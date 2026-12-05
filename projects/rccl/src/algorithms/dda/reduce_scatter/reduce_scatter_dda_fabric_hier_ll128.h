/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Hierarchical LL128-protocol reduce-scatter device kernel for the DDA fabric
 * path on partitioned cards (gfx1250 DPX). The two levels of the hierarchical
 * DDA kernel (reduce_scatter_dda_fabric_hier.h) with every handoff an LL128
 * push (CollCommon_ll128.h lines: 120B of payload and an epoch flag), so a
 * shard crosses packages once, as a partial sum, and no flag, credit or
 * barrier is needed beyond the lines themselves.
 *
 * Ranks form packages of scaleIn consecutive ranks (one card) and nGroups
 * packages. Rank r owns output shard r.
 *   Phase A (push): send each other rank of my package the shards it sums for
 *     its scale-up peers and itself, those of ranks with its place in their
 *     package, into its scratch.
 *   Phase B (send): for each other package, sum my copy of the shard my
 *     counterpart there owns with the copies my package peers pushed me, and
 *     push that partial sum into the counterpart's scratch.
 *   Phase C (finish): sum my own shard, my package peers' copies of it and the
 *     other packages' partial sums into recvbuff.
 * Every remote access is a push and every wait polls local scratch. A never
 * waits, B waits on package peers' A, C on package peers' A and remote B, so
 * with every block resident there is no wait cycle.
 * A shard longer than a scratch slot runs in one launch by reusing the slot
 * as a ring of slices: the readers of a slice credit its writers (an 8B
 * store into the writer's scratch), and a writer reusing the position polls
 * those credits locally first.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include "algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric_ll128.h"

namespace dda::common {

// Block size the kernel is compiled for, as the flat LL128 reduce-scatter.
constexpr unsigned kDdaHierLL128RsMaxThreads = kDdaLL128RsMaxThreads;
// Shards (phase A) or packages (phase B) whose lines are in flight together.
constexpr int kDdaHierLL128RsBatch = 4;

// Shard slots in a bank: per other rank of the package, one per package (what it pushes in phase A), then one
// per other package (the partial sums phase B pushes).
__host__ __device__ constexpr int ddaHierLL128RsSlots(int scaleIn, int nGroups) {
  return (scaleIn - 1) * nGroups + nGroups - 1;
}

// Credit words per ring position: per other rank of the package a send and a finish credit (its phase A lines), then
// one per other package (its phase B partial sums).
__host__ __device__ constexpr int ddaHierLL128RsCredits(int scaleIn, int nGroups) {
  return 2 * (scaleIn - 1) + nGroups - 1;
}

// Words of one shard slot, a whole number of slices: the ring positions R a bank holds once each position's credit
// words, which follow the slots, are set aside.
constexpr size_t ddaHierLL128RsSlotWords(size_t bankSize, int scaleIn, int nGroups) {
  const size_t perPos = (size_t)ddaHierLL128RsSlots(scaleIn, nGroups) * (size_t)kDdaLL128WireWordsPerSlice +
                        (size_t)ddaHierLL128RsCredits(scaleIn, nGroups);
  return bankSize / sizeof(uint64_t) / perPos * (size_t)kDdaLL128WireWordsPerSlice;
}

// Payload bytes of slice s of a shard, and its place in the slot ring. The slice's id is s, or with a ring shared
// across launches the launch's first id plus s; id i takes position i % R in generation i / R, so a shard longer than
// a slot, or the next launch, reuses positions once their readers have credited them. With warp rings (stride, the
// grid's warps, non-zero) each warp keeps its own positions instead: its j-th slice s = w + j * stride takes
// position w + (j % D) * stride in generation j / D, D = R / stride, so a position's last user is the same warp's
// slice D before on every rank.
struct DdaHierLL128Slice {
  size_t byte;
  size_t wire;
  size_t pos;
  uint64_t id;
  uint32_t gen;
  int bytes;
  __device__ __forceinline__ DdaHierLL128Slice(size_t s, size_t shardBytes, size_t ring, uint64_t idBase,
                                               size_t stride)
    : byte(s * (size_t)kDdaLL128DataBytesPerSlice), id(idBase + s) {
    if (stride != 0) {
      const size_t depth = ring / stride;
      const size_t j = s / stride;
      pos = s % stride + (j % depth) * stride;
      gen = (uint32_t)(j / depth);
    } else {
      pos = (size_t)(id % ring);
      gen = (uint32_t)(id / ring);
    }
    wire = pos * (size_t)kDdaLL128WireWordsPerSlice;
    const size_t rem = shardBytes - byte;
    bytes = rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;
  }
};

// Set every slice-id cell this block owns (cell e belongs to block e % total) to the next launch's first id, as
// ddaSetLLEpoch does for the epoch; the shared ring's ids then run on across launches.
__device__ __forceinline__ void ddaHierLL128RsSetIds(uint64_t* __restrict__ ids, int len, int flatBlockId, int total,
                                                     uint64_t next) {
  for (int e = flatBlockId + (int)threadIdx.x * total; e < len; e += total * (int)blockDim.x) ids[e] = next;
}

// Wait for the loads before a credit store, which releases the lines they read.
__device__ __forceinline__ void ddaHierLL128RsWaitLoads() {
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
  asm volatile("s_wait_loadcnt 0x0" ::: "memory");
#else
  __builtin_amdgcn_s_waitcnt(0);
#endif
}

// How each warp orders its slices' phases.
enum DdaHierLL128RsPipe : int {
  kDdaHierLL128RsPhased = 0, // A for all its slices, then B for all, then C for all
  kDdaHierLL128RsPipeAB = 1, // A of the next slice, then B of this one; then C for all
  kDdaHierLL128RsPipeABC = 2, // A of the next slice, B of this one, C of the one before
};

// One thread's view of a launch: where its package peers and counterparts are, and the three phases for one slice.
// ScaleIn and NGroups are the package size and count when fixed at compile time, else 0.
template <typename T, int ScaleIn, int NGroups>
struct DdaHierLL128Rs {
  T* const* __restrict__ peerScratch;
  const int8_t* srcBytes;
  int8_t* dstBytes;
  const uint64_t* mine; // my scratch, this launch's bank
  size_t shardBytes; // bytes of each shard this launch reduces
  size_t srcStride; // bytes between consecutive shards in sendbuff
  size_t slotWords;
  size_t ring; // slices a slot holds (R); slices past it reuse positions
  size_t slicesTotal;
  uint64_t idBase; // id of slice 0: 0, or with the shared ring where the last launch's ids ended
  uint64_t bankWords;
  uint64_t creditWords; // offset of the credit words in a bank
  uint32_t flag32;
  DdaKernelParams params;
  int S, G, rank, inRank, upRank, pkg0, sumSlot0, lane, laneWord;
  bool flagLane;
  bool sendCredits; // phase B credits the pushes it read (role warps); else phase C covers both
  bool shared; // one ring over the whole scratch, shared across launches, instead of one per launch in its bank
  size_t warpRing; // pipe ABC warp rings: the grid's warps, and positions are freed by the schedule, not credits; or 0

  __device__ __forceinline__ DdaHierLL128Rs(T* const* __restrict__ peerScratch_, T* recvbuff, const T* sendbuff,
                                            size_t shardBytes_, size_t srcStride_, int rank_, int scaleInRt,
                                            int nGroupsRt, uint32_t flag32_, size_t bankSize, size_t slicesTotal_,
                                            bool sendCredits_, const uint64_t* ringIds, size_t warpRing_,
                                            DdaKernelParams params_)
    : peerScratch(peerScratch_), srcBytes(reinterpret_cast<const int8_t*>(sendbuff)),
      dstBytes(reinterpret_cast<int8_t*>(recvbuff)), shardBytes(shardBytes_), srcStride(srcStride_),
      slicesTotal(slicesTotal_), flag32(flag32_), params(params_), rank(rank_), sendCredits(sendCredits_),
      shared(ringIds != nullptr), warpRing(warpRing_) {
    S = ScaleIn ? ScaleIn : scaleInRt;
    G = NGroups ? NGroups : nGroupsRt;
    inRank = rank % S;
    upRank = rank / S;
    pkg0 = rank - inRank;
    lane = threadIdx.x % kDdaLL128Warp;
    laneWord = 2 * lane;
    flagLane = ddaLL128IsFlagLane(lane);
    slotWords = ddaHierLL128RsSlotWords(bankSize, S, G);
    ring = slotWords / (size_t)kDdaLL128WireWordsPerSlice;
    // The shared ring is the whole region below the id cells: no banks. Its ids were read before the epoch barrier.
    bankWords = shared ? 0 : (uint64_t)(flag32 & 1u) * (uint64_t)(bankSize / sizeof(uint64_t));
    idBase = shared ? ringIds[blockIdx.x] : 0;
    creditWords = (uint64_t)ddaHierLL128RsSlots(S, G) * (uint64_t)slotWords;
    // Slot of the partial sums, the last (G - 1) of a bank.
    sumSlot0 = (S - 1) * G;
    mine = reinterpret_cast<const uint64_t*>(peerScratch[rank]) + bankWords;
  }

  // Line flag of a slice: the epoch, and in the upper half the epoch plus the slice's generation, so a reader never
  // takes a line an earlier generation left in the position. Generation 0 is the plain epoch flag. On the shared ring
  // the slice's id and its complement, unique to the use of the position and never the zero of fresh scratch.
  __device__ __forceinline__ uint64_t lineFlag(const DdaHierLL128Slice& sl) const {
    if (shared) return ((uint64_t)(uint32_t)sl.id << 32) | (uint64_t)(uint32_t)~(uint32_t)sl.id;
    return ((uint64_t)(flag32 + sl.gen) << 32) | (uint64_t)flag32;
  }

  // Whether the slice's position held an earlier slice whose readers must credit it first. Not with warp rings: in pipe
  // ABC a warp's package peer pushes its slice k only after finishing its slice k - 3, and another package's rank at
  // my place sends me its partial of slice k only after finishing its slice k - 2. My send of slice k waits for the
  // former and my finish of it for the latter, so by the time a warp pushes slice j + 1 (sends slice j) it has seen
  // its readers finish its slice j - 4 (j - 4); a ring of at least 5 slices per warp then never overwrites a line still
  // to be read.
  __device__ __forceinline__ bool reuses(const DdaHierLL128Slice& sl) const {
    return sl.gen != 0 && warpRing == 0;
  }

  // Credit word c of ring position pos in rank r's bank.
  __device__ __forceinline__ uint64_t* credit(int r, int c, size_t pos) const {
    return reinterpret_cast<uint64_t*>(peerScratch[r]) + bankWords + creditWords + (uint64_t)c * (uint64_t)ring + pos;
  }

  // Wait until my credit words c(0) .. c(n - 1) of the slice's position say the readers of the slice before it there
  // are done: this epoch and a count of at least its generation, or on the shared ring at least its id - R + 1. Lanes
  // take a word each. False on abort.
  template <typename C>
  __device__ __forceinline__ bool waitCredits(const DdaHierLL128Slice& sl, int n, C c) const {
    for (int base = 0; base < n; base += kDdaLL128Warp) {
      const bool mineLane = base + lane < n;
      const uint64_t* const w = credit(rank, mineLane ? c(base + lane) : 0, sl.pos);
      int spins = 0;
      while (true) {
        const uint64_t v = mineLane ? ddaLL128LoadWord(w) : 0;
        const bool ok = !mineLane || (shared ? v >= sl.id - ring + 1
                                             : (uint32_t)(v >> 32) == flag32 && (uint32_t)v >= sl.gen);
        if (__all(ok)) break;
        if (params.abortSpinTick(spins)) return false;
      }
    }
    return true;
  }

  // Credit the writers of the slice's lines this phase read, unless no later slice reuses the position (the shared
  // ring's next launch always may): lane k stores gen + 1 with the epoch, or the slice's id + 1, to writer k, credit
  // word c(k) given by f(k) -> (rank, word).
  template <typename F>
  __device__ __forceinline__ void giveCredits(size_t s, const DdaHierLL128Slice& sl, int n, F f) const {
    if (warpRing != 0 || (!shared && s + ring >= slicesTotal)) return;
    ddaHierLL128RsWaitLoads();
    const uint64_t v = shared ? sl.id + 1 : ((uint64_t)flag32 << 32) | (uint64_t)(sl.gen + 1);
    for (int k = lane; k < n; k += kDdaLL128Warp) {
      int r, c;
      f(k, r, c);
      ddaLL128StoreWord(credit(r, c, sl.pos), v);
    }
  }

  // My package peer j places up wrote my area-1 slots (j - 1) * G + package as its push i = S - j, whose credits are
  // its words 2 * (i - 1) (send) and 2 * (i - 1) + 1 (finish).
  __device__ __forceinline__ void pushWriter(int j, int kind, int& r, int& c) const {
    const int in = inRank + j < S ? inRank + j : inRank + j - S;
    r = pkg0 + in;
    c = 2 * (S - j - 1) + kind;
  }

  // Phase A: for each other rank of my package, i places up, the G shards of ranks with its place in their package.
  // I am its copy S - i, so my pushes take its slots (S - i - 1) * G + package. A later generation first waits for
  // the readers' credits of the one before: the finish (and, with role warps, the send) of every peer it pushes to.
  // False if the comm aborted while waiting.
  __device__ __forceinline__ bool push(size_t s) const {
    const DdaHierLL128Slice sl(s, shardBytes, ring, idBase, warpRing);
    const uint64_t flag = lineFlag(sl);
    if (reuses(sl)) {
      const bool ok = sendCredits ? waitCredits(sl, 2 * (S - 1), [](int k) { return k; })
                                  : waitCredits(sl, S - 1, [](int k) { return 2 * k + 1; });
      if (!ok) return false;
    }
    for (int i = 1; i < S; ++i) {
      const int peerIn = inRank + i < S ? inRank + i : inRank + i - S;
      uint64_t* const area = wave::uniform(reinterpret_cast<uint64_t*>(peerScratch[pkg0 + peerIn]) + bankWords +
                                           (uint64_t)(S - i - 1) * (uint64_t)G * (uint64_t)slotWords + sl.wire);
      for (int base = 0; base < G; base += kDdaHierLL128RsBatch) {
        uint64_t regs[kDdaHierLL128RsBatch][kDdaLL128WordsPerThread];
#pragma unroll
        for (int k = 0; k < kDdaHierLL128RsBatch; ++k) {
          const int u = base + k;
          if (u < G) {
            ddaLL128LoadRegsBegin<int8_t>(regs[k], srcBytes + (size_t)(u * S + peerIn) * srcStride + sl.byte,
                                          sl.bytes, lane, flagLane);
          }
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int k = 0; k < kDdaHierLL128RsBatch; ++k) {
          const int u = base + k;
          if (u < G) {
            ddaLL128LoadRegsFinish(regs[k], flagLane);
            ddaLL128StoreWire(area + (uint64_t)u * (uint64_t)slotWords + laneWord, regs[k], flag, flagLane);
          }
        }
      }
    }
    return true;
  }

  // Phase B: package q places up owns, at my place, shard w. Sum my copy of w with my package peers' (their pushes
  // into my slots (j - 1) * G + package) and push that into w's partial-sum slot q, where it is the sum from q places
  // down. A later generation first waits for the G - 1 owners' finish credits (my words 2 * (S - 1) + q) of the one
  // before. False if the comm aborted while waiting.
  __device__ __forceinline__ bool send(size_t s) const {
    const DdaHierLL128Slice sl(s, shardBytes, ring, idBase, warpRing);
    const uint64_t flag = lineFlag(sl);
    if (reuses(sl)) {
      const int c0 = 2 * (S - 1);
      if (!waitCredits(sl, G - 1, [c0](int k) { return c0 + k; })) return false;
    }
    for (int base = 0; base < G - 1; base += kDdaHierLL128RsBatch) {
      uint64_t acc[kDdaHierLL128RsBatch][kDdaLL128WordsPerThread];
      int pkg[kDdaHierLL128RsBatch];
      bool valid[kDdaHierLL128RsBatch];
#pragma unroll
      for (int k = 0; k < kDdaHierLL128RsBatch; ++k) {
        const int q = base + k;
        valid[k] = q < G - 1;
        pkg[k] = upRank + 1 + (valid[k] ? q : 0);
        if (pkg[k] >= G) pkg[k] -= G;
        ddaLL128LoadRegsBegin<int8_t>(acc[k], srcBytes + (size_t)(pkg[k] * S + inRank) * srcStride + sl.byte,
                                      sl.bytes, lane, flagLane);
      }
      for (int j = 1; j < S; ++j) {
        const uint64_t* lines[kDdaHierLL128RsBatch];
#pragma unroll
        for (int k = 0; k < kDdaHierLL128RsBatch; ++k) {
          lines[k] = mine + (uint64_t)((j - 1) * G + pkg[k]) * (uint64_t)slotWords + sl.wire;
        }
        uint64_t vr[kDdaHierLL128RsBatch][kDdaLL128WordsPerThread];
        if (!ddaLL128RsWaitBatch(lines, valid, laneWord, flag, flagLane, params, vr)) return false;
        if (j == 1) {
#pragma unroll
          for (int k = 0; k < kDdaHierLL128RsBatch; ++k) ddaLL128LoadRegsFinish(acc[k], flagLane);
        }
#pragma unroll
        for (int k = 0; k < kDdaHierLL128RsBatch; ++k) {
#pragma unroll
          for (int u = 0; u < kDdaLL128WordsPerThread; ++u) acc[k][u] = ddaLL128AddWord<T>(acc[k][u], vr[k][u]);
        }
      }
#pragma unroll
      for (int k = 0; k < kDdaHierLL128RsBatch; ++k) {
        if (valid[k]) {
          const int q = base + k;
          uint64_t* const slot = wave::uniform(reinterpret_cast<uint64_t*>(peerScratch[pkg[k] * S + inRank]) +
                                               bankWords + (uint64_t)(sumSlot0 + q) * (uint64_t)slotWords + sl.wire);
          ddaLL128StoreWire(slot + laneWord, acc[k], flag, flagLane);
        }
      }
    }
    if (sendCredits) {
      giveCredits(s, sl, S - 1, [this](int k, int& r, int& c) { pushWriter(k + 1, 0, r, c); });
    }
    return true;
  }

  // Phase C: my shard, my package peers' copies of it (slots (j - 1) * G + upRank) and the G - 1 partial sums,
  // folded in that order, in poll batches. Then it credits the pushes and partial sums it read. False if the comm
  // aborted while waiting.
  __device__ __forceinline__ bool finish(size_t s) const {
    constexpr int kPollBatch = kDdaLL128RsPollBatch<T>;
    const int nIn = S + G - 2;
    const DdaHierLL128Slice sl(s, shardBytes, ring, idBase, warpRing);
    const uint64_t flag = lineFlag(sl);
    uint64_t acc[kDdaLL128WordsPerThread];
    ddaLL128LoadRegsBegin<int8_t>(acc, srcBytes + (size_t)rank * srcStride + sl.byte, sl.bytes, lane, flagLane);
    for (int base = 0; base < nIn; base += kPollBatch) {
      const uint64_t* lines[kPollBatch];
      bool valid[kPollBatch];
#pragma unroll
      for (int k = 0; k < kPollBatch; ++k) {
        const int e = base + k;
        valid[k] = e < nIn;
        // A past-the-end entry reads the first slot again and is ignored.
        const int slot = !valid[k] ? 0 : e < S - 1 ? e * G + upRank : sumSlot0 + e - (S - 1);
        lines[k] = mine + (uint64_t)slot * (uint64_t)slotWords + sl.wire;
      }
      uint64_t vr[kPollBatch][kDdaLL128WordsPerThread];
      if (!ddaLL128RsWaitBatch(lines, valid, laneWord, flag, flagLane, params, vr)) return false;
      if (base == 0) ddaLL128LoadRegsFinish(acc, flagLane);
      // As the flat kernel: flag-lane odd words fold flags, which ddaLL128StoreRegs never writes out.
#pragma unroll
      for (int u = 0; u < kDdaLL128WordsPerThread; ++u) {
#pragma unroll
        for (int k = 0; k < kPollBatch; ++k) {
          const uint64_t sum = ddaLL128AddWord<T>(acc[u], vr[k][u]);
          acc[u] = valid[k] ? sum : acc[u];
        }
      }
    }
    ddaLL128StoreRegs<int8_t>(dstBytes + sl.byte, acc, sl.bytes, lane, flagLane);
    // Entry e < S - 1 is package peer e + 1's push; entry S - 1 + q the partial sum from q packages down, written by
    // that package's rank at my place into its word 2 * (S - 1) + q.
    giveCredits(s, sl, S + G - 2, [this](int k, int& r, int& c) {
      if (k < S - 1) {
        pushWriter(k + 1, 1, r, c);
      } else {
        const int q = k - (S - 1);
        int up = upRank - 1 - q;
        if (up < 0) up += G;
        r = up * S + inRank;
        c = 2 * (S - 1) + q;
      }
    });
    return true;
  }
};

// Every warp takes slices gwarp, gwarp + wstride, ... and runs the three phases on them in the order Pipe gives
// (DdaHierLL128RsPipe). Pipelining lets a warp's in-card pushes (A) overlap its cross-card ones (B): A never waits, B
// waits only on the package peer's A of the same slice, issued an iteration earlier, and C on that and the other
// packages' B of the slice, so every wait is on an operation issued earlier and no order here forms a cycle.
// A shard longer than a slot reuses slot positions (DdaHierLL128Slice): A of slice s + R waits for the package peer's
// C of slice s, issued an iteration after s, so pipe ABC needs R >= 3 * wstride (the launcher sizes the grid so) and
// the other orders, which finish only after every send, run on one generation.
template <typename T, int ScaleIn, int NGroups, int Pipe = kDdaHierLL128RsPhased>
__launch_bounds__(kDdaHierLL128RsMaxThreads) __global__ void ddaReduceScatterFabricHierLL128(
  T* const* __restrict__ peerScratch, // ddaPeerPtrsDev: scratch bases
  T* __restrict__ recvbuff, // local user output (one shard)
  const T* __restrict__ sendbuff, // local user input (nRanks shards)
  size_t shardBytes, // bytes of each shard this launch reduces; multiple of 16
  size_t srcStride, // bytes between shards in sendbuff (the whole shard, when a launch takes part of it)
  int rank, int scaleInRt, int nGroupsRt,
  uint32_t* __restrict__ epochDev, // per-block LL epoch cells
  int epochLen, // number of cells in epochDev
  size_t slicesTotal, // slices per shard
  size_t bankSize, // scratch bank size, or the shared ring's region (from host)
  uint64_t* __restrict__ ringIds, // my scratch's slice-id cells for the ring shared across launches, else null
  int warpRings, // pipe ABC: each warp keeps its own ring positions, freed by the schedule (DdaHierLL128Rs::reuses)
  DdaKernelParams params) {
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
  const int warp = __builtin_amdgcn_readfirstlane(threadIdx.x / kDdaLL128Warp);
#else
  const int warp = threadIdx.x / kDdaLL128Warp;
#endif
  const int nwarps = blockDim.x / kDdaLL128Warp;
  const size_t gwarp = (size_t)blockIdx.x * (size_t)nwarps + (size_t)warp;
  const size_t wstride = (size_t)gridDim.x * (size_t)nwarps;
  // The context reads this block's id cell before the epoch barrier, so no thread sets it before all have read it.
  const uint32_t flag32 = ddaNextLLEpoch(epochDev, blockIdx.x, 1);
  const bool warpRing = Pipe == kDdaHierLL128RsPipeABC && warpRings != 0 && ringIds == nullptr;
  const DdaHierLL128Rs<T, ScaleIn, NGroups> rs(peerScratch, recvbuff, sendbuff, shardBytes, srcStride, rank,
                                               scaleInRt, nGroupsRt, flag32, bankSize, slicesTotal, false, ringIds,
                                               warpRing ? wstride : 0, params);
  __syncthreads();

  if constexpr (Pipe == kDdaHierLL128RsPhased) {
    bool ok = true;
    for (size_t s = gwarp; s < slicesTotal && ok; s += wstride) ok = rs.push(s);
    for (size_t s = gwarp; s < slicesTotal && ok; s += wstride) ok = rs.send(s);
    for (size_t s = gwarp; s < slicesTotal && ok; s += wstride) ok = rs.finish(s);
  } else {
    bool ok = true;
    if (gwarp < slicesTotal) ok = rs.push(gwarp);
    size_t prev = slicesTotal; // the slice before s, still to finish (pipe ABC)
    for (size_t s = gwarp; s < slicesTotal && ok; s += wstride) {
      if (s + wstride < slicesTotal) ok = rs.push(s + wstride);
      ok = ok && rs.send(s);
      if constexpr (Pipe == kDdaHierLL128RsPipeABC) {
        if (ok && prev < slicesTotal) ok = rs.finish(prev);
        prev = s;
      }
    }
    if constexpr (Pipe == kDdaHierLL128RsPipeABC) {
      if (ok && prev < slicesTotal) ok = rs.finish(prev);
    } else {
      for (size_t s = gwarp; s < slicesTotal && ok; s += wstride) ok = rs.finish(s);
    }
  }

  ddaLL128WaitStores();

  ddaSetLLEpoch(epochDev, epochLen, blockIdx.x, gridDim.x, flag32);
  if (ringIds != nullptr) ddaHierLL128RsSetIds(ringIds, epochLen, blockIdx.x, gridDim.x, rs.idBase + slicesTotal);
}

// The same three phases with each warp given one of them: warps [0, pushWarps) push, the next sendWarps send, the rest
// finish. Each role sweeps all the slices with a grid-wide index of its own, so its in-card pushes, cross-card sends
// and finishes run at once with no sync inside the block; they couple only through the lines. Pushers never wait,
// senders wait on the package peers' pushers and finishers on those and the other packages' senders, so with every
// block resident no role waits on itself. Reused slot positions add waits only on readers of earlier slices, and
// every warp takes its slices in increasing order, so any ring length is free of cycles.
template <typename T, int ScaleIn, int NGroups>
__launch_bounds__(kDdaHierLL128RsMaxThreads) __global__ void ddaReduceScatterFabricHierLL128Roles(
  T* const* __restrict__ peerScratch, T* __restrict__ recvbuff, const T* __restrict__ sendbuff, size_t shardBytes,
  size_t srcStride, int rank, int scaleInRt, int nGroupsRt, uint32_t* __restrict__ epochDev, int epochLen,
  size_t slicesTotal, size_t bankSize, uint64_t* __restrict__ ringIds, DdaKernelParams params, int pushWarps,
  int sendWarps) {
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
  const int warp = __builtin_amdgcn_readfirstlane(threadIdx.x / kDdaLL128Warp);
#else
  const int warp = threadIdx.x / kDdaLL128Warp;
#endif
  const int nwarps = blockDim.x / kDdaLL128Warp;
  const uint32_t flag32 = ddaNextLLEpoch(epochDev, blockIdx.x, 1);
  const DdaHierLL128Rs<T, ScaleIn, NGroups> rs(peerScratch, recvbuff, sendbuff, shardBytes, srcStride, rank,
                                               scaleInRt, nGroupsRt, flag32, bankSize, slicesTotal, true, ringIds, 0,
                                               params);
  __syncthreads();

  const int role = warp < pushWarps ? 0 : warp < pushWarps + sendWarps ? 1 : 2;
  const int first = role == 0 ? 0 : role == 1 ? pushWarps : pushWarps + sendWarps;
  const int roleWarps = role == 0 ? pushWarps : role == 1 ? sendWarps : nwarps - pushWarps - sendWarps;
  const size_t idx = (size_t)blockIdx.x * (size_t)roleWarps + (size_t)(warp - first);
  const size_t stride = (size_t)gridDim.x * (size_t)roleWarps;

  if (role == 0) {
    bool ok = true;
    for (size_t s = idx; s < slicesTotal && ok; s += stride) ok = rs.push(s);
  } else if (role == 1) {
    bool ok = true;
    for (size_t s = idx; s < slicesTotal && ok; s += stride) ok = rs.send(s);
  } else {
    bool ok = true;
    for (size_t s = idx; s < slicesTotal && ok; s += stride) ok = rs.finish(s);
  }

  ddaLL128WaitStores();

  ddaSetLLEpoch(epochDev, epochLen, blockIdx.x, gridDim.x, flag32);
  if (ringIds != nullptr) ddaHierLL128RsSetIds(ringIds, epochLen, blockIdx.x, gridDim.x, rs.idBase + slicesTotal);
}

} // namespace dda::common
