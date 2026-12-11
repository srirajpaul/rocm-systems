/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Hierarchical LL128 reduce-scatter for the DDA fabric path on partitioned cards (gfx1250 DPX). Ranks form
 * nGroups packages of scaleIn consecutive ranks (one card); rank r owns output shard r. Per slice:
 *   A (push):   push each other rank of my package the shards it reduces for its scale-up peers, into its scratch.
 *   B (send):   for each other package, sum my copy of the shard my counterpart there owns with my package peers'
 *               pushed copies, and push the partial sum into the counterpart's scratch.
 *   C (finish): sum my shard, my package peers' copies and the other packages' partial sums into recvbuff.
 * So a shard crosses packages once, as a partial sum. Every remote access is an LL128 push and every wait polls
 * local scratch; there is no barrier. A never waits, B waits on package peers' A, C on that and remote B, so with
 * every block resident there is no wait cycle.
 * A shard longer than the scratch reuses it as a ring of slices: the readers of a slice credit its writers (an 8B
 * store into the writer's scratch), and a writer reusing the position polls those credits locally first.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include "algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric_ll128.h"

namespace dda::common {

constexpr unsigned kDdaHierLL128RsMaxThreads = kDdaLL128RsMaxThreads;
// Shards (A) or packages (B) whose lines are in flight together.
constexpr int kDdaHierLL128RsBatch = 4;

// Shard slots in a bank: per other rank of the package, one per package (its A pushes), then one per other package
// (the B partial sums).
__host__ __device__ constexpr int ddaHierLL128RsSlots(int scaleIn, int nGroups) {
  return (scaleIn - 1) * nGroups + nGroups - 1;
}

// Credit words per ring position: per other rank of the package a send and a finish credit (its A lines), then one
// per other package (its B partial sum).
__host__ __device__ constexpr int ddaHierLL128RsCredits(int scaleIn, int nGroups) {
  return 2 * (scaleIn - 1) + nGroups - 1;
}

// Ring positions R of a bank: a slice of every slot plus the position's credit words, which follow the slots.
__host__ __device__ constexpr size_t ddaHierLL128RsRing(size_t bankSize, int scaleIn, int nGroups) {
  return bankSize / ((size_t)ddaHierLL128RsSlots(scaleIn, nGroups) * (size_t)kDdaLL128WireBytesPerSlice +
                     (size_t)ddaHierLL128RsCredits(scaleIn, nGroups) * sizeof(uint64_t));
}

// Push and send warps of a block of nwarps (at least 3); the rest finish. A and B move about the same bytes, C reads
// more but writes only local memory.
__host__ __device__ constexpr int ddaHierLL128RsPushWarps(int nwarps) {
  return nwarps * 3 / 8 > 1 ? nwarps * 3 / 8 : 1;
}

// Slice s of every shard takes ring position s % R in generation s / R. The generation rides in the upper half of the
// line flag, so a reader never takes a line an earlier generation left in the position. Generation 0 is the plain
// epoch flag, so a shard that fits the slot is unchanged.
struct DdaHierLL128Slice {
  size_t byte;
  size_t pos;
  size_t wire;
  uint64_t flag;
  uint32_t gen;
  int bytes;
  __device__ __forceinline__ DdaHierLL128Slice(size_t s, size_t shardBytes, size_t ring, uint32_t flag32) {
    pos = s % ring;
    gen = (uint32_t)(s / ring);
    byte = s * (size_t)kDdaLL128DataBytesPerSlice;
    wire = pos * (size_t)kDdaLL128WireWordsPerSlice;
    flag = ((uint64_t)(flag32 + gen) << 32) | (uint64_t)flag32;
    const size_t rem = shardBytes - byte;
    bytes = rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;
  }
};

// One thread's view of a launch. ScaleIn and NGroups are fixed at compile time, or 0 for the runtime values.
template <typename T, int ScaleIn, int NGroups, bool kAligned>
struct DdaHierLL128Rs {
  T* const* __restrict__ peerScratch;
  const int8_t* srcBytes;
  int8_t* dstBytes;
  const uint64_t* mine; // my scratch, this launch's bank
  size_t shardBytes;
  size_t slotWords;
  size_t ring; // R
  size_t slicesTotal;
  uint64_t bankWords;
  uint64_t creditWords; // offset of the credit words in a bank
  uint32_t flag32;
  DdaKernelParams params;
  int S, G, rank, inRank, upRank, pkg0, sumSlot0, lane, laneWord;
  bool flagLane;

  __device__ __forceinline__ DdaHierLL128Rs(T* const* __restrict__ peerScratch_, T* recvbuff, const T* sendbuff,
                                            size_t shardBytes_, int rank_, int scaleInRt, int nGroupsRt,
                                            uint32_t flag32_, size_t bankSize, size_t slicesTotal_,
                                            DdaKernelParams params_)
    : peerScratch(peerScratch_), srcBytes(reinterpret_cast<const int8_t*>(sendbuff)),
      dstBytes(reinterpret_cast<int8_t*>(recvbuff)), shardBytes(shardBytes_), slicesTotal(slicesTotal_),
      flag32(flag32_), params(params_), rank(rank_) {
    S = ScaleIn ? ScaleIn : scaleInRt;
    G = NGroups ? NGroups : nGroupsRt;
    inRank = rank % S;
    upRank = rank / S;
    pkg0 = rank - inRank;
    lane = threadIdx.x % kDdaLL128Warp;
    laneWord = 2 * lane;
    flagLane = ddaLL128IsFlagLane(lane);
    ring = ddaHierLL128RsRing(bankSize, S, G);
    slotWords = ring * (size_t)kDdaLL128WireWordsPerSlice;
    bankWords = (uint64_t)(flag32 & 1u) * (uint64_t)(bankSize / sizeof(uint64_t));
    creditWords = (uint64_t)ddaHierLL128RsSlots(S, G) * (uint64_t)slotWords;
    sumSlot0 = (S - 1) * G;
    mine = reinterpret_cast<const uint64_t*>(peerScratch[rank]) + bankWords;
  }

  __device__ __forceinline__ DdaHierLL128Slice slice(size_t s) const {
    return DdaHierLL128Slice(s, shardBytes, ring, flag32);
  }

  // Credit word c of ring position pos in rank r's bank.
  __device__ __forceinline__ uint64_t* credit(int r, int c, size_t pos) const {
    return reinterpret_cast<uint64_t*>(peerScratch[r]) + bankWords + creditWords + (uint64_t)c * (uint64_t)ring + pos;
  }

  // Wait until my credit words c0 .. c0 + n - 1 of the slice's position say the readers of the generation before are
  // done: this epoch and a count of at least the slice's generation. A lane a word. False on abort.
  __device__ __forceinline__ bool waitCredits(const DdaHierLL128Slice& sl, int c0, int n) const {
    if (sl.gen == 0) return true;
    for (int base = 0; base < n; base += kDdaLL128Warp) {
      const bool mineLane = base + lane < n;
      const uint64_t* const w = credit(rank, c0 + (mineLane ? base + lane : 0), sl.pos);
      int spins = 0;
      while (true) {
        const uint64_t v = mineLane ? ddaLL128LoadWord(w) : 0;
        if (__all(!mineLane || ((uint32_t)(v >> 32) == flag32 && (uint32_t)v >= sl.gen))) break;
        if (params.abortSpinTick(spins)) return false;
      }
    }
    return true;
  }

  // Credit the writers of the lines this phase read, unless no later slice reuses the position: lane k stores
  // generation + 1 with the epoch to writer k's word, f(k) -> (rank, word).
  template <typename F>
  __device__ __forceinline__ void giveCredits(size_t s, const DdaHierLL128Slice& sl, int n, F f) const {
    if (s + ring >= slicesTotal) return;
    // A credit must not overtake the loads of the lines it releases.
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
    asm volatile("s_wait_loadcnt 0x0" ::: "memory");
#else
    __builtin_amdgcn_s_waitcnt(0);
#endif
    const uint64_t v = ((uint64_t)flag32 << 32) | (uint64_t)(sl.gen + 1);
    for (int k = lane; k < n; k += kDdaLL128Warp) {
      int r, c;
      f(k, r, c);
      ddaLL128StoreWord(credit(r, c, sl.pos), v);
    }
  }

  // My package peer j places up wrote my slots (j - 1) * G + package as its push i = S - j, whose send and finish
  // credits are its words 2 * (i - 1) and 2 * (i - 1) + 1.
  __device__ __forceinline__ void pushWriter(int j, int kind, int& r, int& c) const {
    const int in = inRank + j < S ? inRank + j : inRank + j - S;
    r = pkg0 + in;
    c = 2 * (S - j - 1) + kind;
  }

  // A: for each other rank of my package, i places up, the G shards of ranks at its place in their package. I am
  // its copy S - i, so my pushes take its slots (S - i - 1) * G + package. A reused position first waits for its
  // readers' send and finish credits. False on abort.
  __device__ __forceinline__ bool push(size_t s) const {
    const DdaHierLL128Slice sl = slice(s);
    if (!waitCredits(sl, 0, 2 * (S - 1))) return false;
    for (int i = 1; i < S; ++i) {
      const int peerIn = inRank + i < S ? inRank + i : inRank + i - S;
      uint64_t* const area = wave::uniform(reinterpret_cast<uint64_t*>(peerScratch[pkg0 + peerIn]) + bankWords +
                                           (uint64_t)(S - i - 1) * (uint64_t)G * (uint64_t)slotWords + sl.wire);
      for (int base = 0; base < G; base += kDdaHierLL128RsBatch) {
        uint64_t regs[kDdaHierLL128RsBatch][kDdaLL128WordsPerThread];
#pragma unroll
        for (int k = 0; k < kDdaHierLL128RsBatch; ++k) {
          if (base + k < G) {
            ddaLL128LoadRegsBegin<int8_t, kDdaLL128LineElems, kAligned>(
              regs[k], srcBytes + (size_t)((base + k) * S + peerIn) * shardBytes + sl.byte, sl.bytes, lane, flagLane);
          }
        }
        // Keeps every flag-lane shuffle below the batch's loads.
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int k = 0; k < kDdaHierLL128RsBatch; ++k) {
          if (base + k < G) {
            ddaLL128LoadRegsFinish(regs[k], flagLane);
            ddaLL128StoreWire(area + (uint64_t)(base + k) * (uint64_t)slotWords + laneWord, regs[k], sl.flag, flagLane);
          }
        }
      }
    }
    return true;
  }

  // B: package q places up owns, at my place, shard w. Sum my copy of w with my package peers' (slots
  // (j - 1) * G + package) and push it into w's partial-sum slot q. A reused position first waits for the G - 1
  // owners' finish credits; then it credits the pushes it read. False on abort.
  __device__ __forceinline__ bool send(size_t s) const {
    const DdaHierLL128Slice sl = slice(s);
    if (!waitCredits(sl, 2 * (S - 1), G - 1)) return false;
    for (int base = 0; base < G - 1; base += kDdaHierLL128RsBatch) {
      uint64_t acc[kDdaHierLL128RsBatch][kDdaLL128WordsPerThread];
      int pkg[kDdaHierLL128RsBatch];
      bool valid[kDdaHierLL128RsBatch];
#pragma unroll
      for (int k = 0; k < kDdaHierLL128RsBatch; ++k) {
        valid[k] = base + k < G - 1;
        // A past-the-end entry repeats the first package and is ignored.
        pkg[k] = upRank + 1 + (valid[k] ? base + k : 0);
        if (pkg[k] >= G) pkg[k] -= G;
        ddaLL128LoadRegsBegin<int8_t, kDdaLL128LineElems, kAligned>(
          acc[k], srcBytes + (size_t)(pkg[k] * S + inRank) * shardBytes + sl.byte, sl.bytes, lane, flagLane);
      }
      for (int j = 1; j < S; ++j) {
        const uint64_t* lines[kDdaHierLL128RsBatch];
#pragma unroll
        for (int k = 0; k < kDdaHierLL128RsBatch; ++k) {
          lines[k] = mine + (uint64_t)((j - 1) * G + pkg[k]) * (uint64_t)slotWords + sl.wire;
        }
        uint64_t vr[kDdaHierLL128RsBatch][kDdaLL128WordsPerThread];
        if (!ddaLL128RsWaitBatch(lines, valid, laneWord, sl.flag, flagLane, params, vr)) return false;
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
          uint64_t* const slot =
            wave::uniform(reinterpret_cast<uint64_t*>(peerScratch[pkg[k] * S + inRank]) + bankWords +
                          (uint64_t)(sumSlot0 + base + k) * (uint64_t)slotWords + sl.wire);
          ddaLL128StoreWire(slot + laneWord, acc[k], sl.flag, flagLane);
        }
      }
    }
    giveCredits(s, sl, S - 1, [this](int k, int& r, int& c) { pushWriter(k + 1, 0, r, c); });
    return true;
  }

  // C: my shard, my package peers' copies of it (slots (j - 1) * G + upRank) and the G - 1 partial sums, in poll
  // batches. Then it credits the pushes and partial sums it read. False on abort.
  __device__ __forceinline__ bool finish(size_t s) const {
    constexpr int kPollBatch = kDdaLL128RsPollBatch<T>;
    const int nIn = S + G - 2;
    const DdaHierLL128Slice sl = slice(s);
    uint64_t acc[kDdaLL128WordsPerThread];
    ddaLL128LoadRegsBegin<int8_t, kDdaLL128LineElems, kAligned>(acc, srcBytes + (size_t)rank * shardBytes + sl.byte,
                                                                sl.bytes, lane, flagLane);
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
      if (!ddaLL128RsWaitBatch(lines, valid, laneWord, sl.flag, flagLane, params, vr)) return false;
      if (base == 0) ddaLL128LoadRegsFinish(acc, flagLane);
      // As in the flat kernel, flag-lane odd words fold flags, which ddaLL128StoreRegs never writes out.
#pragma unroll
      for (int u = 0; u < kDdaLL128WordsPerThread; ++u) {
#pragma unroll
        for (int k = 0; k < kPollBatch; ++k) {
          const uint64_t sum = ddaLL128AddWord<T>(acc[u], vr[k][u]);
          acc[u] = valid[k] ? sum : acc[u];
        }
      }
    }
    ddaLL128StoreRegs<int8_t, kDdaLL128LineElems, kAligned>(dstBytes + sl.byte, acc, sl.bytes, lane, flagLane);
    // Entry S - 1 + q is the partial sum from q + 1 packages down, written by that package's rank at my place into
    // its word 2 * (S - 1) + q.
    giveCredits(s, sl, nIn, [this](int k, int& r, int& c) {
      if (k < S - 1) {
        pushWriter(k + 1, 1, r, c);
      } else {
        const int q = k - (S - 1);
        const int up = upRank - 1 - q;
        r = (up < 0 ? up + G : up) * S + inRank;
        c = 2 * (S - 1) + q;
      }
    });
    return true;
  }
};

// A block's warps take one phase each: the first push, the next send, the rest finish. Each role sweeps all the slices
// with a grid-wide index of its own, so in-card pushes, cross-card sends and finishes run at once with no sync in the
// block; they couple only through lines and credits. Waits on a reused position are on readers of an earlier slice,
// and every warp takes its slices in increasing order, so with every block resident any ring length is free of
// cycles.
//
// In place (recvbuff aliasing my shard of sendbuff) is safe: only C reads my shard, and a warp finishes a slice
// after reading it.
template <typename T, int ScaleIn, int NGroups, bool kAligned>
__launch_bounds__(kDdaHierLL128RsMaxThreads) __global__ void ddaReduceScatterFabricHierLL128(
  T* const* __restrict__ peerScratch, // ddaPeerPtrsDev: scratch bases
  T* __restrict__ recvbuff, // local user output (one shard)
  const T* __restrict__ sendbuff, // local user input (nRanks shards)
  size_t shardBytes, // multiple of 16
  int rank, int scaleInRt, int nGroupsRt,
  uint32_t* __restrict__ epochDev, // per-block LL epoch cells
  int epochLen, size_t slicesTotal,
  size_t bankSize, // scratch bank the tier uses (from host)
  DdaKernelParams params) {
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
  const int warp = __builtin_amdgcn_readfirstlane(threadIdx.x / kDdaLL128Warp);
#else
  const int warp = threadIdx.x / kDdaLL128Warp;
#endif
  const int nwarps = blockDim.x / kDdaLL128Warp;
  const int pushWarps = ddaHierLL128RsPushWarps(nwarps);
  const int role = warp < pushWarps ? 0 : warp < 2 * pushWarps ? 1 : 2;
  const int first = role * pushWarps;
  const int roleWarps = role < 2 ? pushWarps : nwarps - 2 * pushWarps;
  // Slices go to blocks first, so a shard of few slices spreads over the grid.
  const size_t idx = (size_t)(warp - first) * (size_t)gridDim.x + (size_t)blockIdx.x;
  const size_t stride = (size_t)gridDim.x * (size_t)roleWarps;
  const uint32_t flag32 = ddaGetLLEpochInc(epochDev, blockIdx.x, 1);
  const DdaHierLL128Rs<T, ScaleIn, NGroups, kAligned> rs(peerScratch, recvbuff, sendbuff, shardBytes, rank,
                                                         scaleInRt, nGroupsRt, flag32, bankSize, slicesTotal, params);

  bool ok = true;
  if (role == 0) {
    for (size_t s = idx; s < slicesTotal && ok; s += stride) ok = rs.push(s);
  } else if (role == 1) {
    for (size_t s = idx; s < slicesTotal && ok; s += stride) ok = rs.send(s);
  } else {
    for (size_t s = idx; s < slicesTotal && ok; s += stride) ok = rs.finish(s);
  }

  ddaLL128WaitStores();

  ddaSetLLEpoch(epochDev, epochLen, blockIdx.x, gridDim.x, flag32);
}

} // namespace dda::common
