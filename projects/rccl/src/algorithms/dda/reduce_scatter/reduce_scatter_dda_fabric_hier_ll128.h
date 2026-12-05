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

// Words of one shard slot, a whole number of slices.
constexpr size_t ddaHierLL128RsSlotWords(size_t bankSize, int scaleIn, int nGroups) {
  return ddaLLSlotPkts(bankSize, sizeof(uint64_t) * (size_t)ddaHierLL128RsSlots(scaleIn, nGroups),
                       (size_t)kDdaLL128WireWordsPerSlice);
}

// Payload bytes and wire offset of slice s of a shard.
struct DdaHierLL128Slice {
  size_t byte;
  size_t wire;
  int bytes;
  __device__ __forceinline__ DdaHierLL128Slice(size_t s, size_t shardBytes)
    : byte(s * (size_t)kDdaLL128DataBytesPerSlice), wire(s * (size_t)kDdaLL128WireWordsPerSlice) {
    const size_t rem = shardBytes - byte;
    bytes = rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;
  }
};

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
  uint64_t bankWords;
  uint64_t flag;
  DdaKernelParams params;
  int S, G, rank, inRank, upRank, pkg0, sumSlot0, lane, laneWord;
  bool flagLane;

  __device__ __forceinline__ DdaHierLL128Rs(T* const* __restrict__ peerScratch_, T* recvbuff, const T* sendbuff,
                                            size_t shardBytes_, size_t srcStride_, int rank_, int scaleInRt,
                                            int nGroupsRt, uint32_t flag32, size_t bankSize, DdaKernelParams params_)
    : peerScratch(peerScratch_), srcBytes(reinterpret_cast<const int8_t*>(sendbuff)),
      dstBytes(reinterpret_cast<int8_t*>(recvbuff)), shardBytes(shardBytes_), srcStride(srcStride_),
      params(params_), rank(rank_) {
    S = ScaleIn ? ScaleIn : scaleInRt;
    G = NGroups ? NGroups : nGroupsRt;
    inRank = rank % S;
    upRank = rank / S;
    pkg0 = rank - inRank;
    lane = threadIdx.x % kDdaLL128Warp;
    laneWord = 2 * lane;
    flagLane = ddaLL128IsFlagLane(lane);
    flag = ((uint64_t)flag32 << 32) | (uint64_t)flag32;
    slotWords = ddaHierLL128RsSlotWords(bankSize, S, G);
    bankWords = (uint64_t)(flag32 & 1u) * (uint64_t)(bankSize / sizeof(uint64_t));
    // Slot of the partial sums, the last (G - 1) of a bank.
    sumSlot0 = (S - 1) * G;
    mine = reinterpret_cast<const uint64_t*>(peerScratch[rank]) + bankWords;
  }

  // Phase A: for each other rank of my package, i places up, the G shards of ranks with its place in their package.
  // I am its copy S - i, so my pushes take its slots (S - i - 1) * G + package.
  __device__ __forceinline__ void push(size_t s) const {
    const DdaHierLL128Slice sl(s, shardBytes);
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
  }

  // Phase B: package q places up owns, at my place, shard w. Sum my copy of w with my package peers' (their pushes
  // into my slots (j - 1) * G + package) and push that into w's partial-sum slot q, where it is the sum from q places
  // down. False if the comm aborted while waiting.
  __device__ __forceinline__ bool send(size_t s) const {
    const DdaHierLL128Slice sl(s, shardBytes);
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
    return true;
  }

  // Phase C: my shard, my package peers' copies of it (slots (j - 1) * G + upRank) and the G - 1 partial sums,
  // folded in that order, in poll batches. False if the comm aborted while waiting.
  __device__ __forceinline__ bool finish(size_t s) const {
    constexpr int kPollBatch = kDdaLL128RsPollBatch<T>;
    const int nIn = S + G - 2;
    const DdaHierLL128Slice sl(s, shardBytes);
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
    return true;
  }
};

// Every warp takes slices gwarp, gwarp + wstride, ... and runs the three phases on them in the order Pipe gives
// (DdaHierLL128RsPipe). Pipelining lets a warp's in-card pushes (A) overlap its cross-card ones (B): A never waits, B
// waits only on the package peer's A of the same slice, issued an iteration earlier, and C on that and the other
// packages' B of the slice, so every wait is on an operation issued earlier and no order here forms a cycle.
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
  size_t bankSize, // scratch bank size (from host)
  DdaKernelParams params) {
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
  const int warp = __builtin_amdgcn_readfirstlane(threadIdx.x / kDdaLL128Warp);
#else
  const int warp = threadIdx.x / kDdaLL128Warp;
#endif
  const int nwarps = blockDim.x / kDdaLL128Warp;
  const uint32_t flag32 = ddaGetLLEpochInc(epochDev, blockIdx.x, 1);
  const DdaHierLL128Rs<T, ScaleIn, NGroups> rs(peerScratch, recvbuff, sendbuff, shardBytes, srcStride, rank,
                                               scaleInRt, nGroupsRt, flag32, bankSize, params);

  const size_t gwarp = (size_t)blockIdx.x * (size_t)nwarps + (size_t)warp;
  const size_t wstride = (size_t)gridDim.x * (size_t)nwarps;

  if constexpr (Pipe == kDdaHierLL128RsPhased) {
    for (size_t s = gwarp; s < slicesTotal; s += wstride) rs.push(s);
    bool ok = true;
    for (size_t s = gwarp; s < slicesTotal && ok; s += wstride) ok = rs.send(s);
    for (size_t s = gwarp; s < slicesTotal && ok; s += wstride) ok = rs.finish(s);
  } else {
    bool ok = true;
    if (gwarp < slicesTotal) rs.push(gwarp);
    size_t prev = slicesTotal; // the slice before s, still to finish (pipe ABC)
    for (size_t s = gwarp; s < slicesTotal && ok; s += wstride) {
      if (s + wstride < slicesTotal) rs.push(s + wstride);
      ok = rs.send(s);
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
}

// The same three phases with each warp given one of them: warps [0, pushWarps) push, the next sendWarps send, the rest
// finish. Each role sweeps all the slices with a grid-wide index of its own, so its in-card pushes, cross-card sends
// and finishes run at once with no sync inside the block; they couple only through the lines. Pushers never wait,
// senders wait on the package peers' pushers and finishers on those and the other packages' senders, so with every
// block resident no role waits on itself.
template <typename T, int ScaleIn, int NGroups>
__launch_bounds__(kDdaHierLL128RsMaxThreads) __global__ void ddaReduceScatterFabricHierLL128Roles(
  T* const* __restrict__ peerScratch, T* __restrict__ recvbuff, const T* __restrict__ sendbuff, size_t shardBytes,
  size_t srcStride, int rank, int scaleInRt, int nGroupsRt, uint32_t* __restrict__ epochDev, int epochLen,
  size_t slicesTotal, size_t bankSize, DdaKernelParams params, int pushWarps, int sendWarps) {
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
  const int warp = __builtin_amdgcn_readfirstlane(threadIdx.x / kDdaLL128Warp);
#else
  const int warp = threadIdx.x / kDdaLL128Warp;
#endif
  const int nwarps = blockDim.x / kDdaLL128Warp;
  const uint32_t flag32 = ddaGetLLEpochInc(epochDev, blockIdx.x, 1);
  const DdaHierLL128Rs<T, ScaleIn, NGroups> rs(peerScratch, recvbuff, sendbuff, shardBytes, srcStride, rank,
                                               scaleInRt, nGroupsRt, flag32, bankSize, params);

  const int role = warp < pushWarps ? 0 : warp < pushWarps + sendWarps ? 1 : 2;
  const int first = role == 0 ? 0 : role == 1 ? pushWarps : pushWarps + sendWarps;
  const int roleWarps = role == 0 ? pushWarps : role == 1 ? sendWarps : nwarps - pushWarps - sendWarps;
  const size_t idx = (size_t)blockIdx.x * (size_t)roleWarps + (size_t)(warp - first);
  const size_t stride = (size_t)gridDim.x * (size_t)roleWarps;

  if (role == 0) {
    for (size_t s = idx; s < slicesTotal; s += stride) rs.push(s);
  } else if (role == 1) {
    bool ok = true;
    for (size_t s = idx; s < slicesTotal && ok; s += stride) ok = rs.send(s);
  } else {
    bool ok = true;
    for (size_t s = idx; s < slicesTotal && ok; s += stride) ok = rs.finish(s);
  }

  ddaLL128WaitStores();

  ddaSetLLEpoch(epochDev, epochLen, blockIdx.x, gridDim.x, flag32);
}

} // namespace dda::common
