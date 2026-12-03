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

// Every warp runs phase A for its slices, then B, then C. ScaleIn and NGroups are the package size and count when
// fixed at compile time, else 0.
template <typename T, int ScaleIn, int NGroups>
__launch_bounds__(kDdaHierLL128RsMaxThreads) __global__ void ddaReduceScatterFabricHierLL128(
  T* const* __restrict__ peerScratch, // ddaPeerPtrsDev: scratch bases
  T* __restrict__ recvbuff, // local user output (one shard)
  const T* __restrict__ sendbuff, // local user input (nRanks shards)
  size_t shardBytes, // per-rank shard payload; multiple of 16
  int rank, int scaleInRt, int nGroupsRt,
  uint32_t* __restrict__ epochDev, // per-block LL epoch cells
  int epochLen, // number of cells in epochDev
  size_t slicesTotal, // slices per shard
  size_t bankSize, // scratch bank size (from host)
  DdaKernelParams params) {
  const int S = ScaleIn ? ScaleIn : scaleInRt;
  const int G = NGroups ? NGroups : nGroupsRt;
  const int inRank = rank % S;
  const int upRank = rank / S;
  const int pkg0 = rank - inRank;

  const int tid = threadIdx.x;
  const int lane = tid % kDdaLL128Warp;
  const int laneWord = 2 * lane;
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
  const int warp = __builtin_amdgcn_readfirstlane(tid / kDdaLL128Warp);
#else
  const int warp = tid / kDdaLL128Warp;
#endif
  const int nwarps = blockDim.x / kDdaLL128Warp;
  const bool flagLane = ddaLL128IsFlagLane(lane);

  const uint32_t flag32 = ddaGetLLEpochInc(epochDev, blockIdx.x, 1);
  const uint64_t flag = ((uint64_t)flag32 << 32) | (uint64_t)flag32;
  const size_t slotWords = ddaHierLL128RsSlotWords(bankSize, S, G);
  const uint64_t bankWords = (uint64_t)(flag32 & 1u) * (uint64_t)(bankSize / sizeof(uint64_t));
  // Slot of the partial sums, the last (G - 1) of a bank.
  const int sumSlot0 = (S - 1) * G;

  const size_t gwarp = (size_t)blockIdx.x * (size_t)nwarps + (size_t)warp;
  const size_t wstride = (size_t)gridDim.x * (size_t)nwarps;

  const int8_t* srcBytes = reinterpret_cast<const int8_t*>(sendbuff);
  int8_t* dstBytes = reinterpret_cast<int8_t*>(recvbuff);
  const uint64_t* mine = reinterpret_cast<const uint64_t*>(peerScratch[rank]) + bankWords;

  // Phase A: for each other rank of my package, i places up, the G shards of ranks with its place in their package.
  // I am its copy S - i, so my pushes take its slots (S - i - 1) * G + package.
  for (size_t s = gwarp; s < slicesTotal; s += wstride) {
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
            ddaLL128LoadRegsBegin<int8_t>(regs[k], srcBytes + (size_t)(u * S + peerIn) * shardBytes + sl.byte,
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
  // down.
  bool aborted = false;
  for (size_t s = gwarp; s < slicesTotal && !aborted; s += wstride) {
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
        ddaLL128LoadRegsBegin<int8_t>(acc[k], srcBytes + (size_t)(pkg[k] * S + inRank) * shardBytes + sl.byte,
                                      sl.bytes, lane, flagLane);
      }
      for (int j = 1; j < S; ++j) {
        const uint64_t* lines[kDdaHierLL128RsBatch];
#pragma unroll
        for (int k = 0; k < kDdaHierLL128RsBatch; ++k) {
          lines[k] = mine + (uint64_t)((j - 1) * G + pkg[k]) * (uint64_t)slotWords + sl.wire;
        }
        uint64_t vr[kDdaHierLL128RsBatch][kDdaLL128WordsPerThread];
        if (!ddaLL128RsWaitBatch(lines, valid, laneWord, flag, flagLane, params, vr)) {
          aborted = true;
          break;
        }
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
      if (aborted) break;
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
  }

  // Phase C: my shard, my package peers' copies of it (slots (j - 1) * G + upRank) and the G - 1 partial sums,
  // folded in that order, in poll batches.
  constexpr int kPollBatch = kDdaLL128RsPollBatch<T>;
  const int nIn = S + G - 2;
  for (size_t s = gwarp; s < slicesTotal && !aborted; s += wstride) {
    const DdaHierLL128Slice sl(s, shardBytes);
    uint64_t acc[kDdaLL128WordsPerThread];
    ddaLL128LoadRegsBegin<int8_t>(acc, srcBytes + (size_t)rank * shardBytes + sl.byte, sl.bytes, lane, flagLane);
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
      if (!ddaLL128RsWaitBatch(lines, valid, laneWord, flag, flagLane, params, vr)) {
        aborted = true;
        break;
      }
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
    if (aborted) break;
    ddaLL128StoreRegs<int8_t>(dstBytes + sl.byte, acc, sl.bytes, lane, flagLane);
  }

  ddaLL128WaitStores();

  ddaSetLLEpoch(epochDev, epochLen, blockIdx.x, gridDim.x, flag32);
}

} // namespace dda::common
