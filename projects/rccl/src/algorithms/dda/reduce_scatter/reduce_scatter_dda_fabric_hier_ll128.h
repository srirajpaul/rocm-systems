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
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include "algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric_ll128.h"

namespace dda::common {

constexpr unsigned kDdaHierLL128RsMaxThreads = kDdaLL128RsMaxThreads;
// Shards (A) or packages (B) whose lines are in flight together.
constexpr int kDdaHierLL128RsBatch = 4;
// Ring positions a warp needs once its slices wrap the scratch (see ddaReduceScatterFabricHierLL128).
constexpr size_t kDdaHierLL128RsRingDepth = 5;

// Shard slots in a bank: per other rank of the package, one per package (its A pushes), then one per other package
// (the B partial sums).
__host__ __device__ constexpr int ddaHierLL128RsSlots(int scaleIn, int nGroups) {
  return (scaleIn - 1) * nGroups + nGroups - 1;
}

// Slices a slot holds: the ring positions R of a bank.
__host__ __device__ constexpr size_t ddaHierLL128RsRing(size_t bankSize, int scaleIn, int nGroups) {
  return bankSize / ((size_t)ddaHierLL128RsSlots(scaleIn, nGroups) * (size_t)kDdaLL128WireBytesPerSlice);
}

// Slice s of every shard. With T warps in the grid, warp w = s % T takes slices w, w + T, ...; its j-th one goes to
// ring position w + (j % D) * T, D = R / T, in generation j / D. The generation rides in the upper half of the line
// flag, so a reader never takes a line an earlier generation left in the position. Generation 0 is the plain epoch
// flag, so a shard that fits the slot is unchanged.
struct DdaHierLL128Slice {
  size_t byte;
  size_t wire;
  uint64_t flag;
  int bytes;
  __device__ __forceinline__ DdaHierLL128Slice(size_t s, size_t shardBytes, size_t warps, size_t depth,
                                               uint32_t flag32) {
    const size_t j = s / warps;
    const size_t pos = s % warps + (j % depth) * warps;
    const uint32_t gen = (uint32_t)(j / depth);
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
  size_t warps; // T
  size_t depth; // D
  uint64_t bankWords;
  uint32_t flag32;
  DdaKernelParams params;
  int S, G, rank, inRank, upRank, pkg0, sumSlot0, lane, laneWord;
  bool flagLane;

  __device__ __forceinline__ DdaHierLL128Rs(T* const* __restrict__ peerScratch_, T* recvbuff, const T* sendbuff,
                                            size_t shardBytes_, int rank_, int scaleInRt, int nGroupsRt,
                                            uint32_t flag32_, size_t bankSize, size_t warps_, DdaKernelParams params_)
    : peerScratch(peerScratch_), srcBytes(reinterpret_cast<const int8_t*>(sendbuff)),
      dstBytes(reinterpret_cast<int8_t*>(recvbuff)), shardBytes(shardBytes_), warps(warps_), flag32(flag32_),
      params(params_), rank(rank_) {
    S = ScaleIn ? ScaleIn : scaleInRt;
    G = NGroups ? NGroups : nGroupsRt;
    inRank = rank % S;
    upRank = rank / S;
    pkg0 = rank - inRank;
    lane = threadIdx.x % kDdaLL128Warp;
    laneWord = 2 * lane;
    flagLane = ddaLL128IsFlagLane(lane);
    const size_t ring = ddaHierLL128RsRing(bankSize, S, G);
    slotWords = ring * (size_t)kDdaLL128WireWordsPerSlice;
    depth = ring / warps;
    bankWords = (uint64_t)(flag32 & 1u) * (uint64_t)(bankSize / sizeof(uint64_t));
    sumSlot0 = (S - 1) * G;
    mine = reinterpret_cast<const uint64_t*>(peerScratch[rank]) + bankWords;
  }

  __device__ __forceinline__ DdaHierLL128Slice slice(size_t s) const {
    return DdaHierLL128Slice(s, shardBytes, warps, depth, flag32);
  }

  // A: for each other rank of my package, i places up, the G shards of ranks at its place in their package. I am
  // its copy S - i, so my pushes take its slots (S - i - 1) * G + package.
  __device__ __forceinline__ void push(size_t s) const {
    const DdaHierLL128Slice sl = slice(s);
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
  }

  // B: package q places up owns, at my place, shard w. Sum my copy of w with my package peers' (slots
  // (j - 1) * G + package) and push it into w's partial-sum slot q. False on abort.
  __device__ __forceinline__ bool send(size_t s) const {
    const DdaHierLL128Slice sl = slice(s);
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
    return true;
  }

  // C: my shard, my package peers' copies of it (slots (j - 1) * G + upRank) and the G - 1 partial sums, in poll
  // batches. False on abort.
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
    return true;
  }
};

// Each warp runs its slices pipelined: iteration j pushes slice j + 1, sends slice j and finishes slice j - 1, so its
// in-card pushes overlap its cross-card ones and every wait is on an operation issued an iteration earlier.
//
// The order also frees ring positions without credits. A package peer's push of slice k comes after its finish of
// k - 3, and a remote send of k after the sender's finish of k - 2. My push of j + 1 follows my send of j - 1, which
// waited for the peer's push of j - 1, so the peer has finished j - 4; my send of j follows my finish of j - 2,
// which waited for the remote sends of j - 2, so those ranks have finished j - 4. A depth of
// kDdaHierLL128RsRingDepth positions per warp therefore never overwrites a line still to be read; the launcher
// sizes the grid so.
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
  const size_t gwarp = (size_t)blockIdx.x * (size_t)nwarps + (size_t)warp;
  const size_t wstride = (size_t)gridDim.x * (size_t)nwarps;
  const uint32_t flag32 = ddaGetLLEpochInc(epochDev, blockIdx.x, 1);
  const DdaHierLL128Rs<T, ScaleIn, NGroups, kAligned> rs(peerScratch, recvbuff, sendbuff, shardBytes, rank,
                                                         scaleInRt, nGroupsRt, flag32, bankSize, wstride, params);

  bool ok = true;
  if (gwarp < slicesTotal) rs.push(gwarp);
  size_t prev = slicesTotal; // the slice before s, still to finish
  for (size_t s = gwarp; s < slicesTotal && ok; s += wstride) {
    if (s + wstride < slicesTotal) rs.push(s + wstride);
    ok = rs.send(s);
    if (ok && prev < slicesTotal) ok = rs.finish(prev);
    prev = s;
  }
  if (ok && prev < slicesTotal) rs.finish(prev);

  ddaLL128WaitStores();

  ddaSetLLEpoch(epochDev, epochLen, blockIdx.x, gridDim.x, flag32);
}

} // namespace dda::common
