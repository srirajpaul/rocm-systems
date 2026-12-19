/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Hierarchical LL128 reduce-scatter for the DDA fabric path on partitioned cards (gfx1250 DPX). Ranks form G
 * packages of S consecutive ranks (one card); rank r owns output shard r. As in the symmetric
 * ReduceScatter_HierLsaLDST (device/symmetric/hier.cuh), senders sum the package's copies of a shard and store one
 * partial sum into its owner on each other package, so a shard crosses packages once, and finishers sum the package's
 * copies of their own shard with those partial sums. DDA input is not registered, so pushers first copy it into the
 * package peers' scratch. Per slice of a shard:
 *   push:   for each other rank of my package, my copies of the G shards at its place in their packages;
 *   send:   for each other package, my copy of the shard my counterpart there owns plus my package peers' copies;
 *   finish: my shard, my package peers' copies of it and the G - 1 partial sums, into recvbuff.
 * Every remote access is an LL128 store and every wait polls a line flag in my scratch, so there is no barrier. Push
 * never waits, send waits on push and finish on both, so with every block resident nothing waits in a cycle. A slot
 * holds a whole shard and launches alternate between two banks, as in the flat kernel.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include "algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric_ll128.h"

namespace dda::common {

// A block's warps: 3 push, 3 send and the rest finish.
constexpr unsigned kDdaHierLL128RsThreads = 256;
constexpr int kDdaHierLL128RsPushWarps = 3;
constexpr int kDdaHierLL128RsSendWarps = 3;
// Shards whose loads a push warp, and packages whose sums a send warp, has in flight together.
constexpr int kDdaHierLL128RsPushBatch = 4;
constexpr int kDdaHierLL128RsSendBatch = 4;

// Shard slots in a bank: the pushes of my package rank i places up take slots (i - 1) * G + package, then the partial
// sum from the package q + 1 places down takes slot (S - 1) * G + q.
__host__ __device__ constexpr int ddaHierLL128RsSlots(int scaleIn, int nGroups) {
  return (scaleIn - 1) * nGroups + nGroups - 1;
}

// One thread's view of a launch.
template <typename T, bool kAligned>
struct DdaHierLL128Rs {
  T* const* __restrict__ peerScratch;
  const int8_t* src;
  int8_t* dst;
  size_t shardBytes;
  size_t slotWords;
  uint64_t bankWords;
  uint64_t flag;
  DdaKernelParams params;
  int S, G, rank, inRank, upRank, lane;
  bool flagLane;

  __device__ __forceinline__ DdaHierLL128Rs(T* const* __restrict__ peerScratch_, T* recvbuff, const T* sendbuff,
                                            size_t shardBytes_, int rank_, int scaleIn, int nGroups,
                                            uint32_t flag32, size_t bankSize, DdaKernelParams params_)
    : peerScratch(peerScratch_), src(reinterpret_cast<const int8_t*>(sendbuff)),
      dst(reinterpret_cast<int8_t*>(recvbuff)), shardBytes(shardBytes_), params(params_), S(scaleIn), G(nGroups),
      rank(rank_) {
    inRank = rank % S;
    upRank = rank / S;
    lane = threadIdx.x % kDdaLL128Warp;
    flagLane = ddaLL128IsFlagLane(lane);
    slotWords = ddaLL128SlotWords(bankSize, ddaHierLL128RsSlots(S, G), 1);
    bankWords = (uint64_t)(flag32 & 1u) * (uint64_t)(bankSize / sizeof(uint64_t));
    flag = ((uint64_t)flag32 << 32) | (uint64_t)flag32;
  }

  // The rank of my package i places up from me (symm's hierCopyLsa).
  __device__ __forceinline__ int copyUp(int i) const {
    const int in = inRank + i;
    return rank - inRank + (in < S ? in : in - S);
  }

  // The package q + 1 places up from mine (symm's hierPeerUp).
  __device__ __forceinline__ int pkgUp(int q) const {
    const int p = upRank + 1 + q;
    return p < G ? p : p - G;
  }

  // Slice s of slot k in rank r's bank.
  __device__ __forceinline__ uint64_t* slot(int r, int k, size_t s) const {
    return wave::uniform(reinterpret_cast<uint64_t*>(peerScratch[r]) + bankWords + (uint64_t)k * (uint64_t)slotWords +
                         (uint64_t)s * (uint64_t)kDdaLL128WireWordsPerSlice);
  }

  __device__ __forceinline__ int sliceBytes(size_t s) const {
    const size_t rem = shardBytes - s * (size_t)kDdaLL128DataBytesPerSlice;
    return rem < (size_t)kDdaLL128DataBytesPerSlice ? (int)rem : kDdaLL128DataBytesPerSlice;
  }

  // For each of the batch's nb <= kB entries b: acc[b] = my copy of shard(b) plus the n >= 1 lines line(b, k) of my
  // scratch, kPoll lines an entry at a time, all of the batch's in flight together. False on abort.
  template <int kB, int kPoll, typename Shard, typename Line>
  __device__ __forceinline__ bool sum(uint64_t (&acc)[kB][kDdaLL128WordsPerThread], size_t s, int nb, Shard shard,
                                      int n, Line line) const {
    // A past-the-end entry repeats the first and is ignored.
#pragma unroll
    for (int b = 0; b < kB; ++b) {
      ddaLL128LoadRegsBegin<int8_t, kDdaLL128LineElems, kAligned>(
        acc[b], src + (size_t)shard(b < nb ? b : 0) * shardBytes + s * (size_t)kDdaLL128DataBytesPerSlice,
        sliceBytes(s), lane, flagLane);
    }
    for (int base = 0; base < n; base += kPoll) {
      const uint64_t* lines[kB * kPoll];
      bool valid[kB * kPoll];
#pragma unroll
      for (int b = 0; b < kB; ++b) {
#pragma unroll
        for (int k = 0; k < kPoll; ++k) {
          valid[b * kPoll + k] = b < nb && base + k < n;
          lines[b * kPoll + k] = line(b < nb ? b : 0, base + k < n ? base + k : 0);
        }
      }
      uint64_t vr[kB * kPoll][kDdaLL128WordsPerThread];
      if (!ddaLL128RsWaitBatch(lines, valid, 2 * lane, flag, flagLane, params, vr)) return false;
      if (base == 0) {
#pragma unroll
        for (int b = 0; b < kB; ++b) ddaLL128LoadRegsFinish(acc[b], flagLane);
      }
      // As in the flat kernel, flag-lane odd words fold flags, which are never stored.
#pragma unroll
      for (int b = 0; b < kB; ++b) {
#pragma unroll
        for (int u = 0; u < kDdaLL128WordsPerThread; ++u) {
#pragma unroll
          for (int k = 0; k < kPoll; ++k) {
            const uint64_t v = ddaLL128AddWord<T>(acc[b][u], vr[b * kPoll + k][u]);
            acc[b][u] = valid[b * kPoll + k] ? v : acc[b][u];
          }
        }
      }
    }
    return true;
  }

  // For each other rank of my package, i places up, my copies of the G shards at its place. I am its copy S - i, so
  // they take its slots (S - i - 1) * G + package. Part `part` of `parts` takes every parts-th batch of shards.
  __device__ __forceinline__ void push(size_t s, int part, int parts) const {
    const int bytes = sliceBytes(s);
    const size_t byte = s * (size_t)kDdaLL128DataBytesPerSlice;
    constexpr int kBatch = kDdaHierLL128RsPushBatch;
    for (int i = 1; i < S; ++i) {
      const int peer = copyUp(i);
      for (int g0 = part * kBatch; g0 < G; g0 += parts * kBatch) {
        uint64_t regs[kBatch][kDdaLL128WordsPerThread];
#pragma unroll
        for (int k = 0; k < kBatch; ++k) {
          if (g0 + k < G) {
            ddaLL128LoadRegsBegin<int8_t, kDdaLL128LineElems, kAligned>(
              regs[k], src + (size_t)((g0 + k) * S + peer % S) * shardBytes + byte, bytes, lane, flagLane);
          }
        }
        // Keeps every flag-lane shuffle below the batch's loads.
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int k = 0; k < kBatch; ++k) {
          if (g0 + k < G) {
            ddaLL128LoadRegsFinish(regs[k], flagLane);
            ddaLL128StoreWire(slot(peer, (S - i - 1) * G + g0 + k, s) + 2 * lane, regs[k], flag, flagLane);
          }
        }
      }
    }
  }

  // For the package q + 1 places up, my copy of the shard my counterpart there owns plus my package peers' copies
  // (slots (i - 1) * G + package), into the counterpart's slot (S - 1) * G + q; kDdaHierLL128RsSendBatch packages at
  // a time; part `part` of `parts` takes every parts-th batch. False on abort.
  __device__ __forceinline__ bool send(size_t s, int part, int parts) const {
    constexpr int kB = kDdaHierLL128RsSendBatch;
    for (int q0 = part * kB; q0 < G - 1; q0 += parts * kB) {
      const int nb = G - 1 - q0 < kB ? G - 1 - q0 : kB;
      uint64_t acc[kB][kDdaLL128WordsPerThread];
      if (!sum<kB, 1>(
            acc, s, nb, [&](int b) { return pkgUp(q0 + b) * S + inRank; }, S - 1,
            [&](int b, int i) { return slot(rank, i * G + pkgUp(q0 + b), s); })) {
        return false;
      }
#pragma unroll
      for (int b = 0; b < kB; ++b) {
        if (b < nb) {
          ddaLL128StoreWire(slot(pkgUp(q0 + b) * S + inRank, (S - 1) * G + q0 + b, s) + 2 * lane, acc[b], flag,
                            flagLane);
        }
      }
    }
    return true;
  }

  // My shard plus my package peers' copies of it (slots (i - 1) * G + my package) and the G - 1 partial sums, into
  // recvbuff. False on abort.
  __device__ __forceinline__ bool finish(size_t s) const {
    const int nCopies = S - 1;
    uint64_t acc[1][kDdaLL128WordsPerThread];
    if (!sum<1, kDdaLL128RsPollBatch<T>>(
          acc, s, 1, [&](int) { return rank; }, nCopies + G - 1,
          [&](int, int k) { return slot(rank, k < nCopies ? k * G + upRank : nCopies * G + k - nCopies, s); })) {
      return false;
    }
    ddaLL128StoreRegs<int8_t, kDdaLL128LineElems, kAligned>(dst + s * (size_t)kDdaLL128DataBytesPerSlice, acc[0],
                                                            sliceBytes(s), lane, flagLane);
    return true;
  }
};

// A block's warps take one role each, and each role sweeps the block's slices, s = block + j * grid, with an index of
// its own. So pushes, sends and finishes run at once with no sync in the block; they couple only through lines. Slice
// s is on block s % grid in every role and on every rank, so writer and reader use the same epoch flag. A block with
// one slice (a small shard) has its push and send warps split that slice's batches rather than leave all but one idle.
//
// In place (recvbuff aliasing my shard of sendbuff) is safe: only finish reads my shard, and a warp writes a slice
// after reading it.
template <typename T, bool kAligned>
__launch_bounds__(kDdaHierLL128RsThreads) __global__ void ddaReduceScatterFabricHierLL128(
  T* const* __restrict__ peerScratch, // ddaRegionLL128.peersDev
  T* __restrict__ recvbuff, // local user output (one shard)
  const T* __restrict__ sendbuff, // local user input (nRanks shards)
  size_t shardBytes, // multiple of 16
  int rank, int scaleIn, int nGroups,
  uint32_t* __restrict__ epochDev, // per-block LL epoch cells
  int epochLen, size_t slicesTotal,
  size_t bankSize, // scratch bank size (from host)
  DdaKernelParams params) {
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
  const int warp = __builtin_amdgcn_readfirstlane(threadIdx.x / kDdaLL128Warp);
#else
  const int warp = threadIdx.x / kDdaLL128Warp;
#endif
  constexpr int kPush = kDdaHierLL128RsPushWarps;
  constexpr int kSend = kDdaHierLL128RsSendWarps;
  const int role = warp < kPush ? 0 : warp < kPush + kSend ? 1 : 2;
  const int first = role == 0 ? 0 : role == 1 ? kPush : kPush + kSend;
  const int roleWarps = role == 0 ? kPush : role == 1 ? kSend : (int)(blockDim.x / kDdaLL128Warp) - kPush - kSend;
  const size_t blockSlices = (slicesTotal - blockIdx.x + gridDim.x - 1) / gridDim.x;
  const uint32_t flag32 = ddaGetLLEpochInc(epochDev, blockIdx.x, 1);
  const DdaHierLL128Rs<T, kAligned> rs(peerScratch, recvbuff, sendbuff, shardBytes, rank, scaleIn, nGroups, flag32,
                                       bankSize, params);

  // Warp w of a role takes the block's slices j = w, w + roleWarps, ...; with one slice, the push and send warps
  // take parts of it.
  const size_t w = (size_t)(warp - first);
  const int parts = blockSlices == 1 ? roleWarps : 1;
  bool ok = true;
  if (role == 0) {
    for (size_t i = w; i < blockSlices * (size_t)parts; i += (size_t)roleWarps) {
      rs.push((size_t)blockIdx.x + i / (size_t)parts * (size_t)gridDim.x, (int)(i % (size_t)parts), parts);
    }
  } else if (role == 1) {
    for (size_t i = w; i < blockSlices * (size_t)parts && ok; i += (size_t)roleWarps) {
      ok = rs.send((size_t)blockIdx.x + i / (size_t)parts * (size_t)gridDim.x, (int)(i % (size_t)parts), parts);
    }
  } else {
    for (size_t j = w; j < blockSlices && ok; j += (size_t)roleWarps) {
      ok = rs.finish((size_t)blockIdx.x + j * (size_t)gridDim.x);
    }
  }

  ddaLL128WaitStores();

  ddaSetLLEpoch(epochDev, epochLen, blockIdx.x, gridDim.x, flag32);
}

} // namespace dda::common
