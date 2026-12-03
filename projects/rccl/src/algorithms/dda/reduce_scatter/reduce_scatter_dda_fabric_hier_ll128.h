/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include "algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric_ll128.h"

namespace dda::common {

// Each rank's bank has nRanks equal slots, sized exactly as for flat RS.
// Slots [0, packages) hold the sibling's contributions indexed by destination
// package. Slots [packages, 2*packages) hold BF16 partials indexed by source
// package; the local package never sends itself a partial.
static __device__ __forceinline__ bool ddaLL128RsHierSlice(
    bf16* const* peers, bf16* recv, const bf16* send, size_t shardBytes,
    int rank, int packages, size_t slice, size_t bankWords, size_t slotWords,
    uint64_t flag, DdaKernelParams params) {
  const int lane = threadIdx.x % kDdaLL128Warp;
  const bool flagLane = ddaLL128IsFlagLane(lane);
  const size_t byte = slice * kDdaLL128DataBytesPerSlice;
  const int bytes = min(shardBytes - byte, size_t(kDdaLL128DataBytesPerSlice));
  const size_t wire = bankWords + slice * kDdaLL128WireWordsPerSlice + 2 * lane;
  const int myPackage = rank / 2;
  const int parity = rank & 1;
  auto input = [&](int dest) { return reinterpret_cast<const int8_t*>(send) + dest * shardBytes + byte; };
  auto slot = [&](int peer, int row) {
    return reinterpret_cast<uint64_t*>(peers[peer]) + row * slotWords + wire;
  };

  // Publish every opposite-parity shard for this slice before polling our
  // partner. Group the input loads before the flag-lane shuffles and stores.
  constexpr int batch = 4;
  for (int first = 0; first < packages; first += batch) {
    uint64_t data[batch][kDdaLL128WordsPerThread];
#pragma unroll
    for (int i = 0; i < batch; ++i) {
      if (first + i < packages)
        ddaLL128LoadRegsBegin(data[i], input(2 * (first + i) + (parity ^ 1)), bytes, lane, flagLane);
    }
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
    __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
    for (int i = 0; i < batch; ++i) {
      if (first + i < packages) {
        ddaLL128LoadRegsFinish(data[i], flagLane);
        ddaLL128StoreWire(slot(rank ^ 1, first + i), data[i], flag, flagLane);
      }
    }
  }

  uint64_t own[kDdaLL128WordsPerThread], incoming[kDdaLL128WordsPerThread];
  // Rotate destinations across packages, just as in the SIMPLE hierarchy.
  for (int step = 1; step < packages; ++step) {
    int dst = myPackage + step;
    if (dst >= packages) dst -= packages;
    const int dest = 2 * dst + parity;
    ddaLL128LoadRegsBatched(own, input(dest), bytes, lane, flagLane);
    if (!ddaLL128PollWire(slot(rank, dst), incoming, flag, lane, params)) return false;
#pragma unroll
    for (int u = 0; u < kDdaLL128WordsPerThread; ++u)
      own[u] = ddaLL128AddWord<bf16>(own[u], incoming[u]);
    ddaLL128StoreWire(slot(dest, packages + myPackage), own, flag, flagLane);
  }

  // Match SIMPLE's finisher: both local inputs enter the FP32 sum directly;
  // only partials that crossed the scale-up link were rounded to BF16.
  ddaLL128LoadRegsBatched(own, input(rank), bytes, lane, flagLane);
  if (!ddaLL128PollWire(slot(rank, myPackage), incoming, flag, lane, params)) return false;
  constexpr int perWord = sizeof(uint64_t) / sizeof(bf16);
  float sum[kDdaLL128WordsPerThread][perWord];
#pragma unroll
  for (int u = 0; u < kDdaLL128WordsPerThread; ++u) {
    bf16 a[perWord], b[perWord];
    __builtin_memcpy(a, &own[u], sizeof(a));
    __builtin_memcpy(b, &incoming[u], sizeof(b));
#pragma unroll
    for (int j = 0; j < perWord; ++j) sum[u][j] = float(a[j]) + float(b[j]);
  }
  for (int step = 1; step < packages; ++step) {
    int src = myPackage - step;
    if (src < 0) src += packages;
    if (!ddaLL128PollWire(slot(rank, packages + src), incoming, flag, lane, params)) return false;
#pragma unroll
    for (int u = 0; u < kDdaLL128WordsPerThread; ++u) {
      bf16 partial[perWord];
      __builtin_memcpy(partial, &incoming[u], sizeof(partial));
#pragma unroll
      for (int j = 0; j < perWord; ++j) sum[u][j] += float(partial[j]);
    }
  }
#pragma unroll
  for (int u = 0; u < kDdaLL128WordsPerThread; ++u) {
    bf16 result[perWord];
#pragma unroll
    for (int j = 0; j < perWord; ++j) result[j] = bf16(sum[u][j]);
    __builtin_memcpy(&own[u], result, sizeof(result));
  }
  ddaLL128StoreRegs(reinterpret_cast<int8_t*>(recv) + byte, own, bytes, lane, flagLane);
  return true;
}

__global__ __launch_bounds__(kDdaLL128RsMaxThreads)
void ddaReduceScatterFabricHierLL128(bf16* const* peers, bf16* recv, const bf16* send,
                                     size_t shardBytes, int rank, int nRanks, uint32_t* epochDev,
                                     int epochLen, size_t slices, size_t bankSize, DdaKernelParams params) {
  const uint32_t epoch = ddaGetLLEpochInc(epochDev, blockIdx.x, 1);
  const uint64_t flag = (uint64_t(epoch) << 32) | epoch;
  const size_t bankWords = (epoch & 1) * (bankSize / sizeof(uint64_t));
  const size_t slotWords = ddaLL128RsSlotWords(bankSize, nRanks);
  const int warps = blockDim.x / kDdaLL128Warp;
  const size_t first = size_t(blockIdx.x) * warps + threadIdx.x / kDdaLL128Warp;
  for (size_t s = first; s < slices; s += size_t(gridDim.x) * warps) {
    if (!ddaLL128RsHierSlice(peers, recv, send, shardBytes, rank, nRanks / 2, s,
                             bankWords, slotWords, flag, params)) break;
  }
  ddaLL128WaitStores();
  ddaSetLLEpoch(epochDev, epochLen, blockIdx.x, gridDim.x, epoch);
}

} // namespace dda::common
