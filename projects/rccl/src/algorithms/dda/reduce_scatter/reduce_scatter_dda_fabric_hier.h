/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#pragma once

#include "sym_kernels.h"
#include "symmetric/data_ops.h"

namespace dda::hier_rs {

// Adapted from the symmetric HierLsaLDST reduce-scatter for DDA's packed sibling scratch.
// Rank of scaleUp s + 1 places up from ours: where our s-th send goes, and whose credits we wait on.
static __device__ __forceinline__ int rsHierPeerUp(ncclTeam scaleUp, int s) {
  int r = scaleUp.rank + 1 + s;
  return r >= scaleUp.nRanks ? r - scaleUp.nRanks : r;
}

// Rank of scaleUp s + 1 places down from ours: whose send lands in our s-th slot.
static __device__ __forceinline__ int rsHierPeerDown(ncclTeam scaleUp, int s) {
  int r = scaleUp.rank - 1 - s;
  return r < 0 ? r + scaleUp.nRanks : r;
}

// This block's slots for a round on the given rank of scaleUp, one per other package. Rounds alternate
// between two sets so senders can store a round while the owners' finishers still read the one before.
static __device__ char* rsHierSlots(ncclDevComm const& comm, ncclTeam scaleUp, ncclDevResourceHandle slotsBuf, int peer,
                                    uint64_t round, size_t chunkBytes) {
  size_t roundBytes = size_t(scaleUp.nRanks - 1) * chunkBytes;
  return (char*)ncclGetResourceBufferLsaPointer(comm, slotsBuf, ncclTeamRankToLsa(comm, scaleUp, peer)) +
         (2 * blockIdx.x + (round & 1)) * roundBytes;
}

// How the hierarchical ReduceScatter runs reduceBatch: plain loads through the global aperture, the
// packages' slots written side by side, and each group of sources in flight together.
struct rsHierBatchMode : ReduceBatchMode {
  using SrcSpace = GMemApertureTag;
  static constexpr bool Interleave = true;
  static constexpr bool Overlap = true;
};

// A sender's part of a round: for each other package, sums our package's copies of the block its
// counterpart of us owns and stores that into our slot there.
template <typename T, typename Red, typename Input>
static __device__ void rsHierSend(ncclDevComm const& comm, ncclTeam scaleIn, ncclTeam scaleUp, Red red,
                                  ncclCoopWarpSpan role, Input input, size_t lo,
                                  ncclDevResourceHandle slotsBuf, uint64_t round, int nElts, size_t chunkBytes,
                                  bool aligned) {
  reduceBatch</*PostOp=*/false, rsHierBatchMode>(
    role, /*inPlace=*/false, /*nBatch=*/scaleUp.nRanks - 1, nElts, GMemApertureTag(), /*dstAlignMin=*/16,
    /*getDst=*/
    [&] __device__(int s) -> T* {
      return (T*)(rsHierSlots(comm, scaleUp, slotsBuf, rsHierPeerUp(scaleUp, s), round, chunkBytes) + s * chunkBytes);
    },
    red, /*nSrcs=*/scaleIn.nRanks,
    /*getSrc=*/
    [&] __device__(int s, int i) -> T* {
      return input(i, ncclTeamRankToWorld(comm, scaleUp, rsHierPeerUp(scaleUp, s))) + lo;
    },
    /*srcPtrCommonMask=*/aligned ? 15u : 0u, /*getSrcPtrMasked=*/[&] __device__(int) -> unsigned { return 0u; });
}

// A finisher's part of a round: sums our package's copies of our own block with the sums the other
// packages stored into our slots, and writes that to output with the post-op applied.
template <typename T, typename Red, typename Input>
static __device__ void rsHierFinish(ncclDevComm const& comm, ncclTeam scaleIn, ncclTeam scaleUp, Red red,
                                    ncclCoopWarpSpan role, Input input, size_t lo, char const* slots,
                                    T* output, int nElts, size_t chunkBytes, bool aligned) {
  size_t const slotElts = chunkBytes / sizeof(T);
  reduceBatch</*PostOp=*/true, rsHierBatchMode>(
    role, /*inPlace=*/false, /*nBatch=*/1, nElts, GMemApertureTag(), /*dstAlignMin=*/16,
    /*getDst=*/[&] __device__(int) -> T* { return output; }, red, /*nSrcs=*/scaleIn.nRanks + scaleUp.nRanks - 1,
    /*getSrc=*/
    [&] __device__(int, int i) -> T* {
      return i < scaleIn.nRanks ? input(i, comm.rank) + lo :
                                  (T*)slots + size_t(i - scaleIn.nRanks) * slotElts;
    },
    /*srcPtrCommonMask=*/aligned ? 15u : 0u, /*getSrcPtrMasked=*/[&] __device__(int) -> unsigned { return 0u; });
}

// This block's row of rsHierFlags on the given rank of scaleUp.
static __device__ uint64_t* rsHierFlagRow(ncclDevComm const& comm, ncclTeam scaleUp, ncclDevResourceHandle flagsBuf,
                                          int peer) {
  return (uint64_t*)ncclGetResourceBufferLsaPointer(comm, flagsBuf, ncclTeamRankToLsa(comm, scaleUp, peer)) +
         blockIdx.x * ncclSymkRsHierFlagsPerBlock(scaleUp.nRanks);
}

// Spins until each of the n flags starting at flags reaches target, then orders the caller's later
// accesses after what their raisers did before raising them.
static __device__ void rsHierWaitFlags(ncclDevComm const& comm, uint64_t* flags, int n, uint64_t target) {
  uint32_t steps = 0;
  NVCC_PRAGMA_UNROLL_DISABLED
  for (int s = 0; s < n; s++) {
    cuda::atomic_ref<uint64_t> flag(flags[s]);
    while (flag.load(cuda::memory_order_relaxed) < target) {
      if (nccl::utility::testAbort(comm.abortFlag, steps)) return;
    }
  }
  cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
}

// Block b on each tile consumes the same [lo, hi) range in each packed shard.
static __device__ void stageSiblingShards(hip_bfloat16 const* __restrict__ send, hip_bfloat16* __restrict__ scratch,
                                         int rank, int shardCount, size_t count, size_t lo, size_t hi, int lane, int width) {
  constexpr size_t packElts = sizeof(uint4) / sizeof(hip_bfloat16);
  size_t scalarLo = lo;
  auto src = send + (1 - (rank & 1)) * count;
  if (((uintptr_t(src + lo) | uintptr_t(scratch + lo) | (count * sizeof(*send))) & 15) == 0) {
    scalarLo = hi - (hi - lo) % packElts;
    for (size_t i = lo + lane * packElts; i < scalarLo; i += width * packElts) {
      using Pack = unsigned int __attribute__((ext_vector_type(4)));
      int first = 0;
      for (; first + 4 <= shardCount; first += 4) {
        Pack values[4];
#pragma unroll
        for (int row = 0; row < 4; row++) {
          values[row] = *reinterpret_cast<Pack const*>(src + 2 * (first + row) * count + i);
        }
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
        // Keep the scheduler from sinking a shard load past the previous shard's store.
        asm volatile("" : "+v"(values[0]), "+v"(values[1]), "+v"(values[2]), "+v"(values[3]));
#endif
#pragma unroll
        for (int row = 0; row < 4; row++) {
          *reinterpret_cast<Pack*>(scratch + (first + row) * count + i) = values[row];
        }
      }
      // A communicator can have any number of complete pairs, including fewer than four.
      for (; first < shardCount; first++) {
        *reinterpret_cast<Pack*>(scratch + first * count + i) =
          *reinterpret_cast<Pack const*>(src + 2 * first * count + i);
      }
    }
  }
  for (size_t i = scalarLo + lane; i < hi; i += width) {
    for (int row = 0; row < shardCount; row++) scratch[row * count + i] = src[2 * row * count + i];
  }
}

// Two-level ReduceScatter: LD within a package, ST one partial sum per other package, so a block crosses packages once.
// Sender and finisher warps run concurrently, handing off through double-buffered slots with ready and credit flags.
template <bool StageInKernel, int ExtraStageWarps = 0, bool RemotePush = false>
__global__ __launch_bounds__(ncclSymkMaxThreads + ExtraStageWarps * 32)
void ddaReduceScatterHier(ncclSymkDevComm kcomm, hip_bfloat16 const* send, hip_bfloat16* recv, void* const* peers,
                          size_t count, size_t cellsPerBlock) {
  int rank = kcomm.devComm.rank;
  // Scale-up destinations have our parity. Our sibling stages the matching shards.
  static_assert(!RemotePush || (StageInKernel && ExtraStageWarps == 8));
  auto stagedInput = static_cast<hip_bfloat16*>(peers[RemotePush ? rank : (rank ^ 1)]);
  size_t blockElts = cellsPerBlock * (NCCL_SYM_KERNEL_CELL_SIZE / sizeof(hip_bfloat16));
  size_t lo = blockIdx.x * blockElts;
  size_t hi = min(lo + blockElts, count);
  bool aligned = ((uintptr_t(send) | uintptr_t(recv) | (count * sizeof(hip_bfloat16))) & 15) == 0;
  using Acc = ncclSymkAccumType<FuncSum, hip_bfloat16, false>::Type;
  FuncSum<Acc> red(0);
  auto shard = [&] __device__(int copy, int dest) -> hip_bfloat16* {
    if (copy == 0) return const_cast<hip_bfloat16*>(send) + dest * count;
    return stagedInput + (dest / 2) * count;
  };
  auto const& comm = kcomm.devComm;
  size_t const chunkBytes = kcomm.rsHierChunkSize;
  size_t const RoundElts = chunkBytes / sizeof(hip_bfloat16);
  ncclLsaBarrierSession<ncclCoopCta> bar{ncclCoopCta(), comm, ncclTeamTagLsa(), blockIdx.x};
  ncclTeam lsa = ncclTeamLsa(comm);
  ncclTeam scaleIn = ncclTeamInnerFactor(lsa, kcomm.hierScaleInSize);
  ncclTeam scaleUp = ncclTeamOuterFactor(lsa, kcomm.hierScaleInSize);
  // There is one packed shard per destination in this tile's scale-up team.
  int shardCount = scaleUp.nRanks;
  int nPeers = shardCount - 1;
  ncclDevResourceHandle slotsBuf = kcomm.rsHierSlots;
  ncclDevResourceHandle flagsBuf = kcomm.rsHierFlags;
  uint64_t* flags = (uint64_t*)ncclGetResourceBufferLocalPointer(comm, flagsBuf) +
                    blockIdx.x * ncclSymkRsHierFlagsPerBlock(scaleUp.nRanks);
  uint64_t* ready = flags;
  uint64_t* credit = flags + scaleUp.nRanks;
  // Peers never write the round count, so it carries over from this block's last launch.
  uint64_t seq = flags[nPeers];

  // Per element, a sender reads every package rank's copy of the block for each other package, and a
  // finisher reads every package rank's copy of ours plus a slot per other package. Split the warps in
  // that proportion, keeping at least one of each.
  int nWarps = blockDim.x / WARP_SIZE;
  int sendReads = scaleIn.nRanks * nPeers;
  int allReads = sendReads + scaleIn.nRanks + nPeers;
  int nSendWarps = ExtraStageWarps != 0 ? 4 : min(max((2 * nWarps * sendReads + allReads) / (2 * allReads), 1), nWarps - 1);
  int warp = threadIdx.x / WARP_SIZE;
  static_assert(ExtraStageWarps == 0 ||
                (StageInKernel && (ExtraStageWarps == 8 || ExtraStageWarps == 12 || ExtraStageWarps == 16)));
  auto stageDst = static_cast<hip_bfloat16*>(peers[RemotePush ? (rank ^ 1) : rank]);

  ncclCoopNamedBarrierInit();
  if constexpr (StageInKernel) {
    size_t primeHi = ExtraStageWarps != 0 ? min(hi, lo + RoundElts) : hi;
    stageSiblingShards(send, stageDst, rank, shardCount, count, lo, primeHi, threadIdx.x, blockDim.x);
    // Every producing lane orders its remote stores before the CTA publishes readiness.
    if constexpr (RemotePush) cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
    bar.sync(ncclCoopCta(), cuda::memory_order_acq_rel);
    if constexpr (RemotePush) cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
  } else {
    bar.sync(ncclCoopCta(), cuda::memory_order_acquire);
  }

  uint64_t round = 0;
  NVCC_PRAGMA_UNROLL_DISABLED
  for (; lo < hi; lo += RoundElts, round++) {
    int n = int(min(RoundElts, hi - lo));
    if constexpr (ExtraStageWarps != 0) {
      // Dedicated copy warps stage the next chunk while the lower eight warps reduce this one.
      if (warp >= 8) {
        size_t nextLo = lo + RoundElts;
        if (nextLo < hi) {
          ncclCoopWarpSpan copy(8, ExtraStageWarps, 2);
          stageSiblingShards(send, stageDst, rank, shardCount, count, nextLo, min(hi, nextLo + RoundElts),
                             copy.thread_rank(), copy.size());
          cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
          copy.sync();
          // The unused final credit word carries the sibling's staging-ready sequence.
          if (copy.thread_rank() == 0) {
            int siblingLsa = ncclTeamRankToLsa(comm, scaleIn, scaleIn.rank ^ 1);
            auto siblingFlags = static_cast<uint64_t*>(ncclGetResourceBufferLsaPointer(comm, flagsBuf, siblingLsa));
            size_t endOfRow = (blockIdx.x + 1) * ncclSymkRsHierFlagsPerBlock(scaleUp.nRanks);
            cuda::atomic_ref<uint64_t>(siblingFlags[endOfRow - 1]).store(seq + round + 2, cuda::memory_order_release);
          }
        }
        continue;
      }
    }
    bool sender = warp < nSendWarps;
    ncclCoopWarpSpan role(sender ? 0 : nSendWarps, sender ? nSendWarps : nWarps - ExtraStageWarps - nSendWarps,
                          sender ? 0 : 1);
    if constexpr (ExtraStageWarps != 0) {
      if (round != 0) {
        if (role.thread_rank() == 0) rsHierWaitFlags(comm, credit + nPeers, 1, seq + round + 1);
        role.sync();
        if constexpr (RemotePush) cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
      }
    }
    if (sender) {
      // The opening barrier frees the slots for this launch's first two rounds. After that, a round's
      // slots last held the round two back, which each owner credits once it has read it.
      if (round >= 2) {
        if (role.thread_rank() == 0) rsHierWaitFlags(comm, credit, nPeers, seq + round - 1);
        role.sync();
      }
      rsHierSend<hip_bfloat16>(comm, scaleIn, scaleUp, red, role, shard, lo, slotsBuf, round, n, chunkBytes, aligned);
      role.sync();
      if (role.thread_rank() == 0) {
        cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
        NVCC_PRAGMA_UNROLL_DISABLED
        for (int s = 0; s < nPeers; s++) {
          cuda::atomic_ref<uint64_t>(rsHierFlagRow(comm, scaleUp, flagsBuf, rsHierPeerUp(scaleUp, s))[s])
            .store(seq + round + 1, cuda::memory_order_relaxed);
        }
      }
    } else {
      char const* slots = rsHierSlots(comm, scaleUp, slotsBuf, scaleUp.rank, round, chunkBytes);
      if (role.thread_rank() == 0) rsHierWaitFlags(comm, ready, nPeers, seq + round + 1);
      role.sync();
      rsHierFinish<hip_bfloat16>(comm, scaleIn, scaleUp, red, role, shard, lo, slots, recv + lo, n, chunkBytes,
                                aligned);
      role.sync();
      if (role.thread_rank() == 0) {
        cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
        NVCC_PRAGMA_UNROLL_DISABLED
        for (int s = 0; s < nPeers; s++) {
          uint64_t* row = rsHierFlagRow(comm, scaleUp, flagsBuf, rsHierPeerDown(scaleUp, s));
          cuda::atomic_ref<uint64_t>(row[scaleUp.nRanks + s])
            .store(seq + round + 1, cuda::memory_order_relaxed);
        }
      }
    }
  }
  if (threadIdx.x == 0) flags[nPeers] = seq + round;

  bar.sync(ncclCoopCta(), cuda::memory_order_release);
}

} // namespace dda::hier_rs
