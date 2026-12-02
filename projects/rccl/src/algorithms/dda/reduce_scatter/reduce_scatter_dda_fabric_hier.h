/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Hierarchical DDA reduce-scatter kernel for the fabric/VMM path on partitioned
 * cards (gfx1250 DPX). It is the symmetric ReduceScatter_HierLsaLDST kernel
 * (src/device/symmetric/reduce_scatter.cuh) on DDA buffers: package peers read
 * each other's input from DDA scratch, staged either into the owner's scratch
 * or pushed into the reader's, and the landing slots and ready/credit flags
 * live in a region at the top of that scratch.
 *
 * Only the input that package peers read is staged; a rank reads its own copy
 * straight from sendbuff.
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include "symmetric/data_ops.h"

#include "algorithms/dda/device/dda_kernel_params.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h"

namespace dda::common {

// Threads per block that send and finish, as the symmetric kernels launch. Staging overlapped with the
// rounds adds warps beyond these, up to kDdaRsHierMaxThreads. The kernel is built for 256, 512 and 768
// threads and launched with the smallest that fits: a launch bound above the block costs registers.
constexpr int kDdaRsHierThreads = 256;
constexpr int kDdaRsHierMidThreads = 512;
constexpr int kDdaRsHierMaxThreads = 768;
// Threads per warp on gfx1250, for the host to size the extra warps.
constexpr int kDdaRsHierWarpThreads = 32;

// Words in a block's row of flags: the symmetric kernel's ready counts, round count and credit counts, then
// one staging count from each other rank of our package (how many rounds of its input it has staged).
__host__ __device__ constexpr int ddaRsHierFlagsPerBlock(int nGroups, int scaleIn) {
  return ncclSymkRsHierFlagsPerBlock(nGroups) + scaleIn - 1;
}

// Where the kernel stages its input into scratch.
enum DdaRsHierStage : int {
  kDdaRsHierStageHost = 0,    // the host copies it before the launch
  kDdaRsHierStageFirst = 1,   // every warp copies the block's whole range before the rounds
  kDdaRsHierStageOverlap = 2, // every warp copies round 0, then extra warps copy the rest during the rounds;
                              // their counts publish every round, so the kernel skips the opening barrier
};

// With staging overlapped, which rounds go straight into the reading package peer's scratch instead of ours
// (bits of the push mask).
enum DdaRsHierPush : int {
  kDdaRsHierPushFirst = 1, // round 0, which every warp copies
  kDdaRsHierPushRest = 2,  // rounds 1 on, which the staging warps copy
};

// How the hierarchical ReduceScatter runs reduceBatch: plain loads through the global aperture, the
// packages' slots written side by side, and each group of sources in flight together.
struct DdaRsHierBatchMode : ReduceBatchMode {
  using SrcSpace = GMemApertureTag;
  static constexpr bool Interleave = true;
  static constexpr bool Overlap = true;
};

// Where a rank sits: scaleIn is the package (consecutive ranks on one card), scaleUp the ranks with the
// same place in every package. ScaleIn is the package size when known at compile time, else 0.
template <typename T, int ScaleIn>
struct DdaRsHierGeom {
  int rank, scaleIn, nGroups, inRank, upRank;
  size_t nAllElts;
  // Our package's copies of the input, copy 0 our own: sendbuff for us, staged scratch for the others.
  // Held in registers when the package size is known, since stores through the slots would otherwise
  // make every source pointer reload from the peer table. A round reads the others' copies either from
  // their scratch (pulled) or from ours, where they pushed them (see ddaRsHierStageRange); useRound picks.
  T* copies[ScaleIn > 0 ? ScaleIn : 1];
  T* pulled[ScaleIn > 0 ? ScaleIn : 1];
  T* pushed[ScaleIn > 0 ? ScaleIn : 1];
  T* const* inPeers;
  T* selfIn;
  bool pushedNow = false;

  __device__ DdaRsHierGeom(T* const* inPeers_, const T* selfIn_, int rank_, int scaleIn_, int nGroups_,
                           size_t nAllElts_)
    : rank(rank_), scaleIn(ScaleIn > 0 ? ScaleIn : scaleIn_), nGroups(nGroups_), nAllElts(nAllElts_),
      inPeers(inPeers_), selfIn(const_cast<T*>(selfIn_)) {
    inRank = rank % scaleIn;
    upRank = rank / scaleIn;
    if constexpr (ScaleIn > 0) {
#pragma unroll
      for (int i = 0; i < ScaleIn; i++) {
        pulled[i] = i == 0 ? selfIn : inPeers[copyRank(i)];
        pushed[i] = i == 0 ? selfIn : pushedCopy(i);
        copies[i] = pulled[i];
      }
    }
  }

  // World rank of the package rank i places up from ours, so copy 0 is our own.
  __device__ __forceinline__ int copyRank(int i) const {
    int r = inRank + i;
    if (r >= scaleIn) r -= scaleIn;
    return upRank * scaleIn + r;
  }
  // Copy i as pushed into our scratch: block w of it sits at block w - inRank + inRank(copyRank(i)), so it
  // keeps sendbuff's stride. The base can point below our scratch; every block read through it does not.
  __device__ __forceinline__ T* pushedCopy(int i) const {
    return inPeers[rank] + ptrdiff_t(copyRank(i) - rank) * ptrdiff_t(nAllElts);
  }
  // Reads the others' copies of the next round from our scratch if they pushed it, else from theirs.
  __device__ __forceinline__ void useRound(bool pushed_) {
    if constexpr (ScaleIn > 0) {
#pragma unroll
      for (int i = 1; i < ScaleIn; i++) copies[i] = pushed_ ? pushed[i] : pulled[i];
    }
    pushedNow = pushed_;
  }
  __device__ __forceinline__ T* copy(int i) const {
    if constexpr (ScaleIn > 0) return copies[i];
    return i == 0 ? selfIn : pushedNow ? pushedCopy(i) : inPeers[copyRank(i)];
  }
  // Rank of scaleUp s + 1 places up from ours: where our s-th send goes, and whose credits we wait on.
  __device__ __forceinline__ int peerUp(int s) const {
    int r = upRank + 1 + s;
    return r >= nGroups ? r - nGroups : r;
  }
  // Rank of scaleUp s + 1 places down from ours: whose send lands in our s-th slot.
  __device__ __forceinline__ int peerDown(int s) const {
    int r = upRank - 1 - s;
    return r < 0 ? r + nGroups : r;
  }
  // World rank of the given rank of scaleUp.
  __device__ __forceinline__ int upWorld(int p) const { return p * scaleIn + inRank; }
};

// This block's slots for a round on the given world rank, one per other package. Rounds alternate
// between two sets so senders can store a round while the owners' finishers still read the one before.
__device__ __forceinline__ char* ddaRsHierSlots(char* const* scratch, size_t slotsOffset, int nGroups, int peerWorld,
                                                uint64_t round, size_t chunkBytes) {
  size_t roundBytes = size_t(nGroups - 1) * chunkBytes;
  return scratch[peerWorld] + slotsOffset + (2 * blockIdx.x + (round & 1)) * roundBytes;
}

// This block's row of flags on the given world rank.
__device__ __forceinline__ uint64_t* ddaRsHierFlagRow(char* const* scratch, size_t flagsOffset, int nGroups,
                                                      int scaleIn, int peerWorld) {
  return (uint64_t*)(scratch[peerWorld] + flagsOffset) + blockIdx.x * ddaRsHierFlagsPerBlock(nGroups, scaleIn);
}

// Copies the range [lo, hi) of the blocks our package peers read (those of ranks whose place in their package
// differs from ours) from sendbuff, with threads tid of nThreads. Only this block's namesakes read the range.
// Each thread keeps Unroll strided 16-byte lines of one block in flight: one at a time, the copy is
// latency-bound. Block r goes to our scratch at block r, or with push straight into the scratch of the
// package peer that reads it, at block r - inRank(r) + inRank: there its rounds read it locally, and each
// package peer's pushes land in blocks of their own. When only some rounds are pushed, the peer stages the
// others into those same blocks, but only at the rounds' own element ranges, which do not overlap.
template <typename T>
__device__ __forceinline__ void ddaRsHierStageRange(T* const* scratch, const T* sendbuff, size_t nElts, size_t lo,
                                                    size_t hi, int rank, int scaleIn, int nRanks, bool push,
                                                    bool aligned, int tid, int nThreads) {
  constexpr int EltsPerPack = 16 / sizeof(T);
  constexpr int Unroll = 4;
  const int inRank = rank % scaleIn;
  const int pkg0 = rank - inRank;
#pragma unroll 1
  for (int r = 0; r < nRanks; r++) {
    const int rIn = r % scaleIn;
    if (rIn == inRank) continue;
    T* dst = push ? scratch[pkg0 + rIn] + size_t(r - rIn + inRank) * nElts : scratch[rank] + size_t(r) * nElts;
    const T* src = sendbuff + r * nElts;
    size_t done = lo;
    if (aligned) {
      const size_t nPacks = (hi - lo) / EltsPerPack;
      const uint4* s = (const uint4*)(src + lo);
      uint4* d = (uint4*)(dst + lo);
      size_t i = tid;
#pragma unroll 1
      for (; i + (Unroll - 1) * nThreads < nPacks; i += Unroll * nThreads) {
        uint4 v[Unroll];
#pragma unroll
        for (int u = 0; u < Unroll; u++) v[u] = s[i + u * nThreads];
#pragma unroll
        for (int u = 0; u < Unroll; u++) d[i + u * nThreads] = v[u];
      }
#pragma unroll 1
      for (; i < nPacks; i += nThreads) d[i] = s[i];
      done = lo + nPacks * EltsPerPack;
    }
#pragma unroll 1
    for (size_t e = done + tid; e < hi; e += nThreads) dst[e] = src[e];
  }
}

// Spins until each of the n flags starting at flags reaches target, then orders the caller's later
// accesses after what their raisers did before raising them.
__device__ __forceinline__ void ddaRsHierWaitFlags(DdaKernelParams params, uint64_t* flags, int n, uint64_t target) {
  int spins = 0;
#pragma unroll 1
  for (int s = 0; s < n; s++) {
    cuda::atomic_ref<uint64_t> flag(flags[s]);
    while (flag.load(cuda::memory_order_relaxed) < target) {
      if (params.abortSpinTick(spins)) return;
    }
  }
  cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
}

// A sender's part of a round: for each other package, sums our package's copies of the block its
// counterpart of us owns and stores that into our slot there.
template <typename T, int ScaleIn, typename Red>
__device__ void ddaRsHierSend(DdaRsHierGeom<T, ScaleIn> const& g, Red red, ncclCoopWarpSpan role,
                              char* const* regions, size_t slotsOffset, size_t lo, uint64_t round, int nElts,
                              size_t chunkBytes, bool aligned) {
  reduceBatch</*PostOp=*/false, DdaRsHierBatchMode>(
    role, /*inPlace=*/false, /*nBatch=*/g.nGroups - 1, nElts, GMemApertureTag(), /*dstAlignMin=*/16,
    /*getDst=*/
    [&] __device__(int s) -> T* {
      return (T*)(ddaRsHierSlots(regions, slotsOffset, g.nGroups, g.upWorld(g.peerUp(s)), round, chunkBytes) +
                  s * chunkBytes);
    },
    red, /*nSrcs=*/g.scaleIn,
    /*getSrc=*/
    [&] __device__(int s, int i) -> T* { return g.copy(i) + g.upWorld(g.peerUp(s)) * g.nAllElts + lo; },
    /*srcPtrCommonMask=*/aligned ? 15u : 0u, /*getSrcPtrMasked=*/[&] __device__(int) -> unsigned { return 0u; });
}

// A finisher's part of a round: sums our package's copies of our own block with the sums the other
// packages stored into our slots, and writes that to output with the post-op applied.
template <typename T, int ScaleIn, typename Red>
__device__ void ddaRsHierFinish(DdaRsHierGeom<T, ScaleIn> const& g, Red red, ncclCoopWarpSpan role, char const* slots,
                                T* output, size_t lo, int nElts, size_t chunkBytes, bool aligned) {
  size_t const slotElts = chunkBytes / sizeof(T);
  reduceBatch</*PostOp=*/true, DdaRsHierBatchMode>(
    role, /*inPlace=*/false, /*nBatch=*/1, nElts, GMemApertureTag(), /*dstAlignMin=*/16,
    /*getDst=*/[&] __device__(int) -> T* { return output + lo; }, red, /*nSrcs=*/g.scaleIn + g.nGroups - 1,
    /*getSrc=*/
    [&] __device__(int, int i) -> T* {
      return i < g.scaleIn ? g.copy(i) + g.rank * g.nAllElts + lo :
                             (T*)slots + size_t(i - g.scaleIn) * slotElts;
    },
    /*srcPtrCommonMask=*/aligned ? 15u : 0u, /*getSrcPtrMasked=*/[&] __device__(int) -> unsigned { return 0u; });
}

// Two-level ReduceScatter: LD within a package, ST one partial sum per other package, so a block crosses
// packages once. Sender and finisher warps run concurrently, handing off through double-buffered slots
// with ready and credit flags. Every rank launches the same grid, and block b handles the same element
// range of every rank's block, so a block only meets its namesakes on the other ranks.
template <typename T, int ScaleIn, int MaxThreads>
__global__ __launch_bounds__(MaxThreads) void ddaReduceScatterFabricHier(
  // Every rank's scratch: its staged input from 0, its flags at flagsOffset, its slots at slotsOffset. inPeers
  // and regions are the same read-only table, passed twice: each __restrict__ table keeps its loads from being
  // redone after every store through a slot pointer, which one shared table does not manage. push (overlapped
  // staging only, DdaRsHierPush bits): which rounds are staged into the package peers' scratch, not ours.
  T* const* __restrict__ inPeers, char* const* __restrict__ regions, const T* selfIn, T* output, size_t nElts,
  int rank, int scaleIn, int nGroups,
  uint32_t chunkBytes, size_t flagsOffset, size_t slotsOffset, bool aligned, int stage, int push,
  FabricGpuBarrier barrier, DdaKernelParams params) {
  using Acc = typename ncclSymkAccumType<FuncSum, T, /*nvls=*/false>::Type;
  FuncSum<Acc> red(0);
  size_t const RoundElts = chunkBytes / sizeof(T);
  DdaRsHierGeom<T, ScaleIn> g(inPeers, selfIn, rank, scaleIn, nGroups, nElts);

  int nPeers = nGroups - 1;
  uint64_t* flags = ddaRsHierFlagRow(regions, flagsOffset, nGroups, g.scaleIn, rank);
  uint64_t* ready = flags;
  uint64_t* credit = flags + nGroups;
  // Rounds each other rank of our package has staged, in the order of copyRank.
  uint64_t* staged = flags + ncclSymkRsHierFlagsPerBlock(nGroups);
  // Peers never write the round count, so it carries over from this block's last launch.
  uint64_t seq = flags[nPeers];

  // Per element, a sender reads every package rank's copy of the block for each other package, and a
  // finisher reads every package rank's copy of ours plus a slot per other package. Split the warps in
  // that proportion, keeping at least one of each. Warps past kDdaRsHierThreads stage.
  int nWarps = kDdaRsHierThreads / WARP_SIZE;
  int sendReads = g.scaleIn * nPeers;
  int allReads = sendReads + g.scaleIn + nPeers;
  int nSendWarps = min(max((2 * nWarps * sendReads + allReads) / (2 * allReads), 1), nWarps - 1);
  int warp = threadIdx.x / WARP_SIZE;
  bool stager = warp >= nWarps;
  bool sender = !stager && warp < nSendWarps;
  ncclCoopWarpSpan role(stager ? nWarps : sender ? 0 : nSendWarps,
                        stager ? blockDim.x / WARP_SIZE - nWarps : sender ? nSendWarps : nWarps - nSendWarps,
                        stager ? 2 : sender ? 0 : 1);

  // Same split as the symmetric scheduler's: whole 1 KiB cells, the same count to each block.
  size_t const cellElts = 1024 / sizeof(T);
  size_t const cellsPerBlock = (((nElts + cellElts - 1) / cellElts) + gridDim.x - 1) / gridDim.x;
  size_t lo = min(blockIdx.x * cellsPerBlock * cellElts, nElts);
  size_t const hi = min(lo + cellsPerBlock * cellElts, nElts);

  // With staging overlapped, every warp copies round 0, the staging warps copy the rest, and their counts
  // publish every round, round 0 included: they raise it after the block-wide sync that follows this copy.
  bool const overlap = stage == kDdaRsHierStageOverlap;
  size_t const firstHi = overlap ? min(lo + RoundElts, hi) : hi;
  if (stage != kDdaRsHierStageHost) {
    ddaRsHierStageRange(inPeers, selfIn, nElts, lo, firstHi, rank, g.scaleIn, g.scaleIn * nGroups,
                        (push & kDdaRsHierPushFirst) != 0, aligned, threadIdx.x, blockDim.x);
  }
  ncclCoopNamedBarrierInit();
  // Every rank's staged input is in its scratch, and no peer still reads the slots this launch's first
  // two rounds use. With staging overlapped the counts see to the first and the last launch's closing barrier
  // to the second, so the opening barrier would only cost a round trip.
  if (!overlap) barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */>();

  uint64_t round = 0;
  if (stager) {
    // Stage each round past what every warp copied, telling each other rank of our package after each one;
    // it reads them from us, or from its own scratch where we pushed them. Pushed stores are published like
    // the senders' slot stores: the role's sync, then a system-scope release ahead of the count.
#pragma unroll 1
    for (; lo < hi; lo += RoundElts, round++) {
      size_t const from = max(lo, firstHi), to = min(lo + RoundElts, hi);
      if (from < to) {
        ddaRsHierStageRange(inPeers, selfIn, nElts, from, to, rank, g.scaleIn, g.scaleIn * nGroups,
                            (push & kDdaRsHierPushRest) != 0, aligned, role.thread_rank(), role.size());
      }
      role.sync();
      if (role.thread_rank() == 0) {
        cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
#pragma unroll 1
        for (int i = 1; i < g.scaleIn; i++) {
          // We are copy scaleIn - i of copyRank(i), so its count from us is word scaleIn - i - 1.
          cuda::atomic_ref<uint64_t>(ddaRsHierFlagRow(regions, flagsOffset, nGroups, g.scaleIn, g.copyRank(i))
                                       [ncclSymkRsHierFlagsPerBlock(nGroups) + g.scaleIn - i - 1])
            .store(seq + round + 1, cuda::memory_order_relaxed);
        }
      }
    }
    lo = hi;
  }
  bool const waitStaged = overlap;
#pragma unroll 1
  for (; lo < hi; lo += RoundElts, round++) {
    int n = int(min(RoundElts, hi - lo));
    // Read each round from where it was staged.
    g.useRound((push & (round == 0 ? kDdaRsHierPushFirst : kDdaRsHierPushRest)) != 0);
    if (sender) {
      // The slots for this launch's first two rounds are free (see the opening barrier). After that, a
      // round's slots last held the round two back, which each owner credits once it has read it.
      if (round >= 2 || waitStaged) {
        if (role.thread_rank() == 0) {
          if (round >= 2) ddaRsHierWaitFlags(params, credit, nPeers, seq + round - 1);
          if (waitStaged) ddaRsHierWaitFlags(params, staged, g.scaleIn - 1, seq + round + 1);
        }
        role.sync();
      }
      ddaRsHierSend(g, red, role, regions, slotsOffset, lo, round, n, chunkBytes, aligned);
      role.sync();
      if (role.thread_rank() == 0) {
        cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
#pragma unroll 1
        for (int s = 0; s < nPeers; s++) {
          uint64_t* row = ddaRsHierFlagRow(regions, flagsOffset, nGroups, g.scaleIn, g.upWorld(g.peerUp(s)));
          cuda::atomic_ref<uint64_t>(row[s]).store(seq + round + 1, cuda::memory_order_relaxed);
        }
      }
    } else {
      char const* slots = ddaRsHierSlots(regions, slotsOffset, nGroups, rank, round, chunkBytes);
      if (role.thread_rank() == 0) {
        ddaRsHierWaitFlags(params, ready, nPeers, seq + round + 1);
        if (waitStaged) ddaRsHierWaitFlags(params, staged, g.scaleIn - 1, seq + round + 1);
      }
      role.sync();
      ddaRsHierFinish(g, red, role, slots, output, lo, n, chunkBytes, aligned);
      role.sync();
      if (role.thread_rank() == 0) {
        cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
#pragma unroll 1
        for (int s = 0; s < nPeers; s++) {
          uint64_t* row = ddaRsHierFlagRow(regions, flagsOffset, nGroups, g.scaleIn, g.upWorld(g.peerDown(s)));
          cuda::atomic_ref<uint64_t>(row[nGroups + s]).store(seq + round + 1, cuda::memory_order_relaxed);
        }
      }
    }
  }
  if (threadIdx.x == 0) flags[nPeers] = seq + round;

  // No rank leaves, and no next launch restages scratch, while a package peer still reads it. That covers
  // pushes too: a peer's next launch writes into our scratch only once all its blocks passed this barrier,
  // each with our same-index block, which got here after its last read.
  barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, false /* hasSubsequentMemAccess */>();
}

} // namespace dda::common
