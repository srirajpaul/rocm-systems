/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Hierarchical DDA reduce-scatter kernel for the fabric/VMM path on partitioned
 * cards (gfx1250 DPX). It is the symmetric ReduceScatter_HierLsaLDST kernel
 * (src/device/symmetric/reduce_scatter.cuh) on DDA buffers: peers read each
 * other's input from the DDA scratch the host stages it into, and the landing
 * slots and ready/credit flags live in a region at the top of that scratch.
 *
 * The host stages into scratch only the input that package peers read; a rank
 * reads its own copy straight from sendbuff.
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
// Round sizes with many packages, where the senders are bound by the scale-up links and blocks get few rounds:
// smaller rounds overlap the staging better, and from kDdaRsHierFirstRoundGroups packages a small first round,
// which every warp stages before the rounds start, lets the senders start sooner.
constexpr int kDdaRsHierSmallRoundGroups = 8;
constexpr uint32_t kDdaRsHierSmallRoundBytes = 32 << 10;
constexpr int kDdaRsHierFirstRoundGroups = 16;
constexpr uint32_t kDdaRsHierFirstRoundBytes = 8 << 10;
// Slot sets per block. Two let senders store a round while the owners still read the one before; from
// kDdaRsHierDeepSlotGroups packages the small rounds make senders wait on the owners' credits, so they get more.
constexpr int kDdaRsHierSlotSets = 2;
constexpr int kDdaRsHierDeepSlotGroups = 16;
constexpr int kDdaRsHierDeepSlotSets = 4;

// Words in a block's row of flags: the symmetric kernel's ready counts, round count and credit counts, then
// one staging count from each other rank of our package (how many rounds of its input it has staged), then for
// the staging ring, from each of them the rounds of our ring its senders and then its finishers have read.
__host__ __device__ constexpr int ddaRsHierFlagsPerBlock(int nGroups, int scaleIn) {
  return ncclSymkRsHierFlagsPerBlock(nGroups) + 3 * (scaleIn - 1);
}

// Where the kernel stages its input into scratch.
enum DdaRsHierStage : int {
  kDdaRsHierStageHost = 0,    // the host copies it before the launch
  kDdaRsHierStageFirst = 1,   // every warp copies the block's whole range before the rounds
  kDdaRsHierStageOverlap = 2, // every warp copies round 0, then extra warps copy the rest during the rounds;
                              // their counts publish every round, so the kernel skips the opening barrier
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
  // make every source pointer reload from the peer table.
  T* copies[ScaleIn > 0 ? ScaleIn : 1];
  T* const* inPeers;
  T* selfIn;
  // With ringSets > 0 the other copies are staging rings, not the whole input: per block, ringSets rounds, each
  // per other place in the package and per package ringElts.
  int ringSets;
  size_t ringElts;

  __device__ DdaRsHierGeom(T* const* inPeers_, const T* selfIn_, int rank_, int scaleIn_, int nGroups_,
                           size_t nAllElts_, int ringSets_, size_t ringElts_)
    : rank(rank_), scaleIn(ScaleIn > 0 ? ScaleIn : scaleIn_), nGroups(nGroups_), nAllElts(nAllElts_),
      ringSets(ringSets_), ringElts(ringElts_),
      inPeers(inPeers_), selfIn(const_cast<T*>(selfIn_)) {
    inRank = rank % scaleIn;
    upRank = rank / scaleIn;
    if constexpr (ScaleIn > 0) {
#pragma unroll
      for (int i = 0; i < ScaleIn; i++) copies[i] = i == 0 ? selfIn : inPeers[copyRank(i)] + ringBlock(i);
    }
  }

  // World rank of the package rank i places up from ours, so copy 0 is our own.
  __device__ __forceinline__ int copyRank(int i) const {
    int r = inRank + i;
    if (r >= scaleIn) r -= scaleIn;
    return upRank * scaleIn + r;
  }
  // Where this block's part of copyRank(i)'s ring starts at the rounds it stages for our place in the package.
  __device__ __forceinline__ size_t ringBlock(int i) const {
    if (ringSets == 0) return 0;
    int const from = copyRank(i) % scaleIn;
    return (size_t(blockIdx.x) * ringSets * (scaleIn - 1) + (inRank < from ? inRank : inRank - 1)) * nGroups *
           ringElts;
  }
  __device__ __forceinline__ T* copy(int i) const {
    if constexpr (ScaleIn > 0) return copies[i];
    return i == 0 ? selfIn : inPeers[copyRank(i)] + ringBlock(i);
  }
  // Offset of a round's set within a block's ring.
  __device__ __forceinline__ size_t ringOff(uint64_t round) const {
    return ringSets == 0 ? 0 : size_t(round % uint64_t(ringSets)) * (scaleIn - 1) * nGroups * ringElts;
  }
  // Copy i of the block package pkg's rank in our place owns, from lo, the round's first element; ringOff is
  // the round's ring set.
  __device__ __forceinline__ T* src(int i, int pkg, size_t lo, size_t ringOff) const {
    if (ringSets > 0 && i > 0) return copy(i) + ringOff + size_t(pkg) * ringElts;
    return copy(i) + size_t(pkg * scaleIn + inRank) * nAllElts + lo;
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

// This block's slots for a round on the given world rank, one per other package. Rounds rotate through
// slotSets sets so senders can store a round while the owners' finishers still read earlier ones.
__device__ __forceinline__ char* ddaRsHierSlots(char* const* scratch, size_t slotsOffset, int nGroups, int peerWorld,
                                                uint64_t round, size_t chunkBytes, int slotSets) {
  size_t roundBytes = size_t(nGroups - 1) * chunkBytes;
  return scratch[peerWorld] + slotsOffset + (size_t(slotSets) * blockIdx.x + round % uint64_t(slotSets)) * roundBytes;
}

// This block's row of flags on the given world rank.
__device__ __forceinline__ uint64_t* ddaRsHierFlagRow(char* const* scratch, size_t flagsOffset, int nGroups,
                                                      int scaleIn, int peerWorld) {
  return (uint64_t*)(scratch[peerWorld] + flagsOffset) + blockIdx.x * ddaRsHierFlagsPerBlock(nGroups, scaleIn);
}

// Copies the range [lo, hi) of the blocks our package peers read (those of ranks whose place in their package
// differs from ours) from sendbuff into our scratch, with threads tid of nThreads. Only this block's namesakes
// read the range. Scratch keeps sendbuff's layout, or with ringElts > 0 it is the round's ring set, which
// starts at element roundLo. Each thread keeps Unroll strided 16-byte lines of one block in flight: one at a time, the
// copy is latency-bound.
template <typename T>
__device__ __forceinline__ void ddaRsHierStageRange(T* scratch, const T* sendbuff, size_t nElts, size_t lo, size_t hi,
                                                    int rank, int scaleIn, int nRanks, bool aligned, int tid,
                                                    int nThreads, size_t ringElts = 0, size_t roundLo = 0) {
  constexpr int EltsPerPack = 16 / sizeof(T);
  constexpr int Unroll = 4;
  const int inRank = rank % scaleIn;
#pragma unroll 1
  for (int r = 0; r < nRanks; r++) {
    if (r % scaleIn == inRank) continue;
    int const from = r % scaleIn;
    T* dst = ringElts == 0 ? scratch + r * nElts :
                             scratch + (size_t(from < inRank ? from : from - 1) * (nRanks / scaleIn) + r / scaleIn) *
                                         ringElts - roundLo;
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
                              size_t chunkBytes, bool aligned, int slotSets, size_t ringOff) {
  reduceBatch</*PostOp=*/false, DdaRsHierBatchMode>(
    role, /*inPlace=*/false, /*nBatch=*/g.nGroups - 1, nElts, GMemApertureTag(), /*dstAlignMin=*/16,
    /*getDst=*/
    [&] __device__(int s) -> T* {
      return (T*)(ddaRsHierSlots(regions, slotsOffset, g.nGroups, g.upWorld(g.peerUp(s)), round, chunkBytes,
                                 slotSets) +
                  s * chunkBytes);
    },
    red, /*nSrcs=*/g.scaleIn,
    /*getSrc=*/
    [&] __device__(int s, int i) -> T* { return g.src(i, g.peerUp(s), lo, ringOff); },
    /*srcPtrCommonMask=*/aligned ? 15u : 0u, /*getSrcPtrMasked=*/[&] __device__(int) -> unsigned { return 0u; });
}

// A finisher's part of a round: sums our package's copies of our own block with the sums the other
// packages stored into our slots, and writes that to output with the post-op applied.
template <typename T, int ScaleIn, typename Red>
__device__ void ddaRsHierFinish(DdaRsHierGeom<T, ScaleIn> const& g, Red red, ncclCoopWarpSpan role, char const* slots,
                                T* output, size_t lo, int nElts, size_t chunkBytes, bool aligned, size_t ringOff) {
  size_t const slotElts = chunkBytes / sizeof(T);
  reduceBatch</*PostOp=*/true, DdaRsHierBatchMode>(
    role, /*inPlace=*/false, /*nBatch=*/1, nElts, GMemApertureTag(), /*dstAlignMin=*/16,
    /*getDst=*/[&] __device__(int) -> T* { return output + lo; }, red, /*nSrcs=*/g.scaleIn + g.nGroups - 1,
    /*getSrc=*/
    [&] __device__(int, int i) -> T* {
      return i < g.scaleIn ? g.src(i, g.upRank, lo, ringOff) :
                             (T*)slots + size_t(i - g.scaleIn) * slotElts;
    },
    /*srcPtrCommonMask=*/aligned ? 15u : 0u, /*getSrcPtrMasked=*/[&] __device__(int) -> unsigned { return 0u; });
}

// With the staging ring, tells each other rank of our package that a role (word 0 senders, scaleIn - 1
// finishers) has read the rounds of its ring that value counts.
template <typename T, int ScaleIn>
__device__ __forceinline__ void ddaRsHierReadBack(char* const* regions, size_t flagsOffset,
                                                  DdaRsHierGeom<T, ScaleIn> const& g, int word, uint64_t value) {
  if (g.ringSets == 0) return;
#pragma unroll 1
  for (int i = 1; i < g.scaleIn; i++) {
    // We are copy scaleIn - i of copyRank(i), as with the staging counts.
    cuda::atomic_ref<uint64_t>(ddaRsHierFlagRow(regions, flagsOffset, g.nGroups, g.scaleIn, g.copyRank(i))
                                 [ncclSymkRsHierFlagsPerBlock(g.nGroups) + g.scaleIn - 1 + word + g.scaleIn - i - 1])
      .store(value, cuda::memory_order_relaxed);
  }
}

// Two-level ReduceScatter: LD within a package, ST one partial sum per other package, so a block crosses
// packages once. Sender and finisher warps run concurrently, handing off through double-buffered slots
// with ready and credit flags. Every rank launches the same grid, and block b handles the same element
// range of every rank's block, so a block only meets its namesakes on the other ranks.
template <typename T, int ScaleIn, int MaxThreads>
__global__ __launch_bounds__(MaxThreads) void ddaReduceScatterFabricHier(
  // Every rank's scratch: its staged input (or ring) from 0, its flags at flagsOffset, its slots at slotsOffset.
  // inPeers and regions are the same read-only table, passed twice: each __restrict__ table keeps its loads from
  // being redone after every store through a slot pointer, which one shared table does not manage.
  T* const* __restrict__ inPeers, char* const* __restrict__ regions, const T* selfIn, T* output, size_t nElts,
  int rank, int scaleIn, int nGroups,
  // Rounds are chunkBytes, except the first, which is firstBytes (at most chunkBytes). With ringSets > 0 (staging
  // overlapped only) the input is staged through a ring of that many rounds per block.
  uint32_t chunkBytes, uint32_t firstBytes, int slotSets, int ringSets, size_t flagsOffset, size_t slotsOffset,
  bool aligned, int stage, FabricGpuBarrier barrier, DdaKernelParams params) {
  using Acc = typename ncclSymkAccumType<FuncSum, T, /*nvls=*/false>::Type;
  FuncSum<Acc> red(0);
  size_t const RoundElts = chunkBytes / sizeof(T);
  size_t const FirstElts = firstBytes / sizeof(T);
  DdaRsHierGeom<T, ScaleIn> g(inPeers, selfIn, rank, scaleIn, nGroups, nElts, ringSets, RoundElts);

  int nPeers = nGroups - 1;
  uint64_t* flags = ddaRsHierFlagRow(regions, flagsOffset, nGroups, g.scaleIn, rank);
  uint64_t* ready = flags;
  uint64_t* credit = flags + nGroups;
  // Rounds each other rank of our package has staged, in the order of copyRank.
  uint64_t* staged = flags + ncclSymkRsHierFlagsPerBlock(nGroups);
  // With the ring, the rounds of it each other rank of our package has read, by its senders then its finishers.
  uint64_t* readBack = staged + g.scaleIn - 1;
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
  // This block's set of our ring for a round.
  auto myRing = [&](uint64_t r) -> T* {
    return inPeers[rank] + size_t(blockIdx.x) * ringSets * (g.scaleIn - 1) * nGroups * RoundElts + g.ringOff(r);
  };
  size_t const firstHi = overlap ? min(lo + FirstElts, hi) : hi;
  if (stage != kDdaRsHierStageHost) {
    ddaRsHierStageRange(ringSets ? myRing(0) : inPeers[rank], selfIn, nElts, lo, firstHi, rank, g.scaleIn,
                        g.scaleIn * nGroups, aligned, threadIdx.x, blockDim.x, ringSets ? RoundElts : 0, lo);
  }
  ncclCoopNamedBarrierInit();
  // Every rank's staged input is in its scratch, and no peer still reads the slots this launch's first
  // two rounds use. With staging overlapped the counts see to the first and the last launch's closing barrier
  // to the second, so the opening barrier would only cost a round trip.
  if (!overlap) barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */>();

  uint64_t round = 0;
  if (stager) {
    // Stage each round past what every warp copied, telling each other rank of our package after each one;
    // it reads them from us.
#pragma unroll 1
    for (; lo < hi; lo += round == 0 ? FirstElts : RoundElts, round++) {
      size_t const from = max(lo, firstHi), to = min(lo + (round == 0 ? FirstElts : RoundElts), hi);
      if (from < to) {
        // The ring set last held the round ringSets back: wait until every package peer's senders and finishers
        // have read it.
        if (ringSets && round >= uint64_t(ringSets)) {
          if (role.thread_rank() == 0) {
            ddaRsHierWaitFlags(params, readBack, 2 * (g.scaleIn - 1), seq + round - ringSets + 1);
          }
          role.sync();
        }
        ddaRsHierStageRange(ringSets ? myRing(round) : inPeers[rank], selfIn, nElts, from, to, rank, g.scaleIn,
                            g.scaleIn * nGroups, aligned, role.thread_rank(), role.size(), ringSets ? RoundElts : 0,
                            lo);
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
  for (; lo < hi; lo += round == 0 ? FirstElts : RoundElts, round++) {
    int n = int(min(round == 0 ? FirstElts : RoundElts, hi - lo));
    if (sender) {
      // The slots for this launch's first slotSets rounds are free (see the opening barrier). After that, a
      // round's slots last held the round slotSets back, which each owner credits once it has read it.
      if (round >= uint64_t(slotSets) || waitStaged) {
        if (role.thread_rank() == 0) {
          if (round >= uint64_t(slotSets)) ddaRsHierWaitFlags(params, credit, nPeers, seq + round - slotSets + 1);
          if (waitStaged) ddaRsHierWaitFlags(params, staged, g.scaleIn - 1, seq + round + 1);
        }
        role.sync();
      }
      ddaRsHierSend(g, red, role, regions, slotsOffset, lo, round, n, chunkBytes, aligned, slotSets, g.ringOff(round));
      role.sync();
      if (role.thread_rank() == 0) {
        cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
#pragma unroll 1
        for (int s = 0; s < nPeers; s++) {
          uint64_t* row = ddaRsHierFlagRow(regions, flagsOffset, nGroups, g.scaleIn, g.upWorld(g.peerUp(s)));
          cuda::atomic_ref<uint64_t>(row[s]).store(seq + round + 1, cuda::memory_order_relaxed);
        }
        ddaRsHierReadBack(regions, flagsOffset, g, 0, seq + round + 1);
      }
    } else {
      char const* slots = ddaRsHierSlots(regions, slotsOffset, nGroups, rank, round, chunkBytes, slotSets);
      if (role.thread_rank() == 0) {
        ddaRsHierWaitFlags(params, ready, nPeers, seq + round + 1);
        if (waitStaged) ddaRsHierWaitFlags(params, staged, g.scaleIn - 1, seq + round + 1);
      }
      role.sync();
      ddaRsHierFinish(g, red, role, slots, output, lo, n, chunkBytes, aligned, g.ringOff(round));
      role.sync();
      if (role.thread_rank() == 0) {
        cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
#pragma unroll 1
        for (int s = 0; s < nPeers; s++) {
          uint64_t* row = ddaRsHierFlagRow(regions, flagsOffset, nGroups, g.scaleIn, g.upWorld(g.peerDown(s)));
          cuda::atomic_ref<uint64_t>(row[nGroups + s]).store(seq + round + 1, cuda::memory_order_relaxed);
        }
        ddaRsHierReadBack(regions, flagsOffset, g, g.scaleIn - 1, seq + round + 1);
      }
    }
  }
  if (threadIdx.x == 0) flags[nPeers] = seq + round;

  // No rank leaves, and no next launch restages scratch, while a package peer still reads it.
  barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, false /* hasSubsequentMemAccess */>();
}

} // namespace dda::common
