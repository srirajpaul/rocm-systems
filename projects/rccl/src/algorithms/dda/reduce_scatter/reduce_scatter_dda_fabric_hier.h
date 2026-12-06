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
  // make every source pointer reload from the peer table. EXPERIMENT: a round reads the others' copies from
  // their scratch (pulled) or from ours, where they pushed them; useRound picks.
  T* copies[ScaleIn > 0 ? ScaleIn : 1];
  T* pulled[ScaleIn > 0 ? ScaleIn : 1];
  T* pushed[ScaleIn > 0 ? ScaleIn : 1];
  T* const* inPeers;
  T* selfIn;
  bool pushedNow = false;
  int pushParity = 0; // which package ranks push: 0 all, 1 place 0 only, 2 place 1 only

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

  // Sets which package ranks push, and where their pushed copies sit in our scratch accordingly.
  __device__ __forceinline__ void setPushParity(int parity) {
    pushParity = parity;
    if constexpr (ScaleIn > 0) {
#pragma unroll
      for (int i = 1; i < ScaleIn; i++) pushed[i] = pushedCopy(i);
    }
  }
  // Whether the package rank at place inR pushes its staged rounds into its readers' scratch.
  __device__ __forceinline__ bool pushes(int inR) const {
    return pushParity == 0 || (pushParity == 1 && inR == 0) || (pushParity == 2 && inR == 1);
  }
  // Copy i as pushed into our scratch. When every package rank pushes, block w of it sits at block
  // w - inRank + inRank(copyRank(i)), so it keeps sendbuff's stride (the base can point below our scratch;
  // every block read through it does not). When only some push, at block w itself: the blocks we stage locally
  // for our readers are the others, so the two never overlap.
  __device__ __forceinline__ T* pushedCopy(int i) const {
    return inPeers[rank] + (pushParity == 0 ? ptrdiff_t(copyRank(i) - rank) * ptrdiff_t(nAllElts) : 0);
  }
  // Reads the others' copies of the next round from our scratch where they pushed it, else from theirs.
  __device__ __forceinline__ void useRound(bool roundPushed) {
    if constexpr (ScaleIn > 0) {
#pragma unroll
      for (int i = 1; i < ScaleIn; i++) {
        copies[i] = roundPushed && pushes(copyRank(i) % scaleIn) ? pushed[i] : pulled[i];
      }
    }
    pushedNow = roundPushed;
  }

  // World rank of the package rank i places up from ours, so copy 0 is our own.
  __device__ __forceinline__ int copyRank(int i) const {
    int r = inRank + i;
    if (r >= scaleIn) r -= scaleIn;
    return upRank * scaleIn + r;
  }
  __device__ __forceinline__ T* copy(int i) const {
    if constexpr (ScaleIn > 0) return copies[i];
    return i == 0 ? selfIn : pushedNow && pushes(copyRank(i) % scaleIn) ? pushedCopy(i) : inPeers[copyRank(i)];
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
// read the range. Each thread keeps Unroll strided 16-byte lines of one block in flight: one at a time, the
// copy is latency-bound.
// EXPERIMENT: with push, block r goes straight into the scratch of the package peer that reads it, where its
// rounds read it locally: at block r - inRank(r) + inRank when every package rank pushes (shiftPushed), else at
// block r (see DdaRsHierGeom::pushedCopy).
template <typename T>
__device__ __forceinline__ void ddaRsHierStageRange(T* const* scratch, const T* sendbuff, size_t nElts, size_t lo,
                                                    size_t hi, int rank, int scaleIn, int nRanks, bool push,
                                                    bool shiftPushed, bool aligned, int tid, int nThreads) {
  constexpr int EltsPerPack = 16 / sizeof(T);
  constexpr int Unroll = 4;
  const int inRank = rank % scaleIn;
  const int pkg0 = rank - inRank;
#pragma unroll 1
  for (int r = 0; r < nRanks; r++) {
    const int rIn = r % scaleIn;
    if (rIn == inRank) continue;
    T* dst = push ? scratch[pkg0 + rIn] + size_t(shiftPushed ? r - rIn + inRank : r) * nElts :
                    scratch[rank] + size_t(r) * nElts;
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
                              size_t chunkBytes, bool aligned, int slotSets) {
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

// EXPERIMENT (not for commit): per-block profile words the kernel writes when Prof is on, in wall_clock64
// ticks except kRsProfRounds.
enum DdaRsHierProfWord : int {
  kRsProfStart = 0,     // kernel start (thread 0)
  kRsProfOpen,          // after the up-front copy and the opening barrier, if any (thread 0)
  kRsProfSendEnd,       // sender lead leaves its round loop
  kRsProfFinishEnd,     // finisher lead is done with its last round (after the join, if any)
  kRsProfStageEnd,      // staging lead leaves its loop
  kRsProfClose,         // after the closing barrier (thread 0)
  kRsProfCreditWait,    // sender lead: total wait for credits
  kRsProfSendStaged,    // sender lead: total wait for staged counts
  kRsProfSendBusy,      // sender lead: reduceBatch plus role syncs
  kRsProfReadyWait,     // finisher lead: total wait for ready (rounds it finishes alone)
  kRsProfFinishStaged,  // finisher lead: total wait for staged counts
  kRsProfFinishBusy,    // finisher lead: reduceBatch plus role syncs
  kRsProfStageBusy,     // staging lead: copies plus role syncs
  kRsProfRounds,        // rounds
  kRsProfJoinWait,      // join lead: wait for the last round's ready and staged counts, plus the join's first sync
  kRsProfJoinBusy,      // join lead: the last round's reduceBatch plus syncs
  kRsProfWords = 16,
};

// Two-level ReduceScatter: LD within a package, ST one partial sum per other package, so a block crosses
// packages once. Sender and finisher warps run concurrently, handing off through double-buffered slots
// with ready and credit flags. Every rank launches the same grid, and block b handles the same element
// range of every rank's block, so a block only meets its namesakes on the other ranks.
template <typename T, int ScaleIn, int MaxThreads, bool Prof>
__global__ __launch_bounds__(MaxThreads) void ddaReduceScatterFabricHier(
  // Every rank's scratch: its staged input from 0, its flags at flagsOffset, its slots at slotsOffset. inPeers
  // and regions are the same read-only table, passed twice: each __restrict__ table keeps its loads from being
  // redone after every store through a slot pointer, which one shared table does not manage.
  T* const* __restrict__ inPeers, char* const* __restrict__ regions, const T* selfIn, T* output, size_t nElts,
  int rank, int scaleIn, int nGroups,
  // Rounds are chunkBytes, except the first, which is firstBytes (at most chunkBytes).
  uint32_t chunkBytes, uint32_t firstBytes, int slotSets, size_t flagsOffset, size_t slotsOffset, bool aligned,
  int stage, FabricGpuBarrier barrier, DdaKernelParams params,
  // EXPERIMENT: profile words, a last round of lastBytes (0 = none) and joinWarps extra warps finishing it.
  uint64_t* prof, uint32_t lastBytes, int joinWarps, int push, int pushParity) {
  using Acc = typename ncclSymkAccumType<FuncSum, T, /*nvls=*/false>::Type;
  FuncSum<Acc> red(0);
  uint64_t tStart = 0;
  if constexpr (Prof) tStart = wall_clock64();
  size_t const RoundElts = chunkBytes / sizeof(T);
  size_t const FirstElts = firstBytes / sizeof(T);
  size_t const LastElts = min(size_t(lastBytes), size_t(chunkBytes)) / sizeof(T);
  DdaRsHierGeom<T, ScaleIn> g(inPeers, selfIn, rank, scaleIn, nGroups, nElts);
  g.setPushParity(pushParity);
  bool const myPush = push != 0 && g.pushes(g.inRank);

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

  // Where each round ends; every role and every rank computes the same rounds. Round 0 is FirstElts, the rest
  // RoundElts, except that (EXPERIMENT) the last LastElts of the range may be a round of their own.
  size_t const lastLo = LastElts && hi - lo > FirstElts + LastElts ? hi - LastElts : hi;
  auto roundEnd = [&](size_t at, uint64_t r) -> size_t {
    size_t end = at + (r == 0 ? FirstElts : RoundElts);
    if (at < lastLo) end = min(end, lastLo);
    return min(end, hi);
  };
  uint64_t nRounds = 0;
  size_t lastStart = lo;
  for (size_t at = lo; at < hi; nRounds++) {
    lastStart = at;
    at = roundEnd(at, nRounds);
  }
  // EXPERIMENT: the last round may be finished by the finishers plus joinWarps more, first copy warps, then
  // senders; one contiguous span, so it syncs on one named barrier.
  int const nStageWarps = blockDim.x / WARP_SIZE - nWarps;
  int const joinUp = min(joinWarps, nStageWarps), joinDown = min(joinWarps - joinUp, nSendWarps);
  int const join0 = nSendWarps - joinDown, joinN = nWarps - nSendWarps + joinUp + joinDown;
  bool const joinLast = joinWarps > 0 && nRounds > 0;

  // With staging overlapped, every warp copies round 0, the staging warps copy the rest, and their counts
  // publish every round, round 0 included: they raise it after the block-wide sync that follows this copy.
  bool const overlap = stage == kDdaRsHierStageOverlap;
  size_t const firstHi = overlap && lo < hi ? roundEnd(lo, 0) : hi;
  if (stage != kDdaRsHierStageHost) {
    ddaRsHierStageRange(inPeers, selfIn, nElts, lo, firstHi, rank, g.scaleIn, g.scaleIn * nGroups,
                        myPush && (push & 1), pushParity == 0, aligned, threadIdx.x, blockDim.x);
  }
  ncclCoopNamedBarrierInit();
  // Every rank's staged input is in its scratch, and no peer still reads the slots this launch's first
  // two rounds use. With staging overlapped the counts see to the first and the last launch's closing barrier
  // to the second, so the opening barrier would only cost a round trip.
  if (!overlap) barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, true /* hasSubsequentMemAccess */>();

  // EXPERIMENT: lead-thread timers; only meaningful in each role's thread 0.
  uint64_t tOpen = 0, tWaitA = 0, tWaitB = 0, tBusy = 0, t0 = 0;
  if constexpr (Prof) tOpen = wall_clock64();
  bool const lead = role.thread_rank() == 0;

  uint64_t round = 0;
  if (stager) {
    // Stage each round past what every warp copied, telling each other rank of our package after each one;
    // it reads them from us.
#pragma unroll 1
    for (size_t end; lo < hi; lo = end, round++) {
      end = roundEnd(lo, round);
      if constexpr (Prof) t0 = wall_clock64();
      size_t const from = max(lo, firstHi), to = end;
      if (from < to) {
        ddaRsHierStageRange(inPeers, selfIn, nElts, from, to, rank, g.scaleIn, g.scaleIn * nGroups,
                            myPush && (push & 2), pushParity == 0, aligned, role.thread_rank(), role.size());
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
      if constexpr (Prof) tBusy += wall_clock64() - t0;
    }
    if constexpr (Prof) {
      if (lead) {
        uint64_t* p = prof + blockIdx.x * kRsProfWords;
        p[kRsProfStageEnd] = wall_clock64();
        p[kRsProfStageBusy] = tBusy;
      }
    }
    lo = hi;
  }
  bool const waitStaged = overlap;
#pragma unroll 1
  for (size_t end; lo < hi; lo = end, round++) {
    end = roundEnd(lo, round);
    int n = int(end - lo);
    g.useRound((push & (round == 0 ? 1 : 2)) != 0);
    if (sender) {
      // The slots for this launch's first slotSets rounds are free (see the opening barrier). After that, a
      // round's slots last held the round slotSets back, which each owner credits once it has read it.
      if (round >= uint64_t(slotSets) || waitStaged) {
        if (role.thread_rank() == 0) {
          if constexpr (Prof) t0 = wall_clock64();
          if (round >= uint64_t(slotSets)) ddaRsHierWaitFlags(params, credit, nPeers, seq + round - slotSets + 1);
          if constexpr (Prof) {
            uint64_t t1 = wall_clock64();
            tWaitA += t1 - t0;
            t0 = t1;
          }
          if (waitStaged) ddaRsHierWaitFlags(params, staged, g.scaleIn - 1, seq + round + 1);
          if constexpr (Prof) tWaitB += wall_clock64() - t0;
        }
        role.sync();
      }
      if constexpr (Prof) t0 = wall_clock64();
      ddaRsHierSend(g, red, role, regions, slotsOffset, lo, round, n, chunkBytes, aligned, slotSets);
      role.sync();
      if constexpr (Prof) tBusy += wall_clock64() - t0;
      if (role.thread_rank() == 0) {
        cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
#pragma unroll 1
        for (int s = 0; s < nPeers; s++) {
          uint64_t* row = ddaRsHierFlagRow(regions, flagsOffset, nGroups, g.scaleIn, g.upWorld(g.peerUp(s)));
          cuda::atomic_ref<uint64_t>(row[s]).store(seq + round + 1, cuda::memory_order_relaxed);
        }
      }
    } else if (!(joinLast && end == hi)) {
      char const* slots = ddaRsHierSlots(regions, slotsOffset, nGroups, rank, round, chunkBytes, slotSets);
      if (role.thread_rank() == 0) {
        if constexpr (Prof) t0 = wall_clock64();
        ddaRsHierWaitFlags(params, ready, nPeers, seq + round + 1);
        if constexpr (Prof) {
          uint64_t t1 = wall_clock64();
          tWaitA += t1 - t0;
          t0 = t1;
        }
        if (waitStaged) ddaRsHierWaitFlags(params, staged, g.scaleIn - 1, seq + round + 1);
        if constexpr (Prof) tWaitB += wall_clock64() - t0;
      }
      role.sync();
      if constexpr (Prof) t0 = wall_clock64();
      ddaRsHierFinish(g, red, role, slots, output, lo, n, chunkBytes, aligned);
      role.sync();
      if constexpr (Prof) tBusy += wall_clock64() - t0;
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
  if constexpr (Prof) {
    if (!stager && lead) {
      uint64_t* p = prof + blockIdx.x * kRsProfWords;
      if (sender) {
        p[kRsProfSendEnd] = wall_clock64();
        p[kRsProfCreditWait] = tWaitA;
        p[kRsProfSendStaged] = tWaitB;
        p[kRsProfSendBusy] = tBusy;
        p[kRsProfRounds] = round;
      } else {
        p[kRsProfReadyWait] = tWaitA;
        p[kRsProfFinishStaged] = tWaitB;
        p[kRsProfFinishBusy] = tBusy;
      }
    }
  }

  // EXPERIMENT: the last round, finished by the finishers and the warps that join them, once each is done with
  // its own rounds. Its ready and staged counts are waited for as the finishers would.
  if (joinLast && warp >= join0 && warp < join0 + joinN) {
    ncclCoopWarpSpan join(join0, joinN, 3);
    uint64_t const last = nRounds - 1;
    g.useRound((push & (last == 0 ? 1 : 2)) != 0);
    char const* slots = ddaRsHierSlots(regions, slotsOffset, nGroups, rank, last, chunkBytes, slotSets);
    if constexpr (Prof) t0 = wall_clock64();
    if (join.thread_rank() == 0) {
      ddaRsHierWaitFlags(params, ready, nPeers, seq + last + 1);
      if (waitStaged) ddaRsHierWaitFlags(params, staged, g.scaleIn - 1, seq + last + 1);
    }
    join.sync();
    uint64_t tJoin = 0;
    if constexpr (Prof) tJoin = wall_clock64();
    ddaRsHierFinish(g, red, join, slots, output, lastStart, int(hi - lastStart), chunkBytes, aligned);
    join.sync();
    if (join.thread_rank() == 0) {
      cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
#pragma unroll 1
      for (int s = 0; s < nPeers; s++) {
        uint64_t* row = ddaRsHierFlagRow(regions, flagsOffset, nGroups, g.scaleIn, g.upWorld(g.peerDown(s)));
        cuda::atomic_ref<uint64_t>(row[nGroups + s]).store(seq + last + 1, cuda::memory_order_relaxed);
      }
      if constexpr (Prof) {
        uint64_t* p = prof + blockIdx.x * kRsProfWords;
        uint64_t t2 = wall_clock64();
        p[kRsProfJoinWait] = tJoin - t0;
        p[kRsProfJoinBusy] = t2 - tJoin;
      }
    }
  }
  if constexpr (Prof) {
    if (!stager && !sender && lead) prof[blockIdx.x * kRsProfWords + kRsProfFinishEnd] = wall_clock64();
  }
  if (threadIdx.x == 0) flags[nPeers] = seq + nRounds;

  // No rank leaves, and no next launch restages scratch, while a package peer still reads it.
  barrier.syncOnSameBlockIdx<true /* hasPreviousMemAccess */, false /* hasSubsequentMemAccess */>();
  if constexpr (Prof) {
    if (threadIdx.x == 0) {
      uint64_t* p = prof + blockIdx.x * kRsProfWords;
      p[kRsProfStart] = tStart;
      p[kRsProfOpen] = tOpen;
      p[kRsProfClose] = wall_clock64();
    }
  }
}

} // namespace dda::common
