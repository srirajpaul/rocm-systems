/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host side of the hierarchical DDA reduce-scatter (fabric/VMM path, partitioned cards).
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/reduce_scatter/dda_reduce_scatter.h"

#include "algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric_hier.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"
#include "algorithms/dda/dda_init_detail.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h"
#include "rccl_common.h"

#include <cuda_runtime.h>
#include <hip/hip_ext.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

// Warps per block that stage the input during the rounds, beside the sending and finishing ones.
RCCL_PARAM(DdaRsHierStageWarps, "DDA_RS_HIER_STAGE_WARPS", 16);
// Slot sets per block; 0 picks them by package count (see kDdaRsHierDeepSlotGroups).
RCCL_PARAM(DdaRsHierSlotSets, "DDA_RS_HIER_SLOT_SETS", 0);
// Most staging ring sets per block; 0 takes as many as the scratch holds (see ddaRsHierRingSets).
RCCL_PARAM(DdaRsHierRing, "DDA_RS_HIER_RING", 0);

namespace {

using nccl_dda_detail::DdaFabricBarrierState;

// Where the hierarchical ReduceScatter keeps its flags and slots: a region at the top of every rank's DDA
// scratch, below which the staging ring goes. Per block of the kernel, a row of ready/credit flags, then slotSets
// rounds of landing slots, one per other package. With few packages the slots take the symmetric hierarchical
// kernel's sizes; with more they hold the small rounds those comms use. Scratch is zeroed at init, so the flags
// start counting from zero.
struct DdaRsHierLayout {
  int scaleIn = 0; // ranks per package; 0 where the comm isn't hierarchical
  int nGroups = 0; // packages
  int slotSets = 0;
  size_t chunkBytes = 0; // largest chunk the slots hold
  size_t flagsOffset = 0; // from the scratch base; also the bytes the staging ring may take
  size_t slotsOffset = 0;
};

// The layout with the given slot sets, or none (scaleIn 0) where the scratch cannot also hold
// kDdaRsHierMinRingSets ring sets of the largest launch.
static DdaRsHierLayout ddaRsHierLayoutWith(ncclComm* comm, int scaleIn, int slotSets) {
  DdaRsHierLayout l;
  const int nGroups = comm->nRanks / scaleIn;
  const size_t align = ncclSymkRsHierSlotsAlign;
  using namespace dda::common;
  const size_t slotEntries = size_t(ncclSymkRsHierMaxBlocks) * slotSets * (nGroups - 1);
  size_t chunk = nGroups >= kDdaRsHierSmallRoundGroups ?
                   size_t(kDdaRsHierSmallRoundBytes) :
                   std::min<size_t>(ncclSymkRsHierMaxChunkBytes,
                                    ncclSymkRsHierSlotsMaxBytes / (slotEntries / slotSets * kDdaRsHierSlotSets));
  chunk = std::max<size_t>(chunk & ~(align - 1), align);
  const size_t flagsBytes =
    (size_t(ncclSymkRsHierMaxBlocks) * dda::common::ddaRsHierFlagsPerBlock(nGroups, scaleIn) * sizeof(uint64_t) +
     align - 1) &
    ~(align - 1);
  const size_t regionBytes = flagsBytes + slotEntries * chunk;
  const size_t ringBytes = size_t(ncclSymkRsHierMaxBlocks) * kDdaRsHierMinRingSets * (scaleIn - 1) * nGroups * chunk;
  // Every rank sizes its scratch alike, so the region sits at the same offset on all of them.
  if (comm->ddaScratchBytes < regionBytes + ringBytes + align) return l;
  l.scaleIn = scaleIn;
  l.nGroups = nGroups;
  l.slotSets = slotSets;
  l.chunkBytes = chunk;
  l.flagsOffset = (comm->ddaScratchBytes - regionBytes) & ~(align - 1);
  l.slotsOffset = l.flagsOffset + flagsBytes;
  return l;
}

static DdaRsHierLayout ddaRsHierLayout(ncclComm* comm) {
  if (comm->ddaScratch == nullptr || !ncclSymkHierAvailable(comm)) return {};
  const int nRanks = comm->nRanks;
  const int scaleIn = computeHierScaleInSize(comm);
  if (scaleIn < 2 || nRanks % scaleIn != 0 || nRanks / scaleIn < 2) return {};
  const int nGroups = nRanks / scaleIn;
  using namespace dda::common;
  if (rcclParamDdaRsHierSlotSets() > 0) {
    return ddaRsHierLayoutWith(comm, scaleIn,
                               int(std::min<int64_t>(std::max<int64_t>(rcclParamDdaRsHierSlotSets(), 2), 16)));
  }
  // Where the deep slots leave too little room for the ring, two slot sets: they gain less than the ring does.
  DdaRsHierLayout l = ddaRsHierLayoutWith(
    comm, scaleIn, nGroups >= kDdaRsHierDeepSlotGroups ? kDdaRsHierDeepSlotSets : kDdaRsHierSlotSets);
  return l.scaleIn != 0 ? l : ddaRsHierLayoutWith(comm, scaleIn, kDdaRsHierSlotSets);
}

// Staging ring sets per block for a launch of nBlocks blocks on recvcount elements in rounds of chunkBytes (the
// first firstBytes): one per round of the largest block when the scratch holds them, so the ring never wraps;
// else as many as it holds (at least kDdaRsHierMinRingSets, see ddaRsHierLayoutWith).
static int ddaRsHierRingSets(DdaRsHierLayout const& l, int nBlocks, size_t recvcount, size_t eltBytes,
                             size_t chunkBytes, size_t firstBytes) {
  // The kernel's split: whole 1 KiB cells, the same count to each block.
  const size_t cellElts = 1024 / eltBytes;
  const size_t blockElts = ((recvcount + cellElts - 1) / cellElts + nBlocks - 1) / nBlocks * cellElts;
  const size_t roundElts = chunkBytes / eltBytes, firstElts = firstBytes / eltBytes;
  const size_t rounds = blockElts <= firstElts ? 1 : 1 + (blockElts - firstElts + roundElts - 1) / roundElts;
  const size_t setBytes = size_t(nBlocks) * (l.scaleIn - 1) * l.nGroups * chunkBytes;
  size_t sets = std::min(rounds, l.flagsOffset / setBytes);
  if (rcclParamDdaRsHierRing() > 0) sets = std::min<size_t>(sets, rcclParamDdaRsHierRing());
  return int(std::min<size_t>(sets, INT32_MAX));
}

template <typename T>
static ncclResult_t ncclReduceScatterDdaFabricHierTyped(const void* sendbuff, void* recvbuff, size_t recvcount,
                                                        ncclDataType_t datatype, ncclComm* comm, cudaStream_t stream) {
  const int nRanks = comm->nRanks;
  const size_t recvBytes = recvcount * sizeof(T);
  const DdaRsHierLayout l = ddaRsHierLayout(comm);
  if (l.scaleIn == 0) {
    WARN("DDA fabric hierarchical reduce-scatter: the comm scratch has no room for the staging ring and slots");
    return ncclInvalidArgument;
  }

  const int nBlocks = ncclReduceScatterDdaFabricHierBlocks(comm, recvcount, datatype);
  // The launch's round size. With few packages the staging copy limits, and the symmetric scheduler's rule
  // fits: what the slots hold when every block gets several rounds of it, else the small chunk. With more
  // packages the rounds are smaller, and the first one smaller still (see kDdaRsHierSmallRoundGroups).
  const size_t blockBytes = recvBytes / nBlocks;
  uint32_t chunkBytes = uint32_t(blockBytes >= ncclSymkRsHierChunkSwitchBlockBytes ?
                                   l.chunkBytes :
                                   std::min<size_t>(ncclSymkRsHierMinChunkBytes, l.chunkBytes));
  uint32_t firstBytes = chunkBytes;
  if (l.nGroups >= dda::common::kDdaRsHierSmallRoundGroups) {
    chunkBytes = uint32_t(std::min<size_t>(dda::common::kDdaRsHierSmallRoundBytes, l.chunkBytes));
    firstBytes = l.nGroups >= dda::common::kDdaRsHierFirstRoundGroups ?
                   std::min(dda::common::kDdaRsHierFirstRoundBytes, chunkBytes) :
                   chunkBytes;
  }
  const int ringSets = ddaRsHierRingSets(l, nBlocks, recvcount, sizeof(T), chunkBytes, firstBytes);
  // 16-byte packs need every rank's block aligned, not just ours.
  const bool aligned = ((uintptr_t)sendbuff | (uintptr_t)recvbuff | recvBytes) % 16 == 0;

  auto* barrierState = static_cast<DdaFabricBarrierState*>(comm->ddaFabricBarrierState);
  dda::common::FabricGpuBarrier barrierHost = barrierState->barrierHost;

  const int stageWarps = int(std::min<int64_t>(std::max<int64_t>(rcclParamDdaRsHierStageWarps(), 1),
                                               (dda::common::kDdaRsHierMaxThreads - dda::common::kDdaRsHierThreads) /
                                                 dda::common::kDdaRsHierWarpThreads));
  const int nThreads = dda::common::kDdaRsHierThreads + stageWarps * dda::common::kDdaRsHierWarpThreads;

  INFO(NCCL_COLL,
       "DDA fabric ReduceScatter: launching hierarchical kernel: nRanks=%d recvcount=%zu scaleIn=%d groups=%d "
       "grid=%d block=%d chunk=%u first=%u slotSets=%d ringSets=%d",
       nRanks, recvcount, l.scaleIn, l.nGroups, nBlocks, nThreads, chunkBytes, firstBytes, l.slotSets, ringSets);

  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  constexpr int kNarrow = dda::common::kDdaRsHierThreads, kMid = dda::common::kDdaRsHierMidThreads,
                kWide = dda::common::kDdaRsHierMaxThreads;
#define DDA_RS_HIER_PICK(S)                                                                                         \
  (nThreads <= kNarrow ? dda::common::ddaReduceScatterFabricHier<T, S, kNarrow> :                                  \
   nThreads <= kMid    ? dda::common::ddaReduceScatterFabricHier<T, S, kMid> :                                     \
                         dda::common::ddaReduceScatterFabricHier<T, S, kWide>)
  auto kernel = l.scaleIn == 2 ? DDA_RS_HIER_PICK(2) : DDA_RS_HIER_PICK(0);
#undef DDA_RS_HIER_PICK
  // The scratch table goes in twice, once per kernel role (see the kernel).
  T* const* inPeers = reinterpret_cast<T* const*>(comm->ddaPeerPtrsDev);
  char* const* regions = reinterpret_cast<char* const*>(comm->ddaPeerPtrsDev);
  hipExtLaunchKernelGGL(kernel, dim3(nBlocks), dim3(nThreads), 0, stream,
                        /*startEvent=*/nullptr, stopEvent, /*flags=*/0, inPeers, regions,
                        static_cast<const T*>(sendbuff), static_cast<T*>(recvbuff), recvcount, comm->rank, l.scaleIn,
                        l.nGroups, chunkBytes, firstBytes, l.slotSets, ringSets, l.flagsOffset, l.slotsOffset,
                        aligned, barrierHost,
                        dda::common::DdaKernelParams{comm->abortFlagDev});
  CUDACHECK(cudaGetLastError());
  return ncclSuccess;
}

} // namespace

uint32_t ncclReduceScatterDdaFabricHierBlocks(ncclComm* comm, size_t recvcount, ncclDataType_t datatype) {
  int nBlocks = ncclSymkRsHierLaunchBlocks(comm->nRanks, recvcount * ncclTypeSize(datatype));
  return std::min({nBlocks, comm->ddaFabricMaxBlocks, ncclSymkRsHierMaxBlocks});
}

size_t ncclReduceScatterDdaFabricHierMaxBytes(ncclComm* comm) {
  if (!rcclParamDdaRsHier() || comm->ddaFabricBarrierState == nullptr || comm->ddaPeerPtrsDev == nullptr) return 0;
  const DdaRsHierLayout l = ddaRsHierLayout(comm);
  // With the staging ring, any size fits.
  const size_t cap = l.scaleIn == 0 ? 0 : SIZE_MAX;
  return rcclParamDdaRsHierMaxBytes() > 0 ? std::min(cap, (size_t)rcclParamDdaRsHierMaxBytes()) : cap;
}

bool ncclReduceScatterDdaFabricHierEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t recvcount,
                                            ncclDataType_t datatype, ncclRedOp_t op) {
  (void)sendbuff;
  (void)recvbuff;
  if (recvcount == 0 || op != ncclSum || (datatype != ncclFloat32 && datatype != ncclBfloat16)) {
    return false;
  }
  const size_t recvBytes = recvcount * ncclTypeSize(datatype);
  return recvBytes % 16 == 0 && comm->nRanks * recvBytes <= ncclReduceScatterDdaFabricHierMaxBytes(comm);
}

ncclResult_t ncclReduceScatterDdaFabricHier(const void* sendbuff, void* recvbuff, size_t recvcount,
                                            ncclDataType_t datatype, ncclRedOp_t op, ncclComm* comm,
                                            cudaStream_t stream) {
  (void)op;
  switch (datatype) {
  case ncclFloat32:
    return ncclReduceScatterDdaFabricHierTyped<float>(sendbuff, recvbuff, recvcount, datatype, comm, stream);
  case ncclBfloat16:
    return ncclReduceScatterDdaFabricHierTyped<hip_bfloat16>(sendbuff, recvbuff, recvcount, datatype, comm, stream);
  default:
    return ncclInvalidArgument;
  }
}
