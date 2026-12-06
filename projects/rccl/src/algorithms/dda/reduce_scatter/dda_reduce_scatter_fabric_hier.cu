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
#include <vector>

// Where the input is staged into scratch: 0 by plain copies before the kernel, 1 by the kernel's blocks before
// the rounds, 2 by the kernel's blocks for round 0 and by STAGE_WARPS extra warps per block during the rounds.
RCCL_PARAM(DdaRsHierStage, "DDA_RS_HIER_STAGE", 2);
RCCL_PARAM(DdaRsHierStageWarps, "DDA_RS_HIER_STAGE_WARPS", 16);
// Slot sets per block; 0 picks them by package count (see kDdaRsHierDeepSlotGroups).
RCCL_PARAM(DdaRsHierSlotSets, "DDA_RS_HIER_SLOT_SETS", 0);
// EXPERIMENT (not for commit): per-block profile, a small last round, and warps joining the last round.
RCCL_PARAM(DdaRsHierProf, "DDA_RS_HIER_PROF", 0);
RCCL_PARAM(DdaRsHierProfEvery, "DDA_RS_HIER_PROF_EVERY", 20);
RCCL_PARAM(DdaRsHierLastBytes, "DDA_RS_HIER_LAST_BYTES", 0);
RCCL_PARAM(DdaRsHierJoinLast, "DDA_RS_HIER_JOIN_LAST", 0);
// EXPERIMENT: overlapped staging pushes into the reader's scratch: bit 0 round 0, bit 1 rounds 1 on; and which
// package ranks push: 0 all, 1 place 0 (even) only, 2 place 1 (odd) only.
RCCL_PARAM(DdaRsHierPush, "DDA_RS_HIER_PUSH", 0);
RCCL_PARAM(DdaRsHierPushParity, "DDA_RS_HIER_PUSH_PARITY", 0);

namespace {

using nccl_dda_detail::DdaFabricBarrierState;

// EXPERIMENT (not for commit): the per-block profile buffer, and a dump every PROF_EVERY launches. The dump
// syncs the stream, so only that launch's neighbours are disturbed. One line per rank and dump, in us:
// median and max over blocks of each phase.
static uint64_t* ddaRsHierProfBuffer() {
  static uint64_t* buf = nullptr;
  if (buf == nullptr) {
    const size_t bytes = size_t(ncclSymkRsHierMaxBlocks) * dda::common::kRsProfWords * sizeof(uint64_t);
    CUDACHECKIGNORE(cudaMalloc(&buf, bytes));
    CUDACHECKIGNORE(cudaMemset(buf, 0, bytes));
  }
  return buf;
}

static void ddaRsHierProfDump(ncclComm* comm, uint64_t* buf, int nBlocks, size_t totalBytes, cudaStream_t stream) {
  static uint64_t launches = 0;
  static double usPerTick = 0;
  if (++launches % uint64_t(std::max<int64_t>(rcclParamDdaRsHierProfEvery(), 1)) != 0) return;
  if (usPerTick == 0) {
    int kHz = 0;
    CUDACHECKIGNORE(hipDeviceGetAttribute(&kHz, hipDeviceAttributeWallClockRate, comm->cudaDev));
    usPerTick = kHz > 0 ? 1000.0 / kHz : 0.01;
  }
  constexpr int W = dda::common::kRsProfWords;
  std::vector<uint64_t> h(size_t(nBlocks) * W);
  CUDACHECKIGNORE(cudaStreamSynchronize(stream));
  CUDACHECKIGNORE(cudaMemcpy(h.data(), buf, h.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
  using namespace dda::common;
  const char* names[] = {"span", "open", "send", "finish", "stage", "closeWait", "creditW", "sendStgW", "sendBusy",
                         "readyW", "finStgW", "finBusy", "stageBusy", "rounds", "joinW", "joinBusy"};
  constexpr int M = 16;
  std::vector<double> v[M];
  for (int b = 0; b < nBlocks; b++) {
    const uint64_t* p = &h[size_t(b) * W];
    auto d = [&](uint64_t x, uint64_t y) { return y >= x && x != 0 ? (y - x) * usPerTick : 0.0; };
    const uint64_t lastRole = std::max(p[kRsProfSendEnd], p[kRsProfFinishEnd]);
    double vals[M] = {d(p[kRsProfStart], p[kRsProfClose]), d(p[kRsProfStart], p[kRsProfOpen]),
                      d(p[kRsProfOpen], p[kRsProfSendEnd]), d(p[kRsProfOpen], p[kRsProfFinishEnd]),
                      p[kRsProfStageEnd] ? d(p[kRsProfOpen], p[kRsProfStageEnd]) : 0.0,
                      d(lastRole, p[kRsProfClose]), p[kRsProfCreditWait] * usPerTick,
                      p[kRsProfSendStaged] * usPerTick, p[kRsProfSendBusy] * usPerTick,
                      p[kRsProfReadyWait] * usPerTick, p[kRsProfFinishStaged] * usPerTick,
                      p[kRsProfFinishBusy] * usPerTick, p[kRsProfStageBusy] * usPerTick, double(p[kRsProfRounds]),
                      p[kRsProfJoinWait] * usPerTick, p[kRsProfJoinBusy] * usPerTick};
    for (int m = 0; m < M; m++) v[m].push_back(vals[m]);
  }
  char line[2048];
  int n = snprintf(line, sizeof(line), "RSHIERPROF rank=%d bytes=%zu blocks=%d launch=%llu", comm->rank, totalBytes,
                   nBlocks, (unsigned long long)launches);
  for (int m = 0; m < M; m++) {
    std::sort(v[m].begin(), v[m].end());
    n += snprintf(line + n, sizeof(line) - n, " %s=%.1f/%.1f", names[m], v[m][v[m].size() / 2], v[m].back());
  }
  fprintf(stderr, "%s\n", line);
}

// Where the hierarchical ReduceScatter keeps its flags and slots: a region at the top of every rank's DDA
// scratch, below which the staged input goes. Per block of the kernel, a row of ready/credit flags, then
// slotSets rounds of landing slots, one per other package. With few packages the slots take the symmetric
// hierarchical kernel's sizes; with more they hold the small rounds those comms use. Scratch is zeroed at init,
// so the flags start counting from zero.
struct DdaRsHierLayout {
  int scaleIn = 0; // ranks per package; 0 where the comm isn't hierarchical
  int nGroups = 0; // packages
  int slotSets = 0;
  size_t chunkBytes = 0; // largest chunk the slots hold
  size_t flagsOffset = 0; // from the scratch base; also the most input the scratch can stage
  size_t slotsOffset = 0;
};

static DdaRsHierLayout ddaRsHierLayout(ncclComm* comm) {
  DdaRsHierLayout l;
  if (comm->ddaScratch == nullptr || !ncclSymkHierAvailable(comm)) return l;
  const int nRanks = comm->nRanks;
  const int scaleIn = computeHierScaleInSize(comm);
  if (scaleIn < 2 || nRanks % scaleIn != 0 || nRanks / scaleIn < 2) return l;
  const int nGroups = nRanks / scaleIn;
  const size_t align = ncclSymkRsHierSlotsAlign;
  using namespace dda::common;
  const int slotSets = rcclParamDdaRsHierSlotSets() > 0 ?
                         int(std::min<int64_t>(std::max<int64_t>(rcclParamDdaRsHierSlotSets(), 2), 16)) :
                       nGroups >= kDdaRsHierDeepSlotGroups ? kDdaRsHierDeepSlotSets :
                                                             kDdaRsHierSlotSets;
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
  // Every rank sizes its scratch alike, so the region sits at the same offset on all of them.
  if (comm->ddaScratchBytes < regionBytes + align) return l;
  l.scaleIn = scaleIn;
  l.nGroups = nGroups;
  l.slotSets = slotSets;
  l.chunkBytes = chunk;
  l.flagsOffset = (comm->ddaScratchBytes - regionBytes) & ~(align - 1);
  l.slotsOffset = l.flagsOffset + flagsBytes;
  return l;
}

// Copies into this rank's scratch the input its package peers read: the blocks owned by ranks whose
// place in their package differs from ours, one plain copy each (a strided 2D copy runs at about half the
// rate). Scratch keeps sendbuff's layout.
static ncclResult_t ddaRsHierStage(ncclComm* comm, DdaRsHierLayout const& l, const void* sendbuff, size_t recvBytes,
                                   cudaStream_t stream) {
  char* dst = static_cast<char*>(comm->ddaScratch);
  const char* src = static_cast<const char*>(sendbuff);
  for (int r = 0; r < comm->nRanks; r++) {
    if (r % l.scaleIn == comm->rank % l.scaleIn) continue;
    CUDACHECK(cudaMemcpyAsync(dst + r * recvBytes, src + r * recvBytes, recvBytes, cudaMemcpyDeviceToDevice, stream));
  }
  return ncclSuccess;
}

template <typename T>
static ncclResult_t ncclReduceScatterDdaFabricHierTyped(const void* sendbuff, void* recvbuff, size_t recvcount,
                                                        ncclDataType_t datatype, ncclComm* comm, cudaStream_t stream) {
  const int nRanks = comm->nRanks;
  const size_t recvBytes = recvcount * sizeof(T);
  const DdaRsHierLayout l = ddaRsHierLayout(comm);
  if (l.scaleIn == 0 || nRanks * recvBytes > l.flagsOffset) {
    WARN("DDA fabric hierarchical reduce-scatter: %zu bytes of input; comm scratch stages at most %zu",
         nRanks * recvBytes, l.flagsOffset);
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
  // 16-byte packs need every rank's block aligned, not just ours.
  const bool aligned = ((uintptr_t)sendbuff | (uintptr_t)recvbuff | recvBytes) % 16 == 0;

  auto* barrierState = static_cast<DdaFabricBarrierState*>(comm->ddaFabricBarrierState);
  dda::common::FabricGpuBarrier barrierHost = barrierState->barrierHost;

  const int stage = int(std::min<int64_t>(std::max<int64_t>(rcclParamDdaRsHierStage(), 0), 2));
  if (stage == dda::common::kDdaRsHierStageHost) NCCLCHECK(ddaRsHierStage(comm, l, sendbuff, recvBytes, stream));
  const int stageWarps = int(std::min<int64_t>(std::max<int64_t>(rcclParamDdaRsHierStageWarps(), 1),
                                               (dda::common::kDdaRsHierMaxThreads - dda::common::kDdaRsHierThreads) /
                                                 dda::common::kDdaRsHierWarpThreads));
  const int extraWarps = stage == dda::common::kDdaRsHierStageOverlap ? stageWarps : 0;
  const int nThreads = dda::common::kDdaRsHierThreads + extraWarps * dda::common::kDdaRsHierWarpThreads;

  INFO(NCCL_COLL,
       "DDA fabric ReduceScatter: launching hierarchical kernel: nRanks=%d recvcount=%zu scaleIn=%d groups=%d "
       "grid=%d block=%d chunk=%u first=%u slotSets=%d stage=%d last=%lld join=%lld push=%lld/%lld",
       nRanks, recvcount, l.scaleIn, l.nGroups, nBlocks, nThreads, chunkBytes, firstBytes, l.slotSets, stage,
       (long long)rcclParamDdaRsHierLastBytes(), (long long)rcclParamDdaRsHierJoinLast(),
       (long long)rcclParamDdaRsHierPush(), (long long)rcclParamDdaRsHierPushParity());

  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  constexpr int kNarrow = dda::common::kDdaRsHierThreads, kMid = dda::common::kDdaRsHierMidThreads,
                kWide = dda::common::kDdaRsHierMaxThreads;
  const bool prof = rcclParamDdaRsHierProf() != 0;
#define DDA_RS_HIER_PICK(S, P)                                                                                      \
  (nThreads <= kNarrow ? dda::common::ddaReduceScatterFabricHier<T, S, kNarrow, P> :                               \
   nThreads <= kMid    ? dda::common::ddaReduceScatterFabricHier<T, S, kMid, P> :                                  \
                         dda::common::ddaReduceScatterFabricHier<T, S, kWide, P>)
  auto kernel = l.scaleIn == 2 ? (prof ? DDA_RS_HIER_PICK(2, true) : DDA_RS_HIER_PICK(2, false)) :
                                 (prof ? DDA_RS_HIER_PICK(0, true) : DDA_RS_HIER_PICK(0, false));
#undef DDA_RS_HIER_PICK
  uint64_t* profBuf = prof ? ddaRsHierProfBuffer() : nullptr;
  const uint32_t lastBytes = uint32_t(std::max<int64_t>(rcclParamDdaRsHierLastBytes(), 0) & ~int64_t(1023));
  const int joinWarps = int(std::min<int64_t>(std::max<int64_t>(rcclParamDdaRsHierJoinLast(), 0), 32));
  // The scratch table goes in twice, once per kernel role (see the kernel).
  T* const* inPeers = reinterpret_cast<T* const*>(comm->ddaPeerPtrsDev);
  char* const* regions = reinterpret_cast<char* const*>(comm->ddaPeerPtrsDev);
  hipExtLaunchKernelGGL(kernel, dim3(nBlocks), dim3(nThreads), 0, stream,
                        /*startEvent=*/nullptr, stopEvent, /*flags=*/0, inPeers, regions,
                        static_cast<const T*>(sendbuff), static_cast<T*>(recvbuff), recvcount, comm->rank, l.scaleIn,
                        l.nGroups, chunkBytes, firstBytes, l.slotSets, l.flagsOffset, l.slotsOffset, aligned, stage,
                        barrierHost, dda::common::DdaKernelParams{comm->abortFlagDev}, profBuf, lastBytes, joinWarps,
                        stage == dda::common::kDdaRsHierStageOverlap ? int(rcclParamDdaRsHierPush() & 3) : 0,
                        int(std::min<int64_t>(std::max<int64_t>(rcclParamDdaRsHierPushParity(), 0), 2)));
  if (prof) ddaRsHierProfDump(comm, profBuf, nBlocks, nRanks * recvBytes, stream);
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
  const size_t cap = ddaRsHierLayout(comm).flagsOffset;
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
