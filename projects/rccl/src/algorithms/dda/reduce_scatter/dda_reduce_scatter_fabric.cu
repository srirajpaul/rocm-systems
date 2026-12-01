/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/reduce_scatter/dda_reduce_scatter.h"

#include "algorithms/dda/device/CollCommon.h"
#include "algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric.h"
#include "algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric_hier.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"
#include "algorithms/dda/dda_init_detail.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h"
#include "bootstrap.h"
#include "param.h"
#include "rccl_common.h"

#include <cuda_runtime.h>
#include <hip/hip_ext.h>

#include <cstddef>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

// RCCL_DDA_RS_HIER: 1 (default) runs the hierarchical kernel when the comm splits into packages
// (comm->ddaHierScaleIn, gfx1250 partition mode), 0 always runs the flat kernel. Must be the same on every rank.
RCCL_PARAM(DdaRsHier, "DDA_RS_HIER", 1);
// RCCL_DDA_RS_HIER_THRESHOLD: largest total ReduceScatter (bytes) sent to the hierarchical kernel; the selector lifts
// the RS VMM tier to it on partitioned comms. 0 leaves the arch table's VMM cap.
RCCL_PARAM(DdaRsHierThreshold, "DDA_RS_HIER_THRESHOLD", (int64_t)256 * 1024 * 1024);
// RCCL_DDA_RS_HIER_MIN_BYTES: the hierarchical kernel runs only above this total size; at or below it the flat kernel
// is faster (it reads every peer in one pass, the hierarchical kernel takes two passes and one more barrier).
RCCL_PARAM(DdaRsHierMinBytes, "DDA_RS_HIER_MIN_BYTES", (int64_t)16 * 1024 * 1024);
// RCCL_DDA_RS_HIER_MODE: 0 (default) the pull kernel; 1 the push kernel (stores to peers, local reductions, pipelined
// pieces); 2 loads at scale-in and stores at scale-up; 3 the pull kernel synced with epoch flags; 4 the pull kernel
// pipelined over pieces; 5 the pull kernel without its closing comm sync, on the private scratch region of
// RCCL_DDA_RS_HIER_PRIVATE (mode 0 when the comm has none or the message does not fit a half); 6 mode 2 on the
// private region, with a package-only first sync and no closing sync; 7 mode 6 with the staging copy replaced by
// stores into the package peers; 8 mode 6 with partials for owners on other hosts loaded by the owner instead of
// stored; 9 mode 6 synced by rank-level flags instead of per-block barriers and pipelined over
// RCCL_DDA_RS_HIER_PIECES pieces (mode 2 for 6-9 without the region).
// RCCL_DDA_RS_HIER_PIECES: pieces per block of modes 1 and 4.
// RCCL_DDA_RS_HIER_PUSH_SYS_STORE: 1 (default) mode 1 pushes with system-scope stores, 0 with plain ones. All must be
// the same on every rank.
RCCL_PARAM(DdaRsHierMode, "DDA_RS_HIER_MODE", 0);
RCCL_PARAM(DdaRsHierPieces, "DDA_RS_HIER_PIECES", 4);
// RCCL_DDA_RS_HIER_BLOCKS: grid of the hierarchical kernel, 0 (default) = automatic (see kDdaRsHierMinBlocks).
RCCL_PARAM(DdaRsHierBlocks, "DDA_RS_HIER_BLOCKS", 0);
constexpr int kDdaRsHierMinBlocks = 128;
// Measurement only. RCCL_DDA_RS_HIER_PROF: 1 stamps the phases of mode-6 launches (bf16, scale-in 2 on 8, 16 or 32
// ranks); 2 also drops the scale-in stores, 3 the scale-in loads (garbage output, see dda::common::DdaHierProfKind).
// The first RCCL_DDA_RS_HIER_PROF_LAUNCHES such launches of a comm are recorded and written at comm teardown to
// <RCCL_DDA_RS_HIER_PROF_FILE>.r<rank>.{meta,bin}. RCCL_DDA_RS_HIER_PROF_DRAIN=1 adds the per-wave store drain stamp.
RCCL_PARAM(DdaRsHierProf, "DDA_RS_HIER_PROF", 0);
RCCL_PARAM(DdaRsHierProfLaunches, "DDA_RS_HIER_PROF_LAUNCHES", 8192);
RCCL_PARAM(DdaRsHierProfDrain, "DDA_RS_HIER_PROF_DRAIN", 0);
RCCL_PARAM(DdaRsHierPushSysStore, "DDA_RS_HIER_PUSH_SYS_STORE", 1);

namespace {

using nccl_dda_detail::DdaFabricBarrierState;

// comm->ddaHierRsArriveDev: mode 9's arrival counters, then the DdaHierHalf cells.
constexpr int kDdaHierHalfCellsOffset = 2 * dda::common::kDdaHierMaxPieces;

constexpr const char* kDdaRsHierModeName[] = {
  "pull",         "push",           "pushup",        "pull-epoch",     "pull-pipe",
  "pull-private", "pushup-private", "pushin-pushup", "pushup-farpull", "pushup-rankflags"
};

// Consecutive ranks per host when the comm is a series of equal host blocks that each hold whole packages, else
// nRanks (every rank counts as near). The FAR_PULL push-up kernel loads, rather than stores, across hosts.
int ddaHierHostSize(const ncclComm* comm) {
  const ncclPeerInfo* info = comm->peerInfo;
  const int nRanks = comm->nRanks;
  if (info == nullptr || comm->ddaHierScaleIn <= 0) return nRanks;
  int size = 1;
  while (size < nRanks && info[size].hostHash == info[0].hostHash) size++;
  if (nRanks % size != 0 || size % comm->ddaHierScaleIn != 0) return nRanks;
  for (int r = 0; r < nRanks; ++r) {
    if (info[r].hostHash != info[r - r % size].hostHash) return nRanks;
  }
  return size;
}

// RCCL_DDA_RS_HIER_PROF records of one comm: launch i's blocks stamp dev + i * stride (stride = the block cap times
// kDdaHierProfSlots), host-side metadata in launches.
struct DdaHierProfState {
  struct Launch {
    size_t bytes;
    unsigned grid;
    bool inPlace;
  };
  uint64_t* dev = nullptr;
  size_t stride = 0;
  size_t cap = 0;
  std::vector<Launch> launches;
};
std::mutex gDdaHierProfMutex;
std::unordered_map<const ncclComm*, DdaHierProfState> gDdaHierProf;

// The record for comm's next timed launch, or null once the buffer is full or cannot be allocated.
uint64_t* ddaHierProfNext(const ncclComm* comm, size_t bytes, unsigned grid, bool inPlace) {
  std::lock_guard<std::mutex> lock(gDdaHierProfMutex);
  DdaHierProfState& st = gDdaHierProf[comm];
  if (st.dev == nullptr && st.cap == 0) {
    st.cap = static_cast<size_t>(std::max<int64_t>(rcclParamDdaRsHierProfLaunches(), 1));
    st.stride = static_cast<size_t>(comm->ddaFabricMaxBlocks) * dda::common::kDdaHierProfSlots;
    const size_t total = st.cap * st.stride * sizeof(uint64_t);
    if (cudaMalloc(&st.dev, total) != cudaSuccess || cudaMemset(st.dev, 0, total) != cudaSuccess) {
      WARN("DDA fabric ReduceScatter: phase timing buffer of %zu bytes not allocated", total);
      st.dev = nullptr;
      return nullptr;
    }
    INFO(NCCL_INIT, "DDA fabric ReduceScatter: phase timing kind %lld, %zu launches, drain %lld",
         (long long)rcclParamDdaRsHierProf(), st.cap, (long long)rcclParamDdaRsHierProfDrain());
  }
  if (st.dev == nullptr || st.launches.size() >= st.cap) return nullptr;
  uint64_t* rec = st.dev + st.launches.size() * st.stride;
  st.launches.push_back({bytes, grid, inPlace});
  return rec;
}

// Writes comm's records to <RCCL_DDA_RS_HIER_PROF_FILE>.r<rank>.meta (text: a header line, then one line per launch)
// and .bin (uint64 stamps, launch-major, stride per launch) and frees them.
void ddaHierProfDump(const ncclComm* comm) {
  std::lock_guard<std::mutex> lock(gDdaHierProfMutex);
  auto it = gDdaHierProf.find(comm);
  if (it == gDdaHierProf.end()) return;
  DdaHierProfState& st = it->second;
  if (st.dev != nullptr && !st.launches.empty()) {
    std::vector<uint64_t> host(st.launches.size() * st.stride);
    int rateKHz = 0;
    if (cudaDeviceSynchronize() == cudaSuccess &&
        cudaMemcpy(host.data(), st.dev, host.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
        hipDeviceGetAttribute(&rateKHz, hipDeviceAttributeWallClockRate, comm->cudaDev) == hipSuccess) {
      const char* prefix = getenv("RCCL_DDA_RS_HIER_PROF_FILE");
      char path[4096];
      snprintf(path, sizeof(path), "%s.r%d.meta", prefix != nullptr ? prefix : "/tmp/rs_hier_prof", comm->rank);
      if (FILE* f = fopen(path, "w")) {
        fprintf(f, "rank %d nRanks %d rateKHz %d slots %d stride %zu launches %zu kind %lld drain %lld\n", comm->rank,
                comm->nRanks, rateKHz, dda::common::kDdaHierProfSlots, st.stride, st.launches.size(),
                (long long)rcclParamDdaRsHierProf(), (long long)rcclParamDdaRsHierProfDrain());
        for (size_t i = 0; i < st.launches.size(); ++i) {
          fprintf(f, "%zu %zu %u %d\n", i, st.launches[i].bytes, st.launches[i].grid, st.launches[i].inPlace ? 1 : 0);
        }
        fclose(f);
      }
      snprintf(path, sizeof(path), "%s.r%d.bin", prefix != nullptr ? prefix : "/tmp/rs_hier_prof", comm->rank);
      if (FILE* f = fopen(path, "wb")) {
        fwrite(host.data(), sizeof(uint64_t), host.size(), f);
        fclose(f);
      }
    } else {
      WARN("DDA fabric ReduceScatter: phase timing records of rank %d not read back", comm->rank);
    }
  }
  if (st.dev != nullptr) (void)cudaFree(st.dev);
  gDdaHierProf.erase(it);
}

template <typename T>
static void launchReduceScatterDdaFabricHier(T** d_ipcbuffs, void* recvbuff, size_t recvcount, const void* sendbuff,
                                             ncclComm* comm, int scaleIn, dim3 grid, dim3 block,
                                             const dda::common::FabricGpuBarrier& barrierHost, hipEvent_t stopEvent,
                                             cudaStream_t stream) {
  const int nRanks = comm->nRanks;
  // kernelFor(scaleIn, nGroups) is the instantiation for those compile-time sizes (0 = runtime).
  auto launchSized = [&](auto kernelFor, auto... extra) {
    auto launch = [&](auto kernel) {
      hipExtLaunchKernelGGL(kernel, grid, block, 0, stream, /*startEvent=*/nullptr, stopEvent, /*flags=*/0, d_ipcbuffs,
                            static_cast<T*>(recvbuff), recvcount, static_cast<const T*>(sendbuff), comm->rank, nRanks,
                            scaleIn, extra..., barrierHost);
    };
    if (scaleIn == 2 && nRanks == 8) {
      launch(kernelFor(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}));
    } else if (scaleIn == 2 && nRanks == 16) {
      launch(kernelFor(std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{}));
    } else if (scaleIn == 2 && nRanks == 32) {
      launch(kernelFor(std::integral_constant<int, 2>{}, std::integral_constant<int, 16>{}));
    } else if (scaleIn == 2) {
      launch(kernelFor(std::integral_constant<int, 2>{}, std::integral_constant<int, 0>{}));
    } else {
      launch(kernelFor(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}));
    }
  };
  int64_t mode = rcclParamDdaRsHierMode();
  // The private region's half is picked on the device (see DdaHierHalf), so graph replays alternate as eager
  // launches do; the call count only tells teardown that a barrier-free launch ran.
  auto privHalf = [&] {
    ++comm->ddaHierRsPrivCalls;
    return dda::common::DdaHierHalf{comm->ddaHierRsArriveDev + kDdaHierHalfCellsOffset,
                                    comm->ddaHierRsPrivHalfBytes / sizeof(T), comm->ddaFabricMaxBlocks};
  };
  const size_t totalBytes = recvcount * nRanks * sizeof(T);
  const bool privFits = comm->ddaHierRsArriveDev != nullptr && comm->ddaHierRsPrivHalfBytes >= totalBytes;
  if (mode == 5 && !privFits) {
    mode = 0;
  }
  if (mode == 5) {
    // Alternate the two halves: launch n + 2 reuses launch n's half only after this rank has passed launch n + 1's
    // syncs with every rank that loads from it (its package peers and its tile's ranks), so they are done with it.
    const size_t scratchOff = comm->ddaHierRsPrivOffset / sizeof(T);
    const dda::common::DdaHierHalf half = privHalf();
    launchSized(
      [](auto s, auto g) {
        return dda::common::ddaReduceScatterFabricHier<T, decltype(s)::value, decltype(g)::value, false, false>;
      },
      scratchOff, half);
    return;
  }
  if (mode == 0) {
    launchSized(
      [](auto s, auto g) {
        return dda::common::ddaReduceScatterFabricHier<T, decltype(s)::value, decltype(g)::value, false, true>;
      },
      size_t{0}, dda::common::DdaHierHalf{});
    return;
  }
  if (mode == 3) {
    launchSized(
      [](auto s, auto g) {
        return dda::common::ddaReduceScatterFabricHier<T, decltype(s)::value, decltype(g)::value, true, true>;
      },
      size_t{0}, dda::common::DdaHierHalf{});
    return;
  }
  if (mode >= 6 && mode <= 9 && !privFits) {
    mode = 2;
  }
  if (mode == 9) {
    const size_t scratchOff = comm->ddaHierRsPrivOffset / sizeof(T);
    const dda::common::DdaHierHalf half = privHalf();
    const unsigned pieces = static_cast<unsigned>(std::max<int64_t>(rcclParamDdaRsHierPieces(), 1));
    launchSized(
      [](auto s, auto g) {
        return dda::common::ddaReduceScatterFabricHierPushUpPipe<T, decltype(s)::value, decltype(g)::value>;
      },
      scratchOff, half, pieces, comm->ddaHierRsArriveDev);
    return;
  }
  const int hostSize = ddaHierHostSize(comm);
  if (mode >= 6 && mode <= 8) {
    const size_t scratchOff = comm->ddaHierRsPrivOffset / sizeof(T);
    const dda::common::DdaHierHalf half = privHalf();
    const int64_t profKind = rcclParamDdaRsHierProf();
    uint64_t* profBuf = nullptr;
    if constexpr (std::is_same_v<T, bf16>) {
      if (mode == 6 && profKind >= dda::common::kDdaHierProfStamps && profKind <= dda::common::kDdaHierProfNoPull &&
          scaleIn == 2 && (nRanks == 8 || nRanks == 16 || nRanks == 32)) {
        const bool inPlace = static_cast<const T*>(sendbuff) + static_cast<size_t>(comm->rank) * recvcount == recvbuff;
        profBuf = ddaHierProfNext(comm, recvcount * nRanks * sizeof(T), grid.x, inPlace);
      }
    }
    if (profBuf != nullptr) {
      const dda::common::DdaHierProf prof{profBuf, static_cast<int>(rcclParamDdaRsHierProfDrain())};
      auto launchProf = [&](auto kind) {
        launchSized(
          [](auto s, auto g) {
            // Only the unrolled sizes are timed; launchSized also instantiates the runtime ones.
            constexpr int kKind = (decltype(s)::value > 0 && decltype(g)::value > 0) ? decltype(kind)::value
                                                                                     : dda::common::kDdaHierProfOff;
            return dda::common::ddaReduceScatterFabricHierPushUp<T, decltype(s)::value, decltype(g)::value, true,
                                                                 false, false, kKind>;
          },
          scratchOff, half, hostSize, prof);
      };
      if (profKind == dda::common::kDdaHierProfNoPush) {
        launchProf(std::integral_constant<int, dda::common::kDdaHierProfNoPush>{});
      } else if (profKind == dda::common::kDdaHierProfNoPull) {
        launchProf(std::integral_constant<int, dda::common::kDdaHierProfNoPull>{});
      } else {
        launchProf(std::integral_constant<int, dda::common::kDdaHierProfStamps>{});
      }
    } else if (mode == 6) {
      launchSized(
        [](auto s, auto g) {
          return dda::common::ddaReduceScatterFabricHierPushUp<T, decltype(s)::value, decltype(g)::value, true, false,
                                                               false>;
        },
        scratchOff, half, hostSize, dda::common::DdaHierProf{});
    } else if (mode == 7) {
      launchSized(
        [](auto s, auto g) {
          return dda::common::ddaReduceScatterFabricHierPushUp<T, decltype(s)::value, decltype(g)::value, true, true,
                                                               false>;
        },
        scratchOff, half, hostSize, dda::common::DdaHierProf{});
    } else {
      launchSized(
        [](auto s, auto g) {
          return dda::common::ddaReduceScatterFabricHierPushUp<T, decltype(s)::value, decltype(g)::value, true, false,
                                                               true>;
        },
        scratchOff, half, hostSize, dda::common::DdaHierProf{});
    }
    return;
  }
  if (mode == 2) {
    launchSized(
      [](auto s, auto g) {
        return dda::common::ddaReduceScatterFabricHierPushUp<T, decltype(s)::value, decltype(g)::value, false, false,
                                                             false>;
      },
      size_t{0}, dda::common::DdaHierHalf{}, hostSize, dda::common::DdaHierProf{});
    return;
  }
  const unsigned pieces = static_cast<unsigned>(std::max<int64_t>(rcclParamDdaRsHierPieces(), 1));
  if (mode == 4) {
    launchSized(
      [](auto s, auto g) {
        return dda::common::ddaReduceScatterFabricHierPipe<T, decltype(s)::value, decltype(g)::value>;
      },
      pieces);
    return;
  }
  if (rcclParamDdaRsHierPushSysStore()) {
    launchSized(
      [](auto s, auto g) {
        return dda::common::ddaReduceScatterFabricHierPush<T, decltype(s)::value, decltype(g)::value, true>;
      },
      pieces);
  } else {
    launchSized(
      [](auto s, auto g) {
        return dda::common::ddaReduceScatterFabricHierPush<T, decltype(s)::value, decltype(g)::value, false>;
      },
      pieces);
  }
}

template <typename T>
static ncclResult_t ncclReduceScatterDdaFabricTyped(const void* sendbuff, void* recvbuff, size_t recvcount,
                                                    ncclComm* comm, cudaStream_t stream) {
  if (comm->ddaFabricMemHandler == nullptr || comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr ||
      comm->ddaFabricBarrierState == nullptr) {
    return ncclInvalidUsage;
  }

  const int nRanks = comm->nRanks;
  const size_t totalCount = recvcount * nRanks;
  if (totalCount * sizeof(T) > comm->ddaScratchBytes) {
    WARN("DDA fabric reduce-scatter: total element count %zu needs %zu bytes; comm scratch is %zu bytes", totalCount,
         totalCount * sizeof(T), comm->ddaScratchBytes);
    return ncclInvalidArgument;
  }

  // At most the block cap chosen at init (barrier flag buffer is sized for it).
  // The hierarchical kernel moves up to nRanks - scaleIn shards of stores per rank, so it wants more blocks than the
  // rank-scaled cap of the flat kernel gives at 32 ranks (64). Mode 6, 32 ranks, 256 MiB: 715 us at 64 blocks, 562 us
  // at 96 (the block cap on H13).
  const bool hier = rcclParamDdaRsHier() && comm->ddaHierScaleIn > 0 &&
                    totalCount * sizeof(T) > static_cast<size_t>(rcclParamDdaRsHierMinBytes());
  int nBlocksMax = rcclDdaFabricVmmBlocks(comm);
  if (hier) {
    nBlocksMax = std::max(nBlocksMax, std::min(kDdaRsHierMinBlocks, comm->ddaFabricMaxBlocks));
  }
  if (rcclParamDdaRsHierBlocks() > 0) {
    nBlocksMax = static_cast<int>(std::min<int64_t>(rcclParamDdaRsHierBlocks(), comm->ddaFabricMaxBlocks));
  }
  // For reduce-scatter we use recvcount for grid calculation since each rank
  // processes its own shard.
  auto gridBlock = dda::common::getGridAndBlockDims(recvcount, sizeof(T), nBlocksMax);
  const auto& grid = gridBlock.first;
  const auto& block = gridBlock.second;

  auto* barrierState = static_cast<DdaFabricBarrierState*>(comm->ddaFabricBarrierState);
  dda::common::FabricGpuBarrier barrierHost = barrierState->barrierHost;

  void* peerPtrsDev = comm->ddaPeerPtrsDev;
  T** d_ipcbuffs = reinterpret_cast<T**>(peerPtrsDev);

  // The hierarchical kernels read sendbuff themselves, so they skip the scratch pre-copy.
  const int scaleIn = hier ? comm->ddaHierScaleIn : 0;
  if (scaleIn > 0) {
    INFO(NCCL_COLL,
         "DDA fabric ReduceScatter: launching hierarchical kernel: nRanks=%d scaleIn=%d recvcount=%zu grid=%u block=%u "
         "%s pieces=%lld hostSize=%d",
         nRanks, scaleIn, recvcount, grid.x, block.x,
         kDdaRsHierModeName[std::clamp<int64_t>(rcclParamDdaRsHierMode(), 0, 9)], (long long)rcclParamDdaRsHierPieces(),
         ddaHierHostSize(comm));
    launchReduceScatterDdaFabricHier<T>(d_ipcbuffs, recvbuff, recvcount, sendbuff, comm, scaleIn, grid, block,
                                        barrierHost, rcclTakeAddonStopEvent(comm), stream);
    CUDACHECK(cudaGetLastError());
    return ncclSuccess;
  }

  CUDACHECK(cudaMemcpyAsync(comm->ddaScratch, sendbuff, totalCount * sizeof(T), cudaMemcpyDeviceToDevice, stream));

  INFO(NCCL_COLL, "DDA fabric ReduceScatter: launching kernel: nRanks=%d recvcount=%zu grid=%u block=%u%s", nRanks,
       recvcount, grid.x, block.x, (nRanks == 4 || nRanks == 8) ? " (unrolled)" : " (runtime)");

  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  switch (nRanks) {
  case 4:
    hipExtLaunchKernelGGL((dda::common::ddaReduceScatterFabric<T, 4, false>), grid, block, 0, stream,
                          /*startEvent=*/nullptr, stopEvent, /*flags=*/0, d_ipcbuffs, static_cast<T*>(recvbuff),
                          recvcount, static_cast<const T*>(sendbuff), comm->rank, nRanks, barrierHost, nullptr);
    break;
  case 8:
    hipExtLaunchKernelGGL((dda::common::ddaReduceScatterFabric<T, 8, false>), grid, block, 0, stream,
                          /*startEvent=*/nullptr, stopEvent, /*flags=*/0, d_ipcbuffs, static_cast<T*>(recvbuff),
                          recvcount, static_cast<const T*>(sendbuff), comm->rank, nRanks, barrierHost, nullptr);
    break;
  default:
    hipExtLaunchKernelGGL((dda::common::ddaReduceScatterFabric<T, 0, false>), grid, block, 0, stream,
                          /*startEvent=*/nullptr, stopEvent, /*flags=*/0, d_ipcbuffs, static_cast<T*>(recvbuff),
                          recvcount, static_cast<const T*>(sendbuff), comm->rank, nRanks, barrierHost, nullptr);
    break;
  }

  CUDACHECK(cudaGetLastError());

  return ncclSuccess;
}

} // namespace

ncclResult_t ncclReduceScatterDdaFabricHierDrain(ncclComm* comm) {
  if (comm != nullptr) ddaHierProfDump(comm);
  // Mode 5 skips the closing comm sync, so a peer may still load this rank's private region after this rank's last
  // launch. Every rank finishes its own work, then waits for all ranks to do the same before the region is freed.
  if (comm == nullptr || comm->ddaHierRsPrivCalls == 0 || comm->bootstrap == nullptr ||
      (comm->abortFlag != nullptr && __atomic_load_n(comm->abortFlag, __ATOMIC_ACQUIRE) != 0)) {
    return ncclSuccess;
  }
  CUDACHECK(cudaDeviceSynchronize());
  NCCLCHECK(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0x2395));
  comm->ddaHierRsPrivCalls = 0;
  return ncclSuccess;
}

size_t ncclReduceScatterDdaFabricHierMaxBytes(const ncclComm* comm) {
  if (comm == nullptr || comm->ddaHierScaleIn <= 0 || !rcclParamDdaRsHier()) {
    return 0;
  }
  const int64_t cap = rcclParamDdaRsHierThreshold();
  return cap > 0 ? static_cast<size_t>(cap) : 0;
}

bool ncclReduceScatterDdaFabricEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t recvcount,
                                        ncclDataType_t datatype, ncclRedOp_t op) {
  (void)sendbuff;
  (void)recvbuff;
  if (comm == nullptr || comm->bootstrap == nullptr) {
    return false;
  }
  // Fabric path: requires its own handler + barrier state. Fabric handle
  // exchange works across nodes within an MNNVL clique.
  if (comm->ddaFabricMemHandler == nullptr || comm->ddaFabricBarrierState == nullptr) {
    return false;
  }
  if (comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr) {
    return false;
  }
  if (recvcount == 0) {
    return false;
  }
  if (comm->nRanks < 2 || comm->nRanks > dda::common::kDdaMaxNranks) {
    return false;
  }
  if (op != ncclSum) {
    return false;
  }
  if (!rcclDdaDatatypeSupported(comm, datatype)) {
    return false;
  }

  size_t totalCount = recvcount * comm->nRanks;
  size_t need = totalCount * ncclTypeSize(datatype);
  if (need > comm->ddaScratchBytes) {
    return false;
  }

  // Check 16-byte alignment for total data
  if ((totalCount * ncclTypeSize(datatype)) % 16) {
    return false;
  }

  // Check per-rank byte alignment
  if ((recvcount * ncclTypeSize(datatype)) % 16) {
    return false;
  }

  return true;
}

ncclResult_t ncclReduceScatterDdaFabric(const void* sendbuff, void* recvbuff, size_t recvcount, ncclDataType_t datatype,
                                        ncclRedOp_t op, ncclComm* comm, cudaStream_t stream) {
  (void)op;
  switch (datatype) {
  case ncclFloat32:
    return ncclReduceScatterDdaFabricTyped<float>(sendbuff, recvbuff, recvcount, comm, stream);
  case ncclFloat16:
    return ncclReduceScatterDdaFabricTyped<half>(sendbuff, recvbuff, recvcount, comm, stream);
  case ncclBfloat16:
    return ncclReduceScatterDdaFabricTyped<bf16>(sendbuff, recvbuff, recvcount, comm, stream);
  case ncclFloat8e4m3:
    return ncclReduceScatterDdaFabricTyped<dda::common::fp8e4m3>(sendbuff, recvbuff, recvcount, comm, stream);
  case ncclFloat8e5m2:
    return ncclReduceScatterDdaFabricTyped<dda::common::fp8e5m2>(sendbuff, recvbuff, recvcount, comm, stream);
  default:
    return ncclInvalidArgument;
  }
}
