/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/reduce_scatter/dda_reduce_scatter.h"

#include "algorithms/dda/device/CollCommon.h"
#include "algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric.h"
#include "checks.h"
#include "param.h"
#include "sym_kernels.h"
#include "algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric_hier.h"
#include "comm.h"
#include "debug.h"
#include "algorithms/dda/dda_init_detail.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h"
#include "rccl_common.h"

#include <cuda_runtime.h>
#include <hip/hip_ext.h>

#include <cstddef>
#include <cstdint>

// Set to 1 to stage the sibling shards for hierarchical DPX SIMPLE reduce-scatter.
RCCL_PARAM(DdaRsHierCopy, "DDA_RS_HIER_COPY", 0);

// Total send bytes. Zero keeps the four stream-ordered copies at every size.
RCCL_PARAM(DdaRsHierKernelCopyMaxBytes, "DDA_RS_HIER_KERNEL_COPY_MAX_BYTES", 16LL << 20);

// -1 selects the tuned split. Zero stages with the full CTA; 8, 12 and 16 add dedicated copy warps.
RCCL_PARAM(DdaRsHierStageWarps, "DDA_RS_HIER_STAGE_WARPS", -1);

// Push packed shards into the sibling scratch in the eight-copy-warp fused kernel.
RCCL_PARAM(DdaRsHierRemotePush, "DDA_RS_HIER_REMOTE_PUSH", 0);

namespace {

using nccl_dda_detail::DdaFabricBarrierState;

static bool useHierReduceScatter(ncclComm* comm, ncclDataType_t datatype, ncclRedOp_t op) {
  return rcclParamDdaRsHierCopy() == 1 && datatype == ncclBfloat16 && op == ncclSum &&
         comm->symkState.initialized &&
         comm->symkState.kcomm.hierScaleInSize == 2 && ncclSymkHierGroups(comm) > 0;
}

template <bool StageInKernel>
static ncclResult_t launchHier(const void* send, void* recv, size_t count, ncclComm* comm,
                               cudaStream_t stream) {
  size_t bytes = count * sizeof(hip_bfloat16);
  if constexpr (!StageInKernel) {
    auto src = static_cast<const char*>(send);
    auto dst = static_cast<char*>(comm->ddaScratch);
    size_t first = (1 - (comm->rank & 1)) * bytes;
    for (int row = 0; row < comm->nRanks / 2; row++) {
      CUDACHECK(cudaMemcpyAsync(dst + row * bytes, src + first + 2 * row * bytes, bytes,
                                cudaMemcpyDeviceToDevice, stream));
    }
  }

  size_t cells = divUp(bytes, size_t(NCCL_SYM_KERNEL_CELL_SIZE));
  size_t cellsPerBlock = divUp(cells, size_t(ncclSymkRsHierLaunchBlocks(comm->nRanks, bytes)));
  int blocks = divUp(cells, cellsPerBlock);
  auto kcomm = comm->symkState.kcomm;
  kcomm.rsHierChunkSize = ncclSymkRsHierLaunchChunkSize(comm, bytes / blocks);
  auto kernel = dda::hier_rs::ddaReduceScatterHier<StageInKernel>;
  int threads = ncclSymkMaxThreads;
  if constexpr (StageInKernel) {
    size_t totalBytes = bytes * comm->nRanks;
    bool tunedSize = comm->nRanks == 16 && totalBytes >= (64ull << 20);
    auto stageWarps = rcclParamDdaRsHierStageWarps();
    if (stageWarps == -1) stageWarps = tunedSize ? 8 : 0;
    switch (stageWarps) {
    case 8:
      kernel = rcclParamDdaRsHierRemotePush() == 1 ? dda::hier_rs::ddaReduceScatterHier<true, 8, true>
                                                   : dda::hier_rs::ddaReduceScatterHier<true, 8>;
      break;
    case 12: kernel = dda::hier_rs::ddaReduceScatterHier<true, 12>; break;
    case 16: kernel = dda::hier_rs::ddaReduceScatterHier<true, 16>; break;
    default: stageWarps = 0; break;
    }
    threads += stageWarps * 32;
    if (tunedSize && stageWarps != 0) {
      uint32_t chunk = totalBytes < (512ull << 20) ? 32u << 10 : 64u << 10;
      kcomm.rsHierChunkSize = std::min(chunk, comm->symkState.kcomm.rsHierChunkSize);
    }
  }
  TRACE(NCCL_COLL, "DDA hierarchical ReduceScatter ranks=%d blocks=%d threads=%d chunk=%u fused=%d",
        comm->nRanks, blocks, threads, kcomm.rsHierChunkSize, StageInKernel);
  hipExtLaunchKernelGGL(kernel, dim3(blocks), dim3(threads), 0, stream,
                        nullptr, rcclTakeAddonStopEvent(comm), 0, kcomm, static_cast<const hip_bfloat16*>(send),
                        static_cast<hip_bfloat16*>(recv), static_cast<void**>(comm->ddaPeerPtrsDev), count, cellsPerBlock);
  CUDACHECK(cudaGetLastError());
  return ncclSuccess;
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
  const int nBlocksMax = rcclDdaFabricVmmBlocks(comm);
  // For reduce-scatter we use recvcount for grid calculation since each rank
  // processes its own shard.
  auto gridBlock = dda::common::getGridAndBlockDims(recvcount, sizeof(T), nBlocksMax);
  const auto& grid = gridBlock.first;
  const auto& block = gridBlock.second;

  auto* barrierState = static_cast<DdaFabricBarrierState*>(comm->ddaFabricBarrierState);
  dda::common::FabricGpuBarrier barrierHost = barrierState->barrierHost;

  void* peerPtrsDev = comm->ddaPeerPtrsDev;
  T** d_ipcbuffs = reinterpret_cast<T**>(peerPtrsDev);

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

  size_t stagedShards = useHierReduceScatter(comm, datatype, op) ? comm->nRanks / 2 : comm->nRanks;
  size_t elementBytes = ncclTypeSize(datatype);
  if (recvcount > comm->ddaScratchBytes / stagedShards / elementBytes) return false;
  if ((recvcount * elementBytes) % 16 != 0) return false;
  return true;
}

ncclResult_t ncclReduceScatterDdaFabric(const void* sendbuff, void* recvbuff, size_t recvcount, ncclDataType_t datatype,
                                        ncclRedOp_t op, ncclComm* comm, cudaStream_t stream) {
  if (useHierReduceScatter(comm, datatype, op)) {
    int64_t limit = rcclParamDdaRsHierKernelCopyMaxBytes();
    if (limit > 0 && recvcount <= size_t(limit) / (comm->nRanks * sizeof(hip_bfloat16))) {
      return launchHier<true>(sendbuff, recvbuff, recvcount, comm, stream);
    }
    return launchHier<false>(sendbuff, recvbuff, recvcount, comm, stream);
  }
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
