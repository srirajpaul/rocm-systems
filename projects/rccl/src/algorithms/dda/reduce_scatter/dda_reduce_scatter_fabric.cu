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
#include "symmetric/reduce_scatter.h"
#include "comm.h"
#include "debug.h"
#include "algorithms/dda/dda_init_detail.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h"
#include "rccl_common.h"

#include <cuda_runtime.h>
#include <hip/hip_ext.h>

#include <cstddef>
#include <cstdint>

// Set to 1 to stage the four sibling shards for hierarchical DPX SIMPLE reduce-scatter.
RCCL_PARAM(DdaRsHierCopy, "DDA_RS_HIER_COPY", 0);

namespace {

using nccl_dda_detail::DdaFabricBarrierState;

using HierElt = hip_bfloat16;

__global__ __launch_bounds__(ncclSymkMaxThreads)
void ddaReduceScatterHier(ncclSymkDevComm kcomm, HierElt const* send, HierElt* recv, void* const* peers,
                          size_t count, size_t cellsPerBlock) {
  int rank = kcomm.devComm.rank;
  // Scale-up destinations have our parity. Our sibling stages the matching four shards.
  auto sibling = static_cast<HierElt*>(peers[rank ^ 1]);
  size_t blockElts = cellsPerBlock * (NCCL_SYM_KERNEL_CELL_SIZE / sizeof(HierElt));
  size_t lo = blockIdx.x * blockElts;
  size_t hi = min(lo + blockElts, count);
  bool aligned = ((uintptr_t(send) | uintptr_t(recv) | (count * sizeof(HierElt))) & 15) == 0;
  using Acc = ncclSymkAccumType<FuncSum, HierElt, false>::Type;
  rsHierRun<false, HierElt>(kcomm, FuncSum<Acc>(0), [&] __device__(auto run) {
    auto shard = [&] __device__(int copy, int dest) -> HierElt* {
      if (copy == 0) return const_cast<HierElt*>(send) + dest * count;
      return sibling + (dest / 2) * count;
    };
    run(shard, recv, lo, hi, aligned);
  }, nullptr);
}

static bool useHierReduceScatter(ncclComm* comm, ncclDataType_t datatype, ncclRedOp_t op) {
  return rcclParamDdaRsHierCopy() == 1 && datatype == ncclBfloat16 && op == ncclSum &&
         comm->nRanks == 8 && comm->nNodes == 1 && comm->symkState.initialized &&
         comm->symkState.kcomm.hierScaleInSize == 2 && ncclSymkHierGroups(comm) == 4;
}

static ncclResult_t launchHier(const void* send, void* recv, size_t count, ncclComm* comm,
                               cudaStream_t stream) {
  size_t bytes = count * sizeof(HierElt);
  auto src = static_cast<const char*>(send);
  auto dst = static_cast<char*>(comm->ddaScratch);
  size_t first = (1 - (comm->rank & 1)) * bytes;
  for (int row = 0; row < 4; row++) {
    CUDACHECK(cudaMemcpyAsync(dst + row * bytes, src + first + 2 * row * bytes, bytes,
                              cudaMemcpyDeviceToDevice, stream));
  }

  size_t cells = divUp(bytes, size_t(NCCL_SYM_KERNEL_CELL_SIZE));
  size_t cellsPerBlock = divUp(cells, size_t(ncclSymkRsHierLaunchBlocks(8, bytes)));
  int blocks = divUp(cells, cellsPerBlock);
  auto kcomm = comm->symkState.kcomm;
  kcomm.rsHierChunkSize = ncclSymkRsHierLaunchChunkSize(comm, bytes / blocks);
  TRACE(NCCL_COLL, "DDA hierarchical ReduceScatter blocks=%d chunk=%u", blocks, kcomm.rsHierChunkSize);
  hipExtLaunchKernelGGL(ddaReduceScatterHier, dim3(blocks), dim3(ncclSymkMaxThreads), 0, stream,
                        nullptr, rcclTakeAddonStopEvent(comm), 0, kcomm, static_cast<const HierElt*>(send),
                        static_cast<HierElt*>(recv), static_cast<void**>(comm->ddaPeerPtrsDev), count, cellsPerBlock);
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
    return launchHier(sendbuff, recvbuff, recvcount, comm, stream);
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
