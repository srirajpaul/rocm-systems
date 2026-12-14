/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host launcher + eligibility for the hierarchical Simple-protocol DDA fabric reduce-scatter
 * (reduce_scatter_dda_fabric_hier_simple.h).
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/reduce_scatter/dda_reduce_scatter.h"

#include "algorithms/dda/dda_init_detail.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h" // dda::common::kDdaMaxNranks
#include "algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric_hier_simple.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"
#include "param.h"
#include "rccl_common.h"

#include <cuda_runtime.h>
#include <hip/hip_ext.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

// Experiment: blocks (0 = the block cap), push and finish threads of a block (send has 128).
RCCL_PARAM(DdaRsHierSimpleBlocks, "DDA_RS_HIER_SIMPLE_BLOCKS", 0);
RCCL_PARAM(DdaRsHierSimplePushThreads, "DDA_RS_HIER_SIMPLE_PUSH_THREADS", 96);
RCCL_PARAM(DdaRsHierSimpleFinishThreads, "DDA_RS_HIER_SIMPLE_FINISH_THREADS", 96);
// Experiment: bytes of a shard in the first piece and in every later one.
RCCL_PARAM(DdaRsHierSimpleFirstBytes, "DDA_RS_HIER_SIMPLE_FIRST_BYTES", 512 << 10);
RCCL_PARAM(DdaRsHierSimplePieceBytes, "DDA_RS_HIER_SIMPLE_PIECE_BYTES", 4 << 20);
// Experiment: 1 = no flags, 2 = posts but no waits (timing only, wrong results).
RCCL_PARAM(DdaRsHierSimpleNoSync, "DDA_RS_HIER_SIMPLE_NOSYNC", 0);
// Experiment: bytes of the DDA scratch the kernel uses, both banks; 0 = all of it.
RCCL_PARAM(DdaRsHierSimpleScratchBytes, "DDA_RS_HIER_SIMPLE_SCRATCH_BYTES", 0);

namespace {

using dda::common::DdaHierSimplePieces;
using nccl_dda_detail::DdaFabricBarrierState;

// A role's thread count: a multiple of the wave, at least one wave.
static inline int ddaHierSimpleRsRoleThreads(int64_t user) {
  return (int)std::max<int64_t>(dda::common::kDdaLL128Warp, user / dda::common::kDdaLL128Warp * dda::common::kDdaLL128Warp);
}

struct DdaHierSimpleRsGeom {
  unsigned blocks;
  int pushThreads;
  unsigned threads;
  DdaHierSimplePieces pieces;
  size_t bankSize;
  size_t ring; // piece positions of a slot; 0 = the bank holds less than one
};

static inline DdaHierSimpleRsGeom ddaHierSimpleRsGeom(const ncclComm* comm, size_t shardBytes) {
  const int cap = std::max(1, std::min(comm->ddaFabricMaxBlocks, comm->ddaLLEpochLen));
  const int64_t user = rcclParamDdaRsHierSimpleBlocks();
  const unsigned blocks = (unsigned)(user > 0 ? std::min<int64_t>(user, cap) : cap);
  const int push = ddaHierSimpleRsRoleThreads(rcclParamDdaRsHierSimplePushThreads());
  const int finish = ddaHierSimpleRsRoleThreads(rcclParamDdaRsHierSimpleFinishThreads());
  const unsigned threads = std::min<unsigned>(dda::common::kDdaHierSimpleRsSendThreads + push + finish,
                                              dda::common::kDdaHierSimpleRsMaxThreads);
  // Whole units of lines, at least one.
  const auto lines = [](int64_t bytes) {
    const size_t u = dda::common::kDdaHierSimpleRsUnit;
    return std::max<size_t>(((size_t)std::max<int64_t>(bytes, 0) / 16 + u - 1) / u * u, u);
  };
  const size_t size = lines(rcclParamDdaRsHierSimplePieceBytes());
  const DdaHierSimplePieces pieces{std::min(lines(rcclParamDdaRsHierSimpleFirstBytes()), size), size, shardBytes / 16};
  const int64_t scratchCap = rcclParamDdaRsHierSimpleScratchBytes();
  const size_t bankSize = dda::common::ddaBankSize(scratchCap > 0 ? std::min((size_t)scratchCap, comm->ddaScratchBytes) : comm->ddaScratchBytes);
  // Credit words after the slots, for the largest grid.
  const int scaleIn = comm->ddaHierScaleIn, nGroups = comm->nRanks / scaleIn;
  const size_t creditBytes = (size_t)std::max(1, std::min(comm->ddaFabricMaxBlocks, comm->ddaLLEpochLen)) *
                             dda::common::ddaHierSimpleRsCredits(scaleIn, nGroups) * sizeof(uint64_t);
  const size_t positionBytes = (size_t)dda::common::ddaHierSimpleRsSlots(scaleIn, nGroups) * size * 16;
  const size_t ring = bankSize > creditBytes ? std::min((bankSize - creditBytes) / positionBytes, pieces.count()) : 0;
  return {blocks, push, threads, pieces, bankSize, ring};
}

template <typename T>
static ncclResult_t ncclReduceScatterDdaFabricHierSimpleTyped(const void* sendbuff, void* recvbuff, size_t recvcount,
                                                              ncclComm* comm, cudaStream_t stream) {
  const int scaleIn = comm->ddaHierScaleIn;
  const int nGroups = comm->nRanks / scaleIn;
  const size_t shardBytes = recvcount * sizeof(T);
  const DdaHierSimpleRsGeom geom = ddaHierSimpleRsGeom(comm, shardBytes);
  const size_t bankSize = geom.bankSize;
  const dim3 grid(geom.blocks);
  const dim3 block(geom.threads);
  dda::common::FabricGpuBarrier barrier = static_cast<DdaFabricBarrierState*>(comm->ddaFabricBarrierState)->barrierHost;

  INFO(NCCL_COLL,
       "DDA fabric ReduceScatter hierarchical Simple: nRanks=%d scaleIn=%d shardBytes=%zu grid=%u block=%u "
       "(send %d, push %d) pieces=%zu (first %zu lines, then %zu) bankSize=%zu ring=%zu",
       comm->nRanks, scaleIn, shardBytes, grid.x, block.x, dda::common::kDdaHierSimpleRsSendThreads,
       geom.pushThreads, geom.pieces.count(), geom.pieces.first, geom.pieces.size, bankSize, geom.ring);

  T** peers = reinterpret_cast<T**>(comm->ddaPeerPtrsDev);
  const dda::common::DdaKernelParams params{comm->abortFlagDev};
  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  const auto launch = [&](auto kernel) {
    hipExtLaunchKernelGGL(kernel, grid, block, 0, stream, /*startEvent=*/nullptr, stopEvent, /*flags=*/0, peers,
                          static_cast<T*>(recvbuff), static_cast<const T*>(sendbuff), shardBytes, comm->rank, scaleIn,
                          nGroups, comm->ddaLLEpochDev, comm->ddaLLEpochLen, bankSize, geom.pieces, geom.ring, barrier,
                          params, geom.pushThreads,
                          rcclParamDdaRsHierSimpleNoSync() == 1 ? 0 : rcclParamDdaRsHierSimpleNoSync() == 2 ? 2 : 1);
  };
  // DPX at 8, 16, 32 and 64 ranks unrolled; <0, 0> takes any other layout.
  using two = std::integral_constant<int, 2>;
  switch (scaleIn == 2 ? nGroups : 0) {
  case 4:
    launch(dda::common::ddaReduceScatterFabricHierSimple<T, two::value, 4>);
    break;
  case 8:
    launch(dda::common::ddaReduceScatterFabricHierSimple<T, two::value, 8>);
    break;
  case 16:
    launch(dda::common::ddaReduceScatterFabricHierSimple<T, two::value, 16>);
    break;
  case 32:
    launch(dda::common::ddaReduceScatterFabricHierSimple<T, two::value, 32>);
    break;
  default:
    launch(dda::common::ddaReduceScatterFabricHierSimple<T, 0, 0>);
    break;
  }

  CUDACHECK(cudaGetLastError());

  return ncclSuccess;
}

} // namespace

bool ncclReduceScatterDdaFabricHierSimpleEligible(ncclComm* comm, const void* sendbuff, void* recvbuff,
                                                  size_t recvcount, ncclDataType_t datatype, ncclRedOp_t op) {
  if (comm == nullptr || comm->ddaFabricMemHandler == nullptr || comm->ddaScratch == nullptr ||
      comm->ddaPeerPtrsDev == nullptr || comm->ddaLLEpochDev == nullptr || comm->ddaLLEpochLen < 3 ||
      comm->ddaFabricBarrierState == nullptr || comm->ddaFabricMaxBlocks < 3) {
    return false;
  }
  // Partitioned cards with a regular layout only.
  if (comm->ddaHierScaleIn < 2 || comm->nRanks > dda::common::kDdaMaxNranks) {
    return false;
  }
  if (recvcount == 0 || op != ncclSum) {
    return false;
  }
  if (datatype != ncclFloat32 && datatype != ncclFloat16 && datatype != ncclBfloat16) {
    return false;
  }
  // Data moves in 16B lines, straight from and to the user buffers.
  const size_t shardBytes = recvcount * ncclTypeSize(datatype);
  if (shardBytes % 16 != 0 || !dda::common::ddaUserBuffers16ByteAligned(sendbuff, recvbuff)) {
    return false;
  }
  return ddaHierSimpleRsGeom(comm, shardBytes).ring >= 1;
}

uint32_t ncclReduceScatterDdaFabricHierSimpleBlocks(ncclComm* comm, size_t recvcount, ncclDataType_t datatype) {
  return ddaHierSimpleRsGeom(comm, recvcount * ncclTypeSize(datatype)).blocks;
}

ncclResult_t ncclReduceScatterDdaFabricHierSimple(const void* sendbuff, void* recvbuff, size_t recvcount,
                                                  ncclDataType_t datatype, ncclRedOp_t op, ncclComm* comm,
                                                  cudaStream_t stream) {
  (void)op;
  switch (datatype) {
  case ncclFloat32:
    return ncclReduceScatterDdaFabricHierSimpleTyped<float>(sendbuff, recvbuff, recvcount, comm, stream);
  case ncclFloat16:
    return ncclReduceScatterDdaFabricHierSimpleTyped<half>(sendbuff, recvbuff, recvcount, comm, stream);
  case ncclBfloat16:
    return ncclReduceScatterDdaFabricHierSimpleTyped<bf16>(sendbuff, recvbuff, recvcount, comm, stream);
  default:
    return ncclInvalidArgument;
  }
}
