/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host launcher + eligibility for the hierarchical Simple-protocol DDA fabric reduce-scatter
 * (reduce_scatter_dda_fabric_hier_simple.h).
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/reduce_scatter/dda_reduce_scatter.h"

#include "algorithms/dda/dda_init_detail.h" // DdaFabricBarrierState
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

// Bytes of the DDA scratch the hierarchical kernel uses, both banks; 0 = all of it.
RCCL_PARAM(DdaRsHierSimpleScratchBytes, "DDA_RS_HIER_SIMPLE_SCRATCH_BYTES", 0);
// Experiment: bytes per flag, a multiple of 2 KiB. Above 2 KiB a block, not a warp, carries a chunk.
RCCL_PARAM(DdaRsHierSimpleChunkBytes, "DDA_RS_HIER_SIMPLE_CHUNK_BYTES", 2048);
// Experiment: block size before it narrows, a power of 2 up to kDdaHierSimpleRsMaxThreads.
RCCL_PARAM(DdaRsHierSimpleThreads, "DDA_RS_HIER_SIMPLE_THREADS", 256);
// Experiment: 1 ramps chunk sizes up from 2 KiB and back down at the end.
RCCL_PARAM(DdaRsHierSimpleRamp, "DDA_RS_HIER_SIMPLE_RAMP", 0);
// Experiment: > 1 publishes once per group of this many chunks (warp units, constant chunks).
RCCL_PARAM(DdaRsHierSimpleGroup, "DDA_RS_HIER_SIMPLE_GROUP", 0);
// Experiment: 1 groups the in-card push flags too.
RCCL_PARAM(DdaRsHierSimplePushGroups, "DDA_RS_HIER_SIMPLE_PUSH_GROUPS", 0);
// Experiment: with per-chunk in-card flags, pushes run this many chunks ahead of sends.
RCCL_PARAM(DdaRsHierSimplePushLead, "DDA_RS_HIER_SIMPLE_PUSH_LEAD", 1);
// Experiment: 1 ramps group sizes up from 1 and back down at the end (per-chunk in-card flags).
RCCL_PARAM(DdaRsHierSimpleGroupRamp, "DDA_RS_HIER_SIMPLE_GROUP_RAMP", 0);
// Experiment: with group ramp, finish a group this many iterations after its flags go out.
RCCL_PARAM(DdaRsHierSimpleFinishSlack, "DDA_RS_HIER_SIMPLE_FINISH_SLACK", 0);
// Experiment: with group ramp, in-card push flags per this many chunks.
RCCL_PARAM(DdaRsHierSimplePushGroup, "DDA_RS_HIER_SIMPLE_PUSH_GROUP", 1);
// Experiment: with group ramp, one flag per block and round, posted by the block's last warp to arrive: 1 = own
// flags at ring positions, 2 = the fabric barrier's epoch pieces.
RCCL_PARAM(DdaRsHierSimpleBlockFlags, "DDA_RS_HIER_SIMPLE_BLOCK_FLAGS", 0);
// Experiment: 1 keeps a warp per chunk at any chunk size.
RCCL_PARAM(DdaRsHierSimpleWarpUnits, "DDA_RS_HIER_SIMPLE_WARP_UNITS", 0);

namespace {

using dda::common::ddaBankSize;
using dda::common::kDdaHierSimpleRsPassBytes;
using dda::common::kDdaHierSimpleRsRingDepth;
using dda::common::kDdaLL128Warp;

// The hierarchical kernel's block size before it narrows for small shards.
static inline unsigned ddaHierSimpleRsThreads() {
  const int64_t user = rcclParamDdaRsHierSimpleThreads();
  unsigned t = dda::common::kDdaHierSimpleRsMaxThreads;
  while (t > (unsigned)kDdaLL128Warp && (int64_t)t > user) t /= 2;
  return t;
}

static inline size_t ddaHierSimpleRsChunk() {
  const int64_t user = rcclParamDdaRsHierSimpleChunkBytes();
  const size_t pass = kDdaHierSimpleRsPassBytes;
  return user >= (int64_t)pass ? (size_t)user / pass * pass : pass;
}

static inline size_t ddaHierSimpleRsBankSize(const ncclComm* comm) {
  const int64_t user = rcclParamDdaRsHierSimpleScratchBytes();
  return ddaBankSize(user > 0 ? std::min((size_t)user, comm->ddaScratchBytes) : comm->ddaScratchBytes);
}

// Ring positions R a bank holds.
static inline size_t ddaHierSimpleRsRing(const ncclComm* comm, size_t chunkBytes) {
  const int scaleIn = comm->ddaHierScaleIn;
  return dda::common::ddaHierSimpleRsRing(ddaHierSimpleRsBankSize(comm), chunkBytes, scaleIn, comm->nRanks / scaleIn);
}
static inline size_t ddaHierSimpleRsRing(const ncclComm* comm) {
  return ddaHierSimpleRsRing(comm, ddaHierSimpleRsChunk());
}

// Warps the group-ramp schedule keeps before it gives any up: halving the warps from here costs far more than smaller
// flag groups do.
constexpr size_t kDdaHierSimpleRsTargetWarps = 384;

struct DdaHierSimpleRsGeom {
  dim3 grid;
  dim3 block;
  size_t chunkBytes;
  bool blockUnits;
  int group; // cross-card flag group, after fitting the ring
  int pushLead; // pushes ahead of sends, after fitting the ring
};

// A warp carries one chunk at a time. Blocks narrow from ddaHierSimpleRsThreads() while the grid stays below the block
// cap, so a small shard's few chunks spread over more CUs. When the chunks wrap the ring, the grid keeps
// kDdaHierSimpleRsRingDepth positions per warp, narrowing blocks first.
static inline DdaHierSimpleRsGeom ddaHierSimpleRsGeom(const ncclComm* comm, size_t shardBytes) {
  const size_t maxBlocks0 = (size_t)std::max(1, std::min(comm->ddaFabricMaxBlocks, comm->ddaLLEpochLen));
  if (ddaHierSimpleRsChunk() > kDdaHierSimpleRsPassBytes && !rcclParamDdaRsHierSimpleWarpUnits()) {
    // A block carries a chunk: its passes must tile the chunk.
    unsigned threads = ddaHierSimpleRsThreads();
    while (threads > (unsigned)kDdaLL128Warp && dda::common::ddaHierSimpleRsPassBytes(threads) > ddaHierSimpleRsChunk()) {
      threads /= 2;
    }
    const size_t pass = dda::common::ddaHierSimpleRsPassBytes(threads);
    const size_t chunk = ddaHierSimpleRsChunk() / pass * pass;
    const size_t chunks = (shardBytes + chunk - 1) / chunk;
    const size_t ring = ddaHierSimpleRsRing(comm, chunk);
    size_t blocks = std::min(chunks, maxBlocks0);
    if (chunks > ring / blocks * blocks) blocks = std::min(blocks, ring / kDdaHierSimpleRsRingDepth);
    return {dim3((unsigned)std::max<size_t>(blocks, 1)), dim3(threads), chunk, true,
            (int)rcclParamDdaRsHierSimpleGroup(), (int)rcclParamDdaRsHierSimplePushLead()};
  }
  // With ramp, the first rounds are 2 KiB, so size the grid as if every chunk were.
  const size_t unitBytes = rcclParamDdaRsHierSimpleRamp() ? kDdaHierSimpleRsPassBytes : ddaHierSimpleRsChunk();
  const size_t chunks = (shardBytes + unitBytes - 1) / unitBytes;
  const size_t ring = ddaHierSimpleRsRing(comm);
  const size_t maxBlocks = (size_t)std::max(1, std::min(comm->ddaFabricMaxBlocks, comm->ddaLLEpochLen));
  unsigned threads = ddaHierSimpleRsThreads();
  const auto warps = [&] { return (size_t)(threads / (unsigned)kDdaLL128Warp); };
  const auto blocksFor = [&] { return (chunks + warps() - 1) / warps(); };
  while (threads > (unsigned)kDdaLL128Warp && blocksFor() < maxBlocks) {
    threads /= 2;
  }
  size_t blocks = std::min(blocksFor(), maxBlocks);
  // Rounds, not chunks, now decide the wrap, so always keep enough positions per warp (4K with groups of K).
  int64_t group = rcclParamDdaRsHierSimpleGroup();
  int64_t pushLeadArg = rcclParamDdaRsHierSimplePushLead();
  const size_t slack = (size_t)std::max<int64_t>(rcclParamDdaRsHierSimpleFinishSlack(), 0);
  // Positions per warp: 2P + F + 1 for the in-card pushes and 2F + 1 for the cross-card sends, F the finish lag.
  const auto depthOf = [&](int64_t k, int64_t lead) -> size_t {
    const size_t p = rcclParamDdaRsHierSimplePushGroup() > 1 ? (size_t)rcclParamDdaRsHierSimplePushGroup() + 1 :
                                                               (size_t)std::max<int64_t>(lead, 1);
    const size_t lag = (size_t)std::max<int64_t>(k, 1) + slack;
    return k <= 1                                ? kDdaHierSimpleRsRingDepth :
           rcclParamDdaRsHierSimplePushGroups() ? 3 * (size_t)k + 3 :
                                                  std::max(2 * p + lag + 1, 2 * lag + 1);
  };
  // Group ramp fits the ring by shrinking its groups (powers of 2: the ramp's group starts assume it) and then its push
  // lead before it gives up warps. Only comm-wide values decide, so every rank picks the same schedule.
  if (rcclParamDdaRsHierSimpleGroupRamp() && group > 1 && !rcclParamDdaRsHierSimplePushGroups() &&
      rcclParamDdaRsHierSimplePushGroup() <= 1) {
    const size_t budget = ring / std::min(kDdaHierSimpleRsTargetWarps, warps() * blocks);
    const int64_t lead0 = std::max<int64_t>(pushLeadArg, 1);
    int64_t k = 1;
    while (k * 2 <= group) k *= 2;
    int64_t lead = lead0;
    while (depthOf(k, lead) > budget && (k > 1 || lead > 1)) {
      if (lead > 1) {
        --lead;
      } else {
        k /= 2;
        lead = lead0;
      }
    }
    group = k;
    pushLeadArg = lead;
  }
  const size_t depth = depthOf(group, pushLeadArg);
  if (ring < depth * warps() * blocks) {
    while (threads > (unsigned)kDdaLL128Warp && ring < depth * warps() * maxBlocks) {
      threads /= 2;
    }
    blocks = std::min({blocksFor(), maxBlocks, ring / (depth * warps())});
  }
  return {dim3((unsigned)std::max<size_t>(blocks, 1)), dim3(threads), ddaHierSimpleRsChunk(), false, (int)group,
          (int)pushLeadArg};
}

template <typename T>
static ncclResult_t ncclReduceScatterDdaFabricHierSimpleTyped(const void* sendbuff, void* recvbuff, size_t recvcount,
                                                              ncclComm* comm, cudaStream_t stream) {
  const int scaleIn = comm->ddaHierScaleIn;
  const int nGroups = comm->nRanks / scaleIn;
  const size_t shardBytes = recvcount * sizeof(T);
  const size_t bankSize = ddaHierSimpleRsBankSize(comm);
  const DdaHierSimpleRsGeom geom = ddaHierSimpleRsGeom(comm, shardBytes);
  const size_t chunkBytes = geom.chunkBytes;
  const size_t chunks = (shardBytes + chunkBytes - 1) / chunkBytes;

  T** peers = reinterpret_cast<T**>(comm->ddaPeerPtrsDev);
  uint32_t* epochDev = comm->ddaLLEpochDev;
  const int epochLen = comm->ddaLLEpochLen;
  const bool aligned = dda::common::ddaUserBuffers16ByteAligned(sendbuff, recvbuff);
  INFO(NCCL_COLL,
       "DDA fabric ReduceScatter hierarchical Simple: nRanks=%d scaleIn=%d shardBytes=%zu chunkBytes=%zu chunks=%zu "
       "grid=%u block=%u blockUnits=%d group=%d pushLead=%d (bankSize=%zu, ring=%zu, aligned=%d)",
       comm->nRanks, scaleIn, shardBytes, chunkBytes, chunks, geom.grid.x, geom.block.x, (int)geom.blockUnits,
       geom.group, geom.pushLead, bankSize, ddaHierSimpleRsRing(comm, chunkBytes), (int)aligned);

  const dda::common::DdaKernelParams params{comm->abortFlagDev};
  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  const auto launch = [&](auto kernel) {
    hipExtLaunchKernelGGL(kernel, geom.grid, geom.block, 0, stream, /*startEvent=*/nullptr, stopEvent, /*flags=*/0,
                          peers, static_cast<T*>(recvbuff), static_cast<const T*>(sendbuff), shardBytes, comm->rank,
                          scaleIn, nGroups, epochDev, epochLen, chunks, chunkBytes, bankSize, geom.blockUnits,
                          (bool)rcclParamDdaRsHierSimpleRamp(), geom.group,
                          (bool)rcclParamDdaRsHierSimplePushGroups(), geom.pushLead,
                          (bool)rcclParamDdaRsHierSimpleGroupRamp(), (int)rcclParamDdaRsHierSimpleFinishSlack(),
                          (int)rcclParamDdaRsHierSimplePushGroup(), (int)rcclParamDdaRsHierSimpleBlockFlags(), comm->ddaFabricBarrierState->barrierHost, params);
  };
  const auto launchShape = [&](auto s, auto g) {
    dda::common::ddaPickAligned(aligned, [&](auto a) {
      launch(dda::common::ddaReduceScatterFabricHierSimple<T, decltype(s)::value, decltype(g)::value,
                                                           decltype(a)::value>);
    });
  };
  // DPX at 8, 16, 32 and 64 ranks unrolled; <0, 0> takes any other layout.
  using two = std::integral_constant<int, 2>;
  switch (scaleIn == 2 ? nGroups : 0) {
  case 4:
    launchShape(two{}, std::integral_constant<int, 4>{});
    break;
  case 8:
    launchShape(two{}, std::integral_constant<int, 8>{});
    break;
  case 16:
    launchShape(two{}, std::integral_constant<int, 16>{});
    break;
  case 32:
    launchShape(two{}, std::integral_constant<int, 32>{});
    break;
  default:
    launchShape(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    break;
  }

  CUDACHECK(cudaGetLastError());

  return ncclSuccess;
}

} // namespace

bool ncclReduceScatterDdaFabricHierSimpleEligible(ncclComm* comm, const void* sendbuff, void* recvbuff,
                                                  size_t recvcount, ncclDataType_t datatype, ncclRedOp_t op) {
  (void)sendbuff;
  (void)recvbuff;
  if (comm == nullptr || comm->ddaFabricMemHandler == nullptr || comm->ddaScratch == nullptr ||
      comm->ddaPeerPtrsDev == nullptr || comm->ddaLLEpochDev == nullptr || comm->ddaLLEpochLen < 1) {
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
  // Data moves in 16B vectors.
  if (recvcount * ncclTypeSize(datatype) % 16 != 0) {
    return false;
  }
  return ddaHierSimpleRsRing(comm) >= kDdaHierSimpleRsRingDepth;
}

uint32_t ncclReduceScatterDdaFabricHierSimpleBlocks(ncclComm* comm, size_t recvcount, ncclDataType_t datatype) {
  return ddaHierSimpleRsGeom(comm, recvcount * ncclTypeSize(datatype)).grid.x;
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
