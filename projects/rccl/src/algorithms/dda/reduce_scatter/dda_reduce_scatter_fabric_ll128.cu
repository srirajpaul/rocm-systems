/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host launcher + eligibility for the LL128-protocol DDA fabric reduce-scatter.
 * Reduce-scatter analogue of the LL128 one-shot launcher in
 * dda_all_reduce_fabric_ll.cu. Messages up to the peer-parallel cap take the
 * ddaReduceScatterFabricLL128PeerPar kernel (reduce_scatter_dda_fabric_ll128_peerpar.h),
 * larger ones the batched ddaReduceScatterFabricLL128 kernel (reduce_scatter_dda_fabric_ll128.h).
 * Also the hierarchical LL128 kernel for partitioned cards (reduce_scatter_dda_fabric_hier_ll128.h).
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/reduce_scatter/dda_reduce_scatter.h"

#include "algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric_hier_ll128.h"
#include "algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric_ll128.h"
#include "algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric_ll128_peerpar.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h" // dda::common::kDdaMaxNranks
#include "param.h"
#include "rccl_common.h"

#include <cuda_runtime.h>
#include <hip/hip_ext.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

// Batched kernel block size, overriding the table: a multiple of the warp up to kDdaLL128RsMaxThreads, else ignored.
RCCL_PARAM(DdaLL128RSThreads, "DDA_LL128_RS_THREADS", 0);
// Largest message the peer-parallel kernel takes, overriding the arch table. 0 keeps the batched kernel at every size.
RCCL_PARAM(DdaLL128RSPeerMaxBytes, "DDA_LL128_RS_PEER_MAX_BYTES", kDdaThresholdUnset);
// Hierarchical LL128 kernel: how each warp orders its slices' phases (DdaHierLL128RsPipe); 0 one phase at a time,
// 1 pushes and sends pipelined, 2 (default) finishes pipelined too. Anything else is 0.
RCCL_PARAM(DdaRsHierLL128Pipe, "DDA_RS_HIER_LL128_PIPE", 2);
// Hierarchical LL128 kernel: 1 lets a message whose shard does not fit a scratch slot run as several launches, each on
// an equal part of every shard; 0 (default) leaves it to the next tier.
RCCL_PARAM(DdaRsHierLL128Chunk, "DDA_RS_HIER_LL128_CHUNK", 0);
// Hierarchical LL128 kernel: 1 gives each warp one phase (push, send or finish) instead of pipelining all three;
// PUSH_WARPS and SEND_WARPS split a block, the rest finish (0: about 3/8, 3/8 and the rest).
RCCL_PARAM(DdaRsHierLL128Roles, "DDA_RS_HIER_LL128_ROLES", 0);
RCCL_PARAM(DdaRsHierLL128PushWarps, "DDA_RS_HIER_LL128_PUSH_WARPS", 0);
RCCL_PARAM(DdaRsHierLL128SendWarps, "DDA_RS_HIER_LL128_SEND_WARPS", 0);
// Hierarchical LL128 kernel: 1 runs a shard longer than a scratch slot in one launch, reusing the slot as a ring with
// credits (pipe 2 and role warps; other pipes chunk); 2 makes that one ring over the whole scratch, no banks, its
// slice ids running on across launches so the next launch reuses positions on the same credits. RING_WINDOW is the
// ring slices per warp the grid keeps (per warp of a role with role warps), at least 3 with pipe 2 (its deadlock bound)
// and 1 with role warps; 0 (default) takes those minimums.
RCCL_PARAM(DdaRsHierLL128Ring, "DDA_RS_HIER_LL128_RING", 0);
RCCL_PARAM(DdaRsHierLL128RingWindow, "DDA_RS_HIER_LL128_RING_WINDOW", 0);
// Hierarchical LL128 kernel, pipe 2 with RING=1: 1 gives each warp its own ring positions, which the pipelined
// schedule frees without credits (no credit waits or stores), with at least 5 ring slices per warp.
RCCL_PARAM(DdaRsHierLL128RingImplicit, "DDA_RS_HIER_LL128_RING_IMPLICIT", 0);

namespace {

using dda::common::ddaBankSize;
using dda::common::ddaLL128RsPeerWarps;
using dda::common::ddaLL128RsSlotWords;
using dda::common::ddaLL128Slices;
using dda::common::ddaLL128ValidThreads;
using dda::common::kDdaLL128RsMaxThreads;
using dda::common::kDdaLL128RsPeerMaxThreads;
using dda::common::kDdaLL128RsPeerMaxWarps;
using dda::common::kDdaLL128Warp;
using dda::common::kDdaLL128WireWordsPerSlice;

// A valid DDA_LL128_RS_THREADS, else the arch table's block size if the launch bound allows it, else the bound.
static inline unsigned ddaLL128RSThreads(const ncclComm* comm) {
  const auto fits = [](int64_t v) { return ddaLL128ValidThreads(v) && v <= (int64_t)kDdaLL128RsMaxThreads; };
  const int64_t user = rcclParamDdaLL128RSThreads();
  if (fits(user)) {
    return (unsigned)user;
  }
  const int tuned = rcclDdaFabricRsLL128Threads(comm);
  return fits(tuned) ? (unsigned)tuned : kDdaLL128RsMaxThreads;
}

// Peer-parallel while the whole message is within DDA_LL128_RS_PEER_MAX_BYTES, or the arch table's cap when unset.
static inline bool ddaLL128RsPeerParallel(const ncclComm* comm, size_t shardBytes) {
  const size_t bytes = shardBytes * (size_t)comm->nRanks;
  const int64_t user = rcclParamDdaLL128RSPeerMaxBytes();
  if (user != kDdaThresholdUnset) {
    return user > 0 && bytes <= (size_t)user;
  }
  return bytes <= rcclDdaFabricRsLL128PeerMaxBytes(comm);
}

// Launch shape of whichever kernel the message takes.
struct DdaLL128RsGeom {
  dim3 grid;
  dim3 block;
  bool peerPar;
};

// A warp (batched) or a warp group (peer-parallel) carries one slice, so blocks = ceil(slices / slicesPerBlock),
// capped by the grid budget. More slices than the grid holds just means more passes through the slice loop.
static inline DdaLL128RsGeom ddaReduceScatterFabricLL128Geom(ncclComm* comm, size_t shardBytes) {
  const size_t slices = ddaLL128Slices(shardBytes);
  int nBlocksMax = comm->ddaFabricMaxBlocks;
  if (nBlocksMax < 1) {
    nBlocksMax = 1;
  }
  const bool peerPar = ddaLL128RsPeerParallel(comm, shardBytes);
  unsigned threads = 0;
  size_t slicesPerBlock = 0;
  if (peerPar) {
    // A group is a warp per rank. A block starts as one group and doubles its groups up to kDdaLL128RsPeerMaxThreads
    // only while one group per block would pass the block cap.
    const unsigned groupThreads =
      (unsigned)ddaLL128RsPeerWarps(comm->nRanks, kDdaLL128RsPeerMaxWarps) * (unsigned)kDdaLL128Warp;
    threads = groupThreads;
    while (threads * 2 <= (unsigned)kDdaLL128RsPeerMaxThreads) {
      const size_t groups = threads / groupThreads;
      if ((slices + groups - 1) / groups <= (size_t)nBlocksMax) {
        break;
      }
      threads *= 2;
    }
    slicesPerBlock = threads / groupThreads;
  } else {
    threads = ddaLL128RSThreads(comm);
    slicesPerBlock = threads / (unsigned)kDdaLL128Warp;
  }
  unsigned blocks = (unsigned)std::min<size_t>((slices + slicesPerBlock - 1) / slicesPerBlock, (size_t)nBlocksMax);
  if (blocks == 0) {
    blocks = 1;
  }
  // flatBlockId (blockIdx.x) must stay within the device epoch array.
  if ((int)blocks > comm->ddaLLEpochLen) {
    blocks = (unsigned)comm->ddaLLEpochLen;
    if (blocks == 0) {
      blocks = 1;
    }
  }
  return {dim3(blocks), dim3(threads), peerPar};
}

template <typename T>
static ncclResult_t ncclReduceScatterDdaFabricLL128Typed(const void* sendbuff, void* recvbuff, size_t recvcount,
                                                         ncclComm* comm, cudaStream_t stream) {
  const int nRanks = comm->nRanks;
  const size_t shardBytes = recvcount * sizeof(T);
  const size_t slices = ddaLL128Slices(shardBytes);
  const size_t bankSize = ddaBankSize(comm->ddaScratchBytes);

  const DdaLL128RsGeom geom = ddaReduceScatterFabricLL128Geom(comm, shardBytes);

  T** peers = reinterpret_cast<T**>(comm->ddaPeerPtrsDev);
  // Same epoch counter every other LL/LL128 tier uses: they share a scratch
  // layout, so one monotonic flag is what keeps either from accepting a line
  // the other left.
  uint32_t* epochDev = comm->ddaLLEpochDev;
  const int epochLen = comm->ddaLLEpochLen;

  INFO(NCCL_COLL,
       "DDA fabric ReduceScatter LL128: nRanks=%d shardBytes=%zu slices=%zu grid=%u block=%u "
       "(%s, bankSize=%zu)",
       nRanks, shardBytes, slices, geom.grid.x, geom.block.x, geom.peerPar ? "peer-parallel" : "warp-per-slice",
       bankSize);

  const dda::common::DdaKernelParams params{comm->abortFlagDev};
  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  // The two kernels take the same arguments.
  const auto launch = [&](auto batched, auto peerPar) {
    hipExtLaunchKernelGGL(geom.peerPar ? peerPar : batched, geom.grid, geom.block, 0, stream, /*startEvent=*/nullptr,
                          stopEvent, /*flags=*/0, peers, static_cast<T*>(recvbuff), static_cast<const T*>(sendbuff),
                          shardBytes, comm->rank, nRanks, epochDev, epochLen, slices, bankSize, params);
  };
  // NRANKS_CT 4/8: unrolled peer loops; 0: runtime fallback.
  switch (nRanks) {
  case 4:
    launch(dda::common::ddaReduceScatterFabricLL128<T, 4>, dda::common::ddaReduceScatterFabricLL128PeerPar<T, 4>);
    break;
  case 8:
    launch(dda::common::ddaReduceScatterFabricLL128<T, 8>, dda::common::ddaReduceScatterFabricLL128PeerPar<T, 8>);
    break;
  default:
    launch(dda::common::ddaReduceScatterFabricLL128<T, 0>, dda::common::ddaReduceScatterFabricLL128PeerPar<T, 0>);
    break;
  }

  CUDACHECK(cudaGetLastError());

  return ncclSuccess;
}

// Pipe order the uniform kernel runs (DdaHierLL128RsPipe).
static int ddaHierLL128RsPipe() {
  const int64_t p = rcclParamDdaRsHierLL128Pipe();
  return p == dda::common::kDdaHierLL128RsPipeAB || p == dda::common::kDdaHierLL128RsPipeABC ?
           (int)p :
           dda::common::kDdaHierLL128RsPhased;
}

// Whether a shard longer than a slot may run as one launch on the slot ring: pipe 2 or role warps.
static bool ddaHierLL128RsRing() {
  return rcclParamDdaRsHierLL128Ring() &&
         (rcclParamDdaRsHierLL128Roles() || ddaHierLL128RsPipe() == dda::common::kDdaHierLL128RsPipeABC);
}

// Whether the ring is one over the whole scratch, shared across launches.
static bool ddaHierLL128RsSharedRing() {
  return ddaHierLL128RsRing() && rcclParamDdaRsHierLL128Ring() == 2;
}

// Package size and count of the hierarchical kernel, the scratch region its slots take (a bank, or the shared ring
// below the slice-id cells at the top of the scratch) and its shard slot; zeros where the comm isn't hierarchical.
struct DdaHierLL128RsGeo {
  int scaleIn = 0;
  int nGroups = 0;
  bool shared = false;
  size_t regionBytes = 0;
  size_t idsOffset = 0; // byte offset of the shared ring's slice-id cells, one per epoch cell
  size_t slotWords = 0;
};

static DdaHierLL128RsGeo ddaHierLL128RsGeo(ncclComm* comm) {
  DdaHierLL128RsGeo g;
  if (!ncclSymkHierAvailable(comm)) return g;
  const int nRanks = comm->nRanks;
  const int scaleIn = computeHierScaleInSize(comm);
  if (scaleIn < 2 || nRanks % scaleIn != 0 || nRanks / scaleIn < 2) return g;
  g.scaleIn = scaleIn;
  g.nGroups = nRanks / scaleIn;
  g.shared = ddaHierLL128RsSharedRing();
  const size_t idsBytes = sizeof(uint64_t) * (size_t)std::max(comm->ddaLLEpochLen, 1);
  if (g.shared && comm->ddaScratchBytes < idsBytes) return DdaHierLL128RsGeo{};
  g.idsOffset = g.shared ? (comm->ddaScratchBytes - idsBytes) / 128 * 128 : 0;
  g.regionBytes = g.shared ? g.idsOffset : ddaBankSize(comm->ddaScratchBytes);
  g.slotWords = dda::common::ddaHierLL128RsSlotWords(g.regionBytes, g.scaleIn, g.nGroups);
  return g;
}

// Warp-per-slice grid, as the batched flat kernel's.
static inline dim3 ddaHierLL128RsGrid(ncclComm* comm, size_t shardBytes, unsigned threads) {
  const size_t slices = ddaLL128Slices(shardBytes);
  const size_t slicesPerBlock = threads / (unsigned)kDdaLL128Warp;
  size_t blocks = (slices + slicesPerBlock - 1) / slicesPerBlock;
  blocks = std::min<size_t>(blocks, (size_t)std::max(comm->ddaFabricMaxBlocks, 1));
  blocks = std::min<size_t>(blocks, (size_t)std::max(comm->ddaLLEpochLen, 1));
  return dim3((unsigned)std::max<size_t>(blocks, 1));
}

template <typename T>
static ncclResult_t ncclReduceScatterDdaFabricHierLL128Typed(const void* sendbuff, void* recvbuff, size_t recvcount,
                                                             ncclComm* comm, cudaStream_t stream) {
  const DdaHierLL128RsGeo g = ddaHierLL128RsGeo(comm);
  if (g.scaleIn == 0) return ncclInvalidArgument;
  const size_t shardBytes = recvcount * sizeof(T);
  const size_t bankSize = g.regionBytes;
  uint64_t* const ringIds =
    g.shared ? reinterpret_cast<uint64_t*>(static_cast<char*>(comm->ddaScratch) + g.idsOffset) : nullptr;
  const unsigned threads = ddaLL128RSThreads(comm);
  // A shard larger than a slot runs as nChunks launches on equal 16-byte-aligned parts of every shard.
  const size_t slotBytes = dda::common::ddaLL128SlotPayloadBytes(g.slotWords) / 16 * 16;
  if (slotBytes == 0) return ncclInvalidArgument;
  // Role warps: each role gets at least a warp; the scarcest one has about a slice per warp at the largest grid.
  const int roles = rcclParamDdaRsHierLL128Roles() ? 1 : 0;
  const int nw = (int)(threads / kDdaLL128Warp);
  int pushW = 0, sendW = 0;
  if (roles) {
    if (nw < 3) return ncclInvalidArgument;
    pushW = (int)rcclParamDdaRsHierLL128PushWarps();
    sendW = (int)rcclParamDdaRsHierLL128SendWarps();
    if (pushW <= 0) pushW = std::max(1, nw * 3 / 8);
    if (sendW <= 0) sendW = std::max(1, nw * 3 / 8);
    pushW = std::min(pushW, nw - 2);
    sendW = std::min(sendW, nw - 1 - pushW);
  }
  // On the slot ring a longer shard runs in one launch, on a grid of at most ring / (window x warps) blocks, counting
  // the warps of the largest role with role warps (each role takes all the slices with its own warps); if not one
  // block fits, it chunks.
  const size_t ringSlices = g.slotWords / (size_t)kDdaLL128WireWordsPerSlice;
  const int pipeNow = ddaHierLL128RsPipe();
  const bool warpRings = rcclParamDdaRsHierLL128RingImplicit() && !roles && !g.shared &&
                         pipeNow == dda::common::kDdaHierLL128RsPipeABC;
  // Warp rings only on a launch that wraps, whose grid the window caps to 5 ring slices per warp.
  const int64_t window = std::max<int64_t>(rcclParamDdaRsHierLL128RingWindow(), roles ? 1 : warpRings ? 5 : 3);
  const int ringWarps = roles ? std::max({pushW, sendW, nw - pushW - sendW}) : nw;
  const size_t ringBlocks = ringSlices / ((size_t)window * (size_t)ringWarps);
  const bool ring = shardBytes > slotBytes && ddaHierLL128RsRing() && ringBlocks >= 1;
  const size_t nChunks = ring ? 1 : (shardBytes + slotBytes - 1) / slotBytes;
  const size_t chunkBytes = ring ? shardBytes : ((shardBytes + nChunks - 1) / nChunks + 15) / 16 * 16;
  const size_t maxBlocks = ring ? ringBlocks : SIZE_MAX;

  T** peers = reinterpret_cast<T**>(comm->ddaPeerPtrsDev);
  // The epoch every other LL/LL128 tier uses, so no tier accepts a line another left.
  uint32_t* epochDev = comm->ddaLLEpochDev;
  const int epochLen = comm->ddaLLEpochLen;

  const int pipe = ddaHierLL128RsPipe();

  INFO(NCCL_COLL,
       "DDA fabric ReduceScatter hierarchical LL128: nRanks=%d scaleIn=%d groups=%d shardBytes=%zu chunks=%zu "
       "chunkBytes=%zu block=%u slotWords=%zu bankSize=%zu pipe=%d ring=%zu%s gens=%zu window=%ld maxBlocks=%zu",
       comm->nRanks, g.scaleIn, g.nGroups, shardBytes, nChunks, chunkBytes, threads, g.slotWords, bankSize, pipe,
       ringSlices, g.shared ? " shared" : "", ring ? (ddaLL128Slices(shardBytes) + ringSlices - 1) / ringSlices : 1,
       (long)window,
       ring ? maxBlocks : 0);

  const dda::common::DdaKernelParams params{comm->abortFlagDev};
  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);

  if (roles) {
    const int minW = std::min({pushW, sendW, nw - pushW - sendW});
    INFO(NCCL_COLL, "DDA fabric ReduceScatter hierarchical LL128 roles: push/send/finish warps=%d/%d/%d", pushW, sendW,
         nw - pushW - sendW);
    const auto launchRoles = [&](auto kernel) {
      for (size_t off = 0; off < shardBytes; off += chunkBytes) {
        const size_t len = std::min(chunkBytes, shardBytes - off);
        const size_t slices = ddaLL128Slices(len);
        size_t blocks = (slices + minW - 1) / minW;
        blocks = std::min<size_t>(blocks, (size_t)std::max(comm->ddaFabricMaxBlocks, 1));
        blocks = std::min<size_t>(blocks, (size_t)std::max(comm->ddaLLEpochLen, 1));
        blocks = std::min(blocks, maxBlocks);
        hipExtLaunchKernelGGL(kernel, dim3((unsigned)std::max<size_t>(blocks, 1)), dim3(threads), 0, stream,
                              /*startEvent=*/nullptr, off + len == shardBytes ? stopEvent : nullptr, /*flags=*/0,
                              peers, reinterpret_cast<T*>(static_cast<char*>(recvbuff) + off),
                              reinterpret_cast<const T*>(static_cast<const char*>(sendbuff) + off), len, shardBytes,
                              comm->rank, g.scaleIn, g.nGroups, epochDev, epochLen, slices, bankSize, ringIds, params, pushW,
                              sendW);
      }
    };
    if (g.scaleIn == 2 && g.nGroups == 4) {
      launchRoles(dda::common::ddaReduceScatterFabricHierLL128Roles<T, 2, 4>);
    } else if (g.scaleIn == 2 && g.nGroups == 8) {
      launchRoles(dda::common::ddaReduceScatterFabricHierLL128Roles<T, 2, 8>);
    } else if (g.scaleIn == 2 && g.nGroups == 16) {
      launchRoles(dda::common::ddaReduceScatterFabricHierLL128Roles<T, 2, 16>);
    } else if (g.scaleIn == 2 && g.nGroups == 32) {
      launchRoles(dda::common::ddaReduceScatterFabricHierLL128Roles<T, 2, 32>);
    } else {
      launchRoles(dda::common::ddaReduceScatterFabricHierLL128Roles<T, 0, 0>);
    }
    CUDACHECK(cudaGetLastError());
    return ncclSuccess;
  }

  // Each launch reduces bytes [off, off + len) of every shard; the stop event goes with the last one.
  const auto launch = [&](auto kernel) {
    for (size_t off = 0; off < shardBytes; off += chunkBytes) {
      const size_t len = std::min(chunkBytes, shardBytes - off);
      const bool last = off + len == shardBytes;
      const dim3 grid((unsigned)std::min<size_t>(ddaHierLL128RsGrid(comm, len, threads).x, maxBlocks));
      hipExtLaunchKernelGGL(kernel, grid, dim3(threads), 0, stream,
                            /*startEvent=*/nullptr, last ? stopEvent : nullptr, /*flags=*/0, peers,
                            reinterpret_cast<T*>(static_cast<char*>(recvbuff) + off),
                            reinterpret_cast<const T*>(static_cast<const char*>(sendbuff) + off), len, shardBytes,
                            comm->rank, g.scaleIn, g.nGroups, epochDev, epochLen, ddaLL128Slices(len), bankSize,
                            ringIds, ring && warpRings ? 1 : 0, params);
    }
  };
  // <2, 4>, <2, 8>, <2, 16> and <2, 32>: 8, 16, 32 and 64 ranks on DPX cards, unrolled; <0, 0>: runtime fallback.
  const auto launchShape = [&](auto pipeTag) {
    constexpr int P = decltype(pipeTag)::value;
    if (g.scaleIn == 2 && g.nGroups == 4) {
      launch(dda::common::ddaReduceScatterFabricHierLL128<T, 2, 4, P>);
    } else if (g.scaleIn == 2 && g.nGroups == 8) {
      launch(dda::common::ddaReduceScatterFabricHierLL128<T, 2, 8, P>);
    } else if (g.scaleIn == 2 && g.nGroups == 16) {
      launch(dda::common::ddaReduceScatterFabricHierLL128<T, 2, 16, P>);
    } else if (g.scaleIn == 2 && g.nGroups == 32) {
      launch(dda::common::ddaReduceScatterFabricHierLL128<T, 2, 32, P>);
    } else {
      launch(dda::common::ddaReduceScatterFabricHierLL128<T, 0, 0, P>);
    }
  };
  if (pipe == dda::common::kDdaHierLL128RsPipeABC) {
    launchShape(std::integral_constant<int, dda::common::kDdaHierLL128RsPipeABC>{});
  } else if (pipe == dda::common::kDdaHierLL128RsPipeAB) {
    launchShape(std::integral_constant<int, dda::common::kDdaHierLL128RsPipeAB>{});
  } else {
    launchShape(std::integral_constant<int, dda::common::kDdaHierLL128RsPhased>{});
  }
  CUDACHECK(cudaGetLastError());
  return ncclSuccess;
}

} // namespace

size_t ncclReduceScatterDdaFabricHierLL128MaxBytes(ncclComm* comm) {
  if (!rcclParamDdaRsHierLL128() || comm == nullptr || comm->ddaFabricMemHandler == nullptr ||
      comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr || comm->ddaLLEpochDev == nullptr ||
      comm->ddaLLEpochLen < 1) {
    return 0;
  }
  const DdaHierLL128RsGeo g = ddaHierLL128RsGeo(comm);
  if (g.scaleIn == 0) return 0;
  // Whole message: nRanks shards, each fitting a slot, unless chunked launches or the slot ring may split them.
  const size_t cap = rcclParamDdaRsHierLL128Chunk() || ddaHierLL128RsRing() ?
                       SIZE_MAX :
                       dda::common::ddaLL128SlotPayloadBytes(g.slotWords) * (size_t)comm->nRanks;
  const int64_t user = rcclParamDdaRsHierLL128MaxBytes();
  return user > 0 ? std::min(cap, (size_t)user) : cap;
}

bool ncclReduceScatterDdaFabricHierLL128Eligible(ncclComm* comm, const void* sendbuff, void* recvbuff,
                                                 size_t recvcount, ncclDataType_t datatype, ncclRedOp_t op) {
  if (recvcount == 0 || op != ncclSum) return false;
  if (datatype != ncclFloat32 && datatype != ncclFloat16 && datatype != ncclBfloat16) return false;
  const size_t shardBytes = recvcount * ncclTypeSize(datatype);
  // 16B wire chunks, as the flat LL128 kernel.
  if (shardBytes % 16 != 0 || !dda::common::ddaUserBuffers16ByteAligned(sendbuff, recvbuff)) return false;
  const size_t maxBytes = ncclReduceScatterDdaFabricHierLL128MaxBytes(comm);
  return maxBytes != 0 && shardBytes * (size_t)comm->nRanks <= maxBytes;
}

uint32_t ncclReduceScatterDdaFabricHierLL128Blocks(ncclComm* comm, size_t recvcount, ncclDataType_t datatype) {
  return ddaHierLL128RsGrid(comm, recvcount * ncclTypeSize(datatype), ddaLL128RSThreads(comm)).x;
}

ncclResult_t ncclReduceScatterDdaFabricHierLL128(const void* sendbuff, void* recvbuff, size_t recvcount,
                                                 ncclDataType_t datatype, ncclRedOp_t op, ncclComm* comm,
                                                 cudaStream_t stream) {
  (void)op;
  switch (datatype) {
  case ncclFloat32:
    return ncclReduceScatterDdaFabricHierLL128Typed<float>(sendbuff, recvbuff, recvcount, comm, stream);
  case ncclFloat16:
    return ncclReduceScatterDdaFabricHierLL128Typed<half>(sendbuff, recvbuff, recvcount, comm, stream);
  case ncclBfloat16:
    return ncclReduceScatterDdaFabricHierLL128Typed<bf16>(sendbuff, recvbuff, recvcount, comm, stream);
  default:
    return ncclInvalidArgument;
  }
}

bool ncclReduceScatterDdaFabricLL128Eligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t recvcount,
                                             ncclDataType_t datatype, ncclRedOp_t op) {
  if (comm == nullptr || comm->bootstrap == nullptr) {
    return false;
  }
  if (comm->ddaFabricMemHandler == nullptr || comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr) {
    return false;
  }
  if (comm->ddaLLEpochDev == nullptr || comm->ddaLLEpochLen < 1) {
    return false;
  }
  if (comm->nRanks < 2 || comm->nRanks > dda::common::kDdaMaxNranks) {
    return false;
  }
  if (recvcount == 0) {
    return false;
  }
  if (op != ncclSum) {
    return false;
  }
  if (!rcclDdaDatatypeSupported(comm, datatype)) {
    return false;
  }

  const size_t shardBytes = recvcount * ncclTypeSize(datatype);

  // The LL128 line format packs 16B-aligned data with no chunk straddling a
  // line, so a partial 16B chunk has nowhere to go, and the 16B wire accesses
  // need both user buffers aligned to match.
  if (shardBytes % 16 != 0) {
    return false;
  }
  if (!dda::common::ddaUserBuffers16ByteAligned(sendbuff, recvbuff)) {
    return false;
  }

  // Wrap compares the full message (nRanks shards) against the arch table; keep
  // that same total here so direct Eligible() callers agree with the selector.
  if (shardBytes * (size_t)comm->nRanks > rcclDdaLL128Threshold(comm, ncclFuncReduceScatter)) {
    return false;
  }

  // The shard has to fit the slices one rank's slot holds.
  const size_t slotWords = ddaLL128RsSlotWords(ddaBankSize(comm->ddaScratchBytes), comm->nRanks);
  if (ddaLL128Slices(shardBytes) * (size_t)kDdaLL128WireWordsPerSlice > slotWords) {
    return false;
  }

  return true;
}

uint32_t ncclReduceScatterDdaFabricLL128Blocks(ncclComm* comm, size_t recvcount, ncclDataType_t datatype) {
  const dim3 grid = ddaReduceScatterFabricLL128Geom(comm, recvcount * ncclTypeSize(datatype)).grid;
  return grid.x * grid.y;
}

ncclResult_t ncclReduceScatterDdaFabricLL128(const void* sendbuff, void* recvbuff, size_t recvcount,
                                             ncclDataType_t datatype, ncclRedOp_t op, ncclComm* comm,
                                             cudaStream_t stream) {
  (void)op;
  switch (datatype) {
  case ncclFloat32:
    return ncclReduceScatterDdaFabricLL128Typed<float>(sendbuff, recvbuff, recvcount, comm, stream);
  case ncclFloat16:
    return ncclReduceScatterDdaFabricLL128Typed<half>(sendbuff, recvbuff, recvcount, comm, stream);
  case ncclBfloat16:
    return ncclReduceScatterDdaFabricLL128Typed<bf16>(sendbuff, recvbuff, recvcount, comm, stream);
  case ncclFloat8e4m3:
    return ncclReduceScatterDdaFabricLL128Typed<dda::common::fp8e4m3>(sendbuff, recvbuff, recvcount, comm, stream);
  case ncclFloat8e5m2:
    return ncclReduceScatterDdaFabricLL128Typed<dda::common::fp8e5m2>(sendbuff, recvbuff, recvcount, comm, stream);
  default:
    return ncclInvalidArgument;
  }
}
