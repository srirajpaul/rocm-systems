/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host entry points for the DDA reduce-scatter paths launched from ncclReduceScatter.
 * See LICENSE.txt for license information.
 ************************************************************************/

#ifndef DDA_REDUCE_SCATTER_H_
#define DDA_REDUCE_SCATTER_H_

#include "nccl.h"

struct ncclComm;

/**
 * Check if DDA reduce-scatter is eligible for the given parameters
 */
bool ncclReduceScatterDdaIpcEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t recvcount,
                                     ncclDataType_t datatype, ncclRedOp_t op);

/**
 * Execute DDA reduce-scatter operation using IPC
 */
ncclResult_t ncclReduceScatterDdaIpc(const void* sendbuff, void* recvbuff, size_t recvcount, ncclDataType_t datatype,
                                     ncclRedOp_t op, ncclComm* comm, cudaStream_t stream);

/**
 * Check if DDA reduce-scatter is eligible for the fabric/VMM path (runtime
 * nRanks up to kDdaMaxNranks, single- or multi-node within an MNNVL clique).
 */
bool ncclReduceScatterDdaFabricEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t recvcount,
                                        ncclDataType_t datatype, ncclRedOp_t op);

/**
 * Execute DDA reduce-scatter operation using the fabric/VMM path
 */
ncclResult_t ncclReduceScatterDdaFabric(const void* sendbuff, void* recvbuff, size_t recvcount, ncclDataType_t datatype,
                                        ncclRedOp_t op, ncclComm* comm, cudaStream_t stream);

// LL-protocol fabric path (small-shard fast lane, 16B lines, no barrier).
bool ncclReduceScatterDdaFabricLLEligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t recvcount,
                                          ncclDataType_t datatype, ncclRedOp_t op);

ncclResult_t ncclReduceScatterDdaFabricLL(const void* sendbuff, void* recvbuff, size_t recvcount,
                                          ncclDataType_t datatype, ncclRedOp_t op, ncclComm* comm, cudaStream_t stream);

// Total CTAs (grid blocks) the DDA LL reduce-scatter launcher would use for the given
// operands. Mirrors the launch grid math so reporting reflects real occupancy.
uint32_t ncclReduceScatterDdaFabricLLBlocks(ncclComm* comm, size_t recvcount, ncclDataType_t datatype);

// LL128-protocol fabric path (mid-shard fast lane, 128B lines, no barrier).
bool ncclReduceScatterDdaFabricLL128Eligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t recvcount,
                                             ncclDataType_t datatype, ncclRedOp_t op);

ncclResult_t ncclReduceScatterDdaFabricLL128(const void* sendbuff, void* recvbuff, size_t recvcount,
                                             ncclDataType_t datatype, ncclRedOp_t op, ncclComm* comm,
                                             cudaStream_t stream);

// Total CTAs (grid blocks) the DDA LL128 reduce-scatter launcher would use for the given
// operands. Mirrors the launch grid math so reporting reflects real occupancy.
uint32_t ncclReduceScatterDdaFabricLL128Blocks(ncclComm* comm, size_t recvcount, ncclDataType_t datatype);

// Hierarchical LL128 fabric path for partitioned cards: reduces within the card, then sends each other card one
// partial sum. Eligible says whether it can run; the size window is the selector's.
bool ncclReduceScatterDdaFabricHierLL128Eligible(ncclComm* comm, const void* sendbuff, void* recvbuff,
                                                 size_t recvcount, ncclDataType_t datatype, ncclRedOp_t op);

ncclResult_t ncclReduceScatterDdaFabricHierLL128(const void* sendbuff, void* recvbuff, size_t recvcount,
                                                 ncclDataType_t datatype, ncclRedOp_t op, ncclComm* comm,
                                                 cudaStream_t stream);

uint32_t ncclReduceScatterDdaFabricHierLL128Blocks(ncclComm* comm, size_t recvcount, ncclDataType_t datatype);

// Hierarchical Simple fabric path for partitioned cards: push, send and finish blocks with piece flags.
bool ncclReduceScatterDdaFabricHierSimpleEligible(ncclComm* comm, const void* sendbuff, void* recvbuff,
                                                  size_t recvcount, ncclDataType_t datatype, ncclRedOp_t op);

ncclResult_t ncclReduceScatterDdaFabricHierSimple(const void* sendbuff, void* recvbuff, size_t recvcount,
                                                  ncclDataType_t datatype, ncclRedOp_t op, ncclComm* comm,
                                                  cudaStream_t stream);

uint32_t ncclReduceScatterDdaFabricHierSimpleBlocks(ncclComm* comm, size_t recvcount, ncclDataType_t datatype);

#endif
