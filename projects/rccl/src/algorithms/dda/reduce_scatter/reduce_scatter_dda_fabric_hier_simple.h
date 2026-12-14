/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Hierarchical Simple-protocol reduce-scatter for the DDA fabric path on partitioned cards (gfx1250 DPX). Ranks form
 * nGroups packages of scaleIn consecutive ranks (one card); rank r owns output shard r. Per chunk:
 *   A (push):   push each other rank of my package the shards it reduces for its scale-up peers, into its scratch.
 *   B (send):   for each other package, sum my copy of the shard my counterpart there owns with my package peers'
 *               pushed copies, and push the partial sum into the counterpart's scratch.
 *   C (finish): sum my shard, my package peers' copies and the other packages' partial sums into recvbuff.
 * Data moves as plain 16B stores. Each writer of a chunk then waits for its stores to complete and publishes them
 * with one flag in the receiver's scratch; the receiver polls its local flags, then loads. There is no barrier.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include "algorithms/dda/fabric/fabric_gpu_barrier.h"
#include "algorithms/dda/reduce_scatter/reduce_scatter_dda_fabric_ll128.h"

// TEMP experiment switches.
#ifndef HS_NOSYNC
#define HS_NOSYNC 0
#endif
#ifndef HS_COOP_ST
#define HS_COOP_ST 0
#endif
#ifndef HS_COOP_LD
#define HS_COOP_LD 0
#endif
#ifndef HS_FSTRIDE
#define HS_FSTRIDE 1
#endif
#ifndef HS_FLINE
#define HS_FLINE 0
#endif
#ifndef HS_FPRE
#define HS_FPRE 0
#endif
#ifndef HS_FLOCAL
#define HS_FLOCAL 0
#endif
#ifndef HS_FADJ
#define HS_FADJ 0
#endif
#ifndef HS_FSERIAL
#define HS_FSERIAL 0
#endif
#ifndef HS_FALL
#define HS_FALL 0
#endif
#ifndef HS_VECS
#define HS_VECS 4
#endif
#ifndef HS_TAIL
#define HS_TAIL 0
#endif
#ifndef HS_PEEK
#define HS_PEEK 1
#endif
#ifndef HS_BATCH
#define HS_BATCH 4
#endif

namespace dda::common {

// TEMP (HS_TAIL): the last vector of each send pass, held back and stored at the next iteration start.
struct HsTail {
  uint64_t* dst[4];
  uint64_t lo[4], hi[4];
};

__device__ __forceinline__ void hsStore(uint64_t* p, uint64_t lo, uint64_t hi) {
  if constexpr (HS_COOP_ST) ddaLL128StoreAtomic16B(p, lo, hi); else ddaLL128Store16B(p, lo, hi);
}
__device__ __forceinline__ void hsLoad(const uint64_t* p, uint64_t& lo, uint64_t& hi) {
  if constexpr (HS_COOP_LD) ddaLL128LoadAtomic16B(p, lo, hi); else ddaLL128Load16B(p, lo, hi);
}

constexpr unsigned kDdaHierSimpleRsMaxThreads = 512;
// Shards (A) or packages (B) whose loads are in flight together.
constexpr int kDdaHierSimpleRsBatch = HS_BATCH;
// Ring positions a warp needs once its chunks wrap the scratch (see ddaReduceScatterFabricHierSimple).
constexpr size_t kDdaHierSimpleRsRingDepth = 5;
// A unit (a warp, or a whole block for large chunks) moves a chunk in passes of 4 16B vectors a thread.
constexpr int kDdaHierSimpleRsVecs = HS_VECS;
constexpr size_t kDdaHierSimpleRsPassBytes = (size_t)kDdaLL128Warp * kDdaHierSimpleRsVecs * 16;
constexpr size_t ddaHierSimpleRsPassBytes(int unitThreads) {
  return (size_t)unitThreads * kDdaHierSimpleRsVecs * 16;
}

// Shard slots in a bank: per other rank of the package, one per package (its A pushes), then one per other package
// (the B partial sums).
__host__ __device__ constexpr int ddaHierSimpleRsSlots(int scaleIn, int nGroups) {
  return (scaleIn - 1) * nGroups + nGroups - 1;
}

// Ranks that write a chunk position of mine: my package peers (A), then the other packages (B). Each has a flag.
__host__ __device__ constexpr int ddaHierSimpleRsWriters(int scaleIn, int nGroups) {
  return scaleIn - 1 + nGroups - 1;
}

// Ring positions R of a bank: each holds a chunk per slot and a flag per writer, flags after the slots.
__host__ __device__ constexpr size_t ddaHierSimpleRsRing(size_t bankSize, size_t chunkBytes, int scaleIn,
                                                         int nGroups) {
  return bankSize / ((size_t)ddaHierSimpleRsSlots(scaleIn, nGroups) * (chunkBytes + HS_FADJ * 128) +
                     (HS_FADJ ? 0 : (size_t)ddaHierSimpleRsWriters(scaleIn, nGroups) * HS_FSTRIDE * sizeof(uint64_t)));
}

// Chunk s of every shard. With T units in the grid, unit w = s % T takes chunks w, w + T, ...; its j-th one goes to
// ring position w + (j % D) * T, D = R / T, in generation j / D, which rides in the upper half of the flag.
struct DdaHierSimpleChunk {
  size_t byte;
  size_t pos;
  uint64_t flag;
  int bytes;
  __device__ __forceinline__ DdaHierSimpleChunk(size_t s, size_t shardBytes, size_t chunkBytes, size_t warps,
                                                size_t depth, uint32_t flag32) {
    const size_t j = s / warps;
    pos = s % warps + (j % depth) * warps;
    flag = ((uint64_t)(flag32 + (uint32_t)(j / depth)) << 32) | (uint64_t)flag32;
    byte = s * chunkBytes;
    const size_t rem = shardBytes - byte;
    bytes = (int)(rem < chunkBytes ? rem : chunkBytes);
  }
  // Warp w's chunk of round j, which starts at byte start with c bytes a warp; empty past the shard's end.
  __device__ __forceinline__ DdaHierSimpleChunk(size_t start, size_t c, size_t j, size_t w, size_t shardBytes,
                                                size_t warps, size_t depth, uint32_t flag32) {
    pos = w + (j % depth) * warps;
    flag = ((uint64_t)(flag32 + (uint32_t)(j / depth)) << 32) | (uint64_t)flag32;
    byte = start + w * c;
    const size_t rem = byte < shardBytes ? shardBytes - byte : 0;
    bytes = (int)(rem < c ? rem : c);
  }
};

// Round j: every unit takes c bytes, the round covers [start, start + units * c). c = 0 past the shard.
struct DdaHierSimpleRound {
  size_t start;
  size_t c;
  size_t j;
};

// One thread's view of a launch. ScaleIn and NGroups are fixed at compile time, or 0 for the runtime values.
template <typename T, int ScaleIn, int NGroups, bool kAligned>
struct DdaHierSimpleRs {
  static constexpr int kVecs = kDdaHierSimpleRsVecs;
  static constexpr int kWords = 2 * kVecs;

  T* const* __restrict__ peerScratch;
  const int8_t* src;
  int8_t* dst;
  size_t shardBytes;
  size_t chunkBytes;
  size_t slotBytes;
  size_t flagByte; // the flags' offset in a bank
  size_t bankByte; // this launch's bank
  size_t warps; // T, units in the grid
  size_t depth; // D
  uint32_t flag32;
  DdaKernelParams params;
  FabricGpuBarrier bar; // epochFlags: the fabric barrier whose epoch pieces carry the flags
  uint32_t ep; // epochFlags: this launch's epoch
  bool epochFlags; // waits are epoch pieces: a gate's flag holds the piece
  int S, G, nW, rank, inRank, upRank, pkg0, sumSlot0, lane;
  int unitThreads, t; // threads of a unit, and mine in it
  size_t posStride;
  uint64_t* sendFlags; // TEMP: lane d's receiver's flag area (HS_FPRE)

  __device__ __forceinline__ DdaHierSimpleRs(T* const* __restrict__ peerScratch_, T* recvbuff, const T* sendbuff,
                                             size_t shardBytes_, size_t chunkBytes_, int rank_, int scaleInRt,
                                             int nGroupsRt, uint32_t flag32_, size_t bankSize, size_t warps_,
                                             int unitThreads_, int group, DdaKernelParams params_,
                                             const FabricGpuBarrier& bar_, uint32_t ep_, bool epochFlags_)
    : peerScratch(peerScratch_), src(reinterpret_cast<const int8_t*>(sendbuff)),
      dst(reinterpret_cast<int8_t*>(recvbuff)), shardBytes(shardBytes_), chunkBytes(chunkBytes_), warps(warps_),
      flag32(flag32_), params(params_), bar(bar_), ep(ep_), epochFlags(epochFlags_), rank(rank_),
      unitThreads(unitThreads_) {
    S = ScaleIn ? ScaleIn : scaleInRt;
    G = NGroups ? NGroups : nGroupsRt;
    nW = ddaHierSimpleRsWriters(S, G);
    inRank = rank % S;
    upRank = rank / S;
    pkg0 = rank - inRank;
    sumSlot0 = (S - 1) * G;
    lane = threadIdx.x % kDdaLL128Warp;
    t = threadIdx.x % unitThreads;
    const size_t ring = ddaHierSimpleRsRing(bankSize, chunkBytes, S, G);
    posStride = chunkBytes + HS_FADJ * 128;
    slotBytes = ring * posStride;
    flagByte = (size_t)ddaHierSimpleRsSlots(S, G) * slotBytes;
    depth = ring / warps;
    bankByte = (size_t)(flag32 & 1u) * bankSize;
    if constexpr (HS_FPRE) {
      const int d = lane < G - 1 ? lane : 0;
      const int q = upRank + 1 + d < G ? upRank + 1 + d : upRank + 1 + d - G;
      sendFlags = flagOf(HS_FLOCAL ? rank : q * S + inRank, 0, S - 1 + d);
    }
  }

  // The round after r. With ramp, sizes double from the smallest up to chunkBytes, and halve the rest once it is under
  // two full rounds; the last round splits what is left evenly. Sizes are whole 2 KiB.
  __device__ __forceinline__ DdaHierSimpleRound nextRound(const DdaHierSimpleRound& r, bool ramp) const {
    constexpr size_t kMin = 2048;
    DdaHierSimpleRound n;
    n.start = r.start + warps * r.c;
    n.j = r.j + 1;
    const size_t rem = n.start < shardBytes ? shardBytes - n.start : 0;
    const auto up2k = [](size_t b) { return (b + kMin - 1) / kMin * kMin; };
    size_t c = chunkBytes;
    if (ramp) {
      const size_t upC = n.j < 16 ? kMin << n.j : chunkBytes;
      const size_t dnC = up2k((rem + 2 * warps - 1) / (2 * warps));
      c = upC < chunkBytes ? upC : chunkBytes;
      c = dnC < c ? (dnC > kMin ? dnC : kMin) : c;
    }
    if (rem <= warps * c) c = up2k((rem + warps - 1) / warps);
    n.c = rem ? c : 0;
    return n;
  }
  // Round j of constant chunkBytes rounds (the last split evenly).
  __device__ __forceinline__ DdaHierSimpleRound roundAt(size_t j) const {
    DdaHierSimpleRound r;
    r.j = j;
    r.start = j * warps * chunkBytes;
    const size_t rem = r.start < shardBytes ? shardBytes - r.start : 0;
    size_t c = chunkBytes;
    if (rem <= warps * c) c = ((rem + warps - 1) / warps + 2047) / 2048 * 2048;
    r.c = rem ? c : 0;
    return r;
  }
  __device__ __forceinline__ DdaHierSimpleChunk chunkOf(const DdaHierSimpleRound& r, size_t w) const {
    return DdaHierSimpleChunk(r.start, r.c, r.j, w, shardBytes, warps, depth, flag32);
  }

  __device__ __forceinline__ DdaHierSimpleChunk chunk(size_t s) const {
    return DdaHierSimpleChunk(s, shardBytes, chunkBytes, warps, depth, flag32);
  }

  // Byte of my vector v in pass p of a chunk.
  // Pass p of np takes every np-th block of unitThreads vectors, so each pass spreads over the whole chunk.
  __device__ __forceinline__ int vecByte(int np, int p, int v) const {
    return ((v * np + p) * unitThreads + t) * 16;
  }
  // The same for a user-buffer load: past the chunk's end it reloads its first vector, so no load branches.
  __device__ __forceinline__ int userByte(const DdaHierSimpleChunk& c, int np, int p, int v) const {
    const int b = vecByte(np, p, v);
    return b < c.bytes ? b : 0;
  }
  // Passes that cover the chunk; only a shard's last chunk takes fewer.
  __device__ __forceinline__ int passesOf(const DdaHierSimpleChunk& c) const {
    const int pass = (int)ddaHierSimpleRsPassBytes(unitThreads);
    return (c.bytes + pass - 1) / pass;
  }

  __device__ __forceinline__ int8_t* bank(int r) const {
    return reinterpret_cast<int8_t*>(peerScratch[r]) + bankByte;
  }

  // Writer e's flag for ring position pos in rank r's bank.
  __device__ __forceinline__ uint64_t* flagOf(int r, size_t pos, int e) const {
    if constexpr (HS_FADJ) {
      // After writer e's chunk in its own slot (a pusher's last slot).
      const int slot = e < S - 1 ? e * G + G - 1 : sumSlot0 + e - (S - 1);
      return reinterpret_cast<uint64_t*>(bank(r) + (size_t)slot * slotBytes + pos * posStride + chunkBytes);
    }
    return reinterpret_cast<uint64_t*>(bank(r) + flagByte) + (pos * (size_t)nW + e) * HS_FSTRIDE;
  }

  // Waits until this wave's loads and stores have completed, so a flag stored next publishes them. Scratch accesses
  // are system scope, so the flags need no cache maintenance (a release or acquire fence would write back or
  // invalidate the cache).
  __device__ __forceinline__ static void drain() {
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
    if constexpr (!HS_NOSYNC) asm volatile("s_wait_loadcnt 0x0\n\ts_wait_storecnt 0x0" ::: "memory");
#else
    __threadfence_system();
#endif
  }
  static constexpr int kPostLanes = HS_FLINE ? 8 : 1;
  __device__ __forceinline__ void post(uint64_t* f, uint64_t flag) const {
    if constexpr (HS_NOSYNC == 2) return;
    if constexpr (HS_FLINE == 2) {
      ddaLL128Store16B(f + 2 * (t % 8), flag, flag);
    } else if constexpr (HS_FLINE) {
      ddaLL128StoreAtomic16B(f + 2 * (t % 8), flag, flag);
    } else {
      ddaLL128StoreWord(f, flag);
    }
  }

  // Loads my flags e0 .. e0 + n - 1 (n <= a warp) of ring position pos early, a lane per flag, so the load's latency
  // hides behind other work; seen() then checks them without a round trip.
  __device__ __forceinline__ uint64_t peek(size_t pos, int e0, int n) const {
    if (epochFlags) {
      if (e0 == 0) return bar.epochPeekPieces([&](int k) { return pkg0 + (inRank + 1 + k) % S; }, n);
      return bar.epochPeekPieces([&](int k) { return (upRank - 1 - k + 2 * G) % G * S + inRank; }, n);
    }
    return lane < n ? ddaLL128LoadWord(flagOf(rank, pos, e0 + lane)) : 0;
  }
  __device__ __forceinline__ bool seen(uint64_t v, int n, uint64_t flag) const {
    if (epochFlags) return FabricGpuBarrier::epochSeenPieces((uint32_t)v, n, ep, (unsigned)flag);
    return !__any(lane < n && v != flag);
  }

  // Waits until my flags e0 .. e0 + n - 1 of ring position pos hold flag, a lane per flag. False on abort.
  __device__ __forceinline__ bool wait(size_t pos, int e0, int n, uint64_t flag) const {
    if constexpr (HS_NOSYNC == 1 || HS_NOSYNC == 2) return true; // 3: waits kept, drains dropped
    if (epochFlags) {
      // flag is the piece. e0 == 0: my package peers' pushes; else the partial sums of the packages 1 .. n down.
      if (e0 == 0) {
        return bar.template epochWaitPieces<false>([&](int k) { return pkg0 + (inRank + 1 + k) % S; }, n, ep,
                                                   (unsigned)flag);
      }
      return bar.template epochWaitPieces<false>([&](int k) { return (upRank - 1 - k + 2 * G) % G * S + inRank; }, n,
                                                 ep, (unsigned)flag);
    }
    int spins = 0;
    for (int base = 0; base < n; base += kDdaLL128Warp) {
      const int e = base + lane;
      while (__any(e < n && ddaLL128LoadWord(flagOf(rank, pos, e0 + (e < n ? e : 0))) != flag)) {
        if (params.abortSpinTick(spins)) return false;
      }
    }
    // The data loads issue only once the flags are seen; this keeps the compiler from hoisting them.
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    return true;
  }

  // A: for each other rank of my package, i places up, the G shards of ranks at its place in their package. I am
  // its writer S - i - 1, so my pushes take its slots (S - i - 1) * G + package.
  __device__ __forceinline__ void push(const DdaHierSimpleChunk& c) const {
    for (int i = 1; i < S; ++i) {
      const int peerIn = inRank + i < S ? inRank + i : inRank + i - S;
      int8_t* const area =
        wave::uniform(bank(pkg0 + peerIn) + (size_t)((S - i - 1) * G) * slotBytes + c.pos * posStride);
      const int8_t* const from = src + (size_t)peerIn * shardBytes + c.byte;
      const int np = passesOf(c);
      for (int p = 0; p < np; ++p) {
        for (int base = 0; base < G; base += kDdaHierSimpleRsBatch) {
          uint64_t r[kDdaHierSimpleRsBatch][kWords];
#pragma unroll
          for (int k = 0; k < kDdaHierSimpleRsBatch; ++k) {
            if (base + k < G) {
#pragma unroll
              for (int v = 0; v < kVecs; ++v) {
                ddaLL128UserLoad16B<kAligned>(from + (size_t)((base + k) * S) * shardBytes + userByte(c, np, p, v),
                                              r[k][2 * v], r[k][2 * v + 1]);
              }
            }
          }
#pragma unroll
          for (int k = 0; k < kDdaHierSimpleRsBatch; ++k) {
            if (base + k < G) {
#pragma unroll
              for (int v = 0; v < kVecs; ++v) {
                hsStore(reinterpret_cast<uint64_t*>(area + (size_t)(base + k) * slotBytes + vecByte(np, p, v)),
                                       r[k][2 * v], r[k][2 * v + 1]);
              }
            }
          }
        }
      }
    }
  }

  // A's flags for chunk s, once drained.
  __device__ __forceinline__ void postPush(const DdaHierSimpleChunk& c) const {
    if constexpr (HS_FALL) {
      const int i = 1 + lane % (S - 1);
      const int peerIn = inRank + i < S ? inRank + i : inRank + i - S;
      ddaLL128StoreWord(flagOf(pkg0 + peerIn, c.pos, S - i - 1), c.flag);
      return;
    }
    for (int i = 1 + t / kPostLanes; i < S; i += unitThreads / kPostLanes) {
      const int peerIn = inRank + i < S ? inRank + i : inRank + i - S;
      post(flagOf(pkg0 + peerIn, c.pos, S - i - 1), c.flag);
    }
  }

  // B: package q places up owns, at my place, shard w. Sum my copy of w with my package peers' (slots
  // (j - 1) * G + package) and push it into w's partial-sum slot, the distance from me to q. False on abort.
  // gate: the chunk whose flags to wait for first (the group's first chunk), or null for none.
  __device__ __forceinline__ bool send(const DdaHierSimpleChunk& c, HsTail& tail, const DdaHierSimpleChunk* gate,
                                      const uint64_t* peeked = nullptr) const {
    if (G == 1) return true;
    const int8_t* const mine = bank(rank) + c.pos * posStride;
    const int np = passesOf(c);
    for (int p = 0; p < np; ++p) {
      for (int base = 0; base < G - 1; base += kDdaHierSimpleRsBatch) {
        uint64_t acc[kDdaHierSimpleRsBatch][kWords];
        int pkg[kDdaHierSimpleRsBatch];
#pragma unroll
        for (int k = 0; k < kDdaHierSimpleRsBatch; ++k) {
          // A past-the-end entry repeats the first package and is ignored.
          pkg[k] = upRank + 1 + (base + k < G - 1 ? base + k : 0);
          if (pkg[k] >= G) pkg[k] -= G;
          if (base + k < G - 1) {
#pragma unroll
            for (int v = 0; v < kVecs; ++v) {
              ddaLL128UserLoad16B<kAligned>(src + (size_t)(pkg[k] * S + inRank) * shardBytes + c.byte +
                                              userByte(c, np, p, v),
                                            acc[k][2 * v], acc[k][2 * v + 1]);
            }
          }
        }
        // The first sendbuff loads overlap the wait.
        if (p == 0 && base == 0 && gate) {
          if (peeked && seen(*peeked, S - 1, gate->flag)) {
            __atomic_signal_fence(__ATOMIC_SEQ_CST);
          } else if (!wait(gate->pos, 0, S - 1, gate->flag)) {
            return false;
          }
        }
        for (int j = 1; j < S; ++j) {
          uint64_t vr[kDdaHierSimpleRsBatch][kWords];
#pragma unroll
          for (int k = 0; k < kDdaHierSimpleRsBatch; ++k) {
            if (base + k < G - 1) {
#pragma unroll
              for (int v = 0; v < kVecs; ++v) {
                hsLoad(reinterpret_cast<const uint64_t*>(mine + (size_t)((j - 1) * G + pkg[k]) * slotBytes +
                                                         vecByte(np, p, v)),
                       vr[k][2 * v], vr[k][2 * v + 1]);
              }
            }
          }
#pragma unroll
          for (int k = 0; k < kDdaHierSimpleRsBatch; ++k) {
            if (base + k < G - 1) {
#pragma unroll
              for (int u = 0; u < kWords; ++u) acc[k][u] = ddaLL128AddWord<T>(acc[k][u], vr[k][u]);
            }
          }
        }
#pragma unroll
        for (int k = 0; k < kDdaHierSimpleRsBatch; ++k) {
          if (base + k < G - 1) {
            int8_t* const slot = wave::uniform(bank(pkg[k] * S + inRank) + (size_t)(sumSlot0 + base + k) * slotBytes +
                                               c.pos * posStride);
#pragma unroll
            for (int v = 0; v < kVecs; ++v) {
              if (HS_TAIL && v == kVecs - 1 && base == 0 && k < 4) {
                tail.dst[k] = reinterpret_cast<uint64_t*>(slot + vecByte(np, p, v));
                tail.lo[k] = acc[k][2 * v];
                tail.hi[k] = acc[k][2 * v + 1];
              } else {
                hsStore(reinterpret_cast<uint64_t*>(slot + vecByte(np, p, v)), acc[k][2 * v],
                        acc[k][2 * v + 1]);
              }
            }
          }
        }
      }
    }
    return true;
  }

  // B's flags for chunk s, once drained.
  __device__ __forceinline__ void flushTail(const HsTail& tail) const {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (k < G - 1) hsStore(tail.dst[k], tail.lo[k], tail.hi[k]);
    }
  }

  __device__ __forceinline__ void postSend(const DdaHierSimpleChunk& c) const {
    if constexpr (HS_FALL) {
      // Every lane stores (duplicates write the same value), so the store needs no exec mask.
      const int d = G > 1 ? lane % (G - 1) : 0;
      const int q = upRank + 1 + d < G ? upRank + 1 + d : upRank + 1 + d - G;
      if (G > 1) ddaLL128StoreWord(flagOf(q * S + inRank, c.pos, S - 1 + d), c.flag);
      return;
    }
    if constexpr (HS_FSERIAL) {
      // One store instruction per receiver.
      for (int d = 0; d < G - 1; ++d) {
        const int q = upRank + 1 + d < G ? upRank + 1 + d : upRank + 1 + d - G;
        uint64_t* const f = wave::uniform(flagOf(q * S + inRank, c.pos, S - 1 + d));
        if (t == 0) ddaLL128StoreWord(f, c.flag);
      }
      return;
    }
    for (int d = t / kPostLanes; d < G - 1; d += unitThreads / kPostLanes) {
      if constexpr (HS_FPRE) {
        post(sendFlags + c.pos * (size_t)nW * HS_FSTRIDE, c.flag);
      } else {
        const int q = upRank + 1 + d < G ? upRank + 1 + d : upRank + 1 + d - G;
        post(flagOf(HS_FLOCAL ? rank : q * S + inRank, c.pos, S - 1 + d), c.flag);
      }
    }
  }

  // C: my shard, my package peers' copies of it (slots e * G + upRank) and the G - 1 partial sums, in load batches.
  // False on abort.
  __device__ __forceinline__ bool finish(const DdaHierSimpleChunk& c, const DdaHierSimpleChunk* gate, int e0,
                                        const uint64_t* peeked = nullptr) const {
    // No wider than the writers when the shape is fixed, so no load is wasted.
    constexpr int kMaxBatch = kDdaLL128RsPollBatch<T>;
    constexpr int kBatch = ScaleIn && NGroups && ScaleIn + NGroups - 2 < kMaxBatch ? ScaleIn + NGroups - 2 : kMaxBatch;
    const int8_t* const mine = bank(rank) + c.pos * posStride;
    const int np = passesOf(c);
    for (int p = 0; p < np; ++p) {
      uint64_t acc[kWords];
#pragma unroll
      for (int v = 0; v < kVecs; ++v) {
        ddaLL128UserLoad16B<kAligned>(src + (size_t)rank * shardBytes + c.byte + userByte(c, np, p, v), acc[2 * v],
                                      acc[2 * v + 1]);
      }
      if (p == 0 && gate) {
        if (peeked && seen(*peeked, nW - e0, gate->flag)) {
          __atomic_signal_fence(__ATOMIC_SEQ_CST);
        } else if (!wait(gate->pos, e0, nW - e0, gate->flag)) {
          return false;
        }
      }
      for (int base = 0; base < nW; base += kBatch) {
        uint64_t vr[kBatch][kWords];
#pragma unroll
        for (int k = 0; k < kBatch; ++k) {
          const int e = base + k;
          if (e < nW) {
            const int slot = e < S - 1 ? e * G + upRank : sumSlot0 + e - (S - 1);
#pragma unroll
            for (int v = 0; v < kVecs; ++v) {
              hsLoad(reinterpret_cast<const uint64_t*>(mine + (size_t)slot * slotBytes + vecByte(np, p, v)), vr[k][2 * v],
                     vr[k][2 * v + 1]);
            }
          }
        }
#pragma unroll
        for (int u = 0; u < kWords; ++u) {
#pragma unroll
          for (int k = 0; k < kBatch; ++k) {
            if (base + k < nW) acc[u] = ddaLL128AddWord<T>(acc[u], vr[k][u]);
          }
        }
      }
#pragma unroll
      for (int v = 0; v < kVecs; ++v) {
        const int b = vecByte(np, p, v);
        if (b < c.bytes) ddaLL128UserStore16B<kAligned>(dst + c.byte + b, acc[2 * v], acc[2 * v + 1]);
      }
    }
    return true;
  }
};

// Each warp runs its chunks pipelined: iteration j pushes chunk j + 1, sends chunk j and finishes chunk j - 1, so its
// in-card pushes overlap its cross-card ones and every wait is on an operation issued an iteration earlier. The
// flags of the stores issued in iteration j - 1 (push of j, send of j - 1) are posted at the start of iteration j,
// when those stores have mostly landed, so the drain rarely stalls; every iteration posts before it waits.
//
// The order also frees ring positions without credits. A flag is stored after the writer's earlier loads and stores
// have completed, so seeing it means the writer is past everything before it: a push flag of chunk k comes after
// the writer's finish of k - 2, a send flag of k after its finish of k - 1. My push of j + 1 follows my send of
// j - 1, which saw the peer's push flag of j - 1, so the peer has finished j - 3; my send of j follows my finish of
// j - 2, which saw the remote send flags of j - 2, so those ranks have finished j - 3. A depth of
// kDdaHierSimpleRsRingDepth >= 4 positions per warp therefore never overwrites a chunk or flag still to be read; the
// launcher sizes the grid so.
//
// In place (recvbuff aliasing my shard of sendbuff) is safe: only C reads my shard, and a warp finishes a chunk
// after reading it.
template <typename T, int ScaleIn, int NGroups, bool kAligned>
__launch_bounds__(kDdaHierSimpleRsMaxThreads) __global__ void ddaReduceScatterFabricHierSimple(
  T* const* __restrict__ peerScratch, // ddaPeerPtrsDev: scratch bases
  T* __restrict__ recvbuff, // local user output (one shard)
  const T* __restrict__ sendbuff, // local user input (nRanks shards)
  size_t shardBytes, // multiple of 16
  int rank, int scaleInRt, int nGroupsRt,
  uint32_t* __restrict__ epochDev, // per-block LL epoch cells
  int epochLen, size_t chunksTotal,
  size_t chunkBytes, // multiple of the unit's pass
  size_t bankSize, // scratch bank the tier uses (from host)
  bool blockUnits, // a block, not a warp, carries a chunk
  bool ramp, // chunk sizes ramp up from 2 KiB and down at the end
  int group, // > 1: one cross-card flag per group of this many chunks
  bool pushGroups, // in-card flags per group too, else per chunk
  int pushLead, // per-chunk in-card flags: pushes run this many chunks ahead of sends
  bool groupRamp, // group sizes 1, 2, .., K / 2, K, .., K, K / 2, .., 1
  int finishSlack, // groupRamp: finish a group this many iterations after its flags go out
  int pushGroup, // groupRamp: in-card push flags per this many chunks (pushes run pushGroup + 1 ahead)
  int blockFlags, // groupRamp: one flag per block and round, posted by the block's last warp to arrive; 1 = own
                  // flags at ring positions, 2 = the fabric barrier's epoch pieces
  FabricGpuBarrier barrier, // blockFlags 2
  DdaKernelParams params) {
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
  const int warp = __builtin_amdgcn_readfirstlane(threadIdx.x / kDdaLL128Warp);
#else
  const int warp = threadIdx.x / kDdaLL128Warp;
#endif
  const int unitThreads = blockUnits ? (int)blockDim.x : kDdaLL128Warp;
  const size_t perBlock = blockUnits ? 1 : blockDim.x / kDdaLL128Warp;
  const size_t unit = (size_t)blockIdx.x * perBlock + (blockUnits ? 0 : (size_t)warp);
  const size_t stride = (size_t)gridDim.x * perBlock;
  const uint32_t flag32 = ddaGetLLEpochInc(epochDev, blockIdx.x, 1);
  // Epoch pieces only on the group-ramp path, the one that posts them.
  const bool epochMode = blockFlags == 2 && group > 1 && groupRamp;
  const uint32_t ep = epochMode ? barrier.epochBegin() : 0u;
  const DdaHierSimpleRs<T, ScaleIn, NGroups, kAligned> rs(peerScratch, recvbuff, sendbuff, shardBytes, chunkBytes,
                                                          rank, scaleInRt, nGroupsRt, flag32, bankSize, stride,
                                                          unitThreads, group, params, barrier, ep, epochMode);
  // Every wave drains its stores; a block unit then syncs, so its flags go out once all of them are done. The vote
  // also makes an abort block-uniform, so no wave is left at a barrier.
  const auto drain = [&](bool ok) {
    rs.drain();
    return blockUnits ? (bool)__syncthreads_and(ok) : ok;
  };

  bool ok = true;
  HsTail tail;
  if (group > 1 && groupRamp) {
    // Cross-card send flags per group, sizes ramping 1, 2, .., K / 2 up, K in the middle, K / 2, .., 1 down. In-card
    // push flags per chunk, pushes P ahead. Each iteration finishes up to two chunks whose group's flags are posted, so
    // a chunk waits at most K iterations and the backlog drains before the end.
    const size_t Kin = (size_t)(pushGroup > 1 ? pushGroup : 1);
    const size_t K = (size_t)group, P = Kin > 1 ? Kin + 1 : (size_t)(pushLead > 1 ? pushLead : 1), h = K - 1;
    const size_t n = (shardBytes + stride * chunkBytes - 1) / (stride * chunkBytes);
    const bool ramped = n >= 2 * h + 1;
    const auto log2 = [](size_t x) { return (size_t)(63 - __builtin_clzll((unsigned long long)x)); };
    const auto startOf = [&](size_t j) -> size_t { // first chunk of j's group
      if (!ramped) return j;
      if (j < h) return ((size_t)1 << log2(j + 1)) - 1;
      if (j < n - h) return h + (j - h) / K * K;
      return n - (((size_t)2 << log2(n - j)) - 1);
    };
    const auto sizeOf = [&](size_t s) -> size_t { // chunks of the group starting at s
      if (!ramped) return 1;
      if (s < h) return s + 1;
      if (s < n - h) return K < n - h - s ? K : n - h - s;
      return (n - s + 1) / 2;
    };
    const auto ck = [&](size_t j) { return rs.chunkOf(rs.roundAt(j), unit); };
    // Block flags: one flag per block and round. Each warp drains its own stores and arrives on an LDS counter per post
    // (in-card and cross-card separately; every warp posts the same sequence, so the n-th post of a kind is counter
    // n % 64); the warp that completes the count posts. Lock-step keeps a warp within a few posts of its block's
    // slowest warp, so 64 counters a kind suffice. 1: the flag is the one at the block's first warp's ring position.
    // 2: the fabric barrier's epoch pieces, piece = chunk (in-card) or the group's first chunk (cross-card).
    __shared__ uint32_t arrived[2][64];
    if (blockFlags) {
      for (int e = (int)threadIdx.x; e < 2 * 64; e += (int)blockDim.x) arrived[e / 64][e % 64] = 0;
      __syncthreads();
    }
    const size_t wib = blockUnits ? 0 : (size_t)warp; // my warp in the block
    const auto gateOf = [&](DdaHierSimpleChunk c, size_t piece) {
      if (epochMode) {
        c.flag = piece;
      } else if (blockFlags) {
        c.pos -= wib;
      }
      return c;
    };
    size_t posts[2] = {0, 0}; // my posts so far, per kind
    const auto lastToArrive = [&](int kind) -> bool {
      if (!blockFlags) return true;
      const size_t r = posts[kind]++;
      uint32_t old = 0;
      if (threadIdx.x % kDdaLL128Warp == 0) old = atomicAdd(&arrived[kind][r % 64], 1u);
      old = __shfl(old, 0);
      return old + 1 == (uint32_t)((r / 64 + 1) * perBlock);
    };
    // Chunk j pushed (in-card), and the group starting at s0 sent (cross-card).
    const auto postIn = [&](size_t j) {
      if (epochMode) {
        if (FabricGpuBarrier::epochArriveLast(arrived[0], 64, (unsigned)posts[0]++, (unsigned)perBlock)) {
          barrier.epochPostPieces([&](int k) { return rs.pkg0 + (rs.inRank + 1 + k) % rs.S; }, rs.S - 1, ep,
                                  (unsigned)j);
        }
      } else if (lastToArrive(0)) {
        rs.postPush(gateOf(ck(j), j));
      }
    };
    const auto postUp = [&](size_t s0) {
      if (epochMode) {
        if (FabricGpuBarrier::epochArriveLast(arrived[1], 64, (unsigned)posts[1]++, (unsigned)perBlock)) {
          barrier.epochPostPieces([&](int d) { return (rs.upRank + 1 + d) % rs.G * rs.S + rs.inRank; }, rs.G - 1, ep,
                                  (unsigned)s0);
        }
      } else if (lastToArrive(1)) {
        rs.postSend(gateOf(ck(s0), s0));
      }
    };
    for (size_t m = 0; m < P && m < n; ++m) {
      const DdaHierSimpleChunk c = ck(m);
      if (c.bytes) rs.push(c);
    }
    if (n && Kin > 1) {
      rs.drain();
      postIn(0); // in-card group 0
    } else if (n && P > 1) {
      rs.drain();
      for (size_t m = 0; m + 1 < P && m < n; ++m) {
        postIn(m);
      }
    }
    size_t f = 0; // next chunk to finish
    for (size_t i = 0; ok && f < n; ++i) {
      // Kin > 1: in-card group (i + 1) / Kin is pushed; else chunk i + P - 1 was pushed last iteration.
      const size_t pj = Kin > 1 ? (i + 1) / Kin * Kin : i + P - 1;
      const bool pp = Kin > 1 ? (i + 1) % Kin == 0 && pj < n : pj < n;
      const bool ps = i > 0 && i <= n && (i == n || startOf(i) == i); // the group ending at i - 1 is sent
      if (pp || ps) {
        rs.drain();
        if (pp) postIn(pj);
        if (ps) postUp(startOf(i - 1));
      }
      const bool sendGate = i % Kin == 0;
      // Flags this iteration's send and first finish wait on, loaded before the push.
      const bool peekOn = HS_PEEK && !(HS_NOSYNC == 1 || HS_NOSYNC == 2);
      uint64_t sendPeek = 0, finPeek = 0;
      const size_t f0 = startOf(f < n ? f : 0);
      const bool finGate = f < n && f0 == f && f0 + sizeOf(f0) + (size_t)finishSlack <= i;
      if (peekOn && i < n && sendGate) sendPeek = rs.peek(gateOf(ck(i), i).pos, 0, rs.S - 1);
      if (peekOn && finGate) finPeek = rs.peek(gateOf(ck(f), f).pos, rs.S - 1, rs.nW - (rs.S - 1));
      if (i + P < n) {
        const DdaHierSimpleChunk c = ck(i + P);
        if (c.bytes) rs.push(c);
      }
      if (i < n) {
        const DdaHierSimpleChunk c = ck(i);
        const DdaHierSimpleChunk g = gateOf(c, i);
        if (c.bytes) ok = rs.send(c, tail, sendGate ? &g : nullptr, peekOn ? &sendPeek : nullptr);
      }
      for (int r = 0; r < 2 && ok && f < n; ++r) {
        const size_t s0 = startOf(f);
        if (s0 + sizeOf(s0) + (size_t)finishSlack > i) break; // its group's flags go out at iteration s0 + size
        const DdaHierSimpleChunk c = ck(f);
        const DdaHierSimpleChunk g = gateOf(c, s0);
        if (c.bytes) ok = rs.finish(c, s0 == f ? &g : nullptr, rs.S - 1, peekOn && r == 0 && finGate ? &finPeek : nullptr);
        ++f;
      }
    }
    // Values posted this launch reach ep + 2 + (n - 1); the next launch starts above them.
    if (epochMode) barrier.epochEnd(ep, (unsigned)(n + 1));
    ddaLL128WaitStores();
    ddaSetLLEpoch(epochDev, epochLen, blockIdx.x, gridDim.x, flag32);
    return;
  }
  if (group > 1) {
    // Cross-card send flags go out once per group of K chunks, and finishes run F = K behind sends. In-card push
    // flags go out per chunk (pushes P = 1 ahead), or per group with pushes P = K + 1 ahead. Every wait is on a flag
    // posted at an earlier iteration (or this one's start). Positions: D >= 2K + 1 (per-chunk push) or 3K + 3.
    const size_t K = (size_t)group, P = pushGroups ? K + 1 : (size_t)(pushLead > 1 ? pushLead : 1), F = K;
    const size_t n = (shardBytes + stride * chunkBytes - 1) / (stride * chunkBytes);
    const auto ck = [&](size_t j) { return rs.chunkOf(rs.roundAt(j), unit); };
    for (size_t m = 0; m < P && m < n; ++m) {
      const DdaHierSimpleChunk c = ck(m);
      if (c.bytes) rs.push(c);
    }
    if (n && pushGroups) {
      rs.drain();
      rs.postPush(ck(0));
    } else if (n && P > 1) {
      rs.drain();
      for (size_t m = 0; m + 1 < P && m < n; ++m) rs.postPush(ck(m));
    }
    for (size_t i = 0; i < n + F && ok; ++i) {
      // pushGroups: push group (i + 1) / K is complete; else chunk i, pushed last iteration.
      const bool pp = pushGroups ? (i + 1) % K == 0 && (i + 1) / K * K < n : i + P - 1 < n;
      const bool ps = i % K == 0 && i > 0 && (i / K - 1) * K < n; // send group i / K - 1 complete
      if (pp || ps) {
        rs.drain();
        if (pp) rs.postPush(ck(pushGroups ? (i + 1) / K * K : i + P - 1));
        if (ps) rs.postSend(ck((i / K - 1) * K));
      }
      if (i + P < n) {
        const DdaHierSimpleChunk c = ck(i + P);
        if (c.bytes) rs.push(c);
      }
      if (i < n) {
        const DdaHierSimpleChunk c = ck(i);
        const DdaHierSimpleChunk g = ck(i / K * K);
        const DdaHierSimpleChunk* gate = pushGroups ? (i % K == 0 ? &g : nullptr) : &c;
        if (c.bytes) ok = rs.send(c, tail, gate);
      }
      if (ok && i >= F && i - F < n) {
        const size_t j = i - F;
        const DdaHierSimpleChunk c = ck(j);
        const DdaHierSimpleChunk g = ck(j / K * K);
        if (c.bytes) ok = rs.finish(c, j % K == 0 ? &g : nullptr, rs.S - 1);
      }
    }
    ddaLL128WaitStores();
    ddaSetLLEpoch(epochDev, epochLen, blockIdx.x, gridDim.x, flag32);
    return;
  }
  DdaHierSimpleRound cur = rs.nextRound(DdaHierSimpleRound{0, 0, ~(size_t)0}, ramp);
  DdaHierSimpleRound prev{0, 0, 0}; // the round before cur, still to finish; c = 0 before the first
  if (cur.c) {
    const DdaHierSimpleChunk c = rs.chunkOf(cur, unit);
    if (c.bytes) rs.push(c);
  }
  while (cur.c) {
    const DdaHierSimpleRound nxt = rs.nextRound(cur, ramp);
    ok = drain(ok);
    if (!ok) break;
    const DdaHierSimpleChunk cc = rs.chunkOf(cur, unit);
    const DdaHierSimpleChunk pc = rs.chunkOf(prev, unit);
    if (cc.bytes) rs.postPush(cc);
    if (prev.c && pc.bytes) {
      if (HS_TAIL) rs.flushTail(tail);
      rs.postSend(pc);
    }
    if (nxt.c) {
      const DdaHierSimpleChunk nc = rs.chunkOf(nxt, unit);
      if (nc.bytes) rs.push(nc);
    }
    if (cc.bytes) ok = rs.send(cc, tail, &cc);
    if (ok && prev.c && pc.bytes) ok = rs.finish(pc, &pc, 0);
    prev = cur;
    cur = nxt;
  }
  if (prev.c && drain(ok)) {
    const DdaHierSimpleChunk pc = rs.chunkOf(prev, unit);
    if (pc.bytes) {
      if (HS_TAIL) rs.flushTail(tail);
      rs.postSend(pc);
      rs.finish(pc, &pc, 0);
    }
  }

  ddaLL128WaitStores();

  ddaSetLLEpoch(epochDev, epochLen, blockIdx.x, gridDim.x, flag32);
}

} // namespace dda::common
