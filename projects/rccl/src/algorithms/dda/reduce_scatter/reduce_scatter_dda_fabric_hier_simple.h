/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Hierarchical Simple-protocol reduce-scatter for the DDA fabric path on partitioned cards (gfx1250 DPX). Ranks form
 * nGroups packages of scaleIn consecutive ranks (one card); rank r owns output shard r. Every block runs three roles on
 * its own threads:
 *   push:   push each other rank of my package the shards it reduces for its scale-up peers, into its scratch.
 *   send:   for each other package, sum my copy of the shard my counterpart there owns with my package peers' pushed
 *           copies, and store the partial sum into the counterpart's scratch.
 *   finish: sum my shard, my package peers' copies and the other packages' partial sums into recvbuff.
 * A shard is cut into pieces (a small first one, so the readers start early), and every piece into 2 KiB units dealt
 * to the blocks in turn from the piece's start (all blocks work side by side, and a ring position always belongs to
 * the same block), so block j of every rank and role moves the same units. Once a role's stores of a piece have landed, it
 * posts the piece to the ranks that read it (FabricGpuBarrier epoch flags, one per source block); a reader waits for
 * those flags. Every slot is a ring of R piece positions (piece p at p % R); a reader credits a piece once its loads of
 * it are done (an 8 B count in the writer's scratch), and a writer reusing a position first polls those credits.
 * Push waits only on credits, send on push and credits, finish on push and send, and every wait is on a piece an
 * earlier step produced, so there is no wait cycle.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include "algorithms/dda/device/CollCommon.h"
#include "algorithms/dda/device/CollCommon_ll128.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h"

namespace dda::common {

constexpr unsigned kDdaHierSimpleRsMaxThreads = 512;
// Send threads of a block; push and finish take the rest.
constexpr int kDdaHierSimpleRsSendThreads = 128;
// A wave moves a unit of kRows 512 B runs per step, each from kBatch sources at once.
constexpr int kDdaHierSimpleRsRows = 4;
constexpr int kDdaHierSimpleRsSrcBatch = 4;
constexpr size_t kDdaHierSimpleRsUnit = (size_t)kDdaLL128Warp * kDdaHierSimpleRsRows; // lines

// Shard slots in a bank: per other rank of the package, one per package (its pushes), then one per other package
// (the partial sums).
__host__ __device__ constexpr int ddaHierSimpleRsSlots(int scaleIn, int nGroups) {
  return (scaleIn - 1) * nGroups + nGroups - 1;
}

// Credit words of a block, in the writer's scratch: for my pushes to the package peer i places up, its send's
// (word i - 1) and finish's (word S - 1 + i - 1); for my partial sum d, its owner's finish (word 2 (S - 1) + d).
__host__ __device__ constexpr int ddaHierSimpleRsCredits(int scaleIn, int nGroups) {
  return 2 * (scaleIn - 1) + nGroups - 1;
}

// Lines [0, first) of a shard are piece 0, then pieces of `size` lines; both are whole units.
struct DdaHierSimplePieces {
  size_t first;
  size_t size;
  size_t total; // a shard's lines
  __host__ __device__ size_t count() const { return total <= first ? 1 : 1 + (total - first + size - 1) / size; }
  // Lines [lo, hi) of piece p.
  __device__ void range(size_t p, size_t& lo, size_t& hi) const {
    lo = p == 0 ? 0 : first + (p - 1) * size;
    hi = p == 0 ? (first < total ? first : total) : (lo + size < total ? lo + size : total);
  }
};

// 16 B at system scope (scratch and sendbuff).
__device__ __forceinline__ uint4 ddaHierSimpleLoad(const void* p) {
  uint64_t lo, hi;
  ddaLL128Load16B(reinterpret_cast<const uint64_t*>(p), lo, hi);
  return make_uint4((uint32_t)lo, (uint32_t)(lo >> 32), (uint32_t)hi, (uint32_t)(hi >> 32));
}

__device__ __forceinline__ void ddaHierSimpleStore(void* p, const uint4& v) {
  ddaLL128Store16B(reinterpret_cast<uint64_t*>(p), ((uint64_t)v.y << 32) | v.x, ((uint64_t)v.w << 32) | v.z);
}

template <typename T>
__device__ __forceinline__ uint4 ddaHierSimpleAdd(const uint4& a, const uint4& b) {
  const uint64_t lo = ddaLL128AddWord<T>(((uint64_t)a.y << 32) | a.x, ((uint64_t)b.y << 32) | b.x);
  const uint64_t hi = ddaLL128AddWord<T>(((uint64_t)a.w << 32) | a.z, ((uint64_t)b.w << 32) | b.z);
  return make_uint4((uint32_t)lo, (uint32_t)(lo >> 32), (uint32_t)hi, (uint32_t)(hi >> 32));
}

// One thread's view of its role. ScaleIn and NGroups are fixed at compile time, or 0 for the runtime values.
template <typename T, int ScaleIn, int NGroups>
struct DdaHierSimpleRs {
  static constexpr int kRows = kDdaHierSimpleRsRows;
  static constexpr int kBatch = kDdaHierSimpleRsSrcBatch;

  T* const* peerScratch;
  const uint4* src; // sendbuff, in lines
  uint4* dst; // recvbuff, in lines
  size_t shardLines;
  size_t bankLines; // this launch's bank
  size_t slotLines; // a ring of piece positions
  size_t creditByte; // the credit words' offset in a bank
  // The u-th unit of a piece is block u % blocks's k-th, k = u / blocks. A block's units run on across pieces: wave w
  // of a role takes those with (done + k) % waves == w, done = the block's units in earlier pieces.
  size_t blocks, block, wave, waves;
  int lane;
  int S, G, rank, inRank, upRank, pkg0, sumSlot0;

  __device__ __forceinline__ DdaHierSimpleRs(T* const* peerScratch_, T* recvbuff, const T* sendbuff, size_t shardBytes,
                                             int rank_, int scaleInRt, int nGroupsRt, size_t bankBytes,
                                             size_t slotLines_, int roleThreads, int roleTid)
    : peerScratch(peerScratch_), src(reinterpret_cast<const uint4*>(sendbuff)), dst(reinterpret_cast<uint4*>(recvbuff)),
      shardLines(shardBytes / sizeof(uint4)), bankLines(bankBytes / sizeof(uint4)), slotLines(slotLines_),
      rank(rank_) {
    S = ScaleIn ? ScaleIn : scaleInRt;
    G = NGroups ? NGroups : nGroupsRt;
    inRank = rank % S;
    upRank = rank / S;
    pkg0 = rank - inRank;
    sumSlot0 = (S - 1) * G;
    creditByte = (size_t)ddaHierSimpleRsSlots(S, G) * slotLines * sizeof(uint4);
    blocks = gridDim.x;
    block = blockIdx.x;
    wave = (size_t)(roleTid / kDdaLL128Warp);
    waves = (size_t)(roleThreads / kDdaLL128Warp);
    lane = roleTid % kDdaLL128Warp;
  }

  // Slot `slot` of rank r's bank, in lines.
  __device__ __forceinline__ uint4* slot(int r, int slot) const {
    return reinterpret_cast<uint4*>(peerScratch[r]) + bankLines + (size_t)slot * slotLines;
  }
  // Credit word w of my block in rank r's bank.
  __device__ __forceinline__ uint64_t* credit(int r, int w) const {
    return reinterpret_cast<uint64_t*>(reinterpret_cast<int8_t*>(peerScratch[r]) + bankLines * sizeof(uint4) +
                                       creditByte) +
           block * (size_t)ddaHierSimpleRsCredits(S, G) + w;
  }
  __device__ __forceinline__ int peerOf(int i) const { return pkg0 + (inRank + i) % S; }
  // My partial sum d goes to the package d + 1 up; partial sum d in my slots came from the package d + 1 down.
  __device__ __forceinline__ int sumDest(int d) const { return (upRank + 1 + d) % G * S + inRank; }
  __device__ __forceinline__ int sumSource(int d) const { return (upRank + G - 1 - d) % G * S + inRank; }

  __device__ __forceinline__ size_t firstK(size_t done) const { return (wave + waves - done % waves) % waves; }
  // First line of my block's k-th unit of the piece from lo.
  __device__ __forceinline__ size_t unit(size_t lo, size_t k) const {
    return lo + (block + k * blocks) * kDdaHierSimpleRsUnit;
  }
  // My block's units of piece [lo, hi).
  __device__ __forceinline__ size_t units(size_t lo, size_t hi) const {
    const size_t n = (hi - lo + kDdaHierSimpleRsUnit - 1) / kDdaHierSimpleRsUnit;
    return n > block ? (n - block + blocks - 1) / blocks : 0;
  }

  // My lines of the unit at s0: line[u], valid while below hi. Loads take ld[u], which is s0 past the end, so no load
  // branches (a branch per load serializes the loads).
  __device__ __forceinline__ void lines(size_t s0, size_t hi, size_t (&line)[kRows], bool (&ok)[kRows],
                                        size_t (&ld)[kRows]) const {
#pragma unroll
    for (int u = 0; u < kRows; ++u) {
      line[u] = s0 + (size_t)u * kDdaLL128Warp + lane;
      ok[u] = line[u] < hi;
      ld[u] = ok[u] ? line[u] : s0;
    }
  }

  // Push my units of piece [lo, hi): for each other rank of my package, i places up, the G shards of ranks at its place in their
  // package, into its slots (S - i - 1) * G + package.
  // Scratch line of shard line l is l + off (its piece's ring position). Returns the stores the wave issued in whole
  // units.
  __device__ __forceinline__ int push(size_t lo, size_t hi, size_t off, size_t done) const {
    int stores = 0;
    for (size_t k = firstK(done), s0; (s0 = unit(lo, k)) < hi; k += waves) {
      stores += s0 + kDdaHierSimpleRsUnit <= hi ? (S - 1) * G * kRows : 0;
      size_t line[kRows], ld[kRows];
      bool ok[kRows];
      lines(s0, hi, line, ok, ld);
      for (int i = 1; i < S; ++i) {
        const int peer = peerOf(i);
        for (int q0 = 0; q0 < G; q0 += kBatch) {
          uint4 v[kBatch][kRows];
#pragma unroll
          for (int k = 0; k < kBatch; ++k) {
#pragma unroll
            for (int u = 0; u < kRows; ++u) {
              if (q0 + k < G) v[k][u] = ddaHierSimpleLoad(src + (size_t)((q0 + k) * S + peer - pkg0) * shardLines + ld[u]);
            }
          }
#pragma unroll
          for (int k = 0; k < kBatch; ++k) {
            uint4* const to = slot(peer, (S - i - 1) * G + q0 + k);
#pragma unroll
            for (int u = 0; u < kRows; ++u) {
              if (q0 + k < G && ok[u]) ddaHierSimpleStore(to + (line[u] + off), v[k][u]);
            }
          }
        }
      }
    }
    return stores;
  }

  // Send my units of piece [lo, hi): package (upRank + 1 + d) owns, at my place, shard w. Sum my copy of w with my package peers'
  // (my slots (j - 1) * G + package) and store it into w's partial-sum slot d.
  // Returns the stores the wave issued in whole units.
  __device__ __forceinline__ int send(size_t lo, size_t hi, size_t off, size_t done) const {
    int stores = 0;
    for (size_t k = firstK(done), s0; (s0 = unit(lo, k)) < hi; k += waves) {
      stores += s0 + kDdaHierSimpleRsUnit <= hi ? (G - 1) * kRows : 0;
      size_t line[kRows], ld[kRows];
      bool ok[kRows];
      lines(s0, hi, line, ok, ld);
      for (int d0 = 0; d0 < G - 1; d0 += kBatch) {
        uint4 acc[kBatch][kRows];
#pragma unroll
        for (int k = 0; k < kBatch; ++k) {
          const int pkg = (upRank + 1 + d0 + k) % G;
#pragma unroll
          for (int u = 0; u < kRows; ++u) {
            if (d0 + k < G - 1) acc[k][u] = ddaHierSimpleLoad(src + (size_t)(pkg * S + inRank) * shardLines + ld[u]);
          }
        }
        for (int j = 1; j < S; ++j) {
          uint4 v[kBatch][kRows];
#pragma unroll
          for (int k = 0; k < kBatch; ++k) {
            const uint4* const from = slot(rank, (j - 1) * G + (upRank + 1 + d0 + k) % G);
#pragma unroll
            for (int u = 0; u < kRows; ++u) {
              if (d0 + k < G - 1) v[k][u] = ddaHierSimpleLoad(from + (ld[u] + off));
            }
          }
#pragma unroll
          for (int k = 0; k < kBatch; ++k) {
#pragma unroll
            for (int u = 0; u < kRows; ++u) acc[k][u] = ddaHierSimpleAdd<T>(acc[k][u], v[k][u]);
          }
        }
#pragma unroll
        for (int k = 0; k < kBatch; ++k) {
          if (d0 + k < G - 1) {
            uint4* const to = slot(sumDest(d0 + k), sumSlot0 + d0 + k);
#pragma unroll
            for (int u = 0; u < kRows; ++u) {
              if (ok[u]) ddaHierSimpleStore(to + (line[u] + off), acc[k][u]);
            }
          }
        }
      }
    }
    return stores;
  }

  // Finish my units of piece [lo, hi): my shard, my package peers' copies of it (slots e * G + upRank) and the G - 1 partial sums.
  __device__ __forceinline__ void finish(size_t lo, size_t hi, size_t off, size_t done) const {
    const int nIn = S + G - 2;
    for (size_t k = firstK(done), s0; (s0 = unit(lo, k)) < hi; k += waves) {
      size_t line[kRows], ld[kRows];
      bool ok[kRows];
      lines(s0, hi, line, ok, ld);
      uint4 acc[kRows];
#pragma unroll
      for (int u = 0; u < kRows; ++u) acc[u] = ddaHierSimpleLoad(src + (size_t)rank * shardLines + ld[u]);
      for (int e0 = 0; e0 < nIn; e0 += kBatch) {
        uint4 v[kBatch][kRows];
#pragma unroll
        for (int k = 0; k < kBatch; ++k) {
          const int e = e0 + k;
          const uint4* const from = slot(rank, e < S - 1 ? e * G + upRank : sumSlot0 + e - (S - 1));
#pragma unroll
          for (int u = 0; u < kRows; ++u) {
            if (e < nIn) v[k][u] = ddaHierSimpleLoad(from + (ld[u] + off));
          }
        }
#pragma unroll
        for (int k = 0; k < kBatch; ++k) {
#pragma unroll
          for (int u = 0; u < kRows; ++u) {
            if (e0 + k < nIn) acc[u] = ddaHierSimpleAdd<T>(acc[u], v[k][u]);
          }
        }
      }
#pragma unroll
      for (int u = 0; u < kRows; ++u) {
        if (ok[u]) dst[line[u]] = acc[u];
      }
    }
  }
};

// Barrier of a role's waves in LDS (sense-reversing, as ncclCoopWarpSpan::sync on AMD).
struct DdaHierSimpleRoleBar {
  uint32_t arrive;
  uint32_t sense;
};

__device__ __forceinline__ void ddaHierSimpleRoleSync(DdaHierSimpleRoleBar& bar, int waves) {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  if (threadIdx.x % kDdaLL128Warp == 0) {
    const uint32_t sense = __scoped_atomic_load_n(&bar.sense, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP);
    if (__scoped_atomic_fetch_add(&bar.arrive, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_WRKGRP) + 1 == (uint32_t)waves) {
      __scoped_atomic_store_n(&bar.arrive, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP);
      __scoped_atomic_store_n(&bar.sense, sense ^ 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_WRKGRP);
    } else {
      while (__scoped_atomic_load_n(&bar.sense, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_WRKGRP) == sense) {
        __builtin_amdgcn_s_sleep(1);
      }
    }
  }
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

// Once every wave of the role has its loads and stores done, lanes k of its first wave post: data flags for piece p to
// rank to(k), k < nFlags, then credit counts p + 1 to word w of rank r, credit(k) -> (r, w), k < nCredits.
template <typename To, typename Credit>
__device__ __forceinline__ void ddaHierSimplePost(FabricGpuBarrier& barrier, DdaHierSimpleRoleBar& bar, int waves,
                                                  int roleTid, int nFlags, To to, int nCredits, Credit credit,
                                                  uint32_t epoch, size_t p) {
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
  asm volatile("s_wait_loadcnt 0x0\n\ts_wait_storecnt 0x0" ::: "memory");
#else
  __threadfence_system();
#endif
  ddaHierSimpleRoleSync(bar, waves);
  if (roleTid >= kDdaLL128Warp) return;
  for (int k = roleTid; k < nFlags; k += kDdaLL128Warp) barrier.epochStorePiece(to(k), epoch, (unsigned)p);
  const uint64_t v = ((uint64_t)epoch << 32) | (uint64_t)(p + 1);
  for (int k = roleTid; k < nCredits; k += kDdaLL128Warp) ddaLL128StoreWord(credit(k), v);
}

// Every wave polls my credit words word(k), k < n, until they hold this launch's epoch and at least `need` pieces.
template <typename Word>
__device__ __forceinline__ void ddaHierSimpleWaitCredits(int n, Word word, uint32_t epoch, uint32_t need,
                                                         const DdaKernelParams& params) {
  for (int base = 0; base < n; base += kDdaLL128Warp) {
    const int k = base + (int)(threadIdx.x % kDdaLL128Warp);
    const uint64_t* w = k < n ? word(k) : nullptr;
    int spins = 0;
    while (__any(k < n && [&] {
      const uint64_t v = ddaLL128LoadWord(w);
      return (uint32_t)(v >> 32) != epoch || (uint32_t)v < need;
    }())) {
      if (params.abortSpinTick(spins)) break;
    }
  }
  // The stores into the reused position issue only after the credits are seen.
  __atomic_signal_fence(__ATOMIC_SEQ_CST);
}

// Every wave polls flags k < n itself (lane k: from(k) -> (rank, block)) until they hold piece p.
template <typename From>
__device__ __forceinline__ void ddaHierSimpleWait(const FabricGpuBarrier& barrier, int n, From from, uint32_t epoch,
                                                  size_t p, const DdaKernelParams& params) {
  const uint32_t want = epoch + 2 + (uint32_t)p;
  for (int base = 0; base < n; base += kDdaLL128Warp) {
    const int k = base + (int)(threadIdx.x % kDdaLL128Warp);
    const uint32_t* flag = nullptr;
    if (k < n) {
      int r, b;
      from(k, r, b);
      flag = barrier.epochFlagFrom(r, b);
    }
    int spins = 0;
    while (__any(k < n && (int32_t)(__scoped_atomic_load_n(flag, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) - want) < 0)) {
      if (params.abortSpinTick(spins)) break;
    }
  }
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

// Threads [0, kDdaHierSimpleRsSendThreads) of a block send, the next pushThreads push, the rest finish; each role walks
// its block's units of every piece in order.
template <typename T, int ScaleIn, int NGroups>
__launch_bounds__(kDdaHierSimpleRsMaxThreads) __global__ void ddaReduceScatterFabricHierSimple(
  T* const* __restrict__ peerScratch, // ddaPeerPtrsDev: scratch bases
  T* __restrict__ recvbuff, // local user output (one shard)
  const T* __restrict__ sendbuff, // local user input (nRanks shards)
  size_t shardBytes, // multiple of 16
  int rank, int scaleInRt, int nGroupsRt,
  uint32_t* __restrict__ epochDev, int epochLen, // LL epoch cells: they pick the scratch bank
  size_t bankSize, DdaHierSimplePieces pieces,
  size_t ring, // piece positions of a slot (R)
  FabricGpuBarrier barrier, DdaKernelParams params, int pushThreads,
  int syncMode) { // EXPERIMENT: 0 = no flags, 2 = posts but no waits (timing only), 1 = both
  __shared__ DdaHierSimpleRoleBar bars[3];
  if (threadIdx.x < 3) bars[threadIdx.x] = {0u, 0u};
  const uint32_t llEpoch = ddaGetLLEpochInc(epochDev, blockIdx.x, 1); // also orders the init above
  const uint32_t epoch = barrier.epochBegin();

  constexpr int kSend = kDdaHierSimpleRsSendThreads;
  const int t = threadIdx.x;
  const int role = t < kSend ? 1 : t < kSend + pushThreads ? 0 : 2; // 0 push, 1 send, 2 finish
  const int first = role == 1 ? 0 : role == 0 ? kSend : kSend + pushThreads;
  const int count = role == 1 ? kSend : role == 0 ? pushThreads : (int)blockDim.x - kSend - pushThreads;
  const int roleTid = t - first;
  const DdaHierSimpleRs<T, ScaleIn, NGroups> rs(peerScratch, recvbuff, sendbuff, shardBytes, rank, scaleInRt,
                                                nGroupsRt, (llEpoch & 1u) * bankSize, ring * pieces.size, count, roleTid);
  const int S = rs.S, G = rs.G;
  const int j = blockIdx.x;
  const size_t nPieces = pieces.count();

  const bool post = syncMode != 0, wait = syncMode == 1;
  const int waves = count / kDdaLL128Warp;
  const auto none = [](int) { return 0; };
  size_t lo = 0, hi = 0;
  const auto noCredit = [](int) { return (uint64_t*)nullptr; };
  // My credit word on the package peer j places up, whose pushes I read: I am its push i = S - j.
  const auto pushCredit = [&](int j, int finisher) { return rs.credit(rs.peerOf(j), finisher * (S - 1) + S - j - 1); };
  size_t done = 0; // my block's units in earlier pieces
  for (size_t p = 0; p < nPieces; done += rs.units(lo, hi), ++p) {
    pieces.range(p, lo, hi);
    const size_t off = (p % ring) * pieces.size - lo;
    const bool reuse = wait && p >= ring; // the position held piece p - R
    const bool credit = post && p + ring < nPieces; // piece p + R reuses it
    const uint32_t need = (uint32_t)(p + 1 - ring);
    if (role == 0) {
      if (reuse) ddaHierSimpleWaitCredits(2 * (S - 1), [&](int k) { return rs.credit(rank, k); }, epoch, need, params);
      rs.push(lo, hi, off, done);
      if (post) {
        ddaHierSimplePost(barrier, bars[0], waves, roleTid, S - 1, [&](int k) { return rs.peerOf(k + 1); }, 0,
                          noCredit, epoch, p);
      }
    } else if (role == 1) {
      // My package peers' pushes into my slots, and my partial sums' owners' credits.
      if (wait) {
        ddaHierSimpleWait(barrier, S - 1, [&](int k, int& r, int& b) { r = rs.peerOf(k + 1); b = j; }, epoch, p,
                          params);
      }
      if (reuse) {
        ddaHierSimpleWaitCredits(G - 1, [&](int k) { return rs.credit(rank, 2 * (S - 1) + k); }, epoch, need, params);
      }
      rs.send(lo, hi, off, done);
      if (post) {
        ddaHierSimplePost(barrier, bars[1], waves, roleTid, G - 1, [&](int k) { return rs.sumDest(k); },
                          credit ? S - 1 : 0, [&](int k) { return pushCredit(k + 1, 0); }, epoch, p);
      }
    } else {
      // The pushes of my shard (my package peers) and the partial sums (my counterparts in the other packages).
      if (wait) {
        ddaHierSimpleWait(barrier, S + G - 2, [&](int k, int& r, int& b) {
          r = k < S - 1 ? rs.peerOf(k + 1) : rs.sumSource(k - (S - 1));
          b = j;
        }, epoch, p, params);
      }
      rs.finish(lo, hi, off, done);
      if (credit) {
        // Partial sum d came from sumSource(d), whose sumDest(d) I am.
        ddaHierSimplePost(barrier, bars[2], waves, roleTid, 0, none, S + G - 2, [&](int k) {
          return k < S - 1 ? pushCredit(k + 1, 1) : rs.credit(rs.sumSource(k - (S - 1)), 2 * (S - 1) + k - (S - 1));
        }, epoch, p);
      }
    }
  }

  barrier.epochEnd(epoch, (unsigned)nPieces);
  ddaSetLLEpoch(epochDev, epochLen, blockIdx.x, gridDim.x, llEpoch);
}

} // namespace dda::common
