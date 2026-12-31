// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
//
// Intentionally included in both fp8_qsa_warp_forward and run_tile.
// Keep the statically allocated arrays in the kernel scope. Passing them
// through a device wrapper spills registers on the packed split path.
// Adaptive launches and the small-group fallback reuse a single arena.
    static_assert(Heads == 6 || Heads == 24 || Heads == 8 || Heads == 12);
    constexpr int KVHeads = PrefixLayout<Heads>::KV;
#if !defined(QSA_FP8_TILE_ARENA) && !defined(QSA_FP8_TILE_GROUP)
    // Complementary grids use the same predicate, so each output
    // has exactly one writer without reading lengths on the host.
    if constexpr (Plan == Schedule::Regular || Plan == Schedule::Mixed) {
        // Very dispersed pages benefit from the wider gathers even
        // for mixed lengths. Keep all decisions uniform across the grid.
        bool const mixed = varied_lengths(p) && has_intermediate_rows(p)
            && !scattered_pages<KVHeads>(p);
        if (mixed != (Plan == Schedule::Mixed)) return;
    }
    if constexpr (Plan == Schedule::EvenLengths || Plan == Schedule::UnevenLengths) {
        if (varied_lengths(p) != (Plan == Schedule::UnevenLengths)) return;
    }
    if constexpr (Plan == Schedule::Local || Plan == Schedule::Scattered) {
        bool const scattered = wide_gather<KVHeads>(p);
        if (scattered != (Plan == Schedule::Scattered)) return;
    }
#endif
    constexpr int Group = Heads / KVHeads;
    // The high eight MMA rows are padding for the six-head layout.
    constexpr int RowHalves = Group <= 8 ? 1 : 2;
    constexpr int ScoreAtoms = N / (Warps * 16);
    constexpr int OutAtoms = 256 / (Warps * 16);
    static_assert((ScoreAtoms == 1 || ScoreAtoms == 2) && N % (Warps * 16) == 0);
    static_assert(Warps == 1 || Warps == 2 || Warps == 4 || Warps == 8);
    static_assert(Stages == 2 || Stages == 3 || (Stages == 1 && Warps == 1 && !Split));
    constexpr bool Serial = Stages == 1;
#ifdef QSA_FP8_TILE_GROUP
    constexpr bool HalfCandidate = false;
#else
    constexpr bool HalfCandidate = Heads == 24 && (!Split || PackedSplits) &&
        (Warps == 8 || (AdaptiveTile && Warps == 4)) && N == 128 && Stages == 2;
#endif
    static_assert(!SingleTile || (Split && Warps == 8 && N == 128 && Stages == 2));
    static_assert(!TwoSplits || (Split && !SingleTile));
    static_assert(!Fold || (TwoSplits && Stages >= 2 && (N == 64 || N == 128)));
    constexpr bool ReuseRows = Stages == 3;
    constexpr bool WarpK = Stages == 2 && Warps == 2 && !Fold;
    // A single specialized gather loop and a shorter V preload
    // help the two-slot folded H6 kernel fit six CTAs per CU.
    constexpr bool FixedRow = Heads == 6 && Fold && Warps == 4 && Stages == 2;
    // Loading a single V fragment per step reduces register pressure on
    // the four-warp, two-stage kernel at five to six CTAs per SM.
    constexpr bool NarrowPV = !Split && Warps == 4 && Stages == 2;
    // Stage V in registers on the short PV paths. With one or two warps
    // the output fragment is too large to profit from a full preload.
    constexpr bool PrefetchV = Stages == 3 || (Split && Warps == 4 && !FixedRow) || SingleTile;
#ifdef QSA_FP8_TILE_VERIFY
    constexpr bool MappedRow = Paged;
    // The short three-way split overlaps V with the softmax instead.
    constexpr bool EarlyMappedV = Paged && Parts != 3;
#else
    constexpr bool MappedRow = false, EarlyMappedV = false;
#endif
    constexpr bool EarlyV = Stages == 3 &&
        (EarlyMappedV || Warps == 2 || (!Split && (Warps == 4 || N == 256)) || (Fold && Heads == 6));
    auto sync_group = []() {
        if constexpr (Warps == 1) __syncwarp();
        else __syncthreads();
    };
    using Packed = std::conditional_t<ScoreAtoms == 1, uint2, uint4>;
#ifdef QSA_FP8_TILE_ARENA
    auto kv = reinterpret_cast<Byte (*)[N * Stride]>(arena);
    constexpr int KVBytes = Stages * N * Stride;
    Byte* high = nullptr;
    if constexpr (HalfCandidate) high = arena + KVBytes;
#else
    __shared__ __align__(128) Byte kv[Stages][N * Stride];
    // Keep the two low K halves in kv[0] and V in kv[1]. The high
    // half of K can be reused after QK. This saves half a tile of
    // TSM compared to a three-slot ring. Scattered rows continue
    // to issue full rows, reusing the extra buffer for the query.
    Byte* high = nullptr;
    if constexpr (HalfCandidate) {
        __shared__ __align__(128) Byte upper[N * 128];
        high = upper;
    }
#endif
    auto low = [&](int tile) { return kv[0] + (tile & 1) * N * 128; };
    using Maxima = std::conditional_t<RowHalves == 1, float, float2>;
#ifdef QSA_FP8_TILE_ARENA
    constexpr int MaxOffset = KVBytes + (HalfCandidate ? N * 128 : 0);
    constexpr int IdOffset = MaxOffset + 8 * Warps * sizeof(Maxima);
    auto exchange = reinterpret_cast<Maxima (*)[Warps]>(arena + MaxOffset);
    auto ids = reinterpret_cast<int (*)[N]>(arena + IdOffset);
#else
    __shared__ __align__(16) Maxima exchange[8][Warps];
#ifdef QSA_FP8_TILE_VERIFY
    __shared__ __align__(16) int ids[((Width + N - 1) / N + Parts - 1) / Parts][N];
#else
    __shared__ __align__(8) int ids[4][N];
#endif
#endif
    // On a small two-split grid, launch both halves of a row together.
    constexpr bool PairSplits = KVHeads == 2 && TwoSplits && Warps == 8 && !Fold;
#ifdef QSA_FP8_TILE_GROUP
    int row = member, count;
#else
    int row = blockIdx.y, count;
#endif
    static_assert(!PackedSplits || (Heads == 24 && Split && !Fold));
#ifdef QSA_FP8_TILE_VERIFY
    count = Width;
    int const hk = KVHeads == 1 ? 0 : blockIdx.x;
#else
    // Reflect one KV head within each half of the schedule. The map
    // is a permutation even for odd batch sizes. Each head still
    // gathers only its own request's selected positions.
    auto reflect = [&]() {
        if (blockIdx.x & 1) {
            row = p.total_q / 2 - 1 - row;
            if (row < 0) row += p.total_q;
        }
    };
    if constexpr (AdaptiveTile) {
        if constexpr (Plan == Schedule::Mixed) {
            if constexpr (Warps == 4) reflect();
            row = scheduled_row<Warps == 4 ? 8 : 32>(p, row, count);
        } else {
            count = row_length(p, row);
        }
    } else if constexpr (Plan == Schedule::Opposed) {
        // When a group consists of nearly empty and full requests,
        // preserve the original ordering of paired partitions.
        if (PackedSplits ? has_intermediate_rows(p) : varied_lengths(p)) {
            if constexpr (PackedSplits) {
                // Place opposite ends of each ranked list on consecutive heads.
                if (blockIdx.x & 1) row = p.total_q - 1 - row;
            } else {
                reflect();
            }
            row = scheduled_row<PackedSplits ? 8 : 16>(p, row, count);
        } else if constexpr (PackedSplits) {
            row = scheduled_row<16>(p, row, count);
        } else {
            count = row_length(p, row);
        }
    } else if constexpr (Plan == Schedule::Adaptive) {
        if (varied_lengths(p)) {
            if constexpr (Heads == 24 && !Split && Warps == 8) reflect();
            row = scheduled_row<Warps == 8 && !Split ? 8 : 16>(p, row, count);
        } else {
            count = row_length(p, row);
        }
    } else if constexpr (Plan == Schedule::Mixed || Plan == Schedule::UnevenLengths) {
        row = scheduled_row<32>(p, row, count);
    } else if constexpr (PackedSplits) {
        row = scheduled_row<16>(p, row, count);
    } else if constexpr (Heads == 24 && !Split && Warps == 4 && Stages == 3) {
        row = scheduled_row<32>(p, row, count);
    } else {
        count = row_length(p, row);
    }
#ifdef QSA_FP8_TILE_GROUP
    int const hk = head;
#else
    int const hk = PackedSplits ? (blockIdx.x & 1) : KVHeads == 1 ? 0 : PairSplits ? blockIdx.z : blockIdx.x;
#endif
#endif
    int const warp = Warps == 1 ? 0 : threadIdx.x / 32, lane = threadIdx.x % 32;
    int const r = lane / 4, c = lane % 4;
    int const tiles = (count + N - 1) / N;
#ifdef QSA_FP8_TILE_VERIFY
    constexpr int per = ((Width + N - 1) / N + Parts - 1) / Parts;
    int const slots = p.num_pages * 64;
#else
    int const per = SingleTile ? 1 : TwoSplits ? (tiles + 1) / 2
        : (tiles + p.num_splits - 1) / p.num_splits;
    int const* table = p.page_table + row * p.page_table_batch_stride;
    int const slots = p.num_pages * 64;
    float const scale = qk_scale(p, row, hk);
    float const vs = p.v_descale_ptr[row * p.v_descale_batch_stride + hk * p.v_descale_head_stride];
#endif
    // Publish Q once. The CTA barrier before the first QK protects
    // those bytes before the next K or the first P overwrites them.
    // On the H6 three-slot path, alias the idle KV slot to keep the
    // shared allocation within five 51 KiB blocks per 256 KiB CU.
    constexpr bool OneWarpTile = AdaptiveTile && Warps == 1;
    constexpr bool StageQ = OneWarpTile || Stages == 3 || Warps == 2 || NarrowPV || Fold || HalfCandidate;
    // A serial mapped warp consumes Q before issuing the first K
    // gather. Keep Q above the bucket counters in the same 8 KiB tile.
    constexpr bool SerialQ = MappedRow && Serial;
    constexpr bool RingQ = !MappedRow && Heads == 6 && Warps == 4 && Stages == 3 && !Split;
    constexpr int QueryRows = Group <= 8 ? 8 : ((Warps == 2 || OneWarpTile || SerialQ) ? 12 : 16);
    constexpr int QBytes = StageQ && !RingQ && !HalfCandidate ? QueryRows * Stride : 0;
    constexpr int PBytes = Warps * 32 * sizeof(Packed);
#ifdef QSA_FP8_TILE_ARENA
    constexpr int Offset = (IdOffset + 4 * N * sizeof(int) + 127) & ~127;
    static_assert(Offset + (QBytes > PBytes ? QBytes : PBytes) <= ArenaBytes);
    auto scratch = arena + Offset;
#else
    __shared__ __align__(128) Byte scratch[QBytes > PBytes ? QBytes : PBytes];
#endif
    auto prob = reinterpret_cast<Packed*>(scratch);
    unsigned q[8][4];
    auto load_query = [&]() {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if constexpr (RowHalves == 1) {
                    if (j & 1) { q[i][j] = 0; continue; }
                }
                int const head = hk * Group + (r + (j & 1) * 8) % Group;
                q[i][j] = static_cast<unsigned const*>(p.q_ptr)[
                    (row * Heads + head) * 64 + i * 8 + (j >> 1) * 4 + c];
            }
        }
    };
    // A folded CTA traverses both partitions in descending order. Only
    // the softmax and PV state change at the boundary. The KV ring keeps
    // running. Each lane retains its upper LSE and reads only its own
    // normalized output columns from TSM during the final merge.
#ifdef QSA_FP8_TILE_ARENA
    float4* upper_out = nullptr;
#else
    __shared__ __align__(16) float4 upper_out[Fold ? Group * 64 : 1];
#endif
    float upper_lse[2] = {};
    int const split = PackedSplits ? (blockIdx.x >> 1) : Fold ? 0 : (PairSplits ? blockIdx.x : blockIdx.z);
    int const begin = OneWarpTile ? 0 : split * per;
    int end = (Fold || OneWarpTile) ? tiles : min(begin + per, tiles);
    // K and V start at (end-1)%3 and end%3 in the three-slot ring.
    auto query = SerialQ ? kv[0] + 4096 : HalfCandidate ? high : RingQ ? kv[(end + 1) % 3] : scratch;
#ifdef QSA_FP8_TILE_VERIFY
    // Hold the complete split locally. Overlap selector reads with Q scaling.
    constexpr int span = per;
    __shared__ __align__(16) float tmp[Warps];
    auto const *select = p.page_table + row * p.page_table_batch_stride;
    int const b = map.row[row];
    bool const active = unsigned(b) < unsigned(Paged ? p.b : p.total_q);
    int const length = active ? min(map.context, map.length[b]) : 0;
    int const req = active ? map.req[b] : -1;
    int const t = threadIdx.x;
    constexpr int Threads = Warps * 32;
    int const start = split * span * N;
    constexpr int Loops = (span * N + Threads - 1) / Threads;
    // Place the suffix after the last nonnegative block. A count would
    // overwrite valid blocks after interior holes. For right-padded rows
    // this preserves the expanded input's split boundaries and FP8 order.
    __shared__ int warp_end[Warps];
    if constexpr (Blocks) {
        static_assert(512 % Threads == 0 && Warps > 1);
        int end_col = 0;
#pragma unroll
        for (int i = 0; i < 512; i += Threads) {
            unsigned const live = __ballot_sync(0xffffffff, select[t + i] >= 0);
            if (live) end_col = i + (warp + 1) * 32 - __clz(live);
        }
        if (!lane) warp_end[warp] = end_col;
    }
    int idx[Loops];
#pragma unroll
    for (int i = 0; i < Loops; ++i) {
        int const col = t + i * Threads + start;
        if constexpr (Blocks)
            idx[i] = col < 2048 ? verify_token(select[col / 4], col) : -1;
        else
            idx[i] = col < Width ? select[col] : -1;
    }
    // Resolve addresses before the BF16 reduction. Padded lanes use a
    // safe load from the nonempty map, then publish an invalid slot.
    auto physical = [&](int x) {
        bool const live = unsigned(req) < unsigned(map.pool) && x >= 0 && x < length;
        int const id = map.slots[live ? int64_t(req) * map.stride + x : 0];
        return live && unsigned(id) < unsigned(slots) ? id : -1;
    };
    __shared__ int tail[Blocks && Paged ? 3 : 1];
    if constexpr (Paged) {
        if constexpr (Blocks) {
            if (t < 3) tail[t] = physical(verify_tail(p.seqused_k[row], t));
        }
        int last = 0;
#pragma unroll
        for (int i = 0; i < Loops; ++i) {
            if constexpr (!Blocks && Width == 2051) {
                unsigned const used = __ballot_sync(0xffffffff, idx[i] >= 0);
                if (used) last = start + i * Threads + 32 * (warp + 1) - __clz(used);
            }
            idx[i] = physical(idx[i]);
        }
        if constexpr (!Blocks && Width == 2051) {
            if (!lane) warp_end[warp] = last;
        }
        __ppu_sched_bound();
    }
    // The quantization barrier publishes both the high watermark and
    // the at most three suffix slots, even with holes in a block list.
    float const scale = fmaxf(0x1p-126f, p.scale_softmax *
        quantize<Warps, Group>(p.q_ptr, row * KVHeads + hk, query, tmp));
    if constexpr (Blocks || (Paged && Width == 2051)) {
        int last = 0;
#pragma unroll
        for (int w = 0; w < Warps; ++w) last = max(last, warp_end[w]);
        if constexpr (Paged) {
            // A split owns only [begin, end). Empty upper splits still
            // publish a zero partial and negative-infinity LSE.
            int const live = Blocks ? 4 * last + 3 : last;
            int const live_tiles = (live + N - 1) / N;
            end = Parts == 1 ? live_tiles : min(end, live_tiles);
        }
        if constexpr (Blocks) {
#pragma unroll
            for (int i = 0; i < Loops; ++i) {
                int const offset = start + t + i * Threads - 4 * last;
                if constexpr (Paged) {
                    if (unsigned(offset) < 3u) idx[i] = tail[offset];
                } else if (offset >= 0) idx[i] = verify_tail(p.seqused_k[row], offset);
            }
        }
    }
    float const vs = 1.f;
#pragma unroll
    for (int i = 0; i < Loops; ++i) {
        int const pos = t + i * Threads;
        if (pos < span * N) {
            if constexpr (Paged) ids[pos / N][pos % N] = idx[i];
            else {
                bool valid = idx[i] >= 0 && idx[i] < length && unsigned(req) < unsigned(map.pool);
                int const s = valid ? map.slots[(int64_t)req * map.stride + idx[i]] : -1;
                ids[pos / N][pos % N] = unsigned(s) < unsigned(slots) ? s : -1;
            }
        }
    }
    // On long low-overlap batches, gather nearby physical pages together.
    // Move 512 complete groups, preserving holes, duplicates and the last
    // three individual selectors. Both input formats have been mapped.
    if constexpr ((Finish == 4 || FourRows) && Wide && Parts == 1 && Warps == 4 && N == 64) {
        if (p.total_q > 256) {
            static_assert(RingQ && Stages == 3 && span == 33);
            // Q occupies kv[(end + 1) % 3] = kv[1]. The other two banks
            // are free until the first K and V requests.
            sync_group();
            auto data = reinterpret_cast<int4*>(ids);
            auto sorted = reinterpret_cast<int4*>(kv[2]);
            group_slots<Threads, FourRows ? 8 : 12, 512, 16, N * Stride>(
                kv[0], [](int) { return true; }, [&](int j) { return data[j].x; },
                [&](int j, int dst, unsigned) { sorted[dst] = data[j]; });
            #pragma unroll
            for (int i = 0; i < 512; i += Threads)
                data[i + t] = sorted[i + t];
        }
    }
    sync_group();
    constexpr bool Staged = true;
    auto prefetch_ids = [](int) {};
    auto stage_ids = [](int) {};
    auto fetch_id = [](int) { return -1; };

    bool full = Wide;
    if constexpr (Paged && Width == 2048 && Warps <= 2) {
        static_assert(N == 32 && Parts == 1);
        // Probe across four-token runs after mapping. A single CTA
        // owns the entire row. Reordering keeps duplicates and holes.
        auto data = reinterpret_cast<int *>(ids);
        full = unsigned((data[0] ^ data[4]) | (data[8] ^ data[12])) >= 65536u;
        bool const scattered = unsigned((data[0] ^ data[1]) | (data[8] ^ data[9])) >= 64u;
        if (full && (Heads == 6 || scattered || map.context > 8192)) {
            group_slots<Threads, 12, 2048, 16, SerialQ ? 4096 : N * Stride, true>(
                kv[0], [](int) { return true; }, [&](int j) { return data[j]; },
                [&](int, int dst, int slot) { data[dst] = slot; });
        }
        if constexpr (SerialQ) {
            read_query<QueryRows>(query, q);
            __syncwarp();
        }
    }
    auto index_slot = [&](int tile) { return tile - begin; };
#else
    if constexpr (StageQ && !HalfCandidate) {
        stage_query<Heads, QueryRows, Warps>(p, row, hk, query);
        cute::cp_async_fence();
    }
    // Choose the gather layout once per CTA.
    constexpr bool Staged = Stages == 3 && Warps >= 4;
    constexpr unsigned Bucket = (8u << 20) / (KVHeads * Stride);
    bool full = FixedRow;
    if constexpr (OneWarpTile)
        full = scattered_pages<KVHeads>(p);
    else if constexpr (!AdaptiveTile && !FixedRow && !Staged)
        full = count > 1 && unsigned(table[0] ^ table[1]) >= Bucket;
    // Make the one-warp index range explicit. Otherwise the mixed tile
    // spills much of its FP32 accumulator in the shared entry point.
    int const idx_thread = Warps == 1 ? lane : threadIdx.x;
    auto fetch_id = [&](int tile) {
        int const col = tile * N + idx_thread;
        int const id = col < count ? table[col] : -1;
        return unsigned(id) < unsigned(slots) ? id : -1;
    };
    // Only the last (highest-index) tile can be partial. Queue the next
    // complete index tile with K. The wait for K covers both before QK.
    auto prefetch_ids = [&](int tile) {
        if (tile >= begin && idx_thread < N)
            cute::PPU_CP_ASYNC_CACHEALWAYS<int>::copy(
                table[tile * N + idx_thread], ids[tile & 3][idx_thread]);
    };
    auto stage_ids = [&](int first) {
        if (idx_thread < N) ids[first][idx_thread] = fetch_id(end - 1);
        sync_group();
    };
    if constexpr (Staged) {
        // The first gather needs these IDs as well. Only a one-position
        // tail needs another pair from the start of the request.
        if (begin < end) {
            int const first = (end - 1) & 3;
            stage_ids(first);
            if constexpr (!AdaptiveTile) {
                full = unsigned(ids[first][0] ^ ids[first][1]) >= Bucket;
                if (count - (end - 1) * N == 1 && count > 1)
                    full = unsigned(table[0] ^ table[1]) >= Bucket;
            }
        }
    }
    auto index_slot = [](int tile) { return tile & 3; };
#endif
    auto pipeline = [&](auto tag) {
        constexpr bool Full = decltype(tag)::value;
        constexpr bool HalfK = HalfCandidate && !Full;
        constexpr bool ReadEarly = HalfK || EarlyV;
        auto qbuf = HalfK ? low(end) : query;
        if constexpr (HalfCandidate) {
            stage_query<Heads, QueryRows, Warps>(p, row, hk, qbuf);
            cute::cp_async_fence();
        }
        if (begin < end) {
            int const first = index_slot(end - 1);
            if constexpr (!Staged) stage_ids(first);
            if constexpr (!SingleTile) prefetch_ids(end - 2);
            if constexpr (Serial) {
                gather<KVHeads, N, Warps, WarpK, Full>(p.k_ptr, kv[0], ids[first], hk, slots);
            } else {
                int list[N / (Warps * (Full ? 2 : 4))];
                int const k = Stages == 2 ? 0 : (end - 1) % 3;
                int const v = Stages == 2 ? 1 : end % 3;
                if constexpr (HalfK) {
                    gather<KVHeads, N, Warps, false, false, 0>(p.k_ptr, low(end - 1), ids[first], hk, slots, list);
                    gather<KVHeads, N, Warps, false, false, 1>(p.k_ptr, high, ids[first], hk, slots, nullptr, list);
                } else {
                    gather<KVHeads, N, Warps, WarpK, Full>(p.k_ptr, kv[k], ids[first], hk, slots, list);
                }
                gather<KVHeads, N, Warps, WarpK, Full>(p.v_ptr, kv[v], ids[first], hk, slots, nullptr, list);
            }
            if constexpr (StageQ) {
                // Wait only for Q. Both K and V can remain in flight.
                flash::cp_async_wait<2>();
                sync_group();
                read_query<QueryRows>(qbuf, q);
            }
        } else if constexpr (StageQ) {
            flash::cp_async_wait<0>();
        }
        if constexpr (!StageQ && !SerialQ) load_query();
        float acc[OutAtoms][8] = {};
        float m[2] = {-INFINITY, -INFINITY}, sums[2] = {};
        auto save = [&](int part) {
            #pragma unroll
            for (int h = 0; h < RowHalves; ++h) {
                if (r + h * 8 >= Group) continue;
                int const head = hk * Group + r + h * 8;
                float const sum = sums[h];
                float const factor = sum > 0 ? vs / sum : 0.f;
                PairWeights weights;
                if constexpr (Fold) {
                    float const lse = sum > 0 ? m[h] + logf(sum / 256.f) : -INFINITY;
                    if (part == 1) upper_lse[h] = lse;
                    else weights = pair_weights(lse, upper_lse[h]);
                }
                if (warp == 0 && c == 0) {
                    float const lse = sum > 0 ? m[h] + logf(sum / 256.f) : -INFINITY;
                    if constexpr (Split)
                        static_cast<float*>(p.softmax_lseaccum_ptr)[part * p.lseaccum_split_stride
                            + head * p.lseaccum_head_stride + row] = lse;
#ifndef QSA_FP8_TILE_VERIFY
                    else static_cast<float*>(p.softmax_lse_ptr)[head * p.total_q + row] = lse;
#endif
                    if constexpr (Fold) {
                        if (!part) static_cast<float*>(p.softmax_lse_ptr)[head * p.total_q + row] = weights.lse;
                    }
                }
                #pragma unroll
                for (int n = 0; n < OutAtoms; ++n) {
                    int const col = (warp * OutAtoms + n) * 16 + c * 4;
                    float4 val;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        reinterpret_cast<float*>(&val)[j] = acc[n][2*h + (j & 1)*4 + (j >> 1)] * factor;
                    if constexpr (Split) {
                        auto dst = static_cast<float*>(p.oaccum_ptr) + part * p.oaccum_split_stride
                            + head * p.oaccum_head_stride + row * p.oaccum_row_stride + col;
                        *reinterpret_cast<float4*>(dst) = val;
                        if constexpr (Fold) {
                            int const idx = (r + 8 * h) * 64 + col / 4;
                            if (part == 1) {
                                upper_out[idx] = val;
                            } else {
                                auto out = reinterpret_cast<uint2*>(p.o_ptr);
                                out[(row * Heads + head) * 64 + col / 4] =
                                    combine_values(val, upper_out[idx], weights);
                            }
                        }
                    } else {
                        cutlass::Array<cutlass::bfloat16_t, 4> y;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            y[j] = cutlass::bfloat16_t(reinterpret_cast<float*>(&val)[j]);
                        auto dst = static_cast<cutlass::bfloat16_t*>(p.o_ptr) +
                            (row * Heads + head) * 256 + col;
                        *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<uint2 const*>(&y);
                    }
                }
            }
        };

        // A row with zero or one tile has an empty upper split. Publish
        // its zeros and -inf, as required by the partial-output API.
        if constexpr (Fold) {
            if (tiles <= 1) save(1);
        }
        for (int tile = end - 1; tile >= begin; --tile) {
            flash::cp_async_wait<Serial ? 0 : 1>();
            sync_group();
            auto sk = kv[Stages == 3 ? tile % 3 : 0];
            auto sv = kv[Stages == 3 ? (tile + 1) % 3 : Stages - 1];
            // K and V use the same slot list. In the three-stage loop, retain
            // the IDs from K(next) until V(next) is issued.
            int next_rows[N / (Warps * (Full ? 2 : 4))];
            // The 3-stage ring issues K(next) before QK and reuses K(current)
            // for V(next) as soon as QK finishes. Traversal is descending.
            if constexpr (HalfK) {
                prefetch_ids(tile - 2);
                if (tile > begin)
                    gather<KVHeads, N, Warps, false, false, 0>(p.k_ptr, low(tile - 1),
                        ids[index_slot(tile - 1)], hk, slots, next_rows);
            } else if constexpr (Stages == 3) {
                prefetch_ids(tile - 2);
                if (tile > begin)
                    gather<KVHeads, N, Warps, WarpK, Full>(p.k_ptr, kv[(tile + 2) % 3], ids[index_slot(tile - 1)],
                                            hk, slots, next_rows);
                else cute::cp_async_fence();
            }
            if constexpr (OneWarpTile) __ppu_sched_bound();
            // Both score rows in the lane use the same sparse columns.
            bool valid[ScoreAtoms][4];
            #pragma unroll
            for (int n = 0; n < ScoreAtoms; ++n) {
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    int const col = (warp * ScoreAtoms + n) * 16 + c * 2 + pair * 8;
                    int2 const idx = *reinterpret_cast<int2 const*>(&ids[index_slot(tile)][col]);
                    valid[n][pair * 2] = unsigned(idx.x) < unsigned(slots);
                    valid[n][pair * 2 + 1] = unsigned(idx.y) < unsigned(slots);
                }
            }
            float s[ScoreAtoms][8] = {};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int n = 0; n < ScoreAtoms; ++n) {
                    int const start = (warp * ScoreAtoms + n) * 16;
                    if constexpr (HalfK) {
                        auto ptr = i < 4 ? low(tile) : high;
                        qk<128>(s[n], q[i], ptr + start * 128, i & 3);
                    } else {
                        qk(s[n], q[i], sk + start * Stride, i);
                    }
                }
            }
            auto refill = [&]() {
                if constexpr (Stages <= 2 && !HalfK) prefetch_ids(tile - 2);
                if constexpr (HalfK) {
                    if (tile > begin)
                        gather<KVHeads, N, Warps, false, false, 1>(p.k_ptr, high,
                            ids[index_slot(tile - 1)], hk, slots, nullptr, next_rows);
                    else cute::cp_async_fence();
                } else if constexpr (Serial) {
                    // QK has consumed all of K. Overwrite it with the same
                    // tile's V and overlap that gather with softmax.
                    gather<KVHeads, N, Warps, WarpK, Full>(p.v_ptr, sk, ids[index_slot(tile)], hk, slots);
                } else if (tile > begin) {
                    auto src = Stages == 2 ? p.k_ptr : p.v_ptr;
                    gather<KVHeads, N, Warps, WarpK, Full>(src, sk, ids[index_slot(tile - 1)],
                                                     hk, slots, nullptr, ReuseRows ? next_rows : nullptr);
                } else cute::cp_async_fence();
            };
            if constexpr (!PrefetchV) {
                if constexpr (WarpK) __syncwarp();
                else sync_group();
                refill();
            }

            float2 local_max = mask_scores<RowHalves>(s, valid, m, scale);
            if constexpr (Warps > 1) {
                // One lane publishes both row maxima in a single store.
                if (c == 0) {
                    if constexpr (RowHalves == 1) exchange[r][warp] = local_max.x;
                    else exchange[r][warp] = local_max;
                }
                // Only K(next) may still be pending when V is read early.
                if constexpr (ReadEarly) flash::cp_async_wait<1>();
                __syncthreads();
            }
            // On the early path, read all of V before publishing P.
            // After that barrier PV can run entirely from the saved fragments.
            constexpr int LeadTiles = ReadEarly ? N / 32 : 1;
            qsa_v4uint lead[LeadTiles][OutAtoms];
            if constexpr (ReadEarly) {
                #pragma unroll
                for (int k = 0; k < LeadTiles; ++k) {
                    #pragma unroll
                    for (int i = 0; i < OutAtoms; ++i)
                        lead[k][i] = qsa_fp8_load_v_direct<Stride>(
                            sv + k * 32 * Stride + ((warp * OutAtoms + i) ^ (lane & 7)) * 16);
                }
            }
            // Once all warps publish maxima, K can be reused for V(next)
            // in the three-slot ring or K(next) in the two-slot path.
            if constexpr (PrefetchV && !SingleTile) refill();
            if constexpr (Warps > 1) {
                #pragma unroll
                for (int w = 0; w < Warps; ++w) {
                    if constexpr (RowHalves == 1) {
                        float const next = exchange[r][w];
                        local_max.x = w ? fmaxf(local_max.x, next) : next;
                    } else {
                        float2 const next = exchange[r][w];
                        local_max.x = w ? fmaxf(local_max.x, next.x) : next.x;
                        local_max.y = w ? fmaxf(local_max.y, next.y) : next.y;
                    }
                }
            }
            // Apply the online correction once, with the first PV partial.
            float alpha[2] = {};
            Packed packed = {};
            update_softmax<RowHalves>(local_max, s, m, sums, alpha, packed);
            if constexpr (ScoreAtoms == 1) {
                // Pack two adjacent QK warps into one 16-byte PV operand.
                prob[(warp / 2) * 64 + 2 * lane + (warp & 1)] = packed;
            } else if constexpr (Warps > 1) {
                prob[warp * 32 + lane] = packed;
            }
            // Wait for V(current) but leave the refill groups in flight.
            if constexpr (!ReadEarly) flash::cp_async_wait<SingleTile ? 0 : Stages - 1>();
            sync_group();
            // The P barrier protects all V fragments already in registers.
            if constexpr (HalfK) {
                if (tile > begin)
                    gather<KVHeads, N, Warps, false, false>(p.v_ptr, sv,
                        ids[index_slot(tile - 1)], hk, slots, nullptr, next_rows);
            }
            // A chain spans at most 128 positions. Longer MMA accumulation
            // loses precision even for some constant V inputs.
            constexpr int Chain = N >= 128 ? 4 : N / 32;
            static_assert(N % (32 * Chain) == 0);
            #pragma unroll
            for (int group = 0; group < N / 32; group += Chain) {
                // Cap the live PV fragments on the two-warp path. Keeping
                // eight live at once pushes the N=32 kernel over 256 VRegs.
                // Keep the serial branch independent. Including the static
                // tile expression here spills the one-warp accumulator.
#ifdef QSA_FP8_TILE_ARENA
                constexpr int Batch = OneWarpTile ? 2 : (Stages == 3 ? 4 : 1);
#else
                constexpr int Batch = (NarrowPV || HalfK) ? 1
                    : ((Warps == 2 && !PackedSplits) || (Serial && Heads == 6)) ? 4
                    : (PrefetchV ? OutAtoms : 2);
#endif
                static_assert(Batch <= OutAtoms && OutAtoms % Batch == 0);
                float dsum[8] = {};
                #pragma unroll
                for (int first = 0; first < OutAtoms; first += Batch) {
                    auto load_v = [&](int k, int i) {
                        if constexpr (ReadEarly) return lead[k][first + i];
                        return qsa_fp8_load_v_direct<Stride>(
                            sv + k * 32 * Stride + ((warp * OutAtoms + first + i) ^ (lane & 7)) * 16);
                    };
                    // Start the matrix loads before the first dependent MMA.
                    qsa_v4uint values[Chain][Batch];
                    if constexpr (PrefetchV) {
                        #pragma unroll
                        for (int k = 0; k < Chain; ++k) {
                            #pragma unroll
                            for (int i = 0; i < Batch; ++i) values[k][i] = load_v(group + k, i);
                        }
                    }
                    float part_o[Batch][8] = {};
                    #pragma unroll
                    for (int k = group; k < group + Chain; ++k) {
                        uint4 a;
                        if constexpr (Warps == 1) {
                            a = packed;
                        } else if constexpr (ScoreAtoms == 2) {
                            a = prob[k * 32 + lane];
                        } else {
                            a = reinterpret_cast<uint4*>(prob)[k * 32 + lane];
                        }
                        qsa_v4uint v[Batch];
                        #pragma unroll
                        for (int i = 0; i < Batch; ++i)
                            v[i] = PrefetchV ? values[k - group][i] : load_v(k, i);
                        if (first == 0) sum_mma(dsum, a);
                        #pragma unroll
                        for (int i = 0; i < Batch; ++i) pv_mma(part_o[i], a, v[i]);
                    }
                    #pragma unroll
                    for (int i = 0; i < Batch; ++i)
                        merge_pv(acc[first + i], part_o[i], alpha, group == 0);
                }
                sums[0] = __fadd_rn(sums[0], dsum[0]);
                sums[1] = __fadd_rn(sums[1], dsum[2]);
            }
            if constexpr (SingleTile) {
                break;
            } else if constexpr (Stages <= 2 && !HalfK) {
                sync_group();
                if (tile > begin) {
                    auto src = Serial ? p.k_ptr : p.v_ptr;
                    gather<KVHeads, N, Warps, WarpK, Full>(src, sv, ids[index_slot(tile - 1)], hk, slots);
                }
            }
            if constexpr (Fold) {
                if (tile == per) {
                    save(1);
                    #pragma unroll
                    for (int i = 0; i < OutAtoms; ++i) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
                    }
                    m[0] = m[1] = -INFINITY;
                    sums[0] = sums[1] = 0.f;
                }
            }
        }
        save(Fold ? 0 : split);
    };
    // A scattered block list still starts with four adjacent tokens.
    // Trust the cross-block probe and fetch 256 bytes per half warp.
    if constexpr (Plan == Schedule::Scattered || (AdaptiveTile && !OneWarpTile)) {
        pipeline(std::bool_constant<Plan == Schedule::Scattered>{});
    } else if (FixedRow || full) {
        pipeline(std::true_type{});
    } else {
        pipeline(std::false_type{});
    }
