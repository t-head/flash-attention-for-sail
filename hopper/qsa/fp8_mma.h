// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
// Hardware FP8 MMA helpers for QSA on PPU0015.
#pragma once

#include <cassert>
#include <cstdint>
#include <cute/numeric/numeric_types.hpp>
#include <cute/tensor.hpp>
#ifdef USE_PPU
#include <cute/arch/copy_ppu.hpp>
#endif

namespace flash {

// Low-level register-direct TC02 MMA helpers (NO .ftz, NO mode writes, NO alloca).
CUTLASS_DEVICE void qsa_fp8_mma_zero_u32(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
                                         float (&acc)[8]) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    asm volatile(
        "{\n"
        ".reg .f32 z;\n"
        "ppu.mov.f32 z, 0f00000000;\n"
        "ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, "
        "{%8,%9,%10,%11}, {%12,%13,%14,%15}, {z,z,z,z,z,z,z,z};\n"
        "}\n"
        : "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3]),
          "=f"(acc[4]), "=f"(acc[5]), "=f"(acc[6]), "=f"(acc[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3));
#else
    assert(false && "QSA exact cross-tile add requires PPU0015");
#endif
}

template <class C>
CUTLASS_DEVICE void qsa_fp8_mma_zero_c_u32(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
                                           C &c) {
    static_assert(decltype(cute::size(c))::value == 8);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    asm volatile(
        "{\n"
        ".reg .f32 z;\n"
        "ppu.mov.f32 z, 0f00000000;\n"
        "ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, "
        "{%8,%9,%10,%11}, {%12,%13,%14,%15}, {z,z,z,z,z,z,z,z};\n"
        "}\n"
        : "=f"(c(0)), "=f"(c(1)), "=f"(c(2)), "=f"(c(3)),
          "=f"(c(4)), "=f"(c(5)), "=f"(c(6)), "=f"(c(7))
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3));
#else
    assert(false && "QSA exact cross-tile add requires PPU0015");
#endif
}

template <class C>
CUTLASS_DEVICE void qsa_fp8_mma_accum_c_u32(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
                                            C &c) {
    static_assert(decltype(cute::size(c))::value == 8);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    asm volatile(
        "{\n"
        "ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, "
        "{%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "}\n"
        : "+f"(c(0)), "+f"(c(1)), "+f"(c(2)), "+f"(c(3)),
          "+f"(c(4)), "+f"(c(5)), "+f"(c(6)), "+f"(c(7))
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3));
#else
    assert(false && "QSA exact cross-tile add requires PPU0015");
#endif
}

template <class C>
CUTLASS_DEVICE void qsa_fp8_mma_accum_fp32_add_u32(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                   uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
                                                   float (&acc)[8], C &c) {
    static_assert(decltype(cute::size(c))::value == 8);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    asm volatile(
        "{\n"
        "ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, "
        "{%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "}\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]),
          "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3));
    // Plain ppu.add.f32 (NO .ftz -> 0 mode writes; prevents --use_fast_math FMA contraction
    // with rescale_o which would otherwise keep all 128 tile_acc regs live and spill).
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        asm volatile("ppu.add.f32 %0, %0, %1;\n" : "+f"(c(i)) : "f"(acc[i]));
    }
#else
    assert(false && "QSA exact cross-tile add requires PPU0015");
#endif
}

template <class C>
CUTLASS_DEVICE void qsa_fp8_mma_accum_fp32_add_sixhead_u32(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                           uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
                                                           float (&acc)[8], C &c) {
    static_assert(decltype(cute::size(c))::value == 8);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    asm volatile(
        "{\n"
        "ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, "
        "{%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "}\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]),
          "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3));
    asm volatile("ppu.add.f32 %0, %0, %1;\n" : "+f"(c(0)) : "f"(acc[0]));
    asm volatile("ppu.add.f32 %0, %0, %1;\n" : "+f"(c(1)) : "f"(acc[1]));
    asm volatile("ppu.add.f32 %0, %0, %1;\n" : "+f"(c(4)) : "f"(acc[4]));
    asm volatile("ppu.add.f32 %0, %0, %1;\n" : "+f"(c(5)) : "f"(acc[5]));
    c(2) = 0.f;
    c(3) = 0.f;
    c(6) = 0.f;
    c(7) = 0.f;
#else
    assert(false && "QSA exact cross-tile add requires PPU0015");
#endif
}

// QK MMA helpers for Fp8Group4PrefixM64 (NO .ftz, NO XOR).
CUTLASS_DEVICE void qsa_fp8_qk_mma_zero(
    float (&acc)[8], uint32_t const (&a)[4], uint32_t const (&b)[4]) {
    qsa_fp8_mma_zero_u32(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], acc);
}

CUTLASS_DEVICE void qsa_fp8_qk_mma_acc(
    float (&acc)[8], uint32_t const (&a)[4], uint32_t const (&b)[4]) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    asm volatile(
        "ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]),
          "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]));
#else
    assert(false && "QSA FP8 MMA requires PPU0015");
#endif
}

// Ping-pong double-buffered per-N64 FP32 promotion for Fp8Group4PrefixM64
// (0 B stack, 0 v.lop3, bit-exact cross-tile IEEE FP32 accumulation).
// buf[2][8] (16 temp VRegs) ping-pongs across all 16 (np, m, h) atoms, hiding 15/16 adds.
template <typename TensorO>
CUTLASS_DEVICE void qsa_fp8_pv_pp_inter_0stack(
    TensorO &tOrO, char const* bcast, int v_col0_16, int lane) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    auto load_v_np = [&](int vc, uint32_t (&b0)[2][4], uint32_t (&b1)[2][4]) {
        vc = __ppu_read_firstlane(vc);
        uint32_t rA0[4], rB0[4], rA1[4], rB1[4];
        cute::PPU0015_TSM_LD_SWZL_IMPL<cute::bfloat16_t, true>()(reinterpret_cast<int*>(rA0), vc + 0,   1, 64, 0);
        cute::PPU0015_TSM_LD_SWZL_IMPL<cute::bfloat16_t, true>()(reinterpret_cast<int*>(rB0), vc + 128, 1, 64, 0);
        cute::PPU0015_TSM_LD_SWZL_IMPL<cute::bfloat16_t, true>()(reinterpret_cast<int*>(rA1), vc + 256, 1, 64, 0);
        cute::PPU0015_TSM_LD_SWZL_IMPL<cute::bfloat16_t, true>()(reinterpret_cast<int*>(rB1), vc + 384, 1, 64, 0);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            b0[h][0] = __byte_perm(rA0[2 * h + 0], rA0[2 * h + 1], 0x6420u);
            b0[h][1] = __byte_perm(rB0[2 * h + 0], rB0[2 * h + 1], 0x6420u);
            b0[h][2] = __byte_perm(rA0[2 * h + 0], rA0[2 * h + 1], 0x7531u);
            b0[h][3] = __byte_perm(rB0[2 * h + 0], rB0[2 * h + 1], 0x7531u);
            b1[h][0] = __byte_perm(rA1[2 * h + 0], rA1[2 * h + 1], 0x6420u);
            b1[h][1] = __byte_perm(rB1[2 * h + 0], rB1[2 * h + 1], 0x6420u);
            b1[h][2] = __byte_perm(rA1[2 * h + 0], rA1[2 * h + 1], 0x7531u);
            b1[h][3] = __byte_perm(rB1[2 * h + 0], rB1[2 * h + 1], 0x7531u);
        }
    };
    float buf[2][8];
    auto issue_k0 = [&](int bi, uint4 const& a0, uint32_t const (&b)[4]) {
        asm volatile(
            "{\n.reg .f32 z;\nppu.mov.f32 z, 0f00000000;\n"
            "ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, "
            "{%8,%9,%10,%11}, {%12,%13,%14,%15}, {z,z,z,z,z,z,z,z};\n}\n"
            : "=f"(buf[bi][0]),"=f"(buf[bi][1]),"=f"(buf[bi][2]),"=f"(buf[bi][3]),
              "=f"(buf[bi][4]),"=f"(buf[bi][5]),"=f"(buf[bi][6]),"=f"(buf[bi][7])
            : "r"(a0.x),"r"(a0.y),"r"(a0.z),"r"(a0.w),
              "r"(b[0]),"r"(b[1]),"r"(b[2]),"r"(b[3]));
    };
    auto issue_k1 = [&](int bi, uint4 const& a1, uint32_t const (&b)[4]) {
        asm volatile(
            "ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, "
            "{%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
            : "+f"(buf[bi][0]),"+f"(buf[bi][1]),"+f"(buf[bi][2]),"+f"(buf[bi][3]),
              "+f"(buf[bi][4]),"+f"(buf[bi][5]),"+f"(buf[bi][6]),"+f"(buf[bi][7])
            : "r"(a1.x),"r"(a1.y),"r"(a1.z),"r"(a1.w),
              "r"(b[0]),"r"(b[1]),"r"(b[2]),"r"(b[3]));
    };
    auto add_buf = [&](int bi, int pm_idx, int pmn) {
        asm volatile(
            "ppu.add.rtte.f32 %0,%0,%8;  ppu.add.rtte.f32 %1,%1,%9;\n"
            "ppu.add.rtte.f32 %2,%2,%10; ppu.add.rtte.f32 %3,%3,%11;\n"
            "ppu.add.rtte.f32 %4,%4,%12; ppu.add.rtte.f32 %5,%5,%13;\n"
            "ppu.add.rtte.f32 %6,%6,%14; ppu.add.rtte.f32 %7,%7,%15;\n"
            : "+f"(tOrO(0,pm_idx,pmn)),"+f"(tOrO(1,pm_idx,pmn)),"+f"(tOrO(2,pm_idx,pmn)),"+f"(tOrO(3,pm_idx,pmn)),
              "+f"(tOrO(4,pm_idx,pmn)),"+f"(tOrO(5,pm_idx,pmn)),"+f"(tOrO(6,pm_idx,pmn)),"+f"(tOrO(7,pm_idx,pmn))
            : "f"(buf[bi][0]),"f"(buf[bi][1]),"f"(buf[bi][2]),"f"(buf[bi][3]),
              "f"(buf[bi][4]),"f"(buf[bi][5]),"f"(buf[bi][6]),"f"(buf[bi][7]));
    };
    #pragma hggc mmatiestrictly
    {
    int prev_m = 0, prev_mn = 0;
    int step = 0;
    #pragma unroll
    for (int np = 0; np < 2; ++np) {
        int vc = v_col0_16 + 2 * np;
        if (np > 0) {
            asm volatile("" : "+r"(vc) : "f"(buf[(step - 1) & 1][0]), "f"(buf[(step - 1) & 1][7]));
        }
        uint32_t b0[2][4], b1[2][4];
        load_v_np(vc, b0, b1);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            uint4 const a0 = *reinterpret_cast<uint4 const*>(bcast + (m * 2 + 0) * 512 + lane * 16);
            uint4 const a1 = *reinterpret_cast<uint4 const*>(bcast + (m * 2 + 1) * 512 + lane * 16);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int const cur = step & 1;
                int const prv = cur ^ 1;
                int const mn = 2 * np + h;
                issue_k0(cur, a0, b0[h]);
                if (step > 0) {
                    add_buf(prv, prev_m, prev_mn);
                }
                issue_k1(cur, a1, b1[h]);
                prev_m = m; prev_mn = mn;
                ++step;
            }
        }
    }
    add_buf((step - 1) & 1, prev_m, prev_mn);
    }
#else
    assert(false && "QSA FP8 MMA requires PPU0015");
#endif
}

// Single-pass packed E4M3x4 conversion + packed f16x2 pair sum for fast tree row_sum.
CUTLASS_DEVICE uint32_t qsa_fp8_cvt_e4m3x4_f16sum(
    float a, float b, float c, float d, __half2 &pair_sum) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150 && defined(PPU_FP8_CVT_ENABLED)
    uint32_t packed, f16_lo, f16_hi;
    asm volatile(
        "{\n"
        ".reg .b16 lo, hi;\n"
        "ppu.cvt.rtte.satfinite.e4m3x2.f32 lo, %4, %3;\n"
        "ppu.cvt.rtte.satfinite.e4m3x2.f32 hi, %6, %5;\n"
        "ppu.cvt.rtte.f16x2.e4m3x2 %1, lo;\n"
        "ppu.cvt.rtte.f16x2.e4m3x2 %2, hi;\n"
        "ppu.mov.b32 %0, {lo, hi};\n"
        "}\n"
        : "=r"(packed), "=r"(f16_lo), "=r"(f16_hi)
        : "f"(a), "f"(b), "f"(c), "f"(d));
    pair_sum = __hadd2(reinterpret_cast<__half2 const&>(f16_lo),
                       reinterpret_cast<__half2 const&>(f16_hi));
    return packed;
#else
    cutlass::float_e4m3_t ea(a), eb(b), ec(c), ed(d);
    pair_sum = __floats2half2_rn(float(ea) + float(ec), float(eb) + float(ed));
    uint32_t b0 = reinterpret_cast<uint8_t const&>(ea);
    uint32_t b1 = reinterpret_cast<uint8_t const&>(eb);
    uint32_t b2 = reinterpret_cast<uint8_t const&>(ec);
    uint32_t b3 = reinterpret_cast<uint8_t const&>(ed);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

} // namespace flash
