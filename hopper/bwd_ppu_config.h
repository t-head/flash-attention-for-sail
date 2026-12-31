/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 ******************************************************************************/

#pragma once

// FA3_BWD192: PPU 1.5 (sm89) hd=192 backward on the dedicated 128 x 128 / 16-warp main loop
// (mainloop_bwd_h192.hpp, 256 KB smem, 1 CTA / CU). 0 = the generic mainloop kernel.
// Causal / non-causal, dense / varlen, MHA / GQA; local, softcap and deterministic keep the
// generic kernel. flash_api.cpp already computes kBlockM / kBlockN = 128 / 128 for this tile.
#ifndef FA3_BWD192
#define FA3_BWD192 1
#endif