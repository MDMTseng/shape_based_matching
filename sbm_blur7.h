// cv::GaussianBlur(src, dst, Size(k,k), 0, 0, BORDER_REPLICATE) for CV_8U, k in {3,5,7}, reproduced
// bit-exactly. With sigma 0 and k <= 7 OpenCV takes its small_gaussian_tab, and the 8U path is bit-exact
// fixed point: the table is scaled by 256 (3: {64,128,64}, 5: {16,64,96,64,16}, 7: {8,28,56,72,56,28,8},
// each summing to 256 exactly, so there is no normalisation residue), the row pass accumulates in 1/256
// units, the column pass in 1/65536, and the result is rounded once at the end. Checked pixel for pixel
// against OpenCV 4.11 (Mac) and the board's 4.9.
//
// Why this exists: OpenCV has no RVV for it, and its generic 8U fixed-point filter is the slowest thing
// left in sbm-lite's per-frame path - 73 ms for 640x400 on a C906 at k=7, and still 0.69 ms of a 1.05 ms
// gradient stage at k=3 on a 160x100 /8 frame, which is 43 ns for a pixel that costs 9 multiply-adds.
#pragma once
#include <opencv2/core.hpp>
#include <vector>
#include <algorithm>
#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif
// true for the kernel sizes blurSym_u8 reproduces; anything else must go to OpenCV.
static inline bool blurSymSupported(int ks) { return ks == 3 || ks == 5 || ks == 7; }
static inline void blurSym_u8(const cv::Mat& src, cv::Mat& dst, int ks, bool forceScalar = false) {
    static const uint16_t TAB3[3] = {64, 128, 64};
    static const uint16_t TAB5[5] = {16, 64, 96, 64, 16};
    static const uint16_t TAB7[7] = {8, 28, 56, 72, 56, 28, 8};
    const uint16_t* C = ks == 3 ? TAB3 : ks == 5 ? TAB5 : TAB7;
    const int hw = ks / 2;                      // taps each side of centre
    const int W = src.cols, H = src.rows;
    dst.create(H, W, CV_8U);
    // Scratch is kept per thread rather than built per call: at the /8 frame size this is only 32 KB,
    // but std::vector would malloc it and zero it every frame, and on a C906 with no L2 that memset
    // alone was a third of the kernel (0.38 -> 0.25 ms). resize never shrinks, so a big frame once
    // does not make the next small one re-allocate.
    static thread_local std::vector<uint16_t> hrows;
    static thread_local std::vector<uint8_t> pad;
    if (hrows.size() < (size_t)H * W) hrows.resize((size_t)H * W);
    if (pad.size() < (size_t)W + 2 * hw) pad.resize((size_t)W + 2 * hw);
    for (int y = 0; y < H; y++) {
        const uint8_t* s = src.ptr<uint8_t>(y);
        for (int i = 0; i < hw; i++) { pad[i] = s[0]; pad[W + hw + i] = s[W - 1]; }   // BORDER_REPLICATE
        std::copy(s, s + W, pad.begin() + hw);
        uint16_t* h = &hrows[(size_t)y * W];
        int x = 0;
        // Row pass stays in uint16: 255 * 256 = 65280, so the 1/256-unit sum can never overflow.
#if defined(__riscv_vector)
        if (!forceScalar)
            for (; x < W;) {
                const size_t vl = vsetvl_e8m2(W - x);
                const uint8_t* p = pad.data() + x;
                vuint16m4_t a = vwmulu_vx_u16m4(vle8_v_u8m2(p + hw, vl), C[hw], vl);
                for (int j = 0; j < hw; j++)
                    a = vmacc_vx_u16m4(a, C[j], vwaddu_vv_u16m4(vle8_v_u8m2(p + j, vl), vle8_v_u8m2(p + ks - 1 - j, vl), vl), vl);
                vse16_v_u16m4(h + x, a, vl);
                x += (int)vl;
            }
#endif
        for (; x < W; x++) {
            const uint8_t* p = pad.data() + x;
            unsigned v = (unsigned)C[hw] * p[hw];
            for (int j = 0; j < hw; j++) v += (unsigned)C[j] * (p[j] + p[ks - 1 - j]);
            h[x] = (uint16_t)v;
        }
    }
    for (int y = 0; y < H; y++) {
        const uint16_t* r[7];
        for (int j = 0; j < ks; j++) r[j] = &hrows[(size_t)std::min(std::max(y + j - hw, 0), H - 1) * W];
        uint8_t* d = dst.ptr<uint8_t>(y);
        int x = 0;
#if defined(__riscv_vector)
        if (!forceScalar)
            for (; x < W;) {
                const size_t vl = vsetvl_e16m2(W - x);
                vuint32m4_t a = vwmulu_vx_u32m4(vle16_v_u16m2(r[hw] + x, vl), C[hw], vl);
                for (int j = 0; j < hw; j++)
                    a = vmacc_vx_u32m4(a, C[j], vwaddu_vv_u32m4(vle16_v_u16m2(r[j] + x, vl), vle16_v_u16m2(r[ks - 1 - j] + x, vl), vl), vl);
                vuint16m2_t n16 = vnsrl_wx_u16m2(vadd_vx_u32m4(a, 32768, vl), 16, vl);
                vse8_v_u8m1(d + x, vnsrl_wx_u8m1(n16, 0, vl), vl);
                x += (int)vl;
            }
#endif
        for (; x < W; x++) {
            uint32_t v = (uint32_t)C[hw] * r[hw][x];
            for (int j = 0; j < hw; j++) v += (uint32_t)C[j] * ((uint32_t)r[j][x] + r[ks - 1 - j][x]);
            d[x] = (uint8_t)std::min<uint32_t>((v + 32768) >> 16, 255);
        }
    }
}
static inline void blur7_u8(const cv::Mat& src, cv::Mat& dst, bool forceScalar = false) {
    blurSym_u8(src, dst, 7, forceScalar);
}
