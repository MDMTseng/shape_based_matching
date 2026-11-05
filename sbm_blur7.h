// cv::GaussianBlur(src, dst, Size(7,7), 0, 0, BORDER_REPLICATE) for CV_8U, reproduced bit-exactly:
// OpenCV's fixed table for ksize 7 is {8,28,56,72,56,28,8}/256 and its 8U path is bit-exact fixed point
// (row pass in 1/256 units, column pass in 1/65536, rounded once). Checked pixel for pixel against
// OpenCV 4.11 (Mac) and the board's 4.9.
#pragma once
#include <opencv2/core.hpp>
#include <vector>
#include <algorithm>
#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif
static inline void blur7_u8(const cv::Mat& src, cv::Mat& dst, bool forceScalar = false) {
    const int W = src.cols, H = src.rows;
    dst.create(H, W, CV_8U);
    std::vector<uint16_t> hrows((size_t)H * W);
    std::vector<uint8_t> pad(W + 6);
    for (int y = 0; y < H; y++) {
        const uint8_t* s = src.ptr<uint8_t>(y);
        pad[0] = pad[1] = pad[2] = s[0]; std::copy(s, s + W, pad.begin() + 3); pad[W + 3] = pad[W + 4] = pad[W + 5] = s[W - 1];
        uint16_t* h = &hrows[(size_t)y * W];
        int x = 0;
#if defined(__riscv_vector)
        if (!forceScalar)
            for (; x < W;) {
                const size_t vl = vsetvl_e8m2(W - x);
                const uint8_t* p = pad.data() + x;
                vuint16m4_t a = vwmulu_vx_u16m4(vle8_v_u8m2(p + 3, vl), 72, vl);
                a = vmacc_vx_u16m4(a, 8, vwaddu_vv_u16m4(vle8_v_u8m2(p, vl), vle8_v_u8m2(p + 6, vl), vl), vl);
                a = vmacc_vx_u16m4(a, 28, vwaddu_vv_u16m4(vle8_v_u8m2(p + 1, vl), vle8_v_u8m2(p + 5, vl), vl), vl);
                a = vmacc_vx_u16m4(a, 56, vwaddu_vv_u16m4(vle8_v_u8m2(p + 2, vl), vle8_v_u8m2(p + 4, vl), vl), vl);
                vse16_v_u16m4(h + x, a, vl);
                x += (int)vl;
            }
#endif
        for (; x < W; x++) {
            const uint8_t* p = pad.data() + x;
            h[x] = (uint16_t)(8 * (p[0] + p[6]) + 28 * (p[1] + p[5]) + 56 * (p[2] + p[4]) + 72 * p[3]);
        }
    }
    for (int y = 0; y < H; y++) {
        const uint16_t* r[7];
        for (int j = 0; j < 7; j++) r[j] = &hrows[(size_t)std::min(std::max(y + j - 3, 0), H - 1) * W];
        uint8_t* d = dst.ptr<uint8_t>(y);
        int x = 0;
#if defined(__riscv_vector)
        if (!forceScalar)
            for (; x < W;) {
                const size_t vl = vsetvl_e16m2(W - x);
                vuint32m4_t a = vwmulu_vx_u32m4(vle16_v_u16m2(r[3] + x, vl), 72, vl);
                a = vmacc_vx_u32m4(a, 8, vwaddu_vv_u32m4(vle16_v_u16m2(r[0] + x, vl), vle16_v_u16m2(r[6] + x, vl), vl), vl);
                a = vmacc_vx_u32m4(a, 28, vwaddu_vv_u32m4(vle16_v_u16m2(r[1] + x, vl), vle16_v_u16m2(r[5] + x, vl), vl), vl);
                a = vmacc_vx_u32m4(a, 56, vwaddu_vv_u32m4(vle16_v_u16m2(r[2] + x, vl), vle16_v_u16m2(r[4] + x, vl), vl), vl);
                vuint16m2_t n16 = vnsrl_wx_u16m2(vadd_vx_u32m4(a, 32768, vl), 16, vl);
                vse8_v_u8m1(d + x, vnsrl_wx_u8m1(n16, 0, vl), vl);
                x += (int)vl;
            }
#endif
        for (; x < W; x++) {
            const uint32_t v = 8u * (r[0][x] + r[6][x]) + 28u * (r[1][x] + r[5][x]) + 56u * (r[2][x] + r[4][x]) + 72u * r[3][x];
            d[x] = (uint8_t)std::min<uint32_t>((v + 32768) >> 16, 255);
        }
    }
}
