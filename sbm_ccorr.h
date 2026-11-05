// TM_CCORR_NORMED for small 8U patches: R = sum T*I / sqrt(sum T^2 * sum I^2), direct.
#pragma once
#include <opencv2/core.hpp>
#include <vector>
#include <cmath>
#include <algorithm>
#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif
// window sums of I^2 for every result position, from a squared-integral of the image
static inline void ccorrWindowSq(const cv::Mat& img, int tw, int th, std::vector<uint32_t>& sq, int rw, int rh) {
    const int W = img.cols, H = img.rows;
    std::vector<uint32_t> I((size_t)(W + 1) * (H + 1), 0);
    for (int y = 0; y < H; y++) { const uint8_t* r = img.ptr<uint8_t>(y); uint32_t run = 0;
        for (int x = 0; x < W; x++) { run += (uint32_t)r[x] * r[x]; I[(size_t)(y + 1) * (W + 1) + x + 1] = I[(size_t)y * (W + 1) + x + 1] + run; } }
    sq.resize((size_t)rw * rh);
    for (int y = 0; y < rh; y++) for (int x = 0; x < rw; x++)
        sq[(size_t)y * rw + x] = I[(size_t)(y + th) * (W + 1) + x + tw] - I[(size_t)y * (W + 1) + x + tw] - I[(size_t)(y + th) * (W + 1) + x] + I[(size_t)y * (W + 1) + x];
}
static inline void ccorrFinish(const std::vector<uint32_t>& num, const std::vector<uint32_t>& sq, double tt, cv::Mat& result, int rw, int rh) {
    result.create(rh, rw, CV_32F);
    for (int y = 0; y < rh; y++) { float* o = result.ptr<float>(y);
        for (int x = 0; x < rw; x++) { const double den = std::sqrt(tt * (double)sq[(size_t)y * rw + x]); o[x] = den > 0 ? (float)std::min(1.0, num[(size_t)y * rw + x] / den) : 0.f; } }
}
static inline double ccorrTT(const cv::Mat& tpl) { double tt = 0; for (int r = 0; r < tpl.rows; r++) { const uint8_t* t = tpl.ptr<uint8_t>(r); for (int c = 0; c < tpl.cols; c++) tt += (double)t[c] * t[c]; } return tt; }

static inline void ccorrNormedScalar(const cv::Mat& img, const cv::Mat& tpl, cv::Mat& result) {
    const int tw = tpl.cols, th = tpl.rows, rw = img.cols - tw + 1, rh = img.rows - th + 1;
    std::vector<uint32_t> num((size_t)rw * rh), sq; ccorrWindowSq(img, tw, th, sq, rw, rh);
    for (int y = 0; y < rh; y++) for (int x = 0; x < rw; x++) {
        uint32_t s = 0;
        for (int r = 0; r < th; r++) { const uint8_t* t = tpl.ptr<uint8_t>(r); const uint8_t* i = img.ptr<uint8_t>(y + r) + x;
            for (int c = 0; c < tw; c++) s += (uint32_t)t[c] * i[c]; }
        num[(size_t)y * rw + x] = s;
    }
    ccorrFinish(num, sq, ccorrTT(tpl), result, rw, rh);
}
#if defined(__riscv_vector)
// lanes = template columns: per position and template row, one u8 x u8 -> u16 multiply of the row and a
// widening reduction into u32
static inline void ccorrNormedRvv(const cv::Mat& img, const cv::Mat& tpl, cv::Mat& result) {
    const int tw = tpl.cols, th = tpl.rows, rw = img.cols - tw + 1, rh = img.rows - th + 1;
    std::vector<uint32_t> num((size_t)rw * rh), sq; ccorrWindowSq(img, tw, th, sq, rw, rh);
    const size_t vl = vsetvl_e8m2(tw);
    for (int y = 0; y < rh; y++) for (int x = 0; x < rw; x++) {
        vuint32m1_t acc = vmv_v_x_u32m1(0, 4);
        for (int r = 0; r < th; r++) {
            vuint16m4_t p = vwmulu_vv_u16m4(vle8_v_u8m2(tpl.ptr<uint8_t>(r), vl), vle8_v_u8m2(img.ptr<uint8_t>(y + r) + x, vl), vl);
            acc = vwredsumu_vs_u16m4_u32m1(acc, p, acc, vl);
        }
        num[(size_t)y * rw + x] = vmv_x_s_u32m1_u32(acc);
    }
    ccorrFinish(num, sq, ccorrTT(tpl), result, rw, rh);
}
#endif
