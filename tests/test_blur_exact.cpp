// Checks sbm_blur7.h's blurSym_u8 against cv::GaussianBlur(ks, ks, 0, 0, BORDER_REPLICATE) for CV_8U,
// pixel for pixel, at every kernel size it claims (3, 5, 7). Run it on the board as well as the Mac: the
// point of the header is the RVV path, and the board carries a different OpenCV (4.9 vs 4.11).
//
//   Mac:   c++ -O2 -std=gnu++17 -I../ -I$(brew --prefix opencv)/include/opencv4 test_blur_exact.cpp \
//            -L$(brew --prefix opencv)/lib -lopencv_core -lopencv_imgproc -o /tmp/blurx
//   Board: see notes - built in the SDK container against /w/ocv/inc49 + /w/ocv/lib49.
//
// Prints one line per (ks, size, pattern) and a final verdict. Exit status 1 on any mismatch.
#include "sbm_blur7.h"
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <cstdio>
#include <random>

int main() {
    const int sizes[][2] = {{160, 100}, {161, 7}, {16, 1}, {1, 16}, {640, 400}, {3, 3}};
    int bad = 0, checks = 0;
    std::mt19937 rng(12345);
    for (int ks : {3, 5, 7}) {
        if (!blurSymSupported(ks)) { std::printf("ks %d not claimed\n", ks); return 1; }
        for (auto& wh : sizes) {
            const int W = wh[0], H = wh[1];
            for (int pattern = 0; pattern < 3; pattern++) {
                cv::Mat src(H, W, CV_8U);
                for (int y = 0; y < H; y++)
                    for (int x = 0; x < W; x++)
                        src.at<uint8_t>(y, x) =
                            pattern == 0 ? (uint8_t)(rng() & 0xFF)                      // noise: every tap value
                          : pattern == 1 ? (uint8_t)(((x / 3 + y / 3) & 1) ? 255 : 0)   // hard edges: rounding ties
                                         : (uint8_t)255;                                // saturation: the clamp
                cv::Mat ref, mine, scalar;
                cv::GaussianBlur(src, ref, cv::Size(ks, ks), 0, 0, cv::BORDER_REPLICATE);
                blurSym_u8(src, mine, ks, false);
                blurSym_u8(src, scalar, ks, true);
                int dOcv = cv::countNonZero(ref != mine), dScalar = cv::countNonZero(mine != scalar);
                checks++;
                if (dOcv || dScalar) {
                    bad++;
                    std::printf("MISMATCH ks %d %dx%d pattern %d: vs opencv %d px, vs own scalar %d px\n",
                                ks, W, H, pattern, dOcv, dScalar);
                }
            }
        }
    }
    // Timing on the size sbm-lite actually blurs (a /8 1280x800 frame), for both paths.
    cv::Mat src(100, 160, CV_8U), dst;
    for (int y = 0; y < src.rows; y++) for (int x = 0; x < src.cols; x++) src.at<uint8_t>(y, x) = (uint8_t)(rng() & 0xFF);
    for (int ks : {3, 7}) {
        auto bench = [&](const char* what, void (*f)(const cv::Mat&, cv::Mat&, int)) {
            for (int i = 0; i < 20; i++) f(src, dst, ks);
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 200; i++) f(src, dst, ks);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 200;
            std::printf("  ks %d %-8s %.4f ms/frame (160x100)\n", ks, what, ms);
        };
        bench("own", [](const cv::Mat& s, cv::Mat& d, int k) { blurSym_u8(s, d, k, false); });
        bench("scalar", [](const cv::Mat& s, cv::Mat& d, int k) { blurSym_u8(s, d, k, true); });
        bench("opencv", [](const cv::Mat& s, cv::Mat& d, int k) {
            cv::GaussianBlur(s, d, cv::Size(k, k), 0, 0, cv::BORDER_REPLICATE); });
    }
    std::printf("%s: %d checks, %d mismatches\n", bad ? "FAIL" : "PASS", checks, bad);
    return bad ? 1 : 0;
}
