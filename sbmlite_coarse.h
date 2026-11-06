#pragma once
#include "line2Dup.h"
// Separate coarse-only API: no changes to Detector, dispatch, pyramids or refinement.
namespace line2Dup { namespace LINE2DUP_ISA {
struct LiteCoarseTiming { double gradient=0, spread=0, response=0, similarity=0; };
class LiteCoarse {
public:
    void prepare(const cv::Mat& gray, float weak, int blur, int spreadSize, LiteCoarseTiming&);
    void score(const Template&, cv::Mat&, LiteCoarseTiming&) const;
    int scoreAt(const Template&, int x, int y) const;
private:
    cv::Size size;
    std::vector<cv::Mat> memories, gridMemories;
};
}}
