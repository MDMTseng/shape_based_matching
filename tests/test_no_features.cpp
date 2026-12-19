// A template with too few edge features (low contrast, or a part too small
// for the match_scale pyramid) is refused at addModel, and match() never
// crashes on it: it finds nothing instead.

#include "shape_matcher.h"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); g_fail++; } } while(0)

static const int kBg = 45;

// A rounded plate with a notch, `step` grey levels above the background.
static cv::Mat plate(int w, int h, int size, int step) {
    cv::Mat m(h, w, CV_8U, cv::Scalar(kBg));
    const cv::Point c(w / 2, h / 2);
    const int hw = size / 2, hh = size * 3 / 8;
    cv::rectangle(m, cv::Rect(c.x - hw, c.y - hh, 2 * hw, 2 * hh), cv::Scalar(kBg + step), cv::FILLED);
    cv::rectangle(m, cv::Rect(c.x + hw / 2, c.y - hh, hw / 4, hh / 3), cv::Scalar(kBg), cv::FILLED);
    cv::circle(m, cv::Point(c.x - hw / 2, c.y), size / 10, cv::Scalar(kBg), cv::FILLED);
    cv::GaussianBlur(m, m, cv::Size(0, 0), 0.8);
    return m;
}

int main() {
    // Defaults: extraction weak 50 / strong 80 via the image overload.
    const int W = 640, H = 480;
    {   // Low contrast: a 40-grey step has too few strong edges.
        sbm::MatchConfig mc; mc.refine = sbm::RefineMode::ROI;
        sbm::ShapeMatcher m(mc);
        cv::Mat scene = plate(W, H, 300, 40);
        cv::Mat templ = scene(cv::Rect(W / 2 - 170, H / 2 - 130, 340, 260)).clone();
        CHECK(!sbm::hasFeatures(sbm::extractFeatures(templ, cv::Mat(), 128, mc.T_levels,
                                                     mc.weak_threshold, mc.strong_threshold)),
              "low contrast: extractFeatures returns no levels");
        const int n = m.addModel("low", templ);
        CHECK(n == sbm::kAddModelNoFeatures, "low contrast: addModel refuses with kAddModelNoFeatures");
        CHECK(m.numModels() == 0, "low contrast: no model added");
        CHECK(m.match(scene).empty(), "low contrast: match finds nothing, no crash");
    }
    {   // Empty FeatureSet straight into addModel.
        sbm::ShapeMatcher m;
        CHECK(m.addModel("empty", sbm::FeatureSet{}) == sbm::kAddModelNoFeatures,
              "empty FeatureSet: refused");
        CHECK(m.match(plate(W, H, 200, 145)).empty(), "empty FeatureSet: match finds nothing");
    }
    {   // Small part at match_scale 0.5: the re-extraction at half size finds
        // too few features; the full-res features are scaled instead.
        sbm::MatchConfig mc; mc.match_scale = 0.5f; mc.refine = sbm::RefineMode::ROI;
        mc.max_results = 1;
        sbm::ShapeMatcher m(mc);
        cv::Mat scene = plate(W, H, 40, 145);
        cv::Mat templ = scene(cv::Rect(W / 2 - 32, H / 2 - 26, 64, 52)).clone();
        const int n = m.addModel("small", templ);
        CHECK(n > 0, "small part: model added");
        auto r = m.match(scene);   // must not crash
        CHECK(r.size() <= 1, "small part: at most one result");
    }
    if (g_fail == 0) printf("test_no_features: PASS\n");
    return g_fail ? 1 : 0;
}
