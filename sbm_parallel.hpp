#pragma once
//
// sbm_parallel.hpp — the library's one parallel loop. An exception must never
// leave an OpenMP region: on a worker thread nothing catches it and the whole
// process dies (MSVC: unhandled 0xE06D7363 on a vcomp thread). sbm::parallel_for
// runs body(i) for i in [0, n) on the OpenMP team, keeps the first exception any
// iteration threw, and rethrows it on the calling thread after the region.
//
// Inside xInsp2 (SBM_USE_XI_PARALLEL, set by the plugin's build) it is
// xi::parallel_for (<xi/xi_parallel.hpp>), which also turns a hardware fault on
// a worker into a catchable xi::seh_exception. Standalone (bench, other hosts)
// it is the small version below: C++ exceptions only.
//
#include <atomic>
#include <exception>
#include <utility>

#ifdef SBM_USE_XI_PARALLEL
#include <xi/xi_parallel.hpp>
#elif defined(_OPENMP)
#include <omp.h>
#endif

namespace sbm {

template <class F>
void parallel_for(int n, F&& body) {
#ifdef SBM_USE_XI_PARALLEL
    xi::parallel_for(n, std::forward<F>(body));
#else
    if (n <= 0) return;
    std::atomic<bool> faulted{false};
    std::exception_ptr first;   // written only by the thread that set `faulted`
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for (int i = 0; i < n; ++i) {
        if (faulted.load(std::memory_order_relaxed)) continue;
        try {
            body(i);
        } catch (...) {
            if (!faulted.exchange(true)) first = std::current_exception();
        }
    }
    if (first) std::rethrow_exception(first);
#endif
}

}  // namespace sbm
