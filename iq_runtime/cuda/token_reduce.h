#pragma once
#include <cfloat>
#include <climits>
#include <cmath>

#ifdef __CUDACC__
#define IQ_HD __host__ __device__
#else
#define IQ_HD
#endif

// A partial represents a max-shifted exponential sum and the lowest argmax
// index. Keeping the max alongside the sum avoids overflow and cancellation.
struct alignas(16) IQPartial {
    float maximum;
    float sum;
    int index;
    int finite;
};
static_assert(sizeof(IQPartial) == 16, "unexpected partial layout");

IQ_HD inline IQPartial iq_identity() {
    return {-FLT_MAX, 0.0f, INT_MAX, 1};
}

IQ_HD inline IQPartial iq_element(float x, int index) {
#ifdef __CUDA_ARCH__
    bool finite = isfinite(x);
#else
    bool finite = std::isfinite(x);
#endif
    return {finite ? x : -FLT_MAX, finite ? 1.0f : 0.0f,
            finite ? index : INT_MAX, static_cast<int>(finite)};
}

IQ_HD inline IQPartial iq_merge(IQPartial a, IQPartial b) {
    const bool a_wins = a.maximum > b.maximum ||
                        (a.maximum == b.maximum && a.index < b.index);
    const IQPartial high = a_wins ? a : b;
    const IQPartial low = a_wins ? b : a;
    // Only one exponential is needed: the winning partial already uses
    // the combined maximum. Empty partials have zero contribution.
    return {high.maximum,
            high.sum + low.sum * expf(low.maximum - high.maximum),
            high.index, a.finite & b.finite};
}
#undef IQ_HD
