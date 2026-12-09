#include "stats.h"

#include <cmath>
#include <limits>

Stats summarize(const std::vector<double>& values) {
    double sum = 0.0;
    int n = 0;
    for (double v : values) {
        if (std::isnan(v)) continue;
        sum += v;
        ++n;
    }
    if (n == 0) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return {nan, nan, 0};
    }
    const double mean = sum / n;
    double sumSq = 0.0;
    for (double v : values)
        if (!std::isnan(v)) sumSq += (v - mean) * (v - mean);
    return {mean, n > 1 ? std::sqrt(sumSq / (n - 1)) : 0.0, n};
}
