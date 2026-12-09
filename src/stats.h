#pragma once

#include <vector>

// 반복 실험 결과의 평균과 표준편차
struct Stats {
    double mean;
    double std;  // 표본 표준편차 (n-1로 나눔). 값이 1개면 0
    int count;   // 집계에 쓴 값의 개수 (NaN은 제외)
};

// NaN(해당 시행에 값이 없음)은 빼고 계산한다. 남는 값이 없으면 mean, std 모두 NaN.
Stats summarize(const std::vector<double>& values);
