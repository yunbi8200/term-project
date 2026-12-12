// F2 시험 투척 데이터 생성기
//
// 랜덤 시험 투척 500번을 시뮬레이션해 LSM 학습용 CSV를 만든다.
// 같은 투척 결과에 측정 잡음 크기(sigma)만 바꿔 파일 4개를 저장하므로,
// 잡음 크기에 따른 학습 성능을 같은 조건에서 비교할 수 있다.
//
// 출력: data/throws_sigma0.csv, throws_sigma0.03.csv, throws_sigma0.1.csv, throws_sigma0.3.csv

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "config.h"
#include "console.h"
#include "dataset.h"

namespace {

void printSplitSummary(const std::vector<Sample>& samples) {
    for (Split split : {Split::Train, Split::Validation, Split::Test}) {
        const std::vector<Sample> part = selectSplit(samples, split);
        // 샘플은 투척 번호 순서로 들어 있으므로, 번호가 바뀔 때마다 투척 하나를 센다.
        int numThrows = 0;
        int lastId = -1;
        for (const Sample& s : part) {
            if (s.throwId != lastId) {
                ++numThrows;
                lastId = s.throwId;
            }
        }
        std::printf("  %-5s 투척 %3d개, 샘플 %6zu개\n", splitName(split), numThrows, part.size());
    }
}

void printRange(const char* name, const std::vector<double>& values) {
    double lo = values[0];
    double hi = values[0];
    for (double v : values) {
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    std::printf("  %-4s %8.3f ~ %8.3f\n", name, lo, hi);
}

// 실제로 더해진 잡음의 표준편차 (설정한 sigma와 비슷해야 정상)
double measuredNoiseStd(const std::vector<Sample>& samples) {
    double sumSq = 0.0;
    for (const Sample& s : samples) {
        sumSq += (s.xObs - s.xTrue) * (s.xObs - s.xTrue) + (s.yObs - s.yTrue) * (s.yObs - s.yTrue);
    }
    return std::sqrt(sumSq / (2.0 * static_cast<double>(samples.size())));
}

std::string sigmaFileName(double sigma) {
    char name[64];
    std::snprintf(name, sizeof(name), "throws_sigma%g.csv", sigma);
    return name;
}

}  // namespace

int main() {
    enableUtf8Console();
    const std::filesystem::path dataDir = "data";
    std::filesystem::create_directories(dataDir);

    const std::vector<Sample> base = generateThrowSamples(cfg::kNumThrows, cfg::kThrowSeed);

    std::printf("시험 투척 %d개, 기록 간격 %.2f s, 연습장(반경 %.0f m) 안 샘플 %zu개\n", cfg::kNumThrows,
                cfg::kRecordInterval, cfg::kPracticeRange, base.size());
    printSplitSummary(base);
    std::printf("값 범위\n");
    std::vector<double> t, x, y, w, v0x, v0y;
    for (const Sample& s : base) {
        t.push_back(s.t);
        x.push_back(s.xTrue);
        y.push_back(s.yTrue);
        w.push_back(s.w);
        v0x.push_back(s.v0x);
        v0y.push_back(s.v0y);
    }
    printRange("t", t);
    printRange("x", x);
    printRange("y", y);
    printRange("w", w);
    printRange("v0x", v0x);
    printRange("v0y", v0y);

    std::printf("\n측정 잡음별 파일 저장\n");
    for (double sigma : cfg::kNoiseSigmas) {
        std::vector<Sample> samples = base;
        addObservationNoise(samples, sigma, cfg::kNoiseSeed);

        const std::filesystem::path file = dataDir / sigmaFileName(sigma);
        if (!writeSamplesCsv(file.string(), samples)) {
            std::printf("  저장 실패: %s\n", file.string().c_str());
            return 1;
        }
        std::printf("  sigma = %-5g m → 실제 잡음 표준편차 %.4f m, %s\n", sigma, measuredNoiseStd(samples),
                    file.string().c_str());
    }
    return 0;
}
