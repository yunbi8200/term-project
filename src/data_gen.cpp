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
#include "dataset.h"

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>  // 콘솔에 한글(UTF-8)을 출력하기 위해 사용
#endif

namespace {

constexpr int kNumThrows = 500;        // 계획서: 투척 수 10~500 실험의 최댓값
constexpr unsigned kThrowSeed = 2026;  // 투척 조건 난수 시드 (재현용)
constexpr unsigned kNoiseSeed = 7;     // 측정 잡음 난수 시드 (재현용)
const std::vector<double> kSigmas = {0.0, 0.03, 0.1, 0.3};  // 측정 잡음 표준편차 [m]

void printSplitSummary(const std::vector<Sample>& samples) {
    for (Split split : {Split::Train, Split::Validation, Split::Test}) {
        const std::vector<Sample> part = selectSplit(samples, split);
        std::vector<int> ids;
        for (const Sample& s : part) ids.push_back(s.throwId);
        std::sort(ids.begin(), ids.end());
        const auto numThrows = std::unique(ids.begin(), ids.end()) - ids.begin();
        std::printf("  %-5s 투척 %3d개, 샘플 %6zu개\n", splitName(split), static_cast<int>(numThrows), part.size());
    }
}

void printRange(const char* name, const std::vector<Sample>& samples, double Sample::*field) {
    const auto [lo, hi] = std::minmax_element(samples.begin(), samples.end(),
                                              [field](const Sample& a, const Sample& b) { return a.*field < b.*field; });
    std::printf("  %-4s %8.3f ~ %8.3f\n", name, (*lo).*field, (*hi).*field);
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
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    const std::filesystem::path dataDir = "data";
    std::filesystem::create_directories(dataDir);

    const std::vector<Sample> base = generateThrowSamples(kNumThrows, kThrowSeed);

    std::printf("시험 투척 %d개, 기록 간격 %.2f s, 필드 안 샘플 %zu개\n", kNumThrows, cfg::kRecordInterval, base.size());
    printSplitSummary(base);
    std::printf("값 범위\n");
    printRange("t", base, &Sample::t);
    printRange("x", base, &Sample::xTrue);
    printRange("y", base, &Sample::yTrue);
    printRange("w", base, &Sample::w);
    printRange("v0x", base, &Sample::v0x);
    printRange("v0y", base, &Sample::v0y);

    std::printf("\n측정 잡음별 파일 저장\n");
    for (double sigma : kSigmas) {
        std::vector<Sample> samples = base;
        addObservationNoise(samples, sigma, kNoiseSeed);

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
