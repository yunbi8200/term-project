// F1 검증 프로그램: 오일러 수치적분과 해석해를 비교해 dt별 위치 오차를 측정한다.
//
// 오일러 방법의 위치 오차는 이론적으로 정확히 (1/2)|a| t dt 이다 (a = (w, -g)).
//   v_k = v0 + a k dt 이므로 x_n = sum v_k dt = v0 t + a t^2/2 - a t dt/2
// 그래서 측정 오차와 이론 오차를 나란히 출력해 구현이 맞는지 확인한다.
//
// 출력: results/dt_error.csv, results/sample_trajectory.csv

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

#include "config.h"
#include "physics.h"

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>  // 콘솔에 한글(UTF-8)을 출력하기 위해 사용
#endif

namespace {

constexpr int kNumLaunches = 200;      // 오차를 잴 랜덤 투척 수
constexpr unsigned kRandomSeed = 42;   // 재현을 위해 고정

struct ErrorStats {
    double maxError;        // 전체 투척 중 가장 큰 위치 오차 [m]
    double meanMaxError;    // 투척별 최대 오차의 평균 [m]
    double theoryMaxError;  // 이론식 (1/2)|a| t dt 로 계산한 최대 오차 [m]
};

std::vector<Launch> makeRandomLaunches(int count, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> speed(cfg::kSpeedMin, cfg::kSpeedMax);
    std::uniform_real_distribution<double> wind(cfg::kWindMin, cfg::kWindMax);

    std::vector<Launch> launches;
    launches.reserve(count);
    for (int i = 0; i < count; ++i) {
        Launch launch;
        launch.v0x = speed(rng);
        launch.v0y = speed(rng);
        launch.w = wind(rng);
        launches.push_back(launch);
    }
    return launches;
}

// 한 투척의 수치 궤적과 해석해 사이 최대 위치 오차 [m]
double maxPositionError(const Launch& launch, const std::vector<BallState>& path) {
    double worst = 0.0;
    for (const BallState& s : path) {
        const BallState exact = analyticState(launch, s.t);
        worst = std::max(worst, std::hypot(s.x - exact.x, s.y - exact.y));
    }
    return worst;
}

ErrorStats measureErrors(const std::vector<Launch>& launches, double dt) {
    ErrorStats stats{0.0, 0.0, 0.0};
    for (const Launch& launch : launches) {
        const std::vector<BallState> path = simulateEuler(launch, dt, cfg::kTimeLimitMax);
        const double err = maxPositionError(launch, path);

        const double accel = std::hypot(launch.w, cfg::kGravity);
        const double theory = 0.5 * accel * path.back().t * dt;

        stats.maxError = std::max(stats.maxError, err);
        stats.meanMaxError += err;
        stats.theoryMaxError = std::max(stats.theoryMaxError, theory);
    }
    stats.meanMaxError /= static_cast<double>(launches.size());
    return stats;
}

void writeSampleTrajectory(const std::filesystem::path& file, const Launch& launch, double dt) {
    std::ofstream out(file);
    out << "t,x,y,x_exact,y_exact\n";
    const std::vector<BallState> path = simulateEuler(launch, dt, cfg::kTimeLimitMax);
    const int recordEvery = std::max(1, static_cast<int>(std::lround(0.01 / dt)));  // 0.01 s마다 기록
    for (size_t i = 0; i < path.size(); i += recordEvery) {
        const BallState& s = path[i];
        const BallState exact = analyticState(launch, s.t);
        out << s.t << ',' << s.x << ',' << s.y << ',' << exact.x << ',' << exact.y << '\n';
    }
}

}  // namespace

int main() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    const std::filesystem::path resultsDir = "results";
    std::filesystem::create_directories(resultsDir);

    const std::vector<double> dts = {1e-2, 5e-3, 2e-3, 1e-3, 5e-4, 2e-4, 1e-4, 5e-5};
    const std::vector<Launch> launches = makeRandomLaunches(kNumLaunches, kRandomSeed);

    std::ofstream csv(resultsDir / "dt_error.csv");
    csv << "dt,max_error_m,mean_max_error_m,theory_max_error_m\n";

    std::printf("기준: 위치 오차 <= %.4f m (표적 반지름의 1%%), 랜덤 투척 %d개\n\n",
                cfg::kPositionTolerance, kNumLaunches);
    std::printf("%10s %16s %16s %16s %6s\n", "dt [s]", "최대 오차 [m]", "평균 오차 [m]", "이론 최대 [m]", "통과");

    double chosenDt = 0.0;  // 기준을 만족하는 가장 큰 dt
    for (double dt : dts) {
        const ErrorStats stats = measureErrors(launches, dt);
        const bool pass = stats.maxError <= cfg::kPositionTolerance;
        if (pass && dt > chosenDt) chosenDt = dt;

        csv << dt << ',' << stats.maxError << ',' << stats.meanMaxError << ',' << stats.theoryMaxError << '\n';
        std::printf("%10.0e %16.6f %16.6f %16.6f %6s\n", dt, stats.maxError, stats.meanMaxError,
                    stats.theoryMaxError, pass ? "O" : "X");
    }

    if (chosenDt > 0.0) {
        std::printf("\n기준을 만족하는 가장 큰 dt = %.0e s\n", chosenDt);
    } else {
        std::printf("\n시험한 dt 중 기준을 만족하는 값이 없습니다.\n");
    }

    // 궤적 그래프용 예시 투척 (설정한 kSimDt로 계산)
    const Launch sample{8.0, 9.5, 0.7};
    writeSampleTrajectory(resultsDir / "sample_trajectory.csv", sample, cfg::kSimDt);
    std::printf("결과 저장: results/dt_error.csv, results/sample_trajectory.csv\n");
    return 0;
}
