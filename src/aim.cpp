#include "aim.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

#include "config.h"

namespace {

constexpr double kPi = 3.14159265358979323846;

// 선분 a-b 위에서 점 p와 가장 가까운 거리의 제곱
// (매 스텝 호출되므로 제곱근을 피하고, 비교도 제곱끼리 한다)
double segmentPointDistanceSq(double ax, double ay, double bx, double by, double px, double py) {
    const double dx = bx - ax;
    const double dy = by - ay;
    const double len2 = dx * dx + dy * dy;
    double u = len2 > 0.0 ? ((px - ax) * dx + (py - ay) * dy) / len2 : 0.0;
    u = std::clamp(u, 0.0, 1.0);
    const double ex = ax + u * dx - px;
    const double ey = ay + u * dy - py;
    return ex * ex + ey * ey;
}

}  // namespace

std::vector<Target> generateTargets(int n, double distMin, double distMax, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(distMin, distMax);
    std::uniform_real_distribution<double> angleDeg(cfg::kTargetAngleMinDeg, cfg::kTargetAngleMaxDeg);
    std::uniform_real_distribution<double> wind(cfg::kWindMin, cfg::kWindMax);
    std::uniform_real_distribution<double> limit(cfg::kTimeLimitMin, cfg::kTimeLimitMax);

    std::vector<Target> targets;
    for (int i = 0; i < n; ++i) {
        const double d = dist(rng);
        const double a = angleDeg(rng) * kPi / 180.0;
        const double w = wind(rng);
        targets.push_back({d * std::cos(a), d * std::sin(a), w, limit(rng)});
    }
    return targets;
}

std::vector<Target> observeTargets(const std::vector<Target>& targets, double sigma, unsigned seed) {
    std::vector<Target> observed = targets;
    if (sigma <= 0.0) return observed;
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0.0, sigma);
    for (Target& t : observed) {
        t.x += noise(rng);
        t.y += noise(rng);
    }
    return observed;
}

Eigen::Vector2d formulaVelocity(double x, double y, double w, double t) {
    return {x / t - 0.5 * w * t, y / t + 0.5 * cfg::kGravity * t};
}

double launchEnergy(double v0x, double v0y) { return 0.5 * (v0x * v0x + v0y * v0y); }

AimChoice chooseMinEnergyLaunch(const VelocityPredictor& predict, const Target& observed) {
    AimChoice best{0.0, {0.0, 0.0, observed.w}, std::numeric_limits<double>::infinity()};
    // t를 더해 가지 않고 후보 번호로 계산해 반올림 오차가 쌓이지 않게 한다.
    const int numCandidates =
        static_cast<int>(std::floor((observed.timeLimit - cfg::kAimTimeMin) / cfg::kAimTimeStep + 1e-9)) + 1;
    for (int k = 0; k < numCandidates; ++k) {
        const double t = cfg::kAimTimeMin + k * cfg::kAimTimeStep;
        const Eigen::Vector2d v = predict(observed.x, observed.y, observed.w, t);
        const double e = launchEnergy(v.x(), v.y());
        if (e < best.energy) best = {t, {v.x(), v.y(), observed.w}, e};
    }
    return best;
}

ShotResult simulateShot(const Launch& launch, const Target& target) {
    // 시각 k·dt가 제한 시간을 넘지 않는 스텝까지만 계산한다.
    const long long steps = static_cast<long long>(std::floor(target.timeLimit / cfg::kSimDt + 1e-9));
    BallState s{0.0, 0.0, 0.0, launch.v0x, launch.v0y};
    const double radiusSq = cfg::kTargetRadius * cfg::kTargetRadius;
    double closestSq = target.x * target.x + target.y * target.y;

    double closestTime = 0.0;

    for (long long k = 1; k <= steps; ++k) {
        const BallState prev = s;
        eulerStep(s, launch.w, cfg::kSimDt);
        const double d2 = segmentPointDistanceSq(prev.x, prev.y, s.x, s.y, target.x, target.y);
        if (d2 < closestSq) {
            closestSq = d2;
            closestTime = static_cast<double>(k) * cfg::kSimDt;
        }
        if (closestSq <= radiusSq) return {true, std::sqrt(closestSq), closestTime};
        if (s.y < 0.0) break;  // 땅에 닿음
    }
    return {false, std::sqrt(closestSq), closestTime};
}

ReferenceSolution referenceSolution(const Target& target) {
    // 도착 시간 t에 표적 중심 (x, y)로 보내는 초기 속도는 formulaVelocity이고, 그 에너지를 정리하면
    //   2E(t) = R^2 / t^2 + A^2 t^2 / 4 + (g y - w x),   R = |(x, y)|,  A = |(w, g)|
    // t에 대해 아래로 볼록하므로 미분 = 0인 t* = sqrt(2R / A)에서 최소다.
    // 제한 시간이 t*보다 짧으면 E가 줄어드는 구간의 끝인 제한 시간이 최적이다.
    const double r = std::hypot(target.x, target.y);
    const double a = std::hypot(target.w, cfg::kGravity);
    const double t = std::min(std::sqrt(2.0 * r / a), target.timeLimit);
    const Eigen::Vector2d v = formulaVelocity(target.x, target.y, target.w, t);
    return {t, launchEnergy(v.x(), v.y())};
}
