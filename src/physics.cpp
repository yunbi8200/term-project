#include "physics.h"

#include <cmath>

#include "config.h"

std::vector<BallState> simulateEuler(const Launch& launch, double dt, double tEnd) {
    const long long steps = std::llround(tEnd / dt);

    std::vector<BallState> path;
    path.reserve(static_cast<size_t>(steps) + 1);

    BallState s{0.0, 0.0, 0.0, launch.v0x, launch.v0y};
    path.push_back(s);

    for (long long k = 1; k <= steps; ++k) {
        // 오일러 방법: 현재 속도로 위치를 먼저 옮기고, 그다음 가속도로 속도를 갱신한다.
        s.x += s.vx * dt;
        s.y += s.vy * dt;
        s.vx += launch.w * dt;
        s.vy -= cfg::kGravity * dt;
        // t += dt를 반복하면 반올림 오차가 쌓이므로 스텝 번호로 계산한다.
        s.t = static_cast<double>(k) * dt;
        path.push_back(s);

        if (s.y < 0.0) break;  // 땅에 닿음
    }
    return path;
}

BallState analyticState(const Launch& launch, double t) {
    BallState s;
    s.t = t;
    s.x = launch.v0x * t + 0.5 * launch.w * t * t;
    s.y = launch.v0y * t - 0.5 * cfg::kGravity * t * t;
    s.vx = launch.v0x + launch.w * t;
    s.vy = launch.v0y - cfg::kGravity * t;
    return s;
}
