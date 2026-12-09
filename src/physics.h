#pragma once

#include <vector>

// 공 하나의 순간 상태
struct BallState {
    double t;       // 던진 뒤 경과 시간 [s]
    double x, y;    // 위치 [m] (발사점 (0,0), 위쪽이 +y)
    double vx, vy;  // 속도 [m/s]
};

// 한 번의 투척 조건
struct Launch {
    double v0x, v0y;  // 초기 속도 [m/s]
    double w;         // 수평 외란 가속도 [m/s^2] (게임 규칙으로 정의한 값, 실제 바람 아님)
};

// 오일러 방법으로 궤적을 계산한다.
// 공이 땅(y < 0)에 닿거나 tEnd에 도달하면 멈춘다. 반환값의 첫 원소는 t = 0 상태다.
std::vector<BallState> simulateEuler(const Launch& launch, double dt, double tEnd);

// 해석해: 같은 투척 조건에서 시각 t의 정확한 상태
//   x(t) = v0x t + w t^2 / 2,   y(t) = v0y t - g t^2 / 2
BallState analyticState(const Launch& launch, double t);
