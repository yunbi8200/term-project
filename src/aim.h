#pragma once

#include <functional>
#include <vector>

#include <Eigen/Dense>

#include "physics.h"

// 조준 문제 하나: 표적 위치, 외란, 제한 시간
struct Target {
    double x, y;       // 표적 중심 [m]
    double w;          // 수평 외란 가속도 [m/s^2] (조준기에 알려 준다)
    double timeLimit;  // 제한 시간 [s]
};

// 표적 n개를 무작위로 만든다. 발사점에서 거리 distMin~distMax [m], 방향은 config의 각도 범위,
// 외란과 제한 시간도 config 범위에서 고른다.
std::vector<Target> generateTargets(int n, double distMin, double distMax, unsigned seed);

// 카메라로 관측한 표적: 위치에 평균 0, 표준편차 sigma [m]인 정규분포 잡음을 더한다.
std::vector<Target> observeTargets(const std::vector<Target>& targets, double sigma, unsigned seed);

// 조준기가 쓰는 예측: 공을 (x, y)에 t초 만에 보내기 위한 초기 속도 [m/s]
using VelocityPredictor = std::function<Eigen::Vector2d(double x, double y, double w, double t)>;

// 물리 공식으로 계산한 정확한 초기 속도: v0x = x/t - w t/2,  v0y = y/t + g t/2
Eigen::Vector2d formulaVelocity(double x, double y, double w, double t);

// 단위 질량당 초기 운동 에너지 |v0|^2 / 2 [J/kg]
double launchEnergy(double v0x, double v0y);

struct AimChoice {
    double t;       // 고른 도착 시간 [s]
    Launch launch;  // 그 t에서 예측한 초기 속도
    double energy;  // [J/kg]
};

// F4 최소 에너지 발사 선택: 도착 시간 후보 t = 0.1, 0.11, ..., 제한 시간마다 초기 속도를 예측하고
// 에너지가 가장 작은 후보를 고른다. target의 위치는 조준기가 관측한 위치를 넣는다.
AimChoice chooseMinEnergyLaunch(const VelocityPredictor& predict, const Target& observed);

struct ShotResult {
    bool hit;        // 제한 시간 안에 표적 원(반지름 kTargetRadius)에 들어갔는지
    double closest;  // 표적 중심과 가장 가까웠던 거리 [m]
    double time;     // 명중한 시각, 빗나갔으면 가장 가까웠던 시각 [s]
};

// F5 성공 판정: 발사를 시뮬레이터로 다시 실행한다. 이웃한 두 프레임을 잇는 선분과 표적 중심의 거리로
// 판정하므로, 한 스텝 사이에 표적을 지나쳐도 놓치지 않는다. target은 실제 표적을 넣는다.
ShotResult simulateShot(const Launch& launch, const Target& target);

// 기준 해: 실제 표적 중심에 제한 시간 안에 도달하는 발사 중 에너지가 가장 작은 것 (해석적 계산, 채점용)
struct ReferenceSolution {
    double t;       // 도착 시간 [s]
    double energy;  // [J/kg]
};
ReferenceSolution referenceSolution(const Target& target);
