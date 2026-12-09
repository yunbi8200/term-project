#pragma once

#include <array>

// 프로젝트 전체에서 공유하는 설정값 (계획서 6번 "설정 예" 기준)
namespace cfg {

constexpr double kGravity = 9.8;        // 중력 가속도 [m/s^2]

constexpr double kFieldWidth = 20.0;    // 필드 가로 [m]
constexpr double kFieldHeight = 10.0;   // 필드 세로 [m]
constexpr double kTargetRadius = 0.3;   // 표적 반지름 [m]

constexpr double kWindMin = -2.0;       // 수평 외란 가속도 w 최솟값 [m/s^2]
constexpr double kWindMax = 2.0;        // 수평 외란 가속도 w 최댓값 [m/s^2]

constexpr double kSpeedMin = 2.0;       // 시험 투척 초기 속도 성분 최솟값 [m/s]
constexpr double kSpeedMax = 15.0;      // 시험 투척 초기 속도 성분 최댓값 [m/s]

constexpr double kTimeLimitMax = 3.0;   // 제한 시간 최댓값 [s]

// 수치적분 시간 간격 [s].
// sim_check 결과: dt = 2e-4에서 최대 오차 2.988 mm로 기준(3 mm)을 겨우 통과하므로,
// 여유를 두고 오차가 절반(1.494 mm)인 1e-4를 쓴다.
constexpr double kSimDt = 1e-4;

// 위 기준(표적 반지름의 1%) [m]
constexpr double kPositionTolerance = 0.01 * kTargetRadius;

// 시험 투척 데이터 (F2)
constexpr double kRecordInterval = 0.05;  // 궤적에서 위치를 기록하는 간격 [s]
constexpr double kTrainRatio = 0.6;       // 투척 단위 분리 비율: 학습
constexpr double kValidationRatio = 0.2;  //                     검증 (나머지는 평가)
constexpr int kNumThrows = 500;           // 한 데이터 세트의 시험 투척 수 (계획서: 10~500 실험의 최댓값)
constexpr unsigned kThrowSeed = 2026;     // 투척 조건·분리 난수 시드 (data/ CSV, 반복 실험 0번 시행)
constexpr unsigned kNoiseSeed = 7;        // 측정 잡음 난수 시드 (같은 용도)
constexpr std::array<double, 4> kNoiseSigmas = {0.0, 0.03, 0.1, 0.3};  // 측정 잡음 표준편차 [m]

}  // namespace cfg
