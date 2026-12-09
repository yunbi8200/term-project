#pragma once

#include <string>
#include <vector>

#include <Eigen/Dense>

#include "dataset.h"

// LSM에 넣을 재료(특징)의 종류
enum class FeatureSet {
    Poly1,        // x, y, w, t 의 1차 다항식 (상수 포함 5개)
    Poly2,        // 2차까지 모든 곱 (15개)
    Poly3,        // 3차까지 모든 곱 (35개)
    MotionEquation,  // 운동방정식 기반 특징: 1, x/t, y/t, t, w*t (5개)
};

// 비교 실험에 쓰는 모델 목록 (출력·CSV의 순서)
inline const std::vector<FeatureSet> kAllFeatureSets = {FeatureSet::Poly1, FeatureSet::Poly2, FeatureSet::Poly3,
                                                        FeatureSet::MotionEquation};

// 최소제곱 해를 구하는 방법
enum class Solver {
    QR,              // Eigen 열 피벗 QR 분해 (기본값, 수치적으로 안정)
    NormalEquation,  // 정규방정식 (A^T A) c = A^T b 를 직접 풀기
};

const char* featureSetName(FeatureSet set);

// 입력 한 점 (x, y, w, t)의 특징 벡터
Eigen::RowVectorXd makeFeatures(FeatureSet set, double x, double y, double w, double t);

// 샘플들의 특징 행렬 A (샘플 수 × 특징 수). 위치는 관측값(xObs, yObs)을 쓴다.
Eigen::MatrixXd buildFeatureMatrix(FeatureSet set, const std::vector<Sample>& samples);

// 학습된 LSM 모델: 초기 속도 (v0x, v0y) = 특징 벡터 × coef
struct LsmModel {
    FeatureSet features;
    Eigen::MatrixXd coef;  // 특징 수 × 2 (0열: v0x 계수, 1열: v0y 계수)
};

// 학습 샘플로 계수를 구한다.
LsmModel fitLsm(FeatureSet set, const std::vector<Sample>& train, Solver solver = Solver::QR);

// 공을 (x, y)에 t초 만에 보내기 위한 초기 속도 예측 [m/s]
Eigen::Vector2d predictVelocity(const LsmModel& model, double x, double y, double w, double t);

// 초기 속도 예측 오차의 RMSE [m/s]: sqrt(평균(dv0x^2 + dv0y^2))
// 입력은 카메라 관측 위치(xObs, yObs)를 쓴다. 조준할 때도 표적 위치를 카메라로 관측해서 넣기 때문이다.
double velocityRmse(const LsmModel& model, const std::vector<Sample>& samples);

// 특징 행렬의 조건수 (가장 큰 특이값 / 가장 작은 특이값). 클수록 수치 오차에 민감하다.
double conditionNumber(const Eigen::MatrixXd& a);
