// F3 LSM 회귀 평가 (반복 실험)
//
// 데이터 한 세트의 결과는 투척 조건, 학습/검증/평가 분리, 측정 잡음이 모두 우연히 정해진 한 번의 결과다.
// 그래서 난수 시드를 바꿔 데이터 세트를 kNumTrials번 새로 만들고, 결과를 평균 ± 표준편차로 보고한다.
// 0번 시행은 data_gen이 저장한 data/ CSV와 같은 시드를 쓴다.
//
// 1) 모델 비교: 측정 잡음 sigma별·특징 종류별 초기 속도 예측 RMSE (검증·평가),
//    특징 행렬 조건수, QR과 정규방정식의 예측 차이
// 2) 짝 비교: 같은 데이터에서 운동방정식 기반 모델과 3차 다항식 중 어느 쪽이 더 정확했는지 시행마다 센다
// 3) 운동방정식 기반 모델이 찾은 계수를 이론값(1, -0.5, g/2)과 비교한다
// 4) 학습 곡선: 학습에 쓰는 투척 수를 10~300개로 늘려 가며 검증 RMSE를 잰다
//
// 출력: results/lsm_model_comparison.csv, lsm_paired_comparison.csv,
//       lsm_eqn_coefficients.csv, lsm_learning_curve.csv

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

#include "config.h"
#include "console.h"
#include "dataset.h"
#include "lsm.h"
#include "stats.h"

namespace {

constexpr int kNumTrials = cfg::kNumTrials;
const std::vector<FeatureSet>& kModels = kAllFeatureSets;
constexpr size_t kPoly3 = 2;  // kModels 안에서의 위치 (짝 비교용)
constexpr size_t kEqn = 3;
const std::vector<int> kTrainThrowCounts = {10, 20, 50, 100, 200, 300};
const std::vector<double> kCurveSigmas = {0.0, 0.1};  // 학습 곡선을 그릴 잡음 크기 [m]
constexpr double kShortTime = 0.3;  // [s] 이보다 짧은 도착 시간을 따로 집계 (x/t 잡음 증폭 확인용)

// ---------- 시행 한 번 ----------

// 한 시행에서, 한 잡음 크기·한 모델의 결과
struct ModelResult {
    double rmseVal, rmseTest, rmseTestShort, rmseTestLong;  // [m/s]
    double condition;                                       // 학습 특징 행렬 조건수
    double solverDiff;  // QR과 정규방정식 예측의 최대 차이 [m/s]
    Eigen::MatrixXd coef;
};

struct TrialResult {
    std::vector<std::vector<ModelResult>> models;        // [잡음][모델]
    std::vector<std::vector<std::vector<double>>> curve;  // [곡선 잡음][학습 투척 수][모델] 검증 RMSE
};

std::vector<Sample> filterByTime(const std::vector<Sample>& samples, bool shortTime) {
    std::vector<Sample> out;
    for (const Sample& s : samples)
        if ((s.t < kShortTime) == shortTime) out.push_back(s);
    return out;
}

double maxSolverDifference(const LsmModel& qr, const LsmModel& normal, const std::vector<Sample>& samples) {
    double worst = 0.0;
    for (const Sample& s : samples) {
        const Eigen::Vector2d d = predictVelocity(qr, s.xObs, s.yObs, s.w, s.t) -
                                  predictVelocity(normal, s.xObs, s.yObs, s.w, s.t);
        worst = std::max(worst, d.norm());
    }
    return worst;
}

ModelResult evaluateModel(FeatureSet set, const std::vector<Sample>& train, const std::vector<Sample>& val,
                          const std::vector<Sample>& test) {
    const LsmModel qr = fitLsm(set, train, Solver::QR);
    const LsmModel normal = fitLsm(set, train, Solver::NormalEquation);
    ModelResult r;
    r.rmseVal = velocityRmse(qr, val);
    r.rmseTest = velocityRmse(qr, test);
    r.rmseTestShort = velocityRmse(qr, filterByTime(test, true));
    r.rmseTestLong = velocityRmse(qr, filterByTime(test, false));
    r.condition = conditionNumber(buildFeatureMatrix(set, train));
    r.solverDiff = maxSolverDifference(qr, normal, test);
    r.coef = qr.coef;
    return r;
}

std::vector<std::vector<double>> learningCurve(const std::vector<Sample>& train, const std::vector<Sample>& val) {
    std::vector<std::vector<double>> rows;
    for (int n : kTrainThrowCounts) {
        const std::vector<Sample> subset = selectFirstThrows(train, n);
        std::vector<double> row;
        for (FeatureSet set : kModels) row.push_back(velocityRmse(fitLsm(set, subset), val));
        rows.push_back(row);
    }
    return rows;
}

TrialResult runTrial(int trial) {
    const std::vector<Sample> base = generateThrowSamples(cfg::kNumThrows, cfg::kThrowSeed + trial);
    TrialResult result;
    for (double sigma : cfg::kNoiseSigmas) {
        std::vector<Sample> data = base;
        addObservationNoise(data, sigma, cfg::kNoiseSeed + trial);
        const std::vector<Sample> train = selectSplit(data, Split::Train);
        const std::vector<Sample> val = selectSplit(data, Split::Validation);
        const std::vector<Sample> test = selectSplit(data, Split::Test);

        std::vector<ModelResult> row;
        for (FeatureSet set : kModels) row.push_back(evaluateModel(set, train, val, test));
        result.models.push_back(row);

        if (std::find(kCurveSigmas.begin(), kCurveSigmas.end(), sigma) != kCurveSigmas.end())
            result.curve.push_back(learningCurve(train, val));
    }
    return result;
}

// ---------- 보고 ----------

void reportModels(const std::vector<TrialResult>& trials) {
    std::ofstream csv("results/lsm_model_comparison.csv");
    csv << "sigma,model,num_features,trials,rmse_val_mean,rmse_val_std,rmse_test_mean,rmse_test_std,"
           "rmse_test_short_t_mean,rmse_test_short_t_std,rmse_test_long_t_mean,rmse_test_long_t_std,"
           "condition_number_mean,max_qr_vs_normal_diff,chosen_by_val\n";

    std::printf("[1] 모델 비교: 데이터 세트 %d개의 평균 ± 표준편차 (학습 투척 %d개, 단위 m/s)\n", kNumTrials,
                static_cast<int>(std::lround(cfg::kNumThrows * cfg::kTrainRatio)));
    std::printf("%5s %6s %15s %15s %15s %15s %9s %9s %8s\n", "sigma", "모델", "검증RMSE", "평가RMSE", "평가(t<0.3)",
                "평가(t≥0.3)", "조건수", "QR-정규", "검증선택");

    for (size_t k = 0; k < cfg::kNoiseSigmas.size(); ++k) {
        // 시행마다 검증 RMSE가 가장 작은 모델을 고른 횟수
        std::vector<int> chosen(kModels.size(), 0);
        for (const TrialResult& t : trials) {
            size_t best = 0;
            for (size_t m = 1; m < kModels.size(); ++m)
                if (t.models[k][m].rmseVal < t.models[k][best].rmseVal) best = m;
            ++chosen[best];
        }

        for (size_t m = 0; m < kModels.size(); ++m) {
            // 모든 시행에서 [잡음 k][모델 m]의 값을 항목별로 모은다.
            std::vector<double> vals, tests, shorts, longs, conds;
            double solverDiff = 0.0;
            for (const TrialResult& t : trials) {
                const ModelResult& r = t.models[k][m];
                vals.push_back(r.rmseVal);
                tests.push_back(r.rmseTest);
                shorts.push_back(r.rmseTestShort);
                longs.push_back(r.rmseTestLong);
                conds.push_back(r.condition);
                solverDiff = std::max(solverDiff, r.solverDiff);
            }
            const Stats val = summarize(vals);
            const Stats test = summarize(tests);
            const Stats shortT = summarize(shorts);
            const Stats longT = summarize(longs);
            const Stats cond = summarize(conds);

            std::printf("%5g %6s %7.4f±%-7.4f %7.4f±%-7.4f %7.4f±%-7.4f %7.4f±%-7.4f %9.2e %9.1e %5d/%d\n",
                        cfg::kNoiseSigmas[k], featureSetName(kModels[m]), val.mean, val.std, test.mean, test.std,
                        shortT.mean, shortT.std, longT.mean, longT.std, cond.mean, solverDiff, chosen[m], kNumTrials);
            csv << cfg::kNoiseSigmas[k] << ',' << featureSetName(kModels[m]) << ','
                << trials[0].models[k][m].coef.rows() << ',' << kNumTrials << ',' << val.mean << ',' << val.std << ','
                << test.mean << ',' << test.std << ',' << shortT.mean << ',' << shortT.std << ',' << longT.mean << ','
                << longT.std << ',' << cond.mean << ',' << solverDiff << ',' << chosen[m] << '\n';
        }
        std::printf("\n");
    }
}

void reportPaired(const std::vector<TrialResult>& trials) {
    std::ofstream csv("results/lsm_paired_comparison.csv");
    csv << "sigma,trials,eqn_better,poly3_better,diff_mean,diff_std,diff_min,diff_max\n";

    std::printf("[2] 짝 비교: 같은 데이터 세트에서 평가 RMSE 비교 (차이 = 3차 - 운동방정식, 양수면 운동방정식 모델이 더 정확)\n");
    std::printf("%5s %12s %12s %17s %20s\n", "sigma", "운동방정식 우세", "3차가 우세", "차이 평균±표준편차", "차이 범위");
    for (size_t k = 0; k < cfg::kNoiseSigmas.size(); ++k) {
        std::vector<double> diffs;
        int eqnBetter = 0;
        for (const TrialResult& t : trials) {
            const double d = t.models[k][kPoly3].rmseTest - t.models[k][kEqn].rmseTest;
            diffs.push_back(d);
            if (d > 0) ++eqnBetter;
        }
        const Stats s = summarize(diffs);
        double lo = diffs[0];
        double hi = diffs[0];
        for (double d : diffs) {
            lo = std::min(lo, d);
            hi = std::max(hi, d);
        }
        std::printf("%5g %9d/%d %9d/%d %8.4f±%-8.4f %9.4f ~ %8.4f\n", cfg::kNoiseSigmas[k], eqnBetter, kNumTrials,
                    kNumTrials - eqnBetter, kNumTrials, s.mean, s.std, lo, hi);
        csv << cfg::kNoiseSigmas[k] << ',' << kNumTrials << ',' << eqnBetter << ',' << kNumTrials - eqnBetter << ','
            << s.mean << ',' << s.std << ',' << lo << ',' << hi << '\n';
    }
    std::printf("\n");
}

void reportEqnCoefficients(const std::vector<TrialResult>& trials) {
    // 이론: v0x = 1·(x/t) - 0.5·(w t),  v0y = 1·(y/t) + g/2·t
    const double theory[2][5] = {{0.0, 1.0, 0.0, 0.0, -0.5}, {0.0, 0.0, 1.0, cfg::kGravity / 2, 0.0}};
    const char* outputs[2] = {"v0x", "v0y"};

    std::ofstream csv("results/lsm_eqn_coefficients.csv");
    csv << "sigma,output,feature,theory,mean,std\n";
    const char* features[5] = {"1", "x/t", "y/t", "t", "w*t"};

    std::printf("[3] 운동방정식 기반 모델 계수: 평균 ± 표준편차 (특징: 1, x/t, y/t, t, w·t)\n");
    for (int out = 0; out < 2; ++out) {
        std::printf("%6s %4s", "이론", outputs[out]);
        for (double c : theory[out]) std::printf(" %16.4f", c);
        std::printf("\n");
    }
    for (size_t k = 0; k < cfg::kNoiseSigmas.size(); ++k) {
        for (int out = 0; out < 2; ++out) {
            std::printf("%6g %4s", cfg::kNoiseSigmas[k], outputs[out]);
            for (Eigen::Index i = 0; i < 5; ++i) {
                std::vector<double> v;
                for (const TrialResult& t : trials) v.push_back(t.models[k][kEqn].coef(i, out));
                const Stats s = summarize(v);
                std::printf(" %8.4f±%-7.4f", s.mean, s.std);
                csv << cfg::kNoiseSigmas[k] << ',' << outputs[out] << ',' << features[i] << ',' << theory[out][i]
                    << ',' << s.mean << ',' << s.std << '\n';
            }
            std::printf("\n");
        }
    }
    std::printf("\n");
}

void reportLearningCurve(const std::vector<TrialResult>& trials) {
    std::ofstream csv("results/lsm_learning_curve.csv");
    csv << "sigma,model,train_throws,trials,rmse_val_mean,rmse_val_std\n";

    std::printf("[4] 학습 곡선: 학습 투척 수별 검증 RMSE 평균 ± 표준편차 (m/s)\n");
    for (size_t c = 0; c < kCurveSigmas.size(); ++c) {
        std::printf("sigma = %g\n%8s", kCurveSigmas[c], "투척 수");
        for (FeatureSet set : kModels) std::printf(" %17s", featureSetName(set));
        std::printf("\n");
        for (size_t n = 0; n < kTrainThrowCounts.size(); ++n) {
            std::printf("%8d", kTrainThrowCounts[n]);
            for (size_t m = 0; m < kModels.size(); ++m) {
                std::vector<double> v;
                for (const TrialResult& t : trials) v.push_back(t.curve[c][n][m]);
                const Stats s = summarize(v);
                std::printf(" %8.4f±%-8.4f", s.mean, s.std);
                csv << kCurveSigmas[c] << ',' << featureSetName(kModels[m]) << ',' << kTrainThrowCounts[n] << ','
                    << kNumTrials << ',' << s.mean << ',' << s.std << '\n';
            }
            std::printf("\n");
        }
        std::printf("\n");
    }
}

}  // namespace

int main() {
    enableUtf8Console();
    std::filesystem::create_directories("results");

    std::vector<TrialResult> trials;
    for (int trial = 0; trial < kNumTrials; ++trial) {
        std::printf("\r데이터 세트 %d/%d 실험 중...", trial + 1, kNumTrials);
        std::fflush(stdout);
        trials.push_back(runTrial(trial));
    }
    std::printf("\r데이터 세트 %d개 실험 완료        \n\n", kNumTrials);

    reportModels(trials);
    reportPaired(trials);
    reportEqnCoefficients(trials);
    reportLearningCurve(trials);
    std::printf("결과 저장: results/lsm_model_comparison.csv, lsm_paired_comparison.csv,\n"
                "          lsm_eqn_coefficients.csv, lsm_learning_curve.csv\n");
    return 0;
}
