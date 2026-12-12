// F4·F5 조준 평가 (반복 실험)
//
// 카메라로 관측한 시험 투척 데이터로 LSM을 학습하고, 카메라로 관측한 표적 위치를 넣어 조준한다.
// 고른 발사를 시뮬레이터로 다시 실행해 "실제" 표적에 제한 시간 안에 맞았는지 판정하고,
// 맞힌 경우의 에너지를 해석적 기준 해(실제 표적 중심에 도달하는 최소 에너지)와 비교한다.
// 시드를 바꿔 데이터 세트·표적을 cfg::kNumTrials번 새로 만들어 평균 ± 표준편차로 보고한다.
//
// 조준기: LSM 모델 4개 + 검증 RMSE로 고른 모델 + 물리 공식(관측 표적을 그대로 넣음, 카메라 잡음만 있는 상한선)
// 1) 학습 범위 안 표적(거리 3~10 m), 2) 범위 밖 표적(10~13 m)의 명중률·에너지 차이율
// 3) 계획서 성공 기준 확인, 4) 시험 투척 수(10~500)별 명중률 학습 곡선
//
// 출력: results/aim_comparison.csv, results/aim_learning_curve.csv

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <string>
#include <vector>

#include "aim.h"
#include "config.h"
#include "console.h"
#include "dataset.h"
#include "lsm.h"
#include "stats.h"

namespace {

const std::vector<FeatureSet>& kModels = kAllFeatureSets;
const size_t kSelected = kModels.size();      // 조준기 번호: 검증 RMSE로 고른 모델
const size_t kFormula = kModels.size() + 1;   // 조준기 번호: 물리 공식
const size_t kNumAimers = kModels.size() + 2;

const std::vector<int> kEfficiencyThrows = {10, 20, 50, 100, 200, 300, 500};
const std::vector<double> kEfficiencySigmas = {0.0, 0.1};

// 계획서 5번 성공 기준
constexpr double kGoalHitClean = 95.0;     // 잡음 없는 조건, 검증으로 고른 모델의 명중률 [%]
constexpr double kGoalHitNoisy = 80.0;     // sigma = 표적 반지름의 1/3 에서 명중률 [%]
constexpr double kGoalEnergyDiff = 5.0;    // 성공 사례의 |에너지 차이율| 평균 [%]
constexpr double kGoalEfficiency = 90.0;   // 데이터 효율: 이 명중률에 도달하는 시험 투척 수 [%]
constexpr double kNoisySigma = cfg::kTargetRadius / 3.0;  // = 0.1 m

enum Range { kInRange = 0, kOutOfRange = 1, kNumRanges = 2 };
const char* kRangeNames[kNumRanges] = {"in", "out"};

std::string aimerName(size_t a) {
    if (a < kModels.size()) return featureSetName(kModels[a]);
    return a == kSelected ? "selected" : "formula";
}

// 한 조준기를 표적 묶음에 쏴 본 결과
struct AimStats {
    double hitRate;     // 명중률 [%]
    double energyDiff;  // 명중한 표적의 |에너지 - 기준 해 에너지| / 기준 해 에너지 평균 [%] (명중 없으면 NaN)
};

struct TrialResult {
    std::vector<std::vector<std::vector<AimStats>>> aim;  // [범위][잡음][조준기]
    std::vector<size_t> chosenModel;                      // [잡음] 검증 RMSE로 고른 모델 번호
    std::vector<std::vector<std::vector<double>>> efficiency;  // [효율 잡음][투척 수][모델] 명중률 [%]
};

AimStats evaluateAimer(const VelocityPredictor& predict, const std::vector<Target>& truth,
                       const std::vector<Target>& observed) {
    int hits = 0;
    double diffSum = 0.0;
    for (size_t i = 0; i < truth.size(); ++i) {
        const AimChoice choice = chooseMinEnergyLaunch(predict, observed[i]);
        if (!simulateShot(choice.launch, truth[i]).hit) continue;
        const ReferenceSolution ref = referenceSolution(truth[i]);
        ++hits;
        diffSum += std::fabs(choice.energy - ref.energy) / ref.energy * 100.0;
    }
    return {100.0 * hits / static_cast<double>(truth.size()),
            hits > 0 ? diffSum / hits : std::numeric_limits<double>::quiet_NaN()};
}

VelocityPredictor modelPredictor(const LsmModel& model) {
    return [&model](double x, double y, double w, double t) { return predictVelocity(model, x, y, w, t); };
}

double hitRate(const LsmModel& model, const std::vector<Target>& truth, const std::vector<Target>& observed) {
    return evaluateAimer(modelPredictor(model), truth, observed).hitRate;
}

TrialResult runTrial(int trial) {
    const unsigned u = static_cast<unsigned>(trial);
    const std::vector<Sample> base = generateThrowSamples(cfg::kNumThrows, cfg::kThrowSeed + u);
    const std::vector<Target> truth[kNumRanges] = {
        generateTargets(cfg::kNumEvalTargets, cfg::kTargetDistMin, cfg::kTargetDistMax, cfg::kTargetSeed + u),
        generateTargets(cfg::kNumEvalTargets, cfg::kTargetDistMax, cfg::kTargetDistMax * cfg::kOutOfRangeScale,
                        cfg::kTargetSeed + cfg::kOutOfRangeSeedOffset + u)};

    TrialResult result;
    result.aim.assign(kNumRanges, {});
    for (double sigma : cfg::kNoiseSigmas) {
        std::vector<Sample> data = base;
        addObservationNoise(data, sigma, cfg::kNoiseSeed + u);
        const std::vector<Sample> train = selectSplit(data, Split::Train);
        const std::vector<Sample> val = selectSplit(data, Split::Validation);

        std::vector<LsmModel> models;
        size_t chosen = 0;
        for (size_t m = 0; m < kModels.size(); ++m) {
            models.push_back(fitLsm(kModels[m], train));
            if (velocityRmse(models[m], val) < velocityRmse(models[chosen], val)) chosen = m;
        }
        result.chosenModel.push_back(chosen);

        for (int r = 0; r < kNumRanges; ++r) {
            const unsigned noiseSeed = cfg::kTargetNoiseSeed + (r == kOutOfRange ? cfg::kOutOfRangeSeedOffset : 0) + u;
            const std::vector<Target> observed = observeTargets(truth[r], sigma, noiseSeed);
            std::vector<AimStats> row;
            for (const LsmModel& model : models) row.push_back(evaluateAimer(modelPredictor(model), truth[r], observed));
            row.push_back(row[chosen]);
            row.push_back(evaluateAimer(formulaVelocity, truth[r], observed));
            result.aim[r].push_back(row);
        }

        if (std::find(kEfficiencySigmas.begin(), kEfficiencySigmas.end(), sigma) != kEfficiencySigmas.end()) {
            // 학습량 실험: 평가는 따로 만든 표적으로 하므로, 시험 투척 500개를 묶음 구분 없이 학습에 쓴다.
            const std::vector<Target> observed =
                observeTargets(truth[kInRange], sigma, cfg::kTargetNoiseSeed + u);
            std::vector<std::vector<double>> curve;
            for (int n : kEfficiencyThrows) {
                const std::vector<Sample> subset = selectFirstThrows(data, n);
                std::vector<double> row;
                for (FeatureSet set : kModels) row.push_back(hitRate(fitLsm(set, subset), truth[kInRange], observed));
                curve.push_back(row);
            }
            result.efficiency.push_back(curve);
        }
    }
    return result;
}

// ---------- 보고 ----------

// 모든 시행에서 [범위 r][잡음 k][조준기 a]의 명중률을 모아 평균 ± 표준편차를 낸다.
Stats collectHitRate(const std::vector<TrialResult>& trials, int r, size_t k, size_t a) {
    std::vector<double> v;
    for (const TrialResult& t : trials) v.push_back(t.aim[r][k][a].hitRate);
    return summarize(v);
}

// 같은 방식으로 에너지 차이율을 모은다.
Stats collectEnergyDiff(const std::vector<TrialResult>& trials, int r, size_t k, size_t a) {
    std::vector<double> v;
    for (const TrialResult& t : trials) v.push_back(t.aim[r][k][a].energyDiff);
    return summarize(v);
}

void reportAim(const std::vector<TrialResult>& trials, std::ofstream& csv, int r) {
    if (r == kInRange)
        std::printf("[1] 학습 범위 안 표적 (거리 %.0f~%.0f m) %d개 × 데이터 세트 %d개: 평균 ± 표준편차\n",
                    cfg::kTargetDistMin, cfg::kTargetDistMax, cfg::kNumEvalTargets, cfg::kNumTrials);
    else
        std::printf("[2] 학습 범위 밖 표적 (거리 %.0f~%.0f m) %d개 × 데이터 세트 %d개: 평균 ± 표준편차\n",
                    cfg::kTargetDistMax, cfg::kTargetDistMax * cfg::kOutOfRangeScale, cfg::kNumEvalTargets,
                    cfg::kNumTrials);
    std::printf("%5s %9s %17s %21s\n", "sigma", "조준기", "명중률 [%]", "|에너지 차이율| [%]");

    for (size_t k = 0; k < cfg::kNoiseSigmas.size(); ++k) {
        for (size_t a = 0; a < kNumAimers; ++a) {
            const Stats hit = collectHitRate(trials, r, k, a);
            const Stats energy = collectEnergyDiff(trials, r, k, a);
            std::printf("%5g %9s %8.1f ± %-6.1f %9.2f ± %-6.2f", cfg::kNoiseSigmas[k], aimerName(a).c_str(), hit.mean,
                        hit.std, energy.mean, energy.std);
            if (a == kSelected) {
                std::vector<int> count(kModels.size(), 0);
                for (const TrialResult& t : trials) ++count[t.chosenModel[k]];
                std::printf("  (고른 모델:");
                for (size_t m = 0; m < kModels.size(); ++m)
                    if (count[m] > 0) std::printf(" %s %d/%d", featureSetName(kModels[m]), count[m], cfg::kNumTrials);
                std::printf(")");
            }
            std::printf("\n");
            csv << kRangeNames[r] << ',' << cfg::kNoiseSigmas[k] << ',' << aimerName(a) << ',' << hit.mean << ','
                << hit.std << ',' << energy.mean << ',' << energy.std << ',' << energy.count << '\n';
        }
        std::printf("\n");
    }
}

// 잡음 목록에서 sigma의 위치. 0.3 / 3 = 0.09999...처럼 부동소수점 값이 딱 맞지 않을 수 있어 허용 오차로 비교한다.
size_t sigmaIndex(double sigma) {
    constexpr double kTolerance = 1e-9;
    for (size_t k = 0; k < cfg::kNoiseSigmas.size(); ++k)
        if (std::fabs(cfg::kNoiseSigmas[k] - sigma) < kTolerance) return k;
    std::printf("잡음 목록에 sigma = %g 가 없습니다.\n", sigma);
    std::exit(1);
}

// 학습 곡선에서 평균 명중률이 목표에 처음 도달하는 시험 투척 수 (못 하면 -1)
int throwsToReach(const std::vector<TrialResult>& trials, size_t c, size_t m, double goal) {
    for (size_t n = 0; n < kEfficiencyThrows.size(); ++n) {
        std::vector<double> v;
        for (const TrialResult& t : trials) v.push_back(t.efficiency[c][n][m]);
        if (summarize(v).mean >= goal) return kEfficiencyThrows[n];
    }
    return -1;
}

void reportCriteria(const std::vector<TrialResult>& trials) {
    std::printf("[3] 계획서 성공 기준 확인 (학습 범위 안 표적, 검증 RMSE로 고른 모델)\n");
    auto verdict = [](bool ok) { return ok ? "달성" : "미달"; };

    const Stats clean = collectHitRate(trials, kInRange, sigmaIndex(0.0), kSelected);
    std::printf("  잡음 없음: 명중률 %.1f%% (목표 %.0f%% 이상) → %s\n", clean.mean, kGoalHitClean,
                verdict(clean.mean >= kGoalHitClean));
    const Stats noisy = collectHitRate(trials, kInRange, sigmaIndex(kNoisySigma), kSelected);
    std::printf("  sigma = %.1f m: 명중률 %.1f%% (목표 %.0f%% 이상) → %s\n", kNoisySigma, noisy.mean, kGoalHitNoisy,
                verdict(noisy.mean >= kGoalHitNoisy));
    for (double sigma : {0.0, kNoisySigma}) {
        const Stats e = collectEnergyDiff(trials, kInRange, sigmaIndex(sigma), kSelected);
        std::printf("  sigma = %.1f m: |에너지 차이율| 평균 %.2f%% (목표 %.0f%% 이내) → %s\n", sigma, e.mean,
                    kGoalEnergyDiff, verdict(e.mean <= kGoalEnergyDiff));
    }
    for (size_t c = 0; c < kEfficiencySigmas.size(); ++c) {
        std::printf("  sigma = %.1f m: 명중률 %.0f%% 도달 시험 투척 수 →", kEfficiencySigmas[c], kGoalEfficiency);
        for (size_t m = 0; m < kModels.size(); ++m) {
            const int n = throwsToReach(trials, c, m, kGoalEfficiency);
            if (n > 0) std::printf(" %s %d회,", featureSetName(kModels[m]), n);
            else std::printf(" %s 미달(%d회 내),", featureSetName(kModels[m]), kEfficiencyThrows.back());
        }
        std::printf("\n");
    }
    std::printf("\n");
}

void reportEfficiency(const std::vector<TrialResult>& trials) {
    std::ofstream csv("results/aim_learning_curve.csv");
    csv << "sigma,model,throws,hit_rate_mean,hit_rate_std\n";

    std::printf("[4] 학습 곡선: 시험 투척 수별 명중률 [%%] 평균 ± 표준편차 (학습 범위 안 표적)\n");
    for (size_t c = 0; c < kEfficiencySigmas.size(); ++c) {
        std::printf("sigma = %g\n%8s", kEfficiencySigmas[c], "투척 수");
        for (FeatureSet set : kModels) std::printf(" %15s", featureSetName(set));
        std::printf("\n");
        for (size_t n = 0; n < kEfficiencyThrows.size(); ++n) {
            std::printf("%8d", kEfficiencyThrows[n]);
            for (size_t m = 0; m < kModels.size(); ++m) {
                std::vector<double> v;
                for (const TrialResult& t : trials) v.push_back(t.efficiency[c][n][m]);
                const Stats s = summarize(v);
                std::printf(" %6.1f ± %-6.1f", s.mean, s.std);
                csv << kEfficiencySigmas[c] << ',' << featureSetName(kModels[m]) << ',' << kEfficiencyThrows[n] << ','
                    << s.mean << ',' << s.std << '\n';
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
    // 시행끼리는 서로 영향이 없으므로 동시에 실행한다 (결과는 순서대로 모으므로 순차 실행과 같다).
    // std::async는 runTrial(trial)을 다른 스레드에서 실행하고, get()은 그 시행이 끝날 때까지 기다려 결과를 받는다.
    std::vector<std::future<TrialResult>> jobs;
    for (int trial = 0; trial < cfg::kNumTrials; ++trial) jobs.push_back(std::async(std::launch::async, runTrial, trial));
    for (int trial = 0; trial < cfg::kNumTrials; ++trial) {
        trials.push_back(jobs[static_cast<size_t>(trial)].get());
        std::printf("\r데이터 세트 %d/%d 조준 실험 완료...", trial + 1, cfg::kNumTrials);
        std::fflush(stdout);
    }
    std::printf("\r데이터 세트 %d개 조준 실험 완료        \n\n", cfg::kNumTrials);
    std::printf("조준기: poly1~3·eqn = LSM 모델, selected = 검증 RMSE로 고른 모델, "
                "formula = 물리 공식(관측 표적 사용, 카메라 잡음만 있는 상한선)\n\n");

    std::ofstream csv("results/aim_comparison.csv");
    csv << "range,sigma,aimer,hit_rate_mean,hit_rate_std,energy_diff_mean,energy_diff_std,energy_trials\n";
    reportAim(trials, csv, kInRange);
    reportAim(trials, csv, kOutOfRange);
    reportCriteria(trials);
    reportEfficiency(trials);
    std::printf("결과 저장: results/aim_comparison.csv, results/aim_learning_curve.csv\n");
    return 0;
}
