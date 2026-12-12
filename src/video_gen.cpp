// F6 YUV 영상: 학습량·모델별 발사 결과 비교
//
// 카메라 잡음 sigma = 0.1 m(표적 반지름의 1/3), 반복 실험 0번 시행의 데이터와 표적을 쓴다.
//
// 1부 (모델 비교): 장면마다 같은 표적에 세 조준기의 공을 동시에 던진다.
//   POLY3 N=500: 3차 다항식, 시험 투척 500회로 학습
//   EQN N=10   : 운동방정식 기반 모델, 시험 투척 10회로 학습
//   EQN N=500  : 운동방정식 기반 모델, 시험 투척 500회로 학습
// 장면 고르기: 보통 표적 1개 → 학습량에 따라 결과가 갈린 표적(10회는 빗나가고 500회는 명중) 최대 3개
//            → POLY3이 맞힌 표적 1개 → 보통 표적으로 연습장 안 6개를 채움 → 연습장 밖 표적 2개
//
// 2부 (학습량): 운동방정식 기반 모델 하나를 시험 투척 1, 2, 5, 10, 20, 50, 100, 500회로 학습하면서
//   단계마다 같은 표적 5개에 공을 동시에 던진다. 배경 점은 그 단계까지 학습에 쓴 관측 위치이고,
//   오른쪽 위 그래프는 연습장 안 표적 200개 전체의 명중률이다.
//
// 출력: video/throw_compare_640x320_30fps.yuv  (YUView: 640x320, YUV 4:2:0 8bit, 30 fps)
//       video/frames/scene_NN.bmp               (1부 장면마다 마지막 프레임)
//       video/frames/learn_NN.bmp               (2부 단계마다 마지막 프레임)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "aim.h"
#include "canvas.h"
#include "config.h"
#include "console.h"
#include "dataset.h"
#include "lsm.h"

namespace {

// ---------- 영상 설정 ----------
constexpr int kWidth = 640;              // [픽셀]
constexpr int kHeight = 320;             // [픽셀]
constexpr double kPixelsPerMeter = 40.0;  // 화면 16 m × 8 m
constexpr double kViewLeft = 0.5;        // 발사점 왼쪽 여백 [m]
constexpr double kViewBottom = 0.5;      // 땅 아래 여백 [m]
constexpr int kFps = 30;
constexpr double kIntroSeconds = 0.5;  // 장면 시작 때 표적만 보여 주는 시간 [s]
constexpr double kHoldSeconds = 1.2;   // 장면 끝에 결과를 멈춰 보여 주는 시간 [s]
constexpr double kTitleSeconds = 2.5;  // 1부·2부 제목 화면 [s]
constexpr double kTrailStep = 1.0 / 60.0;  // 궤적 선을 그릴 때 점 간격 [s]
constexpr int kTextScale = 2;
constexpr int kLineHeight = 18;  // 글자 줄 간격 [픽셀]

constexpr double kVideoSigma = cfg::kTargetRadius / 3.0;  // 카메라 잡음 [m]
constexpr int kNumInRangeScenes = 6;
constexpr int kNumOutOfRangeScenes = 2;
constexpr int kMaxSplitScenes = 3;  // 학습량에 따라 결과가 갈린 장면 최대 수

// 2부
const std::vector<int> kLearnThrows = {1, 2, 5, 10, 20, 50, 100, 500};
constexpr int kNumLearnTargets = 5;
constexpr double kLearnIntroSeconds = 1.0;  // 학습 데이터(배경 점)를 먼저 보여 주는 시간 [s]
constexpr double kLearnHoldSeconds = 2.0;
constexpr double kLastHoldSeconds = 4.0;    // 마지막 단계는 완성된 그래프를 더 오래 보여 준다
constexpr double kLearnTargetMaxY = 5.0;    // 왼쪽 위 글자와 겹치지 않도록 표적 높이 제한 [m]
constexpr double kLearnTargetGap = 1.2;     // 표적끼리 최소 간격 [m]

const Color kBackground{18, 22, 30};
const Color kGrid{36, 42, 56};
const Color kGround{120, 120, 120};
const Color kPracticeArc{95, 95, 125};
const Color kTargetColor{240, 240, 240};
const Color kObservedColor{250, 220, 90};
const Color kText{220, 220, 220};
const Color kDimText{150, 150, 160};
const Color kHitColor{90, 220, 110};
const Color kMissColor{240, 80, 80};
const Color kPoly3Color{255, 150, 40};
const Color kEqnFewColor{230, 90, 210};
const Color kEqnColor{70, 200, 255};
const Color kPracticeDot{50, 64, 88};
const Color kChartBackground{26, 31, 42};

// ---------- 장면 데이터 ----------
struct Aimer {
    std::string label;
    Color color;
    LsmModel model;
};

struct Shot {
    AimChoice choice;
    ShotResult result;
    std::vector<BallState> path;  // 제한 시간 또는 땅에 닿을 때까지의 궤적
    double endTime;               // 공을 멈출 시각: 명중 시각, 아니면 궤적의 끝 [s]
    double energyDiff;            // 기준 해 대비 에너지 차이율 [%]
};

struct Scene {
    Target truth;
    Target observed;
    bool outOfRange;
    std::vector<Shot> shots;  // 조준기 순서
};

struct TargetSet {
    std::vector<Target> truth;
    std::vector<Target> observed;  // 카메라가 본 위치
};

// 2부 한 단계: 시험 투척 throws회로 학습한 모델이 표적 5개에 던진 결과
struct LearnStage {
    int throws;
    std::vector<Sample> practice;  // 학습에 쓴 샘플 (배경 점)
    std::vector<Shot> shots;       // 2부 표적 순서
    int hits;
    double hitRate;  // 연습장 안 표적 200개 전체의 명중률 [%]
};

AimChoice aim(const LsmModel& model, const Target& observed) {
    return chooseMinEnergyLaunch(
        [&model](double x, double y, double w, double t) { return predictVelocity(model, x, y, w, t); }, observed);
}

Shot fireShot(const LsmModel& model, const Target& truth, const Target& observed) {
    Shot shot;
    shot.choice = aim(model, observed);
    shot.result = simulateShot(shot.choice.launch, truth);
    shot.path = simulateEuler(shot.choice.launch, cfg::kSimDt, truth.timeLimit);
    shot.endTime = shot.result.hit ? shot.result.time : shot.path.back().t;
    const double ref = referenceSolution(truth).energy;
    shot.energyDiff = (shot.choice.energy - ref) / ref * 100.0;
    return shot;
}

double hitRate(const LsmModel& model, const TargetSet& targets) {
    int hits = 0;
    for (size_t i = 0; i < targets.truth.size(); ++i)
        if (simulateShot(aim(model, targets.observed[i]).launch, targets.truth[i]).hit) ++hits;
    return 100.0 * hits / static_cast<double>(targets.truth.size());
}

Scene makeScene(const std::vector<Aimer>& aimers, const Target& truth, const Target& observed, bool outOfRange) {
    Scene scene{truth, observed, outOfRange, {}};
    for (const Aimer& a : aimers) scene.shots.push_back(fireShot(a.model, truth, observed));
    return scene;
}

double shotsEnd(const std::vector<Shot>& shots) {
    double end = 0.0;
    for (const Shot& shot : shots) end = std::max(end, shot.endTime);
    return end;
}

// 조준기 번호
constexpr size_t kPoly3 = 0;
constexpr size_t kEqnFew = 1;
constexpr size_t kEqnMany = 2;

// 1부에서 보여 줄 장면의 종류
enum class SceneKind {
    Ordinary,  // 보통: EQN 둘 다 명중, POLY3은 빗나감
    Split,     // 학습량에 따라 갈림: EQN N=10은 빗나가고 EQN N=500은 명중
    Poly3Hit,  // POLY3도 명중 (EQN N=500과 함께)
};

bool isKind(const Scene& s, SceneKind kind) {
    const bool poly3 = s.shots[kPoly3].result.hit;
    const bool eqnFew = s.shots[kEqnFew].result.hit;
    const bool eqnMany = s.shots[kEqnMany].result.hit;
    switch (kind) {
        case SceneKind::Ordinary: return eqnFew && eqnMany && !poly3;
        case SceneKind::Split: return !eqnFew && eqnMany;
        case SceneKind::Poly3Hit: return poly3 && eqnMany;
    }
    return false;
}

// all에서 아직 안 쓴 장면 중 kind에 맞는 것을 앞에서부터 최대 count개 골라 picked 뒤에 붙인다.
void pickScenes(const std::vector<Scene>& all, std::vector<bool>& used, SceneKind kind, int count,
                std::vector<Scene>& picked) {
    for (size_t i = 0; i < all.size() && count > 0; ++i) {
        if (used[i] || !isKind(all[i], kind)) continue;
        used[i] = true;
        picked.push_back(all[i]);
        --count;
    }
}

std::vector<Scene> chooseScenes(const std::vector<Aimer>& aimers, const TargetSet& in, const TargetSet& out) {
    // 연습장 안 표적 200개 모두에 세 조준기로 던져 본 뒤, 보여 줄 장면을 고른다.
    std::vector<Scene> all;
    for (size_t i = 0; i < in.truth.size(); ++i) all.push_back(makeScene(aimers, in.truth[i], in.observed[i], false));
    std::vector<bool> used(all.size(), false);

    std::vector<Scene> scenes;
    pickScenes(all, used, SceneKind::Ordinary, 1, scenes);
    pickScenes(all, used, SceneKind::Split, kMaxSplitScenes, scenes);
    pickScenes(all, used, SceneKind::Poly3Hit, 1, scenes);
    pickScenes(all, used, SceneKind::Ordinary, kNumInRangeScenes - static_cast<int>(scenes.size()), scenes);
    // 연습장 밖 표적은 고르지 않고 앞에서부터 쓴다.
    for (int i = 0; i < kNumOutOfRangeScenes; ++i)
        scenes.push_back(makeScene(aimers, out.truth[static_cast<size_t>(i)], out.observed[static_cast<size_t>(i)], true));
    return scenes;
}

// 2부 표적: 다 배운 모델(500회)이 맞히는 표적 중에서 거리 구간마다 하나씩, 서로 떨어진 것
std::vector<size_t> chooseLearnTargets(const LsmModel& fullModel, const TargetSet& in) {
    const double width = (cfg::kTargetDistMax - cfg::kTargetDistMin) / kNumLearnTargets;
    std::vector<size_t> picked;
    for (int bin = 0; bin < kNumLearnTargets; ++bin) {
        const double lo = cfg::kTargetDistMin + width * bin;
        for (size_t i = 0; i < in.truth.size(); ++i) {
            const Target& t = in.truth[i];
            const double dist = std::hypot(t.x, t.y);
            if (dist < lo || dist >= lo + width || t.y > kLearnTargetMaxY) continue;
            bool apart = true;
            for (size_t j : picked)
                apart = apart && std::hypot(t.x - in.truth[j].x, t.y - in.truth[j].y) >= kLearnTargetGap;
            if (apart && fireShot(fullModel, t, in.observed[i]).result.hit) {
                picked.push_back(i);
                break;
            }
        }
    }
    return picked;
}

// ---------- 그리기 ----------
double toPixelX(double x) { return (x + kViewLeft) * kPixelsPerMeter; }
double toPixelY(double y) { return kHeight - (y + kViewBottom) * kPixelsPerMeter; }

// 시각 t의 공 상태 (궤적이 그보다 짧으면 마지막 상태)
const BallState& stateAt(const std::vector<BallState>& path, double t) {
    const size_t i = static_cast<size_t>(std::max(0L, std::lround(t / cfg::kSimDt)));
    return path[std::min(i, path.size() - 1)];
}

std::string format(const char* fmt, double a, double b = 0.0, double c = 0.0, double d = 0.0) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), fmt, a, b, c, d);
    return buf;
}

int textWidth(const std::string& text, int scale) { return static_cast<int>(text.size()) * 6 * scale; }

void drawCentered(Canvas& canvas, int y, const std::string& text, int scale, Color c) {
    canvas.drawText((kWidth - textWidth(text, scale)) / 2, y, text, scale, c);
}

void drawField(Canvas& canvas) {
    canvas.fill(kBackground);
    for (int m = 0; m <= 16; ++m) {
        const int x = static_cast<int>(std::lround(toPixelX(m)));
        canvas.fillRect(x, 0, x + 1, kHeight, kGrid);
    }
    for (int m = 0; m <= 8; ++m) {
        const int y = static_cast<int>(std::lround(toPixelY(m)));
        canvas.fillRect(0, y, kWidth, y + 1, kGrid);
    }
    const int ground = static_cast<int>(std::lround(toPixelY(0.0)));
    canvas.fillRect(0, ground, kWidth, ground + 2, kGround);
    for (int m = 5; m <= 15; m += 5)
        canvas.drawText(static_cast<int>(toPixelX(m)) - 10, ground + 4, std::to_string(m) + "M", 1, kGround);

    // 연습장 경계 (반경 10 m 점선)
    constexpr double kPi = 3.14159265358979323846;
    for (int deg = 0; deg <= 90; deg += 2) {
        const double a = deg * kPi / 180.0;
        canvas.fillCircle(toPixelX(cfg::kPracticeRange * std::cos(a)), toPixelY(cfg::kPracticeRange * std::sin(a)), 1.5,
                          kPracticeArc);
    }
    canvas.drawText(static_cast<int>(toPixelX(cfg::kPracticeRange)) + 4, ground - 12, "PRACTICE 10M", 1, kPracticeArc);
    canvas.fillCircle(toPixelX(0.0), toPixelY(0.0), 4.0, kText);  // 발사점
}

void drawTarget(Canvas& canvas, const Target& truth, const Target& observed) {
    const double r = cfg::kTargetRadius * kPixelsPerMeter;
    canvas.drawRing(toPixelX(truth.x), toPixelY(truth.y), r, 2.0, kTargetColor);
    // 카메라가 본 표적 위치 (+ 표시)
    const double ox = toPixelX(observed.x);
    const double oy = toPixelY(observed.y);
    canvas.drawLine(ox - 5, oy, ox + 5, oy, 1.5, kObservedColor);
    canvas.drawLine(ox, oy - 5, ox, oy + 5, 1.5, kObservedColor);
}

// 공의 궤적을 시각 t까지 그린다
void drawTrail(Canvas& canvas, const Shot& shot, double t, Color color) {
    const double until = std::min(t, shot.endTime);
    if (until <= 0.0) {
        canvas.fillCircle(toPixelX(0.0), toPixelY(0.0), 5.0, color);
        return;
    }
    const BallState* prev = &shot.path.front();
    for (double s = kTrailStep; s < until + kTrailStep; s += kTrailStep) {
        const BallState& cur = stateAt(shot.path, std::min(s, until));
        canvas.drawLine(toPixelX(prev->x), toPixelY(prev->y), toPixelX(cur.x), toPixelY(cur.y), 2.0, color);
        prev = &cur;
    }
    canvas.fillCircle(toPixelX(prev->x), toPixelY(prev->y), 5.0, color);
}

void drawShots(Canvas& canvas, const Scene& scene, const std::vector<Aimer>& aimers, double t) {
    for (size_t a = 0; a < scene.shots.size(); ++a) {
        const Shot& shot = scene.shots[a];
        drawTrail(canvas, shot, t, aimers[a].color);
        if (shot.result.hit && t >= shot.endTime)  // 명중한 조준기 색으로 표적 둘레를 표시
            canvas.drawRing(toPixelX(scene.truth.x), toPixelY(scene.truth.y),
                            cfg::kTargetRadius * kPixelsPerMeter + 4.0 + 4.0 * static_cast<double>(a), 2.0,
                            aimers[a].color);
    }
}

void drawLabels(Canvas& canvas, const Scene& scene, const std::vector<Aimer>& aimers, int index, int total,
                double t) {
    const double dist = std::hypot(scene.truth.x, scene.truth.y);
    canvas.drawText(6, 6,
                    "SCENE " + std::to_string(index) + "/" + std::to_string(total) +
                        format("  DIST %.1fM  LIMIT %.2fS  W %+.1f", dist, scene.truth.timeLimit, scene.truth.w),
                    kTextScale, kText);
    canvas.drawText(6, 6 + kLineHeight,
                    format("SIGMA %.1fM  ", kVideoSigma) + (scene.outOfRange ? "OUT OF PRACTICE RANGE" : "IN PRACTICE RANGE"),
                    kTextScale, scene.outOfRange ? kObservedColor : kText);
    const std::string clock = format("T %.2fS", std::max(0.0, t));
    canvas.drawText(kWidth - 6 - textWidth(clock, kTextScale), 6 + 2 * kLineHeight, clock, kTextScale, kText);

    for (size_t a = 0; a < scene.shots.size(); ++a) {
        const int y = 6 + static_cast<int>(a + 2) * kLineHeight + 4;
        canvas.fillRect(6, y, 6 + 12, y + 12, aimers[a].color);
        canvas.drawText(24, y, aimers[a].label, kTextScale, aimers[a].color);
        const Shot& shot = scene.shots[a];
        if (t < shot.endTime) continue;  // 결과는 공이 멈춘 뒤에 보여 준다
        const std::string result = shot.result.hit ? format("HIT  E %+.1f%%", shot.energyDiff)
                                                   : format("MISS %.2fM", shot.result.closest);
        canvas.drawText(24 + 12 * 6 * kTextScale, y, result, kTextScale, shot.result.hit ? kHitColor : kMissColor);
    }
}

void renderFrame(Canvas& canvas, const Scene& scene, const std::vector<Aimer>& aimers, int index, int total,
                 double t) {
    drawField(canvas);
    drawTarget(canvas, scene.truth, scene.observed);
    drawShots(canvas, scene, aimers, t);
    drawLabels(canvas, scene, aimers, index, total, t);
}

void renderTitle(Canvas& canvas, const std::string& part, const std::string& title,
                 const std::vector<std::pair<std::string, Color>>& lines) {
    canvas.fill(kBackground);
    drawCentered(canvas, 70, part, 3, kDimText);
    drawCentered(canvas, 110, title, 3, kText);
    for (size_t i = 0; i < lines.size(); ++i)
        drawCentered(canvas, 170 + static_cast<int>(i) * 24, lines[i].first, kTextScale, lines[i].second);
}

// 2부 오른쪽 위 그래프: 단계별 명중률 (표적 200개). shown개 단계까지 점을 찍는다.
void drawLearnChart(Canvas& canvas, const std::vector<LearnStage>& stages, size_t shown) {
    static constexpr int kBoxLeft = 410, kBoxTop = 66, kBoxRight = 636, kBoxBottom = 206;
    static constexpr int kLeft = 440, kRight = 630, kTop = 88, kBottom = 170;
    canvas.fillRect(kBoxLeft, kBoxTop, kBoxRight, kBoxBottom, kChartBackground);
    canvas.drawText(kBoxLeft + 6, kBoxTop + 6, "HIT RATE  200 TARGETS", 1, kText);

    auto py = [](double rate) { return kBottom - (kBottom - kTop) * rate / 100.0; };
    const double step = static_cast<double>(kRight - kLeft) / static_cast<double>(stages.size());
    auto px = [&](size_t i) { return kLeft + step * (static_cast<double>(i) + 0.5); };

    for (int rate : {0, 50, 100}) {
        const double y = py(rate);
        canvas.fillRect(kLeft, static_cast<int>(y), kRight, static_cast<int>(y) + 1, kGrid);
        const std::string label = std::to_string(rate);
        canvas.drawText(kLeft - 4 - textWidth(label, 1), static_cast<int>(y) - 3, label, 1, kDimText);
    }
    for (double x = kLeft; x < kRight; x += 6.0)  // 목표 90% 점선
        canvas.fillRect(static_cast<int>(x), static_cast<int>(py(90.0)), static_cast<int>(x) + 3,
                        static_cast<int>(py(90.0)) + 1, kObservedColor);
    canvas.drawText(kLeft - 4 - textWidth("90", 1), static_cast<int>(py(90.0)) - 3, "90", 1, kObservedColor);

    for (size_t i = 0; i < stages.size(); ++i) {
        const std::string n = std::to_string(stages[i].throws);
        canvas.drawText(static_cast<int>(px(i)) - textWidth(n, 1) / 2 + 1, kBottom + 6, n, 1, kDimText);
    }
    canvas.drawText(kLeft + (kRight - kLeft - textWidth("PRACTICE THROWS N", 1)) / 2, kBottom + 20,
                    "PRACTICE THROWS N", 1, kDimText);

    for (size_t i = 0; i < shown; ++i) {
        if (i > 0)
            canvas.drawLine(px(i - 1), py(stages[i - 1].hitRate), px(i), py(stages[i].hitRate), 1.5, kEqnColor);
        canvas.fillCircle(px(i), py(stages[i].hitRate), i + 1 == shown ? 4.0 : 2.5, kEqnColor);
    }
}

void renderLearnFrame(Canvas& canvas, const std::vector<LearnStage>& stages, size_t index, const TargetSet& targets,
                      double t) {
    const LearnStage& stage = stages[index];
    drawField(canvas);
    for (const Sample& s : stage.practice) canvas.fillCircle(toPixelX(s.xObs), toPixelY(s.yObs), 1.0, kPracticeDot);
    for (size_t i = 0; i < targets.truth.size(); ++i) drawTarget(canvas, targets.truth[i], targets.observed[i]);
    for (size_t i = 0; i < stage.shots.size(); ++i) {
        const Shot& shot = stage.shots[i];
        drawTrail(canvas, shot, t, kEqnColor);
        if (t >= shot.endTime)  // 명중은 초록, 빗나감은 빨강 고리
            canvas.drawRing(toPixelX(targets.truth[i].x), toPixelY(targets.truth[i].y),
                            cfg::kTargetRadius * kPixelsPerMeter + 5.0, 2.5, shot.result.hit ? kHitColor : kMissColor);
    }

    const bool done = t >= shotsEnd(stage.shots);
    canvas.drawText(6, 6,
                    "STAGE " + std::to_string(index + 1) + "/" + std::to_string(stages.size()) +
                        format("  EQN MODEL  SIGMA %.1fM", kVideoSigma),
                    kTextScale, kText);
    canvas.drawText(6, 6 + kLineHeight, "PRACTICE THROWS N = " + std::to_string(stage.throws), kTextScale, kEqnColor);
    if (done) {
        const int numTargets = static_cast<int>(stage.shots.size());
        canvas.drawText(6, 6 + 2 * kLineHeight,
                        "HITS " + std::to_string(stage.hits) + "/" + std::to_string(numTargets),
                        kTextScale, stage.hits == numTargets ? kHitColor : kMissColor);
        canvas.drawText(6, 6 + 3 * kLineHeight, format("200 TARGETS  %.1f%% HIT", stage.hitRate), kTextScale, kText);
    }
    const std::string clock = format("T %.2fS", std::max(0.0, t));
    canvas.drawText(kWidth - 6 - textWidth(clock, kTextScale), 6 + 2 * kLineHeight, clock, kTextScale, kText);
    drawLearnChart(canvas, stages, done ? index + 1 : index);
}

}  // namespace

int main() {
    enableUtf8Console();
    const std::filesystem::path videoDir = "video";
    std::filesystem::create_directories(videoDir / "frames");

    // 0번 시행 데이터에 카메라 잡음을 넣고, 학습량을 달리해 모델 3개를 학습한다.
    std::vector<Sample> data = generateThrowSamples(cfg::kNumThrows, cfg::kThrowSeed);
    addObservationNoise(data, kVideoSigma, cfg::kNoiseSeed);
    const std::vector<Sample> few = selectFirstThrows(data, 10);
    const std::vector<Sample> many = selectFirstThrows(data, cfg::kNumThrows);
    const std::vector<Aimer> aimers = {
        {"POLY3 N=500", kPoly3Color, fitLsm(FeatureSet::Poly3, many)},
        {"EQN   N=10", kEqnFewColor, fitLsm(FeatureSet::MotionEquation, few)},
        {"EQN   N=500", kEqnColor, fitLsm(FeatureSet::MotionEquation, many)},
    };

    TargetSet in;
    in.truth = generateTargets(cfg::kNumEvalTargets, cfg::kTargetDistMin, cfg::kTargetDistMax, cfg::kTargetSeed);
    in.observed = observeTargets(in.truth, kVideoSigma, cfg::kTargetNoiseSeed);
    TargetSet out;
    out.truth = generateTargets(cfg::kNumEvalTargets, cfg::kTargetDistMax, cfg::kTargetDistMax * cfg::kOutOfRangeScale,
                                cfg::kTargetSeed + cfg::kOutOfRangeSeedOffset);
    out.observed = observeTargets(out.truth, kVideoSigma, cfg::kTargetNoiseSeed + cfg::kOutOfRangeSeedOffset);

    const std::filesystem::path yuvPath = videoDir / "throw_compare_640x320_30fps.yuv";
    std::ofstream yuv(yuvPath, std::ios::binary);
    if (!yuv) {
        std::printf("%s 을(를) 만들 수 없습니다.\n", yuvPath.string().c_str());
        return 1;
    }
    Canvas canvas(kWidth, kHeight);
    long long frames = 0;
    auto writeFrames = [&](int count) {
        for (int f = 0; f < count; ++f) canvas.writeYuv420(yuv);
        frames += count;
    };
    auto saveBmp = [&](const char* prefix, size_t number) {
        char name[32];
        std::snprintf(name, sizeof(name), "%s_%02d.bmp", prefix, static_cast<int>(number));
        canvas.writeBmp((videoDir / "frames" / name).string());
    };
    const int titleFrames = static_cast<int>(std::lround(kTitleSeconds * kFps));

    // ---------- 1부: 모델 비교 ----------
    renderTitle(canvas, "PART 1", "THREE AIMERS  SAME TARGET",
                {{"POLY3 N=500", kPoly3Color}, {"EQN   N=10", kEqnFewColor}, {"EQN   N=500", kEqnColor}});
    writeFrames(titleFrames);

    std::printf("[1부] 모델 비교\n");
    const std::vector<Scene> scenes = chooseScenes(aimers, in, out);
    const int total = static_cast<int>(scenes.size());
    for (int s = 0; s < total; ++s) {
        const Scene& scene = scenes[static_cast<size_t>(s)];
        const double end = shotsEnd(scene.shots);
        const int numFrames = static_cast<int>(std::ceil((kIntroSeconds + end + kHoldSeconds) * kFps));
        for (int f = 0; f < numFrames; ++f) {
            const double t = std::min(static_cast<double>(f) / kFps - kIntroSeconds, end);
            renderFrame(canvas, scene, aimers, s + 1, total, t);
            writeFrames(1);
        }
        saveBmp("scene", static_cast<size_t>(s + 1));

        std::printf("장면 %d: 거리 %5.2f m, 제한 %.2f s, %s |", s + 1, std::hypot(scene.truth.x, scene.truth.y),
                    scene.truth.timeLimit, scene.outOfRange ? "연습장 밖" : "연습장 안");
        for (size_t a = 0; a < scene.shots.size(); ++a)
            std::printf(" %s %s", aimers[a].label.c_str(), scene.shots[a].result.hit ? "명중" : "빗나감");
        std::printf("\n");
    }

    // ---------- 2부: 학습량에 따른 명중 (운동방정식 기반 모델) ----------
    TargetSet learnTargets;
    for (size_t i : chooseLearnTargets(aimers[kEqnMany].model, in)) {
        learnTargets.truth.push_back(in.truth[i]);
        learnTargets.observed.push_back(in.observed[i]);
    }
    std::vector<LearnStage> stages;
    for (int n : kLearnThrows) {
        LearnStage stage{n, selectFirstThrows(data, n), {}, 0, 0.0};
        const LsmModel model = fitLsm(FeatureSet::MotionEquation, stage.practice);
        for (size_t i = 0; i < learnTargets.truth.size(); ++i) {
            stage.shots.push_back(fireShot(model, learnTargets.truth[i], learnTargets.observed[i]));
            if (stage.shots.back().result.hit) ++stage.hits;
        }
        stage.hitRate = hitRate(model, in);
        stages.push_back(std::move(stage));
    }

    renderTitle(canvas, "PART 2", "HOW MUCH PRACTICE",
                {{"EQN MODEL  N = 1 TO 500 PRACTICE THROWS", kEqnColor},
                 {"SAME " + std::to_string(learnTargets.truth.size()) + " TARGETS AT EVERY STAGE", kText},
                 {"DOTS = OBSERVED PRACTICE POSITIONS", kDimText}});
    writeFrames(titleFrames);

    std::printf("\n[2부] 운동방정식 기반 모델의 학습량 (표적 %zu개)\n", learnTargets.truth.size());
    for (size_t k = 0; k < stages.size(); ++k) {
        const LearnStage& stage = stages[k];
        const double end = shotsEnd(stage.shots);
        const double hold = k + 1 == stages.size() ? kLastHoldSeconds : kLearnHoldSeconds;
        const int numFrames = static_cast<int>(std::ceil((kLearnIntroSeconds + end + hold) * kFps));
        for (int f = 0; f < numFrames; ++f) {
            const double t = std::min(static_cast<double>(f) / kFps - kLearnIntroSeconds, end);
            renderLearnFrame(canvas, stages, k, learnTargets, t);
            writeFrames(1);
        }
        saveBmp("learn", k + 1);
        std::printf("단계 %zu: 시험 투척 %3d회 (샘플 %4zu개) | 표적 %zu개 중 %d개 명중 | 표적 200개 명중률 %5.1f%%\n",
                    k + 1, stage.throws, stage.practice.size(), stage.shots.size(), stage.hits, stage.hitRate);
    }

    const double seconds = static_cast<double>(frames) / kFps;
    std::printf("\n프레임 %lld개 (%.1f초), %s\n", frames, seconds, yuvPath.string().c_str());
    std::printf("YUView 설정: 가로 %d, 세로 %d, YUV 4:2:0 8-bit (I420), %d fps\n", kWidth, kHeight, kFps);
    return 0;
}
