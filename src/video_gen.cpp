// F6 YUV 영상: 학습량·모델별 발사 결과 비교
//
// 카메라 잡음 sigma = 0.1 m(표적 반지름의 1/3), 반복 실험 0번 시행의 데이터와 표적을 쓴다.
// 장면마다 같은 표적에 세 조준기의 공을 동시에 던진다.
//   POLY3 N=500: 3차 다항식, 시험 투척 500회로 학습
//   EQN N=10   : 운동방정식 기반 모델, 시험 투척 10회로 학습
//   EQN N=500  : 운동방정식 기반 모델, 시험 투척 500회로 학습
// 장면 고르기: 보통 표적 1개 → 학습량에 따라 결과가 갈린 표적(10회는 빗나가고 500회는 명중) 최대 3개
//            → POLY3이 맞힌 표적 1개 → 보통 표적으로 연습장 안 6개를 채움 → 연습장 밖 표적 2개
//
// 출력: video/throw_compare_640x320_30fps.yuv  (YUView: 640x320, YUV 4:2:0 8bit, 30 fps)
//       video/frames/scene_NN.bmp               (장면마다 마지막 프레임)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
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
constexpr double kTrailStep = 1.0 / 60.0;  // 궤적 선을 그릴 때 점 간격 [s]
constexpr int kTextScale = 2;
constexpr int kLineHeight = 18;  // 글자 줄 간격 [픽셀]

constexpr double kVideoSigma = cfg::kTargetRadius / 3.0;  // 카메라 잡음 [m]
constexpr int kNumInRangeScenes = 6;
constexpr int kNumOutOfRangeScenes = 2;
constexpr int kMaxSplitScenes = 3;  // 학습량에 따라 결과가 갈린 장면 최대 수

const Color kBackground{18, 22, 30};
const Color kGrid{36, 42, 56};
const Color kGround{120, 120, 120};
const Color kPracticeArc{95, 95, 125};
const Color kTargetColor{240, 240, 240};
const Color kObservedColor{250, 220, 90};
const Color kText{220, 220, 220};
const Color kHitColor{90, 220, 110};
const Color kMissColor{240, 80, 80};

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

Shot fireShot(const Aimer& aimer, const Target& truth, const Target& observed) {
    Shot shot;
    shot.choice = chooseMinEnergyLaunch(
        [&aimer](double x, double y, double w, double t) { return predictVelocity(aimer.model, x, y, w, t); },
        observed);
    shot.result = simulateShot(shot.choice.launch, truth);
    shot.path = simulateEuler(shot.choice.launch, cfg::kSimDt, truth.timeLimit);
    shot.endTime = shot.result.hit ? shot.result.time : shot.path.back().t;
    const double ref = referenceSolution(truth).energy;
    shot.energyDiff = (shot.choice.energy - ref) / ref * 100.0;
    return shot;
}

Scene makeScene(const std::vector<Aimer>& aimers, const Target& truth, const Target& observed, bool outOfRange) {
    Scene scene{truth, observed, outOfRange, {}};
    for (const Aimer& a : aimers) scene.shots.push_back(fireShot(a, truth, observed));
    return scene;
}

// 조준기 번호
constexpr size_t kPoly3 = 0;
constexpr size_t kEqnFew = 1;
constexpr size_t kEqnMany = 2;

std::vector<Scene> chooseScenes(const std::vector<Aimer>& aimers) {
    const std::vector<Target> inTruth =
        generateTargets(cfg::kNumEvalTargets, cfg::kTargetDistMin, cfg::kTargetDistMax, cfg::kTargetSeed);
    const std::vector<Target> inObserved = observeTargets(inTruth, kVideoSigma, cfg::kTargetNoiseSeed);
    const std::vector<Target> outTruth =
        generateTargets(cfg::kNumEvalTargets, cfg::kTargetDistMax, cfg::kTargetDistMax * cfg::kOutOfRangeScale,
                        cfg::kTargetSeed + cfg::kOutOfRangeSeedOffset);
    const std::vector<Target> outObserved =
        observeTargets(outTruth, kVideoSigma, cfg::kTargetNoiseSeed + cfg::kOutOfRangeSeedOffset);

    std::vector<Scene> all;
    for (size_t i = 0; i < inTruth.size(); ++i) all.push_back(makeScene(aimers, inTruth[i], inObserved[i], false));

    auto hit = [](const Scene& s, size_t a) { return s.shots[a].result.hit; };
    std::vector<bool> used(all.size(), false);
    auto take = [&](auto condition, int count, std::vector<Scene>& out) {
        for (size_t i = 0; i < all.size() && count > 0; ++i)
            if (!used[i] && condition(all[i])) {
                used[i] = true;
                out.push_back(all[i]);
                --count;
            }
    };
    auto ordinary = [&](const Scene& s) { return hit(s, kEqnFew) && hit(s, kEqnMany) && !hit(s, kPoly3); };

    std::vector<Scene> scenes;
    take(ordinary, 1, scenes);
    take([&](const Scene& s) { return !hit(s, kEqnFew) && hit(s, kEqnMany); }, kMaxSplitScenes, scenes);
    take([&](const Scene& s) { return hit(s, kPoly3) && hit(s, kEqnMany); }, 1, scenes);
    take(ordinary, kNumInRangeScenes - static_cast<int>(scenes.size()), scenes);
    for (int i = 0; i < kNumOutOfRangeScenes; ++i)
        scenes.push_back(makeScene(aimers, outTruth[static_cast<size_t>(i)], outObserved[static_cast<size_t>(i)], true));
    return scenes;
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

void drawTarget(Canvas& canvas, const Scene& scene) {
    const double r = cfg::kTargetRadius * kPixelsPerMeter;
    canvas.drawRing(toPixelX(scene.truth.x), toPixelY(scene.truth.y), r, 2.0, kTargetColor);
    // 카메라가 본 표적 위치 (+ 표시)
    const double ox = toPixelX(scene.observed.x);
    const double oy = toPixelY(scene.observed.y);
    canvas.drawLine(ox - 5, oy, ox + 5, oy, 1.5, kObservedColor);
    canvas.drawLine(ox, oy - 5, ox, oy + 5, 1.5, kObservedColor);
}

void drawShots(Canvas& canvas, const Scene& scene, const std::vector<Aimer>& aimers, double t) {
    for (size_t a = 0; a < scene.shots.size(); ++a) {
        const Shot& shot = scene.shots[a];
        const double until = std::min(t, shot.endTime);
        if (until <= 0.0) {
            canvas.fillCircle(toPixelX(0.0), toPixelY(0.0), 5.0, aimers[a].color);
            continue;
        }
        const BallState* prev = &shot.path.front();
        for (double s = kTrailStep; s < until + kTrailStep; s += kTrailStep) {
            const BallState& cur = stateAt(shot.path, std::min(s, until));
            canvas.drawLine(toPixelX(prev->x), toPixelY(prev->y), toPixelX(cur.x), toPixelY(cur.y), 2.0,
                            aimers[a].color);
            prev = &cur;
        }
        canvas.fillCircle(toPixelX(prev->x), toPixelY(prev->y), 5.0, aimers[a].color);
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
    canvas.drawText(kWidth - 6 - static_cast<int>(clock.size()) * 6 * kTextScale, 6 + 2 * kLineHeight, clock,
                    kTextScale, kText);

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
    drawTarget(canvas, scene);
    drawShots(canvas, scene, aimers, t);
    drawLabels(canvas, scene, aimers, index, total, t);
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
        {"POLY3 N=500", {255, 150, 40}, fitLsm(FeatureSet::Poly3, many)},
        {"EQN   N=10", {230, 90, 210}, fitLsm(FeatureSet::MotionEquation, few)},
        {"EQN   N=500", {70, 200, 255}, fitLsm(FeatureSet::MotionEquation, many)},
    };

    const std::vector<Scene> scenes = chooseScenes(aimers);
    const std::filesystem::path yuvPath = videoDir / "throw_compare_640x320_30fps.yuv";
    std::ofstream yuv(yuvPath, std::ios::binary);
    if (!yuv) {
        std::printf("%s 을(를) 만들 수 없습니다.\n", yuvPath.string().c_str());
        return 1;
    }

    Canvas canvas(kWidth, kHeight);
    long long frames = 0;
    const int total = static_cast<int>(scenes.size());
    for (int s = 0; s < total; ++s) {
        const Scene& scene = scenes[static_cast<size_t>(s)];
        double end = 0.0;
        for (const Shot& shot : scene.shots) end = std::max(end, shot.endTime);

        const int numFrames = static_cast<int>(std::ceil((kIntroSeconds + end + kHoldSeconds) * kFps));
        for (int f = 0; f < numFrames; ++f) {
            const double t = std::min(static_cast<double>(f) / kFps - kIntroSeconds, end);
            renderFrame(canvas, scene, aimers, s + 1, total, t);
            canvas.writeYuv420(yuv);
            ++frames;
        }
        char name[32];
        std::snprintf(name, sizeof(name), "scene_%02d.bmp", s + 1);
        canvas.writeBmp((videoDir / "frames" / name).string());

        std::printf("장면 %d: 거리 %5.2f m, 제한 %.2f s, %s |", s + 1, std::hypot(scene.truth.x, scene.truth.y),
                    scene.truth.timeLimit, scene.outOfRange ? "연습장 밖" : "연습장 안");
        for (size_t a = 0; a < scene.shots.size(); ++a)
            std::printf(" %s %s", aimers[a].label.c_str(), scene.shots[a].result.hit ? "명중" : "빗나감");
        std::printf("\n");
    }

    const double seconds = static_cast<double>(frames) / kFps;
    std::printf("\n프레임 %lld개 (%.1f초), %s\n", frames, seconds, yuvPath.string().c_str());
    std::printf("YUView 설정: 가로 %d, 세로 %d, YUV 4:2:0 8-bit (I420), %d fps\n", kWidth, kHeight, kFps);
    return 0;
}
