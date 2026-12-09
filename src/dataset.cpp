#include "dataset.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <random>
#include <set>

#include "config.h"
#include "physics.h"

namespace {

// 연습 기록으로 남길 수 있는 위치: 필드 안이면서 발사점에서 연습장 반경 이내
bool insidePractice(double x, double y) {
    const bool inField = x >= 0.0 && x <= cfg::kFieldWidth && y >= 0.0 && y <= cfg::kFieldHeight;
    return inField && x * x + y * y <= cfg::kPracticeRange * cfg::kPracticeRange;
}

// 투척 번호마다 묶음을 정해 둔 목록 (비율대로 채운 뒤 섞는다)
std::vector<Split> assignSplits(int numThrows, std::mt19937& rng) {
    const int numTrain = static_cast<int>(std::lround(numThrows * cfg::kTrainRatio));
    const int numValidation = static_cast<int>(std::lround(numThrows * cfg::kValidationRatio));

    std::vector<Split> splits(numThrows, Split::Test);
    std::fill_n(splits.begin(), numTrain, Split::Train);
    std::fill_n(splits.begin() + numTrain, numValidation, Split::Validation);
    std::shuffle(splits.begin(), splits.end(), rng);
    return splits;
}

}  // namespace

std::vector<Sample> generateThrowSamples(int numThrows, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> speed(cfg::kSpeedMin, cfg::kSpeedMax);
    std::uniform_real_distribution<double> wind(cfg::kWindMin, cfg::kWindMax);

    const std::vector<Split> splits = assignSplits(numThrows, rng);
    const size_t recordEvery = static_cast<size_t>(std::lround(cfg::kRecordInterval / cfg::kSimDt));

    std::vector<Sample> samples;
    for (int id = 0; id < numThrows; ++id) {
        Launch launch;
        launch.v0x = speed(rng);
        launch.v0y = speed(rng);
        launch.w = wind(rng);

        const std::vector<BallState> path = simulateEuler(launch, cfg::kSimDt, cfg::kTimeLimitMax);

        // t = 0 은 기록하지 않는다 (위치 / 시간 특징을 만들 때 0으로 나누게 됨)
        for (size_t i = recordEvery; i < path.size(); i += recordEvery) {
            const BallState& s = path[i];
            if (!insidePractice(s.x, s.y)) continue;  // 연습장 밖 위치는 기록하지 않는다
            samples.push_back({id, splits[id], launch.w, s.t, s.x, s.y, s.x, s.y, launch.v0x, launch.v0y});
        }
    }
    return samples;
}

void addObservationNoise(std::vector<Sample>& samples, double sigma, unsigned seed) {
    if (sigma <= 0.0) return;
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0.0, sigma);
    for (Sample& s : samples) {
        s.xObs = s.xTrue + noise(rng);
        s.yObs = s.yTrue + noise(rng);
    }
}

std::vector<Sample> selectSplit(const std::vector<Sample>& samples, Split split) {
    std::vector<Sample> out;
    std::copy_if(samples.begin(), samples.end(), std::back_inserter(out),
                 [split](const Sample& s) { return s.split == split; });
    return out;
}

std::vector<Sample> selectFirstThrows(const std::vector<Sample>& samples, int n) {
    std::set<int> ids;
    for (const Sample& s : samples) ids.insert(s.throwId);
    std::set<int> keep;
    for (int id : ids) {
        if (static_cast<int>(keep.size()) == n) break;
        keep.insert(id);
    }
    std::vector<Sample> out;
    std::copy_if(samples.begin(), samples.end(), std::back_inserter(out),
                 [&keep](const Sample& s) { return keep.count(s.throwId) > 0; });
    return out;
}

const char* splitName(Split split) {
    switch (split) {
        case Split::Train: return "train";
        case Split::Validation: return "val";
        case Split::Test: return "test";
    }
    return "?";
}

bool writeSamplesCsv(const std::string& path, const std::vector<Sample>& samples) {
    std::ofstream out(path);
    if (!out) return false;
    out << std::setprecision(10);
    out << "throw_id,split,w,t,x_obs,y_obs,x_true,y_true,v0x,v0y\n";
    for (const Sample& s : samples) {
        out << s.throwId << ',' << splitName(s.split) << ',' << s.w << ',' << s.t << ','
            << s.xObs << ',' << s.yObs << ',' << s.xTrue << ',' << s.yTrue << ','
            << s.v0x << ',' << s.v0y << '\n';
    }
    return static_cast<bool>(out);
}
