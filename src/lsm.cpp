#include "lsm.h"

#include <array>
#include <cmath>

namespace {

// x, y, w, t 의 지수 조합 (a, b, c, d): 특징 = x^a y^b w^c t^d, 차수 a+b+c+d <= degree
std::vector<std::array<int, 4>> monomialExponents(int degree) {
    std::vector<std::array<int, 4>> exps;
    for (int total = 0; total <= degree; ++total)
        for (int a = total; a >= 0; --a)
            for (int b = total - a; b >= 0; --b)
                for (int c = total - a - b; c >= 0; --c)
                    exps.push_back({a, b, c, total - a - b - c});
    return exps;
}

int polyDegree(FeatureSet set) {
    switch (set) {
        case FeatureSet::Poly1: return 1;
        case FeatureSet::Poly2: return 2;
        case FeatureSet::Poly3: return 3;
        default: return 0;
    }
}

// 정답 행렬 B (샘플 수 × 2): 각 샘플의 (v0x, v0y)
Eigen::MatrixXd buildTargetMatrix(const std::vector<Sample>& samples) {
    Eigen::MatrixXd b(static_cast<Eigen::Index>(samples.size()), 2);
    for (size_t i = 0; i < samples.size(); ++i) {
        b(static_cast<Eigen::Index>(i), 0) = samples[i].v0x;
        b(static_cast<Eigen::Index>(i), 1) = samples[i].v0y;
    }
    return b;
}

}  // namespace

const char* featureSetName(FeatureSet set) {
    switch (set) {
        case FeatureSet::Poly1: return "poly1";
        case FeatureSet::Poly2: return "poly2";
        case FeatureSet::Poly3: return "poly3";
        case FeatureSet::MotionEquation: return "eqn";
    }
    return "?";
}

Eigen::RowVectorXd makeFeatures(FeatureSet set, double x, double y, double w, double t) {
    if (set == FeatureSet::MotionEquation) {
        // 정답 관계 v0x = x/t - w t/2, v0y = y/t + g t/2 의 "모양"만 알려 준다. 계수는 LSM이 찾는다.
        Eigen::RowVectorXd f(5);
        f << 1.0, x / t, y / t, t, w * t;
        return f;
    }

    // 차수별 지수 조합 목록. static이라 처음 한 번만 만들고 이후에는 그대로 쓴다 (0번 칸은 비워 둠).
    static const std::vector<std::array<int, 4>> kExps[] = {
        {}, monomialExponents(1), monomialExponents(2), monomialExponents(3)};
    const std::vector<std::array<int, 4>>& exps = kExps[polyDegree(set)];
    const double base[4] = {x, y, w, t};

    // 특징 k = x^a · y^b · w^c · t^d : base[v]를 지수만큼 곱한다.

    Eigen::RowVectorXd f(static_cast<Eigen::Index>(exps.size()));
    for (size_t k = 0; k < exps.size(); ++k) {
        double value = 1.0;
        for (int v = 0; v < 4; ++v)
            for (int p = 0; p < exps[k][v]; ++p) value *= base[v];
        f(static_cast<Eigen::Index>(k)) = value;
    }
    return f;
}

Eigen::MatrixXd buildFeatureMatrix(FeatureSet set, const std::vector<Sample>& samples) {
    const Eigen::Index cols = makeFeatures(set, 1.0, 1.0, 1.0, 1.0).size();
    Eigen::MatrixXd a(static_cast<Eigen::Index>(samples.size()), cols);
    for (size_t i = 0; i < samples.size(); ++i) {
        const Sample& s = samples[i];
        a.row(static_cast<Eigen::Index>(i)) = makeFeatures(set, s.xObs, s.yObs, s.w, s.t);
    }
    return a;
}

LsmModel fitLsm(FeatureSet set, const std::vector<Sample>& train, Solver solver) {
    const Eigen::MatrixXd a = buildFeatureMatrix(set, train);
    const Eigen::MatrixXd b = buildTargetMatrix(train);

    LsmModel model{set, {}};
    if (solver == Solver::QR) {
        model.coef = a.colPivHouseholderQr().solve(b);
    } else {
        // 정규방정식: A^T A c = A^T b
        const Eigen::MatrixXd ata = a.transpose() * a;
        const Eigen::MatrixXd atb = a.transpose() * b;
        model.coef = ata.ldlt().solve(atb);
    }
    return model;
}

Eigen::Vector2d predictVelocity(const LsmModel& model, double x, double y, double w, double t) {
    return (makeFeatures(model.features, x, y, w, t) * model.coef).transpose();
}

double velocityRmse(const LsmModel& model, const std::vector<Sample>& samples) {
    if (samples.empty()) return 0.0;
    double sumSq = 0.0;
    for (const Sample& s : samples) {
        const Eigen::Vector2d v = predictVelocity(model, s.xObs, s.yObs, s.w, s.t);
        sumSq += (v.x() - s.v0x) * (v.x() - s.v0x) + (v.y() - s.v0y) * (v.y() - s.v0y);
    }
    return std::sqrt(sumSq / static_cast<double>(samples.size()));
}

double conditionNumber(const Eigen::MatrixXd& a) {
    const Eigen::VectorXd sv = Eigen::BDCSVD<Eigen::MatrixXd>(a).singularValues();
    return sv(0) / sv(sv.size() - 1);
}
