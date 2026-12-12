#pragma once

#include <string>
#include <vector>

// 학습·검증·평가 데이터 묶음. 같은 투척에서 나온 점들은 항상 같은 묶음에 들어간다.
enum class Split { Train, Validation, Test };

// 시험 투척 궤적 위의 관측 한 줄 = LSM 학습 샘플 하나
//   입력: (xObs, yObs, w, t)   정답: (v0x, v0y)
//   의미: "공을 (x, y)에 t초 만에 보내려면 처음 속도가 (v0x, v0y)여야 한다"
struct Sample {
    int throwId;          // 몇 번째 투척인지
    Split split;          // 이 투척이 속한 묶음
    double w;             // 수평 외란 가속도 [m/s^2]
    double t;             // 던진 뒤 경과 시간 [s]
    double xTrue, yTrue;  // 실제 위치 [m]
    double xObs, yObs;    // 관측 위치 = 실제 위치 + 측정 잡음 [m]
    double v0x, v0y;      // 정답: 그 공을 던진 초기 속도 [m/s]
};

// 랜덤 시험 투척을 numThrows번 시뮬레이션하고, 기록 간격마다 연습장(필드 안, 발사점에서 kPracticeRange 이내)에
// 있는 위치를 샘플로 남긴다.
// 이 단계의 관측 위치는 실제 위치와 같다. 잡음은 addObservationNoise로 따로 넣는다.
// 투척 단위로 학습/검증/평가를 무작위로 나눈다 (비율은 config.h).
std::vector<Sample> generateThrowSamples(int numThrows, unsigned seed);

// 관측 위치에 평균 0, 표준편차 sigma [m]인 정규분포 잡음을 더한다.
// 실제 위치, 시간, 외란, 정답 속도는 바꾸지 않는다.
void addObservationNoise(std::vector<Sample>& samples, double sigma, unsigned seed);

// 지정한 묶음에 속한 샘플만 골라낸다.
std::vector<Sample> selectSplit(const std::vector<Sample>& samples, Split split);

// 투척 번호가 작은 순서로 n개 투척의 샘플만 남긴다 (학습량을 줄여 보는 실험용).
// samples는 투척 번호 순서로 정렬돼 있어야 한다 (generateThrowSamples와 selectSplit의 결과는 항상 그렇다).
std::vector<Sample> selectFirstThrows(const std::vector<Sample>& samples, int n);

const char* splitName(Split split);

// CSV로 저장한다. 성공하면 true.
bool writeSamplesCsv(const std::string& path, const std::vector<Sample>& samples);
