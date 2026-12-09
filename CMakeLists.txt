cmake_minimum_required(VERSION 3.16)
project(throw_lsm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options(/utf-8 /W4)
else()
    add_compile_options(-Wall -Wextra)
endif()

# 공통 부품: 물리 시뮬레이터(F1), 시험 투척 데이터(F2), LSM(F3), 조준·판정(F4·F5), 그리기·YUV(F6), 통계, 콘솔 설정
add_library(core
    src/physics.cpp
    src/dataset.cpp
    src/lsm.cpp
    src/console.cpp
    src/stats.cpp
    src/aim.cpp
    src/canvas.cpp
)
target_include_directories(core PUBLIC src)
# Eigen 3.4.0 (헤더 전용, third_party/eigen, MPL2 라이선스). SYSTEM: 라이브러리 내부 경고는 표시하지 않음
target_include_directories(core SYSTEM PUBLIC third_party/eigen)

# 실행 프로그램 목록
set(PROGRAMS
    sim_check   # F1 검증: dt별 해석해 대비 오차
    data_gen    # F2 시험 투척 데이터 생성
    lsm_eval    # F3 LSM 회귀 모델 비교·학습 곡선
    aim_eval    # F4·F5 최소 에너지 조준, 명중 판정, 기준 해 비교
    video_gen   # F6 학습량·모델별 발사 결과 비교 YUV 영상
)

foreach(prog ${PROGRAMS})
    add_executable(${prog} src/${prog}.cpp)
    target_link_libraries(${prog} PRIVATE core)
    # Visual Studio에서 실행(Ctrl+F5)할 때 results/, data/ 가 저장소 최상위에 생기도록 작업 폴더 지정
    set_target_properties(${prog} PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
endforeach()

set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT aim_eval)
