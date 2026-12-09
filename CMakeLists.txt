cmake_minimum_required(VERSION 3.16)
project(throw_lsm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options(/utf-8 /W4)
else()
    add_compile_options(-Wall -Wextra)
endif()

# 물리 시뮬레이터 (F1)
add_library(physics src/physics.cpp)
target_include_directories(physics PUBLIC src)

# F1 검증: dt별 해석해 대비 오차
add_executable(sim_check src/sim_check.cpp)
target_link_libraries(sim_check PRIVATE physics)

# Visual Studio에서 실행(Ctrl+F5)할 때 results/ 폴더가 저장소 최상위에 생기도록 작업 폴더 지정
set_target_properties(sim_check PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT sim_check)
