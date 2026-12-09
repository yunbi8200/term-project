"""F1 검증 결과 그래프: sim_check가 만든 CSV를 읽어 PNG로 저장한다.

실행 (저장소 최상위 폴더에서):
    python scripts/plot_sim_check.py

입력: results/dt_error.csv, results/sample_trajectory.csv
출력: results/dt_error.png, results/sample_trajectory.png
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path("results")
TARGET_RADIUS = 0.3                    # [m], src/config.h 의 kTargetRadius
TOLERANCE = 0.01 * TARGET_RADIUS       # 계획서 기준: 표적 반지름의 1%

plt.rcParams["font.family"] = "Malgun Gothic"   # 한글 라벨용 (Windows 기본 글꼴)
plt.rcParams["axes.unicode_minus"] = False


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {key: [float(r[key]) for r in rows] for key in rows[0]}


def plot_dt_error():
    d = read_csv(RESULTS / "dt_error.csv")
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.loglog(d["dt"], d["max_error_m"], "o-", label="측정 최대 오차 (200회 투척)")
    ax.loglog(d["dt"], d["theory_max_error_m"], "x--", label="이론 오차 ½|a|·t·dt")
    ax.loglog(d["dt"], d["mean_max_error_m"], "s:", label="투척별 최대 오차의 평균")
    ax.axhline(TOLERANCE, color="red", linewidth=1, label=f"기준 {TOLERANCE * 1000:.0f} mm (표적 반지름의 1%)")
    ax.set_xlabel("시간 간격 dt [s]")
    ax.set_ylabel("해석해 대비 위치 오차 [m]")
    ax.set_title("오일러 수치적분의 dt별 위치 오차")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "dt_error.png", dpi=150)


def plot_sample_trajectory():
    d = read_csv(RESULTS / "sample_trajectory.csv")
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(d["x_exact"], d["y_exact"], "-", linewidth=3, alpha=0.4, label="해석해")
    ax.plot(d["x"], d["y"], "--", linewidth=1.2, label="오일러 수치적분 (dt = 1e-4 s)")
    ax.set_xlabel("수평 위치 x [m]")
    ax.set_ylabel("높이 y [m]")
    ax.set_title("예시 투척 궤적: v0 = (8, 9.5) m/s, w = 0.7 m/s²")
    ax.set_aspect("equal")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "sample_trajectory.png", dpi=150)


if __name__ == "__main__":
    plot_dt_error()
    plot_sample_trajectory()
    print("저장: results/dt_error.png, results/sample_trajectory.png")
