"""결과 그래프: C++ 프로그램들이 만든 results/*.csv를 읽어 PNG로 저장한다.

실행 (저장소 최상위 폴더에서, sim_check · lsm_eval · aim_eval · video_gen 실행 후):
    python scripts/plot_results.py

출력 (results/)
    f1_dt_error.png              dt별 오일러 위치 오차 (측정 vs 이론, 기준 3 mm)
    f3_velocity_rmse_by_noise.png 측정 잡음별 초기 속도 예측 오차 (모델 4개)
    f5_hit_rate_by_noise.png      측정 잡음별 명중률 (모델 4개 + 물리 공식 상한선)
    f5_learning_curve.png         시험 투척 수별 명중률 (잡음 0, 0.1 m)
    f5_in_vs_out_of_range_sigma0.1.png 연습장 안/밖 표적의 명중률과 에너지 차이율 (잡음 0.1 m)
    f6_video_scene02.png, f6_video_scene07.png  YUV 영상 1부 장면 캡처 (video/frames/*.bmp 변환)
    f6_video_learn03.png, f6_video_learn04.png  YUV 영상 2부 학습량 단계 캡처 (N = 5, 10)
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

RESULTS = Path("results")
FRAMES = Path("video/frames")
TARGET_RADIUS = 0.3               # [m], src/config.h 의 kTargetRadius
TOLERANCE = 0.01 * TARGET_RADIUS  # 계획서 기준: 표적 반지름의 1%
SIGMAS = [0.0, 0.03, 0.1, 0.3]    # src/config.h 의 kNoiseSigmas
FOCUS_SIGMA = 0.1                 # 표적 반지름의 1/3 (계획서 측정 잡음 조건)

# 색: 모델마다 고정 (모든 그래프에서 같은 모델 = 같은 색). 검증된 기본 범주 팔레트 1~4번 순서.
MODELS = ["eqn", "poly3", "poly2", "poly1"]
MODEL_COLOR = {"eqn": "#257de0", "poly3": "#f47230", "poly2": "#00b894", "poly1": "#f2a600"}
MODEL_LABEL = {"eqn": "운동방정식 기반", "poly3": "3차 다항", "poly2": "2차 다항", "poly1": "1차 다항"}
REFERENCE_COLOR = "#8c8c8c"  # 비교 기준선(이론값, 물리 공식)은 회색 점선
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
IN_COLOR, OUT_COLOR = "#257de0", "#84b9f3"  # 연습장 안/밖: 같은 색상의 진하기 2단계 + 밖은 빗금

plt.rcParams.update({
    "font.family": "Malgun Gothic",  # 한글 (Windows 기본 글꼴)
    "axes.unicode_minus": False,
    "mathtext.fontset": "dejavusans",  # 로그 눈금 10^-4 의 지수 글꼴
    "figure.dpi": 160,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "axes.edgecolor": "#c8c8c8",
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "legend.frameon": False,
    "legend.labelcolor": TEXT,
    "lines.linewidth": 2.0,
})
MARKER = dict(marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.5)


def read_csv(name):
    with open(RESULTS / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(RESULTS / name, facecolor="white")
    plt.close(fig)
    print("저장:", RESULTS / name)


def plot_dt_error():
    rows = read_csv("dt_error.csv")
    dt = [float(r["dt"]) for r in rows]
    measured = [float(r["max_error_m"]) * 1000 for r in rows]
    theory = [float(r["theory_max_error_m"]) * 1000 for r in rows]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.loglog(dt, theory, color=REFERENCE_COLOR, linestyle="--", linewidth=1.5, label="이론값 ½|a|·t·dt")
    ax.loglog(dt, measured, color=MODEL_COLOR["eqn"], linestyle="none", label="측정값", **MARKER)
    ax.axhline(TOLERANCE * 1000, color="#ec4647", linewidth=1.2, label="기준 3 mm")
    ax.set_xlabel("시간 간격 dt [s]")
    ax.set_ylabel("최대 위치 오차 [mm]")
    # 로그 눈금 글자를 직접 지정 (한글 글꼴에 수학 기호 빼기(−)가 없어 10^-4 표기가 깨지므로)
    ax.minorticks_off()
    ax.set_xticks(dt, [f"{d:g}" for d in dt])
    yticks = [0.5, 1, 3, 10, 30, 100]
    ax.set_yticks(yticks, [f"{y:g}" for y in yticks])
    ax.grid(True, which="major", axis="both")
    ax.legend(loc="upper left")
    save(fig, "f1_dt_error.png")


def plot_model_lines(ax, values, stds):
    """x = 잡음 4단계(범주), 모델별 선 + 표준편차 막대."""
    xs = list(range(len(SIGMAS)))
    for m in MODELS:
        ax.errorbar(xs, values[m], yerr=stds[m], color=MODEL_COLOR[m], capsize=3, elinewidth=1,
                    label=MODEL_LABEL[m], **MARKER)
    ax.set_xticks(xs, [f"{s:g}" for s in SIGMAS])
    ax.set_xlim(-0.3, len(SIGMAS) - 0.7)
    ax.set_xlabel("측정 잡음 σ [m]")


def plot_rmse_by_noise():
    rows = read_csv("lsm_model_comparison.csv")
    values, stds = defaultdict(list), defaultdict(list)
    for r in rows:
        values[r["model"]].append(float(r["rmse_test_mean"]))
        stds[r["model"]].append(float(r["rmse_test_std"]))

    fig, ax = plt.subplots(figsize=(7, 4.2))
    plot_model_lines(ax, values, stds)
    ax.set_ylim(0, 4.2)  # 위쪽은 범례 자리
    ax.set_ylabel("초기 속도 예측 오차 RMSE [m/s]")
    ax.legend(loc="upper left", ncol=4)
    save(fig, "f3_velocity_rmse_by_noise.png")


def plot_hit_rate_by_noise():
    rows = [r for r in read_csv("aim_comparison.csv") if r["range"] == "in"]
    values, stds = defaultdict(list), defaultdict(list)
    for r in rows:
        values[r["aimer"]].append(float(r["hit_rate_mean"]))
        stds[r["aimer"]].append(float(r["hit_rate_std"]))

    fig, ax = plt.subplots(figsize=(7, 4.2))
    xs = list(range(len(SIGMAS)))
    ax.plot(xs, values["formula"], color=REFERENCE_COLOR, linestyle="--", linewidth=1.5, label="물리 공식")
    plot_model_lines(ax, values, stds)
    ax.set_ylim(0, 105)
    ax.set_ylabel("명중률 [%]")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.55))
    save(fig, "f5_hit_rate_by_noise.png")


def plot_learning_curve():
    rows = read_csv("aim_learning_curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, sigma in zip(axes, [0.0, FOCUS_SIGMA]):
        for m in MODELS:
            sel = [r for r in rows if r["model"] == m and abs(float(r["sigma"]) - sigma) < 1e-9]
            n = [int(r["throws"]) for r in sel]
            mean = [float(r["hit_rate_mean"]) for r in sel]
            std = [float(r["hit_rate_std"]) for r in sel]
            ax.fill_between(n, [a - b for a, b in zip(mean, std)], [a + b for a, b in zip(mean, std)],
                            color=MODEL_COLOR[m], alpha=0.12, linewidth=0)
            ax.plot(n, mean, color=MODEL_COLOR[m], label=MODEL_LABEL[m], **MARKER)
        ax.axhline(90, color=REFERENCE_COLOR, linestyle="--", linewidth=1.2, label="목표 90%")
        ax.set_xscale("log")
        ax.set_xticks([10, 20, 50, 100, 200, 500], ["10", "20", "50", "100", "200", "500"])
        ax.minorticks_off()
        ax.set_xlim(8, 650)
        ax.set_ylim(0, 105)
        ax.set_xlabel("시험 투척 수")
        ax.set_title(f"σ = {sigma:g} m")  # 두 칸을 구분하는 표시
    axes[0].set_ylabel("명중률 [%]")
    axes[0].legend(loc="center left", bbox_to_anchor=(0.0, 0.6))
    save(fig, "f5_learning_curve.png")


def plot_in_vs_out():
    rows = [r for r in read_csv("aim_comparison.csv") if abs(float(r["sigma"]) - FOCUS_SIGMA) < 1e-9]
    get = {(r["range"], r["aimer"]): r for r in rows}

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    width = 0.38
    xs = list(range(len(MODELS)))
    panels = [("hit_rate", "명중률 [%]"), ("energy_diff", "|에너지 차이율| [%]")]
    for ax, (key, ylabel) in zip(axes, panels):
        for offset, rng, color, hatch, name in [(-width / 2, "in", IN_COLOR, None, "연습장 안 (3~10 m)"),
                                                (width / 2, "out", OUT_COLOR, "///", "연습장 밖 (10~13 m)")]:
            vals = [float(get[(rng, m)][f"{key}_mean"]) for m in MODELS]
            ax.bar([x + offset for x in xs], vals, width, color=color, hatch=hatch, edgecolor="white",
                   linewidth=1.5, label=name)
        ax.set_xticks(xs, [MODEL_LABEL[m] for m in MODELS])
        ax.set_xlabel("모델")
        ax.set_ylabel(ylabel)
    axes[0].legend(loc="upper right")
    save(fig, f"f5_in_vs_out_of_range_sigma{FOCUS_SIGMA:g}.png")


def save_video_captures():
    captures = [("scene", 2), ("scene", 7), ("learn", 3), ("learn", 4)]
    for kind, number in captures:
        src = FRAMES / f"{kind}_{number:02d}.bmp"
        if not src.exists():
            print("건너뜀 (video_gen을 먼저 실행):", src)
            continue
        dst = RESULTS / f"f6_video_{kind}{number:02d}.png"
        Image.open(src).save(dst)
        print("저장:", dst)


if __name__ == "__main__":
    plot_dt_error()
    plot_rmse_by_noise()
    plot_hit_rate_by_noise()
    plot_learning_curve()
    plot_in_vs_out()
    save_video_captures()
