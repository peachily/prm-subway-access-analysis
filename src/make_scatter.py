import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

OUT_DIR = "output"
FIG_DIR = "figures"
IN_FILE = os.path.join(OUT_DIR, "paths.csv")
OUT_FIG = os.path.join(FIG_DIR, "scatter_steps_vs_elevator.png")


def _set_korean_font():
    candidates = ["Apple SD Gothic Neo", "AppleGothic", "NanumGothic", "Malgun Gothic"]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def make_scatter():
    os.makedirs(FIG_DIR, exist_ok=True)
    _set_korean_font()

    df = pd.read_csv(IN_FILE)

    plt.figure(figsize=(9, 7))
    plt.scatter(df["steps"], df["elevator_cnt"], alpha=0.6)

    plt.xlabel("이동 단계 수")
    plt.ylabel("엘리베이터 이용 횟수")
    plt.title("교통약자 이동 경로 분포 (전체 경로)")

    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=160)
    plt.close()

    print(f"✔ 저장: {OUT_FIG}")
