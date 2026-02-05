import os
import unicodedata
import pandas as pd

OUT_DIR = "output"
IN_FILE = os.path.join(OUT_DIR, "paths.csv")
OUT_TOP10 = os.path.join(OUT_DIR, "top10_stations.csv")

ELEVATOR_WEIGHT = 2.0
TOP_N = 10


def _norm_station(name: str) -> str:
    return unicodedata.normalize("NFC", str(name)).strip()


def select_top10_unique_stations():
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(IN_FILE)
    df["station_norm"] = df["station"].map(_norm_station)
    df["complexity_score"] = df["steps"] + df["elevator_cnt"] * ELEVATOR_WEIGHT

    rows = []
    for st, g in df.groupby("station_norm"):
        g = g.sort_values("complexity_score", ascending=False)

        max_c = float(g["complexity_score"].iloc[0])
        top3_avg = float(g["complexity_score"].head(3).mean())
        avg_steps = float(g["steps"].mean())
        avg_elev = float(g["elevator_cnt"].mean())
        path_count = int(len(g))

        station_display = g["station"].iloc[0]

        rows.append({
            "역": station_display,
            "max_complexity": round(max_c, 2),
            "top3_avg_complexity": round(top3_avg, 2),
            "avg_steps": round(avg_steps, 2),
            "avg_elevator": round(avg_elev, 2),
            "path_count": path_count,
        })

    station_df = pd.DataFrame(rows)

    station_df = station_df.sort_values(
        ["max_complexity", "top3_avg_complexity", "avg_steps", "avg_elevator", "path_count"],
        ascending=False
    ).reset_index(drop=True)

    top10 = station_df.head(TOP_N).copy()
    top10.insert(0, "우선순위", range(1, len(top10) + 1))

    out = top10[["우선순위", "역", "max_complexity", "top3_avg_complexity", "path_count"]].copy()
    out.columns = ["우선순위", "역", "대표_복잡도(최대)", "복잡도_상위3개평균", "경로수"]

    out.to_csv(OUT_TOP10, index=False, encoding="utf-8-sig")
    print(f"✔ 생성: {OUT_TOP10}")
    print("정렬 기준: 대표_복잡도(최대) → 복잡도_상위3개평균 → 평균단계 → 평균엘리베이터 → 경로수")
