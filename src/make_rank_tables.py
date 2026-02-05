import os
import pandas as pd

OUT_DIR = "output"
IN_FILE = os.path.join(OUT_DIR, "paths.csv")

OUT_STEPS = os.path.join(OUT_DIR, "rank_by_steps.csv")
OUT_ELEV = os.path.join(OUT_DIR, "rank_by_elevator.csv")
OUT_COMP = os.path.join(OUT_DIR, "rank_by_complexity.csv")

ELEVATOR_WEIGHT = 2.0


def _dense_rank(df: pd.DataFrame, sort_col: str) -> pd.Series:
    # 값이 같으면 같은 순위(1,1,2,2,3...)
    return df[sort_col].rank(method="dense", ascending=False).astype(int)


def _make_table(df: pd.DataFrame, sort_col: str, value_name: str, out_path: str):
    ranked = df.sort_values(sort_col, ascending=False).copy()
    ranked["순위"] = _dense_rank(ranked, sort_col)

    out = ranked[["순위", "station", "mvPathMgNo", "direction", sort_col]].copy()
    out.columns = ["순위", "역", "경로번호", "방면", value_name]

    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"✔ 생성: {out_path}")


def make_rank_tables():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(IN_FILE)

    df["complexity_score"] = df["steps"] + df["elevator_cnt"] * ELEVATOR_WEIGHT

    _make_table(df, "steps", "이동단계", OUT_STEPS)
    _make_table(df, "elevator_cnt", "엘리베이터횟수", OUT_ELEV)
    _make_table(df, "complexity_score", "복잡도점수", OUT_COMP)
