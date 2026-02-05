import json
import os
import re
import pandas as pd

DATA_DIR = "data"
OUT_DIR = "output"
OUT_PATHS = os.path.join(OUT_DIR, "paths.csv")

ELEV_KEYWORD = "엘리베이터"


def _clean_step_text(s: str) -> str:
    s = re.sub(r"^\s*\d+\)\s*", "", str(s).strip())
    return s


def build_paths_from_json():
    os.makedirs(OUT_DIR, exist_ok=True)

    rows = []

    for line_folder in sorted(os.listdir(DATA_DIR)):
        line_path = os.path.join(DATA_DIR, line_folder)
        if not os.path.isdir(line_path):
            continue
        if not line_folder.isdigit():
            continue

        line_no = int(line_folder)

        for fname in os.listdir(line_path):
            if not fname.endswith(".json"):
                continue

            base = fname.replace(".json", "")
            parts = base.split("_")
            if len(parts) < 3:
                continue

            station_name = parts[0]
            station_code = parts[1]

            fpath = os.path.join(line_path, fname)
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)

            header = data.get("header", {})
            if header.get("resultCnt", 0) == 0:
                continue

            body = data.get("body", [])
            if not body:
                continue

            step_df = pd.DataFrame(body)
            need = {"mvPathMgNo", "exitMvTpOrdr", "mvContDtl", "edMovePath", "imgPath"}
            if not need.issubset(step_df.columns):
                continue

            step_df["mvContDtl_clean"] = step_df["mvContDtl"].map(_clean_step_text)

            for (mvPathMgNo, edMovePath, imgPath), g in step_df.groupby(["mvPathMgNo", "edMovePath", "imgPath"]):
                g = g.sort_values("exitMvTpOrdr")

                steps = int(g["exitMvTpOrdr"].max())
                elevator_cnt = int(g["mvContDtl"].astype(str).str.count(ELEV_KEYWORD).sum())
                route = " → ".join(g["mvContDtl_clean"].tolist())

                path_id = f"{station_name}_{station_code}_{mvPathMgNo}_{edMovePath}"

                rows.append({
                    "path_id": path_id,
                    "line": line_no,
                    "station": station_name,
                    "station_code": station_code,
                    "direction": str(edMovePath),
                    "mvPathMgNo": int(mvPathMgNo),
                    "steps": steps,
                    "elevator_cnt": elevator_cnt,
                    "complexity_score": steps + elevator_cnt * 2.0,
                    "route": route,
                    "imgPath": str(imgPath),
                })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_PATHS, index=False, encoding="utf-8-sig")
    print(f"✔ output/paths.csv 생성 완료 (경로 수: {len(df)})")
