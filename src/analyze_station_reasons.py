import os
import unicodedata
from typing import Dict, Tuple, Optional, List

import cv2
import numpy as np
import pandas as pd
import requests

OUT_DIR = "output"

IN_TOP10 = os.path.join(OUT_DIR, "top10_stations.csv")
IN_PATHS = os.path.join(OUT_DIR, "paths.csv")
OUT_ANALYSIS = os.path.join(OUT_DIR, "top10_station_analysis.csv")

ELEVATOR_WEIGHT = 2.0
TIMEOUT = 12

TOP_K_PATHS_PER_STATION = 3


# ---------------------------
# Utils
# ---------------------------
def _norm_station(name: str) -> str:
    return unicodedata.normalize("NFC", str(name)).strip()


def _safe_float(x, default=0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def _download_image(url: str) -> Optional[np.ndarray]:
    """
    url -> BGR image
    """
    try:
        r = requests.get(url, timeout=TIMEOUT)
        r.raise_for_status()
        arr = np.frombuffer(r.content, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


# ---------------------------
# Image feature extraction
# ---------------------------
def _red_mask(img_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # Red range split in HSV
    lower1 = np.array([0, 80, 80])
    upper1 = np.array([10, 255, 255])
    lower2 = np.array([170, 80, 80])
    upper2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    red = cv2.bitwise_or(mask1, mask2)

    # 작은 노이즈 제거
    kernel = np.ones((3, 3), np.uint8)
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, kernel, iterations=1)
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, kernel, iterations=1)

    return red


def extract_path_structure_features(img_bgr: np.ndarray) -> Dict[str, float]:
    """
    - red_ratio: 빨간 픽셀 비율(대략 경로 길이/면적 proxy)
    - turns: 꼭짓점 기반 꺾임(대략 방향 전환 proxy)
    - bbox_area_ratio: 빨간 영역 최소 bounding box 면적 비율(얼마나 넓게 퍼져있는지)
    - contour_count: 빨간 컨투어 개수(끊김/분기 proxy)
    - centroid_dist: 빨간 픽셀 중심이 이미지 중앙에서 얼마나 멀리 있는지(외곽/우회 proxy)
    """
    h, w = img_bgr.shape[:2]
    total = float(h * w)

    red = _red_mask(img_bgr)
    red_ratio = red.sum() / (255.0 * total)

    cnts, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_count = float(len(cnts))

    turns = 0.0
    bbox_area_ratio = 0.0
    centroid_dist = 0.0

    if cnts:
        # 가장 큰 컨투어를 "주 동선"으로 가정
        c = max(cnts, key=cv2.contourArea)

        # turns: 근사 다각형 꼭짓점 수
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.01 * peri, True)
        turns = float(max(0, len(approx) - 2))

        # bbox area ratio
        x, y, bw, bh = cv2.boundingRect(c)
        bbox_area_ratio = float((bw * bh) / total)

        # centroid distance (normalized)
        m = cv2.moments(c)
        if m["m00"] != 0:
            cx = m["m10"] / m["m00"]
            cy = m["m01"] / m["m00"]
            center_x, center_y = w / 2.0, h / 2.0
            dist = np.sqrt((cx - center_x) ** 2 + (cy - center_y) ** 2)
            # 대각선 길이로 정규화
            diag = np.sqrt(w ** 2 + h ** 2)
            centroid_dist = float(dist / diag)

    return {
        "red_ratio": float(red_ratio),
        "turns": float(turns),
        "bbox_area_ratio": float(bbox_area_ratio),
        "contour_count": float(contour_count),
        "centroid_dist": float(centroid_dist),
    }


# ---------------------------
# Reason scoring (A)
# ---------------------------
REASONS = [
    "단계가 많음(절차·전환 빈번)",
    "엘리베이터 반복(대기·혼잡 누적)",
    "동선 길이 큼(장거리·우회 가능)",
    "방향 전환 많음(길찾기 난이도)",
    "동선 끊김/분기 가능(안내 의존도)",
    "외곽 이동 가능(중심 동선에서 벗어남)",
]


def _score_reasons(
    steps_avg: float,
    elev_avg: float,
    feats_avg: Dict[str, float],
) -> Dict[str, float]:
    """
    각 원인별 점수화.
    - 0~1 스케일로 만들기 위해 대략적인 정규화 적용
    """
    red_ratio = feats_avg.get("red_ratio", 0.0)
    turns = feats_avg.get("turns", 0.0)
    bbox_area_ratio = feats_avg.get("bbox_area_ratio", 0.0)
    contour_count = feats_avg.get("contour_count", 0.0)
    centroid_dist = feats_avg.get("centroid_dist", 0.0)

    # 정규화(경험적): 데이터가 정수/비율이라 과도한 튐을 줄이기
    s_steps = min(1.0, max(0.0, (steps_avg - 3.0) / 6.0))        # steps 3~9
    s_elev = min(1.0, max(0.0, elev_avg / 4.0))                 # elevator 0~4
    s_length = min(1.0, max(0.0, (red_ratio + bbox_area_ratio) / 0.04))  # 비율 기반
    s_turns = min(1.0, max(0.0, turns / 18.0))                  # turns 0~18
    s_break = min(1.0, max(0.0, contour_count / 8.0))           # contour 0~8
    s_outer = min(1.0, max(0.0, centroid_dist / 0.35))          # centroid_dist 0~0.35

    scores = {
        "단계가 많음(절차·전환 빈번)": 0.55 * s_steps + 0.15 * s_turns,
        "엘리베이터 반복(대기·혼잡 누적)": 0.70 * s_elev + 0.10 * s_steps,
        "동선 길이 큼(장거리·우회 가능)": 0.70 * s_length + 0.10 * s_steps,
        "방향 전환 많음(길찾기 난이도)": 0.75 * s_turns + 0.10 * s_break,
        "동선 끊김/분기 가능(안내 의존도)": 0.70 * s_break + 0.10 * s_turns,
        "외곽 이동 가능(중심 동선에서 벗어남)": 0.80 * s_outer + 0.10 * s_length,
    }
    return scores


def _pick_top2(scores: Dict[str, float]) -> Tuple[str, str]:
    items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top1 = items[0][0] if items else ""
    top2 = items[1][0] if len(items) > 1 else ""
    return top1, top2


def _suggest_fixes(top1: str, top2: str) -> str:

    fix_map = {
        "단계가 많음(절차·전환 빈번)": "구간별(출입구→대합실→승강장) 안내를 ‘한 장 요약’으로 통합하고 중간 체크포인트 표지를 강화",
        "엘리베이터 반복(대기·혼잡 누적)": "엘리베이터 환승/재탑승을 줄이는 최단 연결 동선을 우선 안내하고, 혼잡 시간대 대체 동선(우회/반대편 승강장 등)을 함께 제공",
        "동선 길이 큼(장거리·우회 가능)": "구간 이동거리가 긴 동선을 분절 안내(‘현재 위치→다음 지점’)로 제공하고, 우회가 발생하는 구간은 안내/표지/바닥유도선으로 집중 보완",
        "방향 전환 많음(길찾기 난이도)": "회전/분기 지점마다 바닥유도선·픽토그램·다음 목적지 표기를 반복 배치해 길찾기 부담을 줄임",
        "동선 끊김/분기 가능(안내 의존도)": "동선이 끊겨 보이는 구간(전환/우회)은 ‘사진/아이콘 기반 단계 안내’로 보완하고, 안내 표지의 연속성을 확보",
        "외곽 이동 가능(중심 동선에서 벗어남)": "중심 동선에서 벗어나는 구간은 접근 가능한 ‘핵심 안내축(주 통로)’로 유도하도록 표지/유도선 재배치",
    }

    fixes = []
    if top1 in fix_map:
        fixes.append(fix_map[top1])
    if top2 in fix_map and top2 != top1:
        fixes.append(fix_map[top2])

    return " / ".join(fixes[:2])


# ---------------------------
# Main analysis
# ---------------------------
def analyze_top10_stations():
    os.makedirs(OUT_DIR, exist_ok=True)

    top10 = pd.read_csv(IN_TOP10)
    paths = pd.read_csv(IN_PATHS)

    paths["station_norm"] = paths["station"].map(_norm_station)
    paths["complexity_score"] = paths["steps"] + paths["elevator_cnt"] * ELEVATOR_WEIGHT

    results = []

    for _, row in top10.iterrows():
        pr = int(row["우선순위"])
        station_display = str(row["역"])
        station_norm = _norm_station(station_display)

        cand = (
            paths[paths["station_norm"] == station_norm]
            .sort_values("complexity_score", ascending=False)
            .copy()
        )

        if cand.empty:
            results.append({
                "우선순위": pr,
                "역": station_display,
                "주요 원인 1": "데이터 부족",
                "주요 원인 2": "",
                "근거(지표요약)": "해당 역의 경로 데이터가 없어 분석 불가",
                "개선 제안": "데이터 확인 필요",
            })
            continue

        # 역별 상위 3개 경로로 종합
        topk = cand.head(TOP_K_PATHS_PER_STATION)

        steps_avg = float(topk["steps"].mean())
        elev_avg = float(topk["elevator_cnt"].mean())
        max_complexity = float(topk["complexity_score"].max())

        # 이미지 특징: 상위 경로들의 평균
        feat_list: List[Dict[str, float]] = []
        for _, r in topk.iterrows():
            url = r.get("imgPath", "")
            if isinstance(url, str) and url.startswith("http"):
                img = _download_image(url)
                if img is not None:
                    feat_list.append(extract_path_structure_features(img))

        # 이미지가 하나도 못 받아졌으면 0으로
        if feat_list:
            feats_avg = {
                k: float(np.mean([d[k] for d in feat_list]))
                for k in feat_list[0].keys()
            }
        else:
            feats_avg = {
                "red_ratio": 0.0,
                "turns": 0.0,
                "bbox_area_ratio": 0.0,
                "contour_count": 0.0,
                "centroid_dist": 0.0,
            }

        # 원인 점수화 후 Top-2만 선택
        scores = _score_reasons(steps_avg, elev_avg, feats_avg)
        top1, top2 = _pick_top2(scores)

        # 근거 요약
        evidence = (
            f"상위{TOP_K_PATHS_PER_STATION}경로 평균 steps={steps_avg:.2f}, "
            f"elevator={elev_avg:.2f}, max_score={max_complexity:.2f} | "
            f"img(red_ratio={feats_avg['red_ratio']:.4f}, "
            f"turns={feats_avg['turns']:.1f}, "
            f"bbox={feats_avg['bbox_area_ratio']:.4f}, "
            f"contours={feats_avg['contour_count']:.1f}, "
            f"centroid_dist={feats_avg['centroid_dist']:.3f})"
        )

        fixes = _suggest_fixes(top1, top2)

        results.append({
            "우선순위": pr,
            "역": station_display,
            "주요 원인 1": top1,
            "주요 원인 2": top2,
            "근거(지표요약)": evidence,
            "개선 제안": fixes,
        })

    out = pd.DataFrame(results)
    out.to_csv(OUT_ANALYSIS, index=False, encoding="utf-8-sig")
    print(f"✔ 생성: {OUT_ANALYSIS}")


if __name__ == "__main__":
    analyze_top10_stations()
