from src.build_paths_from_json import build_paths_from_json
from src.make_rank_tables import make_rank_tables
from src.make_scatter import make_scatter
from src.select_top_stations import select_top10_unique_stations


def main():
    print("=== 1단계: 전체 경로 분석 시작 ===")

    print("1) JSON → 경로 단위 데이터 생성")
    build_paths_from_json()

    print("2) 전체 경로 순위표(3종) 생성")
    make_rank_tables()

    print("3) 산점도 저장")
    make_scatter()

    print("4) 복잡도 우선순위 높은 '서로 다른 역 10개' 산출")
    select_top10_unique_stations()

    print("1단계 완료! output/와 figures/ 확인")


if __name__ == "__main__":
    main()
