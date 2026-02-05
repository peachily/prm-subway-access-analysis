from src.analyze_station_reasons import analyze_top10_stations


def main():
    print("=== 2단계: 상위 10개 역 심층 분석 시작 ===")
    analyze_top10_stations()
    print("2단계 완료! output/top10_station_analysis.csv 확인")


if __name__ == "__main__":
    main()
