"""
Chapter 12 - 종합과제용 합성데이터 생성

가상의 「한빛시」 자료 4개를 만든다. 난수 시드를 고정했으므로 몇 번을 실행해도 같은 CSV가 나온다.

  12-final-1-did.csv       문제 1 (4장 이중차분법)   심야버스 도입과 야간 택시 이용
  12-final-2-rdd.csv       문제 2 (5장 회귀불연속)   장학금 커트라인과 다음 학기 성적
  12-final-3-quantile.csv  문제 3 (7장 분위회귀)     직업훈련과 월 소득
  12-final-4-edges.csv     문제 4 (11장 네트워크)    시청 부서 협업

※ 이 파일에는 데이터에 심어 둔 참값이 적혀 있다(교수용). 학생에게는 data 폴더의 CSV만 배포한다.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# ----------------------------------------------------------------------
# 데이터에 심어 둔 참값
# ----------------------------------------------------------------------
DID_TRUE_EFFECT = -30.0      # 심야버스가 야간 택시 이용(하루 평균 건수)을 바꾼 크기
DID_COMMON_TREND = 4.0       # 모든 동에서 매달 늘어나는 택시 이용 건수

RDD_CUTOFF = 60              # 장학금 선발 점수 커트라인
RDD_TRUE_EFFECT = 5.0        # 장학금이 다음 학기 성적(100점 만점)을 올린 크기

QTE_TOP = 40.0               # 분위 τ에서의 참 효과 = QTE_TOP × (1 − τ) (만원)
#   τ=0.10 → 36, 0.25 → 30, 0.50 → 20, 0.75 → 10, 0.90 → 4, 평균 효과 = 20

NET_BRIDGE = "정책조정팀"     # 세 묶음을 잇는 부서
NET_GROUPS = {
    "복지": ["복지정책과", "노인복지과", "아동보육과", "장애인복지과",
             "보건정책과", "건강증진과", "여성가족과", "청년정책과"],
    "도시": ["도시계획과", "건축과", "주택과", "도로과",
             "교통정책과", "공원녹지과", "하수과", "환경정책과"],
    "행정": ["총무과", "인사과", "예산과", "세정과", "회계과", "감사과", "정보통신과"],
}
NET_BRIDGE_CONTACTS = ["복지정책과", "도시계획과", "예산과"]   # 정책조정팀이 협업하는 세 부서


def make_did(seed=1201):
    """동 20곳 × 12개월. 동01~동10이 7월부터 심야버스를 운행한다."""
    rng = np.random.default_rng(seed)
    rows = []
    month_shock = rng.normal(0, 3, size=12)              # 그 달에 모든 동이 함께 받는 충격
    for i in range(1, 21):
        treated = int(i <= 10)
        level = 200 + 40 * treated + rng.normal(0, 15)   # 동마다 다른 평소 수준 (처치군이 더 높다)
        for m in range(1, 13):
            post = int(m >= 7)
            y = (level + DID_COMMON_TREND * m + month_shock[m - 1]
                 + DID_TRUE_EFFECT * treated * post + rng.normal(0, 8))
            rows.append({"dong": f"동{i:02d}", "month": m, "treated": treated,
                         "post": post, "taxi": round(y, 1)})
    return pd.DataFrame(rows)


def make_rdd(seed=1202, n=2000):
    """학생 2,000명. 선발 점수 60점 이상이면 전원 장학금을 받는다(예외 없음)."""
    rng = np.random.default_rng(seed)
    ability = rng.normal(0, 1, n)
    score = np.clip(58 + 10 * ability + rng.normal(0, 6, n), 20, 100).round(1)
    scholarship = (score >= RDD_CUTOFF).astype(int)
    x = score - RDD_CUTOFF
    # 점수가 높을수록 다음 학기 성적도 높다. 커트라인 위쪽은 살짝 위로 휜다
    gpa = (62 + 0.5 * x + 0.01 * np.where(x > 0, x, 0) ** 2
           + RDD_TRUE_EFFECT * scholarship + rng.normal(0, 6, n))
    # 고교 내신: 장학금을 받기 전에 정해진 값. 점수와 함께 완만하게 오르고 커트라인에서 끊기지 않는다
    hs_grade = np.clip(70 + 0.4 * x + rng.normal(0, 8, n), 0, 100)
    return pd.DataFrame({"student": np.arange(1, n + 1), "score": score,
                         "scholarship": scholarship, "gpa": gpa.round(1),
                         "hs_grade": hs_grade.round(1)})


def make_quantile(seed=1203, n=4000):
    """구직자 4,000명. 직업훈련은 추첨으로 배정한다. 소득이 낮은 사람일수록 훈련 효과가 크다."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(0, 1, n)                              # 소득 분포에서의 위치 (0=최하위, 1=최상위)
    from scipy.stats import norm
    base = 200 * np.exp(0.3 * norm.ppf(u))                # 훈련을 받지 않았을 때의 월 소득 (만원)
    train = rng.integers(0, 2, n)
    income = base + train * QTE_TOP * (1 - u)
    return pd.DataFrame({"person": np.arange(1, n + 1), "train": train,
                         "income": income.round(1)})


def make_network(seed=1204, p_within=0.7):
    """부서 24곳. 묶음 안에서는 촘촘히 협업하고, 묶음 사이는 정책조정팀만 잇는다."""
    rng = np.random.default_rng(seed)
    edges = []
    for members in NET_GROUPS.values():
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                if rng.random() < p_within:
                    edges.append((members[a], members[b]))
    for contact in NET_BRIDGE_CONTACTS:
        edges.append((NET_BRIDGE, contact))
    # 줄 순서와 좌우 순서를 섞어, 파일을 눈으로 훑어서는 묶음이 보이지 않게 한다
    edges = [e if rng.random() < 0.5 else (e[1], e[0]) for e in edges]
    order = rng.permutation(len(edges))
    edges = [edges[k] for k in order]
    return pd.DataFrame(edges, columns=["source", "target"])


if __name__ == "__main__":
    outputs = {
        "12-final-1-did.csv": make_did(),
        "12-final-2-rdd.csv": make_rdd(),
        "12-final-3-quantile.csv": make_quantile(),
        "12-final-4-edges.csv": make_network(),
    }
    for name, frame in outputs.items():
        frame.to_csv(DATA_DIR / name, index=False, encoding="utf-8-sig")
        print(f"{name}: {len(frame)}행, 열 = {list(frame.columns)}")
