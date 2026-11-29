"""
Chapter 12 종합과제 - 문제 1. 이중차분법(DID)
한빛시 심야버스 도입이 야간 택시 이용을 얼마나 바꿨는가

자료: data/12-final-1-did.csv  (동 20곳 × 12개월 = 240행)
  dong     동 이름
  month    월 (1~12)
  treated  심야버스를 운행하는 동이면 1, 아니면 0
  post     7월 이후면 1, 6월 이전이면 0
  taxi     그 달의 하루 평균 야간 택시 이용 건수

빈칸은 4개다: naive, did_manual, did_column, did_formula
"""
# == 공통 준비: 경로, 로그 저장, 빈칸 검사 (고치지 않는다) ==
import sys
import platform
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"
RESULTS_DIR = HERE.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)
LOG_NAME = Path(__file__).stem + (".solution" if HERE.name == "solution" else "")


class _Tee:
    """콘솔에 찍는 내용을 results 폴더의 로그 파일에도 함께 적는다."""
    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for s in self._streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self._streams:
            s.flush()


sys.stdout = _Tee(sys.stdout, open(RESULTS_DIR / (LOG_NAME + ".log"), "w", encoding="utf-8"))


def check(**blanks):
    """빈칸을 채우지 않았으면 어느 빈칸인지 알리고 멈춘다."""
    for name, value in blanks.items():
        if value is None:
            print(f"\n[멈춤] 빈칸 '{name}' 을(를) 아직 채우지 않았다. "
                  f"이 파일에서 'TODO {name}' 을 찾아 None 을 지우고 식을 써 넣는다.")
            sys.exit(1)


import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = {"Darwin": "AppleGothic", "Windows": "Malgun Gothic"}.get(
    platform.system(), "NanumGothic")
plt.rcParams["axes.unicode_minus"] = False
# == /공통 준비 ==
import statsmodels.formula.api as smf

df = pd.read_csv(DATA_DIR / "12-final-1-did.csv")
print("=" * 60)
print("문제 1. 이중차분법 - 심야버스와 야간 택시 이용")
print("=" * 60)
print(f"행 수 {len(df)}, 동 {df['dong'].nunique()}곳, 월 {df['month'].nunique()}개")

# ----------------------------------------------------------------------
# ① 처치군만 전후 비교
# ----------------------------------------------------------------------
t_pre = df[(df["treated"] == 1) & (df["post"] == 0)]["taxi"].mean()
t_post = df[(df["treated"] == 1) & (df["post"] == 1)]["taxi"].mean()
c_pre = df[(df["treated"] == 0) & (df["post"] == 0)]["taxi"].mean()
c_post = df[(df["treated"] == 0) & (df["post"] == 1)]["taxi"].mean()

# 처치군의 정책 후 평균에서 정책 전 평균을 뺀다
naive = t_post - t_pre  # 빈칸 naive 의 답
check(naive=naive)
print("\n[①] 처치군만 전후 비교")
print(f"  처치군 정책 전 평균 {t_pre:.2f} → 정책 후 평균 {t_post:.2f}")
print(f"  전후 차이 = {naive:.2f}")

# ----------------------------------------------------------------------
# ② 네 칸 평균표와 두 번 뺄셈
# ----------------------------------------------------------------------
# (처치군의 전후 변화) − (대조군의 전후 변화)
did_manual = (t_post - t_pre) - (c_post - c_pre)  # 빈칸 did_manual 의 답
check(did_manual=did_manual)
print("\n[②] 네 칸 평균표")
print(f"  {'':8s}{'정책 전':>10s}{'정책 후':>10s}{'변화':>10s}")
print(f"  {'처치군':8s}{t_pre:>12.2f}{t_post:>12.2f}{t_post - t_pre:>12.2f}")
print(f"  {'대조군':8s}{c_pre:>12.2f}{c_post:>12.2f}{c_post - c_pre:>12.2f}")
print(f"  두 번 뺄셈(DID) = {did_manual:.2f}")

# ----------------------------------------------------------------------
# ③ 동·월 고정효과 회귀
# ----------------------------------------------------------------------
# 처치군이면서 정책 후인 행만 1이 되는 열을 만든다
did_column = df["treated"] * df["post"]  # 빈칸 did_column 의 답
check(did_column=did_column)
df["did"] = did_column
# 결과 ~ did + 동 더미 + 월 더미.  더미는 C(열이름) 으로 쓴다
did_formula = "taxi ~ did + C(dong) + C(month)"  # 빈칸 did_formula 의 답
check(did_formula=did_formula)
dong_id = pd.factorize(df["dong"])[0]
fit = smf.ols(did_formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": dong_id})
lo, hi = fit.conf_int().loc["did"]
print("\n[③] 동·월 고정효과 회귀 (표준오차는 동 단위로 묶어 계산)")
print(f"  did 계수 = {fit.params['did']:.2f}")
print(f"  표준오차 = {fit.bse['did']:.2f}")
print(f"  95% 신뢰구간 = [{lo:.2f}, {hi:.2f}]")
print(f"  p값 = {fit.pvalues['did']:.4f}")

# ----------------------------------------------------------------------
# ④ 정책 전 추세 확인
# ----------------------------------------------------------------------
monthly = df.groupby(["month", "treated"])["taxi"].mean().unstack()
monthly.columns = ["대조군", "처치군"]
monthly["간격"] = monthly["처치군"] - monthly["대조군"]
print("\n[④] 월별 평균과 두 집단의 간격(처치군 − 대조군)")
print(monthly.round(2).to_string())
pre_gap = monthly.loc[1:6, "간격"]
print(f"  정책 전(1~6월) 간격: 최소 {pre_gap.min():.2f}, 최대 {pre_gap.max():.2f}, 평균 {pre_gap.mean():.2f}")
print(f"  정책 후(7~12월) 간격 평균 {monthly.loc[7:12, '간격'].mean():.2f}")

pre = df[df["post"] == 0].copy()
pre_fit = smf.ols("taxi ~ treated:month + C(dong) + C(month)", data=pre).fit(
    cov_type="cluster", cov_kwds={"groups": pd.factorize(pre["dong"])[0]})
print("  정책 전 기간에서 처치군의 추가 기울기(월당) = "
      f"{pre_fit.params['treated:month']:.2f}, p값 = {pre_fit.pvalues['treated:month']:.4f}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(monthly.index, monthly["처치군"], marker="o", label="처치군(심야버스 운행 동)")
ax.plot(monthly.index, monthly["대조군"], marker="s", label="대조군")
ax.axvline(6.5, color="gray", linestyle="--")
ax.set_xlabel("월")
ax.set_ylabel("하루 평균 야간 택시 이용 건수")
ax.set_title("문제 1. 두 집단의 월별 평균 (점선: 심야버스 시작)")
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS_DIR / (LOG_NAME + ".png"), dpi=150)
print(f"  그림 저장: results/{LOG_NAME}.png")

# ----------------------------------------------------------------------
# ⑤ 한 줄 정리
# ----------------------------------------------------------------------
print("\n[⑤] 정리")
print(f"  ① 전후 비교 {naive:.2f}  /  ② 두 번 뺄셈 {did_manual:.2f}  /  ③ 회귀 {fit.params['did']:.2f}")
