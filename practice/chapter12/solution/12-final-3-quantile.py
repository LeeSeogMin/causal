"""
Chapter 12 종합과제 - 문제 3. 분위회귀
한빛시 직업훈련이 월 소득을 누구에게 얼마나 올렸는가

자료: data/12-final-3-quantile.csv  (구직자 4,000명)
  person  사람 번호
  train   직업훈련을 받았으면 1, 아니면 0 (추첨으로 정했다)
  income  1년 뒤 월 소득 (만원)

빈칸은 3개다: ols_formula, quantile_fit, quantile_effect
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

QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]

df = pd.read_csv(DATA_DIR / "12-final-3-quantile.csv")
print("=" * 60)
print("문제 3. 분위회귀 - 직업훈련과 월 소득")
print("=" * 60)
print(f"전체 {len(df)}명, 훈련 받은 사람 {int(df['train'].sum())}명")

# ----------------------------------------------------------------------
# ① 평균 효과 (보통의 회귀)
# ----------------------------------------------------------------------
# 회귀식: 소득 ~ 훈련 여부
ols_formula = "income ~ train"  # 빈칸 ols_formula 의 답
check(ols_formula=ols_formula)
ols = smf.ols(ols_formula, data=df).fit(cov_type="HC1")
lo, hi = ols.conf_int().loc["train"]
print("\n[①] 평균 효과")
print(f"  훈련 안 받은 사람 평균 {df[df['train'] == 0]['income'].mean():.2f}, "
      f"받은 사람 평균 {df[df['train'] == 1]['income'].mean():.2f}")
print(f"  train 계수 = {ols.params['train']:.2f}, 95% 신뢰구간 = [{lo:.2f}, {hi:.2f}]")

# ----------------------------------------------------------------------
# ② 분위별 효과 (분위회귀)
# ----------------------------------------------------------------------
rows = []
for q in QUANTILES:
    # smf.quantreg(회귀식, 자료).fit(q=분위) 로 분위회귀를 돌린다
    quantile_fit = smf.quantreg(ols_formula, data=df).fit(q=q)  # 빈칸 quantile_fit 의 답
    check(quantile_fit=quantile_fit)
    # 추정 결과에서 train 의 계수를 꺼낸다 (.params["열이름"])
    quantile_effect = quantile_fit.params["train"]  # 빈칸 quantile_effect 의 답
    check(quantile_effect=quantile_effect)
    lo, hi = quantile_fit.conf_int().loc["train"]
    q0 = df[df["train"] == 0]["income"].quantile(q)
    q1 = df[df["train"] == 1]["income"].quantile(q)
    rows.append({"분위": q, "안 받은 사람": q0, "받은 사람": q1,
                 "효과": quantile_effect, "하한": lo, "상한": hi})

table = pd.DataFrame(rows)
print("\n[②] 분위별 효과 (만원)")
print(f"  {'분위':>6s}{'안 받은 사람':>10s}{'받은 사람':>9s}{'효과':>8s}{'95% 신뢰구간':>18s}")
for r in rows:
    print(f"  {r['분위']:>6.2f}{r['안 받은 사람']:>14.1f}{r['받은 사람']:>13.1f}{r['효과']:>10.2f}"
          f"      [{r['하한']:.2f}, {r['상한']:.2f}]")

# ----------------------------------------------------------------------
# ③ 분위별 효과 그림
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4))
ax.errorbar(table["분위"], table["효과"],
            yerr=[table["효과"] - table["하한"], table["상한"] - table["효과"]],
            marker="o", capsize=4, label="분위별 효과(95% 신뢰구간)")
ax.axhline(ols.params["train"], color="red", linestyle="--", label="평균 효과")
ax.axhline(0, color="gray", linewidth=0.8)
ax.set_xlabel("소득 분위 (0.1 = 아래에서 10% 위치)")
ax.set_ylabel("훈련 효과 (만원)")
ax.set_title("문제 3. 소득 분위별 직업훈련 효과")
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS_DIR / (LOG_NAME + ".png"), dpi=150)
print("\n[③] 그림")
print(f"  그림 저장: results/{LOG_NAME}.png")

# ----------------------------------------------------------------------
# ④ 한 줄 정리
# ----------------------------------------------------------------------
print("\n[④] 정리")
print(f"  평균 효과 {ols.params['train']:.2f}  /  분위 0.10 효과 {rows[0]['효과']:.2f}  /  "
      f"분위 0.90 효과 {rows[-1]['효과']:.2f}")
