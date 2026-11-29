"""
Chapter 12 종합과제 - 문제 2. 회귀불연속(RDD)
한빛시 장학금이 다음 학기 성적을 얼마나 올렸는가

자료: data/12-final-2-rdd.csv  (학생 2,000명)
  student      학생 번호
  score        장학금 선발 점수 (60점 이상이면 전원 장학금을 받는다)
  scholarship  장학금을 받았으면 1, 아니면 0
  gpa          다음 학기 성적 (100점 만점)
  hs_grade     고교 내신 점수 (장학금을 받기 전에 정해진 값)

빈칸은 4개다: naive, centered, window, rdd_formula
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

CUTOFF = 60

df = pd.read_csv(DATA_DIR / "12-final-2-rdd.csv")
print("=" * 60)
print("문제 2. 회귀불연속 - 장학금과 다음 학기 성적")
print("=" * 60)
print(f"학생 {len(df)}명, 장학금 수혜자 {int(df['scholarship'].sum())}명")

# ----------------------------------------------------------------------
# ① 수혜자와 비수혜자 전체 평균 비교
# ----------------------------------------------------------------------
m1 = df[df["scholarship"] == 1]["gpa"].mean()
m0 = df[df["scholarship"] == 0]["gpa"].mean()
# 수혜자 평균에서 비수혜자 평균을 뺀다
naive = m1 - m0  # 빈칸 naive 의 답
check(naive=naive)
print("\n[①] 전체 평균 비교")
print(f"  수혜자 평균 {m1:.2f}, 비수혜자 평균 {m0:.2f}, 차이 = {naive:.2f}")

# ----------------------------------------------------------------------
# ② 산점도 (점수 2점 구간별 평균)
# ----------------------------------------------------------------------
# 점수에서 커트라인을 빼서, 커트라인이 0이 되게 옮긴다
centered = df["score"] - CUTOFF  # 빈칸 centered 의 답
check(centered=centered)
df["x"] = centered
df["D"] = (df["x"] >= 0).astype(int)

bins = np.floor(df["x"] / 2) * 2 + 1
binned = df.groupby(bins)["gpa"].agg(["mean", "size"])
binned = binned[binned["size"] >= 10]
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(df["x"], df["gpa"], s=4, alpha=0.15, color="gray")
ax.scatter(binned.index, binned["mean"], s=30, color="tab:blue", label="2점 구간 평균")
ax.axvline(0, color="red", linestyle="--", label="커트라인(60점)")
ax.set_xlabel("선발 점수에서 60을 뺀 값")
ax.set_ylabel("다음 학기 성적")
ax.set_title("문제 2. 선발 점수와 다음 학기 성적")
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS_DIR / (LOG_NAME + ".png"), dpi=150)
print("\n[②] 산점도")
print(f"  그림 저장: results/{LOG_NAME}.png")
print("  커트라인 바로 아래 2점 구간 평균 "
      f"{binned.loc[-1.0, 'mean']:.2f}, 바로 위 2점 구간 평균 {binned.loc[1.0, 'mean']:.2f}")

# ----------------------------------------------------------------------
# ③ ④ 커트라인 근처만 골라 좌우에 직선을 하나씩 긋는다
# ----------------------------------------------------------------------
# 회귀식: 성적 ~ 수혜 여부(D) + 점수(x) + 둘의 곱(D:x).  D의 계수가 커트라인에서의 점프다
rdd_formula = "gpa ~ D + x + D:x"  # 빈칸 rdd_formula 의 답
check(rdd_formula=rdd_formula)


def rdd_estimate(h):
    """커트라인에서 ±h점 안에 든 학생만 써서 점프를 추정한다."""
    # x의 절댓값이 h 이하인 행만 고른다
    sub = df[df["x"].abs() <= h]  # 빈칸 window 의 답
    check(window=sub)
    fit = smf.ols(rdd_formula, data=sub).fit(cov_type="HC1")
    lo, hi = fit.conf_int().loc["D"]
    return len(sub), fit.params["D"], fit.bse["D"], lo, hi


print("\n[③] 커트라인 ±10점")
n, est, se, lo, hi = rdd_estimate(10)
est10 = est
print(f"  사용한 학생 {n}명, 점프 = {est:.2f}, 표준오차 = {se:.2f}, 95% 신뢰구간 = [{lo:.2f}, {hi:.2f}]")

print("\n[④] 폭을 바꿔 다시 추정")
print(f"  {'폭':>4s}{'학생 수':>8s}{'점프':>8s}{'표준오차':>8s}{'95% 신뢰구간':>20s}")
for h in [5, 10, 15, 20]:
    n, est, se, lo, hi = rdd_estimate(h)
    print(f"  ±{h:<3d}{n:>10d}{est:>10.2f}{se:>10.2f}      [{lo:.2f}, {hi:.2f}]")

# ----------------------------------------------------------------------
# ⑤ 커트라인 좌우에서 고교 내신이 끊기는지 확인
# ----------------------------------------------------------------------
sub = df[df["x"].abs() <= 10]
cov_fit = smf.ols("hs_grade ~ D + x + D:x", data=sub).fit(cov_type="HC1")
lo, hi = cov_fit.conf_int().loc["D"]
print("\n[⑤] 고교 내신으로 같은 계산 (커트라인 ±10점)")
print(f"  고교 내신의 점프 = {cov_fit.params['D']:.2f}, 95% 신뢰구간 = [{lo:.2f}, {hi:.2f}], "
      f"p값 = {cov_fit.pvalues['D']:.4f}")
left = int(((df["x"] >= -2) & (df["x"] < 0)).sum())
right = int(((df["x"] >= 0) & (df["x"] < 2)).sum())
print(f"  커트라인 바로 아래 2점 안 학생 {left}명, 바로 위 2점 안 학생 {right}명")

# ----------------------------------------------------------------------
# ⑥ 한 줄 정리
# ----------------------------------------------------------------------
print("\n[⑥] 정리")
print(f"  ① 전체 평균 비교 {naive:.2f}  /  ③ 커트라인 ±10점 점프 {est10:.2f}")
