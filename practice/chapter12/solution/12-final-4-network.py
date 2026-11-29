"""
Chapter 12 종합과제 - 문제 4. 네트워크 분석
한빛시청 부서 협업 구조에서 어느 부서가 어떤 뜻으로 중요한가

자료: data/12-final-4-edges.csv  (협업 관계 한 줄에 하나)
  source  협업하는 부서 1
  target  협업하는 부서 2   (방향은 없다. 두 부서가 지난해 공동 사업을 했다는 뜻)

빈칸은 5개다: density, betweenness, communities, modularity, parts_after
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
import networkx as nx

edges = pd.read_csv(DATA_DIR / "12-final-4-edges.csv")
G = nx.from_pandas_edgelist(edges, "source", "target")
print("=" * 60)
print("문제 4. 네트워크 분석 - 시청 부서 협업")
print("=" * 60)

# ----------------------------------------------------------------------
# ① 전체 모양
# ----------------------------------------------------------------------
n_nodes = G.number_of_nodes()
n_edges = G.number_of_edges()
# 밀도 = 실제 연결 수 ÷ 가능한 연결 수.  nx.density(그래프) 로 구한다
density = nx.density(G)  # 빈칸 density 의 답
check(density=density)
print("\n[①] 전체 모양")
print(f"  부서 {n_nodes}곳, 협업 관계 {n_edges}개")
print(f"  가능한 연결 수 = {n_nodes} × {n_nodes - 1} ÷ 2 = {n_nodes * (n_nodes - 1) // 2}")
print(f"  밀도 = {density:.3f}")
print(f"  전체가 하나로 이어져 있는가: {nx.is_connected(G)}")

# ----------------------------------------------------------------------
# ② 중심성 네 가지
# ----------------------------------------------------------------------
degree = dict(G.degree())
closeness = nx.closeness_centrality(G)
# 매개 중심성: 다른 두 부서를 잇는 가장 짧은 길에 얼마나 자주 놓이는가.  nx.betweenness_centrality(그래프)
betweenness = nx.betweenness_centrality(G)  # 빈칸 betweenness 의 답
check(betweenness=betweenness)
eigenvector = nx.eigenvector_centrality(G, max_iter=1000)

cent = pd.DataFrame({"연결 수": degree, "근접": closeness, "매개": betweenness, "고유벡터": eigenvector})
print("\n[②] 중심성별 상위 5곳")
for col in cent.columns:
    top = cent[col].sort_values(ascending=False).head(5)
    text = ", ".join(f"{name}({value:.3f})" if col != "연결 수" else f"{name}({value})"
                     for name, value in top.items())
    print(f"  {col:5s}: {text}")

# ----------------------------------------------------------------------
# ③ 연결 수 순위와 매개 중심성 순위가 크게 다른 부서
# ----------------------------------------------------------------------
cent["연결 수 순위"] = cent["연결 수"].rank(ascending=False, method="min").astype(int)
cent["매개 순위"] = cent["매개"].rank(ascending=False, method="min").astype(int)
cent["순위 차이"] = cent["연결 수 순위"] - cent["매개 순위"]
gap = cent.sort_values("순위 차이", ascending=False).head(3)
print("\n[③] 연결 수 순위보다 매개 순위가 높은 부서 (순위 차이 상위 3곳)")
print(gap[["연결 수", "연결 수 순위", "매개", "매개 순위", "순위 차이"]].round(3).to_string())
star = gap.index[0]
print(f"  순위 차이가 가장 큰 부서: {star}")
print(f"  이 부서의 협업 상대: {', '.join(sorted(G.neighbors(star)))}")

# ----------------------------------------------------------------------
# ④ 묶음 찾기 (Louvain) 와 모듈러리티
# ----------------------------------------------------------------------
# nx.community.louvain_communities(그래프, seed=42) 로 묶음을 찾는다
communities = nx.community.louvain_communities(G, seed=42)  # 빈칸 communities 의 답
check(communities=communities)
# nx.community.modularity(그래프, 묶음 목록) 으로 묶음이 얼마나 뚜렷한지 계산한다
modularity = nx.community.modularity(G, communities)  # 빈칸 modularity 의 답
check(modularity=modularity)
communities = sorted(communities, key=len, reverse=True)
print("\n[④] 묶음 찾기")
print(f"  묶음 수 = {len(communities)}, 모듈러리티 = {modularity:.3f}")
for k, members in enumerate(communities, start=1):
    print(f"  묶음 {k} ({len(members)}곳): {', '.join(sorted(members))}")

# ----------------------------------------------------------------------
# ⑤ 그 부서가 빠지면
# ----------------------------------------------------------------------
H = G.copy()
H.remove_node(star)
# 그 부서를 뺀 그래프가 몇 덩어리로 나뉘는가.  nx.number_connected_components(그래프)
parts_after = nx.number_connected_components(H)  # 빈칸 parts_after 의 답
check(parts_after=parts_after)
print(f"\n[⑤] 부서 하나를 뺐을 때 (뺀 부서: {star})")
print(f"  빼기 전 덩어리 수 = {nx.number_connected_components(G)}, 뺀 뒤 덩어리 수 = {parts_after}")
for k, comp in enumerate(sorted(nx.connected_components(H), key=len, reverse=True), start=1):
    print(f"  덩어리 {k} ({len(comp)}곳): {', '.join(sorted(comp))}")

# 그림: 묶음별로 색을 달리해 그린다
color_of = {}
for k, members in enumerate(communities):
    for name in members:
        color_of[name] = f"C{k}"
pos = nx.spring_layout(G, seed=7)
fig, ax = plt.subplots(figsize=(8, 6))
nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.4)
nx.draw_networkx_nodes(G, pos, ax=ax, node_color=[color_of[n] for n in G.nodes()],
                       node_size=[300 + 3000 * betweenness[n] for n in G.nodes()])
nx.draw_networkx_labels(G, pos, ax=ax, font_size=8, font_family=plt.rcParams["font.family"][0])
ax.set_title("문제 4. 부서 협업 네트워크 (색: 묶음, 크기: 매개 중심성)")
ax.axis("off")
fig.tight_layout()
fig.savefig(RESULTS_DIR / (LOG_NAME + ".png"), dpi=150)
print(f"\n  그림 저장: results/{LOG_NAME}.png")
