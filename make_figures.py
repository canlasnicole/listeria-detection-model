# -*- coding: utf-8 -*-
"""보고서용 그림 생성 — listeria_pipeline.py 실행 후 실행
   python make_figures.py --data synthetic_listeria_weather_3x.xlsx --out outputs_ts"""
import argparse, json, os, sys, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, Patch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import precision_recall_curve, average_precision_score

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="synthetic_listeria_weather_3x.xlsx"); ap.add_argument("--out", default="outputs_ts")
A, _ = ap.parse_known_args(); OUT = A.out; F = f"{OUT}/figures"; os.makedirs(F, exist_ok=True)
import listeria_pipeline as LP

for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "NanumGothic" in f or "malgun" in f.lower(): font_manager.fontManager.addfont(f)
fam = [f.name for f in font_manager.fontManager.ttflist if "CJK" in f.name or "Nanum" in f.name or "Malgun" in f.name]
NAVY, RED, BLUE, ORANGE, GREY, INK, MUTED, GRID = "#16324F", "#D1495B", "#2E86AB", "#F18F01", "#AEB8C2", "#1E2A33", "#6B7785", "#E6EBF0"
plt.rcParams.update({"font.family": sorted(set(fam), key=lambda n: ("KR" not in n, n))[0] if fam else "DejaVu Sans",
    "axes.unicode_minus": False, "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10.5,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": "#C9D3DD",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 9})
def grid(ax, axis="x"): ax.grid(axis=axis, color=GRID, lw=0.8); ax.set_axisbelow(True)
def save(fig, n): fig.savefig(f"{F}/{n}", facecolor="white"); plt.close(fig)

R = json.load(open(f"{OUT}/metrics.json", encoding="utf-8")); res = pd.DataFrame(R["results"])
lims, wx = LP.load(A.data)
X = LP.build_feature_pipeline(wx).fit_transform(lims); X["y"] = (lims.judge_result == "검출").astype(int).values
X["lot"] = X["mnfctur_de"].astype(str) + "|" + X["prduct_nm"]; base = X.y.mean()

# 1) 식품유형별 검출률 — 시료 단위 vs 로트 단위
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z**2 / n; c = (p + z**2 / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return p, c - h, c + h
LOT = X.groupby("lot").agg(y=("y", "max"), p3=("train_prdlst_nm_2", "first"), t=("t_30d_mean", "mean"), h=("h_30d_mean", "mean"))
gs = X.groupby("train_prdlst_nm_2").y.agg(["sum", "size"]); gl = LOT.groupby("p3").y.agg(["sum", "size"])
order = (gs["sum"] / gs["size"]).sort_values().index
fig, ax = plt.subplots(figsize=(7.2, 3.5))
for g_, off, col, lab in ((gs, 0.17, RED, "시료 단위 (n=3,000)"), (gl, -0.17, BLUE, "로트 단위 (n=965)")):
    g_ = g_.loc[order]; w = np.array([wilson(k, n) for k, n in zip(g_["sum"], g_["size"])]); yy = np.arange(len(g_)) + off
    ax.hlines(yy, w[:, 1] * 100, w[:, 2] * 100, color=col, lw=2.2, alpha=0.35); ax.plot(w[:, 0] * 100, yy, "o", color=col, ms=7, label=lab)
ax.axvline(base * 100, color=MUTED, ls="--", lw=1)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order); ax.set_xlabel("검출률 (%) · 점 = 추정치, 막대 = 95% 신뢰구간")
grid(ax); ax.legend(loc="lower right"); ax.tick_params(axis="y", length=0)
save(fig, "fig01_rate_by_p3.png")

# 2) 로트 단위 기상 분포
tests = {t["var"]: t for t in R["assoc_tests"]}
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0)); rng = np.random.default_rng(0)
for ax, c, lab, key in zip(axs, ["t", "h"], ["최근 30일 평균기온 (°C)", "최근 30일 평균습도 (%)"], ["30일 평균기온", "30일 평균습도"]):
    for i, (lbl, col) in enumerate(((0, GREY), (1, RED))):
        v = LOT.loc[LOT.y == lbl, c].values
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=6, color=col, alpha=0.35 if lbl == 0 else 0.8, lw=0)
        ax.boxplot([v], positions=[i], widths=0.45, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="none", edgecolor=INK), medianprops=dict(color=INK, lw=1.6))
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"불검출 로트\n{int((LOT.y==0).sum())}개", f"검출 로트\n{int(LOT.y.sum())}개"])
    ax.set_title(f"{lab}   p = {tests[key]['lot_p']:.2f}", fontsize=10); grid(ax, "y"); ax.tick_params(axis="x", length=0)
fig.tight_layout(w_pad=2); save(fig, "fig02_weather_by_label.png")

# 3) threefold 시계열 분할 도식
sp = R["split"]; folds = sp["folds"]
t0, tend, tcut = pd.Timestamp(sp["train"]["from"]), pd.Timestamp(sp["test"]["to"]), pd.Timestamp(sp["test_cutoff"])
fig, ax = plt.subplots(figsize=(8.6, 3.5))
for k, f in enumerate(folds):
    yk = len(folds) - k; tr_end = pd.Timestamp(f["train_to"]); vf, vt = pd.Timestamp(f["val_from"]), pd.Timestamp(f["val_to"])
    ax.add_patch(Rectangle((t0, yk - 0.35), tr_end - t0, 0.7, facecolor="white", edgecolor=INK, hatch="////", lw=0.8))
    ax.add_patch(Rectangle((vf, yk - 0.35), vt - vf, 0.7, facecolor="#9AA3AD", edgecolor=INK, hatch="////", lw=0.8))
    ax.text(vf + (vt - vf) / 2, yk, f"양성 {f['val_pos']}", va="center", ha="center", fontsize=8, color="white", fontweight="bold")
    ax.text(t0 - pd.Timedelta(days=8), yk, f"Fold {f['fold']}", va="center", ha="right", fontsize=9, color=INK)
ax.add_patch(Rectangle((tcut, 0.4), tend - tcut, len(folds) + 0.2, facecolor="#7F868E", edgecolor=INK, lw=0.8))
ax.text(tcut + (tend - tcut) / 2, (len(folds) + 1) / 2, f"Test\n{sp['test']['n']}건\n양성 {sp['test']['pos']}",
        ha="center", va="center", color="white", fontsize=10, fontweight="bold")
import matplotlib.dates as mdates; ax.xaxis_date(); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m")); ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3)); ax.set_xlim(t0 - pd.Timedelta(days=70), tend + pd.Timedelta(days=8)); ax.set_ylim(0.3, len(folds) + 1.0); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.legend(handles=[Patch(facecolor="white", edgecolor=INK, hatch="////", label="Training (Model fitting)"),
                   Patch(facecolor="#9AA3AD", edgecolor=INK, hatch="////", label="Validation (Parameter selection)"),
                   Patch(facecolor="#7F868E", edgecolor=INK, label="Test (Evaluation)")],
          loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
save(fig, "fig03_threefold_split.png")

# 4) 모델별 Validation vs Test PR-AUC
NAME = {"LogisticRegression": "LR", "LogisticRegression_Optuna": "LR (Optuna)", "RandomForest": "RF", "RandomForest_Optuna": "RF (Optuna)",
        "XGBoost": "XGBoost", "XGBoost_Optuna": "XGBoost (Optuna)", "LightGBM": "LightGBM", "Dense+GRU": "Dense+GRU"}
STG = {"S1_식품단독": "① 식품", "S2_기후결합": "② 기후결합", "S3_하이브리드DL": "③ 하이브리드"}
r = res.copy(); r["label"] = r.stage.map(STG) + " · " + r.model.map(NAME); r = r.iloc[::-1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(8.0, 5.2)); yy = np.arange(len(r))
ax.barh(yy + 0.19, r.val_pr_auc, height=0.36, color=BLUE, label="Validation PR-AUC (모델 선택 기준)")
ax.barh(yy - 0.19, r.test_pr_auc, height=0.36, color=ORANGE, label="Test PR-AUC (최종 평가)")
for i, (v, t) in enumerate(zip(r.val_pr_auc, r.test_pr_auc)):
    ax.text(v + 0.003, i + 0.19, f"{v:.3f}", va="center", fontsize=7.5, color=BLUE); ax.text(t + 0.003, i - 0.19, f"{t:.3f}", va="center", fontsize=7.5, color=ORANGE)
ax.axvline(base, color=RED, ls="--", lw=1); ax.text(base + 0.003, len(r) - 0.35, f"무작위 기준선 ≈ {base:.3f}", color=RED, fontsize=8)
ax.set_yticks(yy); ax.set_yticklabels(r.label, fontsize=8.5); ax.tick_params(axis="y", length=0); ax.set_xlabel("PR-AUC"); grid(ax)
ax.legend(loc="lower right"); save(fig, "fig04_model_comparison.png")

# 5) 최종 모델 Test PR 곡선 + 혼동행렬
tp = pd.read_csv(f"{OUT}/test_predictions.csv"); fin = R["final"]["test"]
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})
pr, rc, _ = precision_recall_curve(tp.y, tp.p)
axs[0].plot(rc, pr, color=NAVY, lw=2, label=f"최종 모델 AP {average_precision_score(tp.y, tp.p):.3f}")
axs[0].axhline(tp.y.mean(), color=RED, ls="--", lw=1, label=f"무작위 {tp.y.mean():.3f}")
axs[0].set(xlabel="재현율 (Recall)", ylabel="정밀도 (Precision)", xlim=(0, 1), ylim=(0, 1.02)); axs[0].set_title("Test Precision–Recall"); axs[0].legend(loc="upper right")
cm = np.array([[fin["tn"], fin["fp"]], [fin["fn"], fin["tp"]]])
axs[1].imshow(np.log1p(cm), cmap=LinearSegmentedColormap.from_list("c", ["#F4F7FA", "#9FC3DA", NAVY]))
for i in range(2):
    for j in range(2):
        dark = np.log1p(cm[i, j]) > np.log1p(cm.max()) * 0.6
        axs[1].text(j, i, f"{cm[i, j]}\n{[['TN','FP'],['FN','TP']][i][j]}", ha="center", va="center", fontsize=12, fontweight="bold", color="white" if dark else INK)
axs[1].set_xticks([0, 1]); axs[1].set_xticklabels(["예측 불검출", "예측 검출"]); axs[1].set_yticks([0, 1]); axs[1].set_yticklabels(["실제 불검출", "실제 검출"])
axs[1].tick_params(length=0); [s_.set_visible(False) for s_ in axs[1].spines.values()]; axs[1].set_title(f"Test 혼동행렬 (임계값 {fin['threshold']:.3f})")
fig.tight_layout(w_pad=2.5); save(fig, "fig05_final_test.png")
print("figures saved to", F)
