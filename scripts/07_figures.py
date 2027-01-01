"""Step 7: report figures (ROC, score distributions, threshold sweep, bars)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from fundus_auth.config import FIGURE_DIR, RESULT_DIR, SCORE_DIR, ensure_output_dirs
from fundus_auth.evaluate import make_view

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

LABELS_CN = {
    "sift": "RootSIFT（本文主方法）",
    "xfeat": "XFeat（深度学习）",
    "sift_l2": "SIFT-L2（消融）",
    "orb": "ORB",
    "hog": "HOG",
    "color": "颜色直方图",
    "lbp": "LBP",
    "gabor": "Gabor",
}
COLORS = {"sift": "#c0392b", "xfeat": "#2c3e50", "sift_l2": "#e67e22", "orb": "#8e44ad",
          "hog": "#2980b9", "color": "#27ae60", "lbp": "#7f8c8d", "gabor": "#16a085"}
ORDER = ["sift", "xfeat", "sift_l2", "orb", "hog", "color", "lbp", "gabor"]


def load_view(dataset: str, label: str, partition: str):
    kp = SCORE_DIR / f"{dataset}__keypoint__{label}__{partition}.npz"
    gl = SCORE_DIR / f"{dataset}__global__{label}__{partition}.npz"
    if kp.exists():
        d = np.load(kp, allow_pickle=True); key = "inliers"
    else:
        d = np.load(gl, allow_pickle=True); key = "score"
    return make_view(d[key], d["query_eye"], d["gallery_eye"])


def fig_roc(dataset: str, metrics: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for label in ORDER:
        try:
            view = load_view(dataset, label, "test")
        except FileNotFoundError:
            continue
        row = metrics[(metrics.dataset == dataset) & (metrics.label == label) & (metrics.partition == "test")]
        if row.empty:
            continue
        fpr, tpr, _ = roc_curve(
            np.r_[np.ones(len(view.genuine)), np.zeros(len(view.impostor))],
            np.r_[view.genuine, view.impostor],
        )
        ax.plot(fpr, tpr, color=COLORS[label], lw=1.8,
                label=f"{LABELS_CN[label]}  AUC={row['auc'].iloc[0]:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
    ax.set_xlabel("错误接受率 FAR (FPR)")
    ax.set_ylabel("正确接受率 TAR (TPR)")
    ax.set_title(f"{'FIRE' if dataset == 'fire' else 'Vistel'} 测试集 ROC 曲线")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.005)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"fig_roc_{dataset}.png")
    plt.close(fig)


def fig_score_dist(dataset: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for ax, label in zip(axes, ["sift", "hog"]):
        view = load_view(dataset, label, "test")
        bins = np.linspace(0, max(view.genuine.max(), view.impostor.max()) * 1.02, 40)
        ax.hist(view.impostor, bins=bins, alpha=0.6, color="#7f8c8d", label="冒充者（最大非本人眼分数）", density=True)
        ax.hist(view.genuine, bins=bins, alpha=0.6, color="#c0392b", label="真实用户（本人眼分数）", density=True)
        ax.set_title(f"{LABELS_CN[label]}：测试集验证分数分布")
        ax.set_xlabel("相似度分数")
        ax.set_ylabel("概率密度")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"fig_score_dist_{dataset}.png")
    plt.close(fig)


def fig_threshold(dataset: str, curves: pd.DataFrame, metrics: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for ax, label in zip(axes, ["sift", "hog"]):
        sub = curves[(curves.dataset == dataset) & (curves.label == label)]
        if sub.empty:
            continue
        tau = sub["tau"].to_numpy()
        row = metrics[(metrics.dataset == dataset) & (metrics.label == label) & (metrics.partition == "val")].iloc[0]
        chosen = float(row["tau"])
        ax.plot(tau, sub["tpr"], color="#c0392b", lw=1.6, label="TPR（正确接受率）")
        ax.plot(tau, sub["fpr"], color="#2980b9", lw=1.6, label="FPR（错误接受率）")
        ax.plot(tau, sub["j"], color="#27ae60", lw=1.4, ls="--", label="Youden J = TPR - FPR")
        ax.axvline(chosen, color="k", lw=1.0, ls=":")
        ax.text(chosen, 1.02, f" τ*={chosen:.3g}", fontsize=8)
        ax.set_title(f"{LABELS_CN[label]}：验证集阈值扫描")
        ax.set_xlabel("阈值 τ")
        ax.set_ylabel("比率")
        ax.set_ylim(-0.02, 1.08)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="center right")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"fig_threshold_{dataset}.png")
    plt.close(fig)


def fig_bars(metrics: pd.DataFrame) -> None:
    test = metrics[metrics.partition == "test"]
    labels = [l for l in ORDER if l in set(test["label"])]
    x = np.arange(len(labels))
    width = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.2), sharey=True)
    for ax, dataset in zip(axes, ["fire", "vistel"]):
        sub = test[test.dataset == dataset].set_index("label")
        ax.bar(x - width * 1.5, [sub.loc[l, "rank1"] for l in labels], width, label="Rank-1 排名准确率", color="#34495e")
        ax.bar(x - width * 0.5, [sub.loc[l, "auth_acc"] for l in labels], width, label="认证准确率（冻结 τ）", color="#c0392b")
        ax.bar(x + width * 0.5, [sub.loc[l, "tpr"] for l in labels], width, label="TPR", color="#2980b9")
        ax.bar(x + width * 1.5, [sub.loc[l, "fpr"] for l in labels], width, label="FPR", color="#95a5a6")
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS_CN[l].split("（")[0] for l in labels], rotation=20, fontsize=8)
        ax.set_title(f"{'FIRE' if dataset == 'fire' else 'Vistel'} 测试集")
        ax.set_ylim(0, 1.30)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("指标值")
    axes[0].legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(1.05, 1.005), frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_methods_bar.png")
    plt.close(fig)


def fig_xfeat_dist(dataset: str, metrics: pd.DataFrame) -> None:
    """Deep keypoint slot: XFeat genuine / impostor score separation."""
    view = load_view(dataset, "xfeat", "test")
    row = metrics[(metrics.dataset == dataset) & (metrics.label == "xfeat") & (metrics.partition == "test")]
    if row.empty:
        return
    tau = float(row["tau"].iloc[0])
    name = "FIRE" if dataset == "fire" else "Vistel"
    rng = np.random.default_rng(0)
    n = len(view.genuine)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))

    ax = axes[0]
    bp = ax.boxplot([view.genuine, view.impostor], widths=0.42, patch_artist=True, showfliers=False,
                    medianprops=dict(color="#1a1a1a", lw=1.4))
    for patch, color in zip(bp["boxes"], ["#c0392b", "#7f8c8d"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    ax.scatter(1 + rng.uniform(-0.16, 0.16, n), view.genuine, s=9, color="#c0392b", alpha=0.55, zorder=3)
    ax.scatter(2 + rng.uniform(-0.16, 0.16, n), view.impostor, s=9, color="#5d6d7e", alpha=0.55, zorder=3)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["真实用户\n（本人眼分数）", "冒充者\n（最大非本人眼分数）"], fontsize=8.5)
    ax.set_yscale("log")
    ax.set_ylabel("RANSAC 内点数（对数轴）")
    ax.set_title(f"XFeat：{name} 测试集真伪分数分布")
    ax.axhline(tau, color="#1E4FA8", ls="--", lw=1.2)
    ax.text(0.55, tau * 1.12, f"冻结阈值 τ={tau:.0f}", fontsize=7.5, color="#1E4FA8")
    ax.text(1.0, view.genuine.min() * 0.62, f"最低 {view.genuine.min():.0f}", fontsize=7.5, color="#c0392b", ha="center")
    ax.text(2.0, view.impostor.max() * 1.45, f"最高 {view.impostor.max():.0f}", fontsize=7.5, color="#5d6d7e", ha="center")
    ax.grid(alpha=0.3, which="both", axis="y")

    ax = axes[1]
    ax.scatter(rng.random(n) * (n - 1), view.impostor, s=12, color="#7f8c8d", alpha=0.65,
               label="冒充者（最大非本人眼分数）")
    ax.scatter(np.arange(n), view.genuine, s=18, color="#c0392b", label="真实用户（本人眼分数）")
    ax.axhline(tau, color="#1E4FA8", ls="--", lw=1.2, label=f"冻结阈值 τ={tau:.0f}")
    ax.set_yscale("log")
    ax.set_xlabel("查询序号")
    ax.set_ylabel("RANSAC 内点数（对数轴）")
    ax.set_title(f"XFeat：{name} 测试集逐查询分数间隔")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"fig_xfeat_dist_{dataset}.png")
    plt.close(fig)


def fig_inliers(dataset: str) -> None:
    view = load_view(dataset, "sift", "test")
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    bins = np.arange(0, max(view.genuine.max(), view.impostor.max()) + 5, 5)
    ax.hist(view.impostor, bins=bins, color="#7f8c8d", alpha=0.7, label="冒充者")
    ax.hist(view.genuine, bins=bins, color="#c0392b", alpha=0.7, label="真实用户")
    ax.set_xlabel("RANSAC 内点数")
    ax.set_ylabel("查询数")
    ax.set_title(f"RootSIFT RANSAC 内点分布（{'FIRE' if dataset == 'fire' else 'Vistel'} 测试集）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"fig_inliers_{dataset}.png")
    plt.close(fig)


def fig_robustness() -> None:
    path = RESULT_DIR / "robustness_vistel_test.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    name_cn = {
        "identity": "无增强", "rotation_plus_4": "旋转+4°", "rotation_minus_4": "旋转-4°",
        "scale_096": "缩放0.96", "scale_104": "缩放1.04",
        "translate_x_plus_15": "平移x+15", "translate_y_minus_15": "平移y-15",
        "brightness_minus_12": "亮度-12", "brightness_plus_12": "亮度+12",
        "contrast_095": "对比度0.95", "blur_08": "高斯模糊σ=0.8", "mild_combined_a": "轻度组合增强",
    }
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    ax.plot(x, df["sift_rank1"], "o-", color="#c0392b", label="RootSIFT Rank-1")
    ax.plot(x, df["sift_auth_acc"], "s--", color="#e67e22", label="RootSIFT 认证准确率")
    ax.plot(x, df["hog_rank1"], "o-", color="#2980b9", label="HOG Rank-1")
    ax.plot(x, df["hog_auth_acc"], "s--", color="#27ae60", label="HOG 认证准确率")
    xfeat_path = RESULT_DIR / "robustness_xfeat_vistel_test.csv"
    if xfeat_path.exists():
        xd = pd.read_csv(xfeat_path)
        ax.plot(x, xd["rank1"], "^-", color="#2c3e50", label="XFeat Rank-1")
        ax.plot(x, xd["auth_acc"], "d--", color="#e67e22", label="XFeat 认证准确率")
    ax.set_xticks(x)
    ax.set_xticklabels([name_cn.get(n, n) for n in df["spec"]], rotation=25, fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("指标值")
    ax.set_title("Vistel 测试集：仅对查询图施加增强（团队 augment.py）后的性能")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7.5, ncol=3)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_robustness.png")
    plt.close(fig)


def main() -> None:
    ensure_output_dirs()
    metrics = pd.read_csv(RESULT_DIR / "metrics_main.csv")
    curves = pd.read_csv(RESULT_DIR / "threshold_curves_val.csv")
    for dataset in ("fire", "vistel"):
        fig_roc(dataset, metrics)
        fig_score_dist(dataset)
        fig_threshold(dataset, curves, metrics)
        fig_inliers(dataset)
        fig_xfeat_dist(dataset, metrics)
    fig_bars(metrics)
    fig_robustness()
    print("figures:", sorted(p.name for p in FIGURE_DIR.glob("*.png")))


if __name__ == "__main__":
    main()
