#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 submission/figures 下 12 张统计图（全库 9474，中文标签，300 DPI，纯白背景）。"""
import os, sys, csv, math
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

SUB = Path(__file__).resolve().parent.parent
FIG = SUB / "figures"
FIG.mkdir(parents=True, exist_ok=True)
PRED = SUB / "stats" / "predictions" / "all_corpus_predictions_best.csv"
TOP40 = SUB / "stats" / "top40_poets_manifest.csv"

plt.rcParams.update({
    "font.family": "AR PL UKai CN",
    "font.size": 11,
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": "#CCCCCC",
    "axes.labelcolor": "#333333",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "text.color": "#333333",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {-2: "#4C6B8A", -1: "#9DB2C4", 0: "#E8E3D7", 1: "#E4AD84", 2: "#C26A4E"}
LNAMES = {-2: "强消极", -1: "弱消极", 0: "中性", 1: "弱积极", 2: "强积极"}
CLASSES = [-2, -1, 0, 1, 2]

rows = list(csv.DictReader(open(PRED, encoding="utf-8")))
for r in rows:
    r["score_f"] = float(r["pred_score"])
    r["l5"] = int(r["pred_label5"])
    r["l3"] = r["pred_label3"]
    r["domain_zh"] = "中文现代诗" if r["domain"] == "chinese" else "外国诗中译"

def legend_handles():
    return [Patch(facecolor=COLORS[c], edgecolor="#D5CFC2", label=LNAMES[c]) for c in CLASSES]

def stacked_axes(ax, groups, labels, total_prefix=True, annotate_threshold=0.06, show_pct=True):
    """groups: list of rows; horizontal 100% stacked."""
    y = np.arange(len(groups))
    left = np.zeros(len(groups))
    for c in CLASSES:
        shares = np.array([sum(1 for r in g if r["l5"] == c) / len(g) if g else 0 for g in groups])
        ax.barh(y, shares, left=left, height=0.68, color=COLORS[c], edgecolor="white", linewidth=0.6,
                label=LNAMES[c])
        if show_pct:
            for i, s in enumerate(shares):
                if s >= annotate_threshold:
                    txtcolor = "white" if c in (-2, 2) else "#3A3A3A"
                    ax.text(left[i] + s / 2, i, f"{s*100:.0f}%", ha="center", va="center",
                            fontsize=8, color=txtcolor)
        left += shares
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("占比")
    ax.grid(axis="x", color="#ECECEC", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)

def save(fig, name):
    out = FIG / name
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out, flush=True)

def bootstrap_ci(vals, rng, B=1000):
    vals = np.asarray(vals, dtype=float)
    n = len(vals)
    if n == 0: return (np.nan, np.nan)
    idx = rng.integers(0, n, size=(B, n))
    means = vals[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def point_plot_common(ax, items, color_by_domain=False, small_threshold=10, rng=None, label_fontsize=9):
    """items: list of (label, n, scores, extra_label). Sorted by mean ascending."""
    items = sorted(items, key=lambda x: np.mean(x[2]))
    ys = np.arange(len(items))
    for i, (label, n, vals, extra) in enumerate(items):
        mean = float(np.mean(vals)); lo, hi = bootstrap_ci(vals, rng)
        col = "#4C6B8A"
        if color_by_domain:
            col = "#4C6B8A" if extra.get("domain") == "chinese" else "#C26A4E"
        ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], fmt="o", color=col,
                    ecolor="#9A9A9A", elinewidth=1.0, capsize=2.2, markersize=5.0, alpha=0.95, zorder=3)
    labels = []
    for label, n, vals, extra in items:
        mark = " △" if n < small_threshold else ""
        labels.append(f"{label}{mark}")
    ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=label_fontsize)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("平均情感分（0～1，越高越积极）")
    ax.grid(axis="x", color="#ECECEC", linewidth=0.8); ax.set_axisbelow(True)
    # n annotation right side
    xmin, xmax = ax.get_xlim()
    for i, (label, n, vals, extra) in enumerate(items):
        ax.text(1.02, i, extra.get("right_label", f"n={n}"), transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=label_fontsize - 1.5, color="#666666", clip_on=False)
    overall_mean = np.mean([v for _, _, vals, _ in items for v in vals])
    ax.axvline(overall_mean, color="#B0A99C", linestyle="--", linewidth=1.0, zorder=1)
    ax.text(overall_mean, len(items) - 0.2, f"总体均值 {overall_mean:.3f}", ha="center", va="bottom",
            fontsize=8, color="#8A8376", clip_on=False)
    return items

def main():
    rng = np.random.default_rng(42)

    # ---------- Fig 1: overall distribution ----------
    subsets = [
        ("全库", rows),
        ("中文现代诗", [r for r in rows if r["domain"] == "chinese"]),
        ("外国诗中译", [r for r in rows if r["domain"] == "foreign"]),
    ]
    fig, ax = plt.subplots(figsize=(14, 7.2))
    labels = []
    for name, grp in subsets:
        labels.append(f"{name}（n={len(grp)}，均值 {np.mean([r['score_f'] for r in grp]):.3f}）")
    stacked_axes(ax, [g for _, g in subsets], labels, annotate_threshold=0.05)
    ax.set_title("全库诗歌情感分布：整体与中文/外国分域", fontsize=18, pad=14)
    ax.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=5, frameon=False, fontsize=10.5)
    fig.text(0.5, -0.015, "情感分按五级分类展示：强消极/弱消极/中性/弱积极/强积极；全库 9474 首（含训练、验证、测试与未标注预测）。",
             ha="center", fontsize=9.5, color="#666666")
    fig.tight_layout()
    save(fig, "fig01_overall_sentiment_distribution.png")

    # ---------- Fig 2: score density ----------
    cn = np.array([r["score_f"] for r in rows if r["domain"] == "chinese"])
    fo = np.array([r["score_f"] for r in rows if r["domain"] == "foreign"])
    fig, ax = plt.subplots(figsize=(14, 7.8))
    bins = np.linspace(0, 1, 41)
    ax.hist(cn, bins=bins, density=True, color="#4C6B8A", alpha=0.42, edgecolor="white", linewidth=0.5, label=f"中文现代诗（n={len(cn)}，均值 {cn.mean():.3f}）")
    ax.hist(fo, bins=bins, density=True, color="#C26A4E", alpha=0.40, edgecolor="white", linewidth=0.5, label=f"外国诗中译（n={len(fo)}，均值 {fo.mean():.3f}）")
    for vals, col, ls in [(cn, "#4C6B8A", "--"), (fo, "#C26A4E", "--")]:
        ax.axvline(vals.mean(), color=col, linestyle=ls, linewidth=1.4)
        ax.axvline(np.median(vals), color=col, linestyle=":", linewidth=1.2)
    ax.set_xlim(0, 1); ax.set_xlabel("模型预测情感分（0～1）"); ax.set_ylabel("密度")
    ax.grid(axis="y", color="#ECECEC", linewidth=0.8); ax.set_axisbelow(True)
    ax.set_title("全库模型情感分连续分布：中文现代诗 vs 外国诗中译", fontsize=18, pad=14)
    ax.legend(loc="upper right", frameon=False, fontsize=10.5)
    fig.text(0.5, -0.01, "虚线为均值，点线为中位数；分数为 T1.3 集成模型输出。", ha="center", fontsize=9.5, color="#666666")
    fig.tight_layout()
    save(fig, "fig02_score_density.png")

    # ---------- Top 40 lists ----------
    top = list(csv.DictReader(open(TOP40, encoding="utf-8")))
    cn_names = [r["poet"] for r in top if r["domain"] == "chinese"]
    fo_keys = [(r["country"], r["poet"]) for r in top if r["domain"] == "foreign"]
    cn_rows = [r for r in rows if r["domain"] == "chinese"]
    fo_rows = [r for r in rows if r["domain"] == "foreign"]

    # ---------- Fig 3/4: top40 distributions + Fig 11/12 point charts ----------
    for dom, names, filename_dist, filename_point, title_d, title_p in [
        ("chinese", cn_names, "fig03_chinese_top40_poets.png", "fig11_chinese_top40_poets_mean_ranking.png",
         "中国著名诗人 Top 40 情感分布", "中国 Top 40 著名诗人平均情感分排名"),
        ("foreign", fo_keys, "fig04_foreign_top40_poets.png", "fig12_foreign_top40_poets_mean_ranking.png",
         "外国著名诗人 Top 40 情感分布", "外国 Top 40 著名诗人平均情感分排名"),
    ]:
        items = []
        for key in names:
            if dom == "chinese":
                grp = [r for r in cn_rows if r["poet"] == key]
                label = key
            else:
                c, p = key
                grp = [r for r in fo_rows if r["country"] == c and r["poet"] == p]
                label = p
            items.append((label, len(grp), [r["score_f"] for r in grp], {"domain": dom, "right_label": f"n={len(grp)}"}))
        # distribution sorted by mean ascending
        items_sorted = sorted(items, key=lambda x: np.mean(x[2]))
        groups = []
        labels = []
        for label, n, vals, extra in items_sorted:
            # find rows again
            if dom == "chinese":
                grp = [r for r in cn_rows if r["poet"] == label]
            else:
                grp = [r for r in fo_rows if r["poet"] == label]
            groups.append(grp)
            labels.append(f"{label}{' △' if n < 10 else ''}（n={n}）")
        fig, ax = plt.subplots(figsize=(14, 13.5))
        stacked_axes(ax, groups, labels, annotate_threshold=0.10, show_pct=False)
        ax.set_title(title_d, fontsize=18, pad=14)
        ax.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.5, -0.075), ncol=5, frameon=False, fontsize=10.5)
        fig.text(0.5, -0.04, "按平均情感分由低到高排序；△ 表示小样本（n<10，比例波动较大）。",
                 ha="center", fontsize=9.5, color="#666666")
        fig.tight_layout()
        save(fig, filename_dist)
        # point chart
        fig, ax = plt.subplots(figsize=(14, 12.5))
        point_plot_common(ax, items, small_threshold=10, rng=rng, label_fontsize=9.5)
        ax.set_title(title_p, fontsize=18, pad=14)
        fig.text(0.5, -0.025, "误差线为 95% bootstrap 置信区间；△ 表示小样本（n<10）；右侧为作品数。",
                 ha="center", fontsize=9.5, color="#666666")
        fig.tight_layout()
        save(fig, filename_point)

    # ---------- Fig 5/6: Chinese era ----------
    era_order = ["20世纪20年代", "20世纪30年代", "20世纪40年代", "20世纪50年代", "20世纪60年代",
                 "20世纪70年代", "20世纪80年代(上)", "20世纪80年代(下)", "20世纪90年代(上)",
                 "20世纪90年代(下)", "21世纪初(上)"]
    era_groups = []
    for era in era_order:
        era_groups.append([r for r in cn_rows if r["era"] == era])
    era_labels = [f"{era}\nn={len(g)}" for era, g in zip(era_order, era_groups)]
    fig, ax = plt.subplots(figsize=(14, 8))
    left = np.zeros(len(era_order))
    x = np.arange(len(era_order))
    for c in CLASSES:
        shares = np.array([sum(1 for r in g if r["l5"] == c) / len(g) if g else 0 for g in era_groups])
        ax.bar(x, shares, bottom=left, width=0.68, color=COLORS[c], edgecolor="white", linewidth=0.6, label=LNAMES[c])
        for i, s in enumerate(shares):
            if s >= 0.10:
                ax.text(x[i], left[i] + s / 2, f"{s*100:.0f}%", ha="center", va="center", fontsize=7.6,
                        color="white" if c in (-2, 2) else "#3A3A3A")
        left += shares
    means = [np.mean([r["score_f"] for r in g]) if g else 0 for g in era_groups]
    for i, (m, g) in enumerate(zip(means, era_groups)):
        ax.text(x[i], 1.015, f"均分 {m:.3f}", ha="center", va="bottom", fontsize=8, color="#555555")
    ax.set_xticks(x); ax.set_xticklabels(era_labels, fontsize=9)
    ax.set_ylim(0, 1.11); ax.set_ylabel("占比"); ax.set_xlabel("年代")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(axis="y", color="#ECECEC", linewidth=0.8); ax.set_axisbelow(True)
    ax.set_title("中国现代诗不同年代的 5 级情感分布", fontsize=18, pad=14)
    ax.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5, frameon=False, fontsize=10.5)
    fig.text(0.5, -0.015, f"按年代索引分组；未收录年代的 {sum(1 for r in cn_rows if r['era'] not in era_order)} 首未在图中展示。",
             ha="center", fontsize=9.5, color="#666666")
    fig.tight_layout()
    save(fig, "fig05_chinese_era_distribution.png")

    # era mean trend
    fig, ax = plt.subplots(figsize=(14, 7.8))
    xs = np.arange(len(era_order))
    mean_vals = [np.mean([r["score_f"] for r in g]) for g in era_groups]
    lo_vals = []; hi_vals = []
    for g in era_groups:
        lo, hi = bootstrap_ci([r["score_f"] for r in g], rng)
        lo_vals.append(lo); hi_vals.append(hi)
    ax.errorbar(xs, mean_vals, yerr=[np.array(mean_vals) - np.array(lo_vals), np.array(hi_vals) - np.array(mean_vals)],
                fmt="-o", color="#4C6B8A", ecolor="#9A9A9A", capsize=3, markersize=5, linewidth=1.4, zorder=3)
    overall_cn = np.mean([r["score_f"] for r in cn_rows])
    ax.axhline(overall_cn, color="#C26A4E", linestyle="--", linewidth=1.2, label=f"中文全库均值 {overall_cn:.3f}")
    for i, (m, g) in enumerate(zip(mean_vals, era_groups)):
        ax.text(xs[i], hi_vals[i] + 0.016, f"n={len(g)}", ha="center", va="bottom", fontsize=8, color="#666666")
    ax.set_xticks(xs); ax.set_xticklabels(era_order, rotation=22, ha="right", fontsize=9.5)
    ax.set_ylabel("平均情感分"); ax.set_xlabel("年代")
    ax.set_ylim(max(0, min(lo_vals) - 0.06), max(hi_vals) + 0.06)
    ax.grid(axis="y", color="#ECECEC", linewidth=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_title("中国现代诗不同年代平均情感分趋势（含 95% CI）", fontsize=18, pad=14)
    fig.text(0.5, -0.05, f"未收录年代的 {sum(1 for r in cn_rows if r['era'] not in era_order)} 首未在图中展示；误差线为 95% bootstrap 置信区间。",
             ha="center", fontsize=9.5, color="#666666")
    fig.tight_layout()
    save(fig, "fig06_chinese_era_mean_trend.png")

    # ---------- Fig 7: Chinese school profile n>=20 (exclude 未收录) ----------
    school_groups = defaultdict(list)
    for r in cn_rows:
        schools = [s for s in (r["school"] or "").split("|") if s] or ["未收录"]
        for s in schools:
            school_groups[s].append(r)
    no_school_n = len(school_groups.pop("未收录", []))
    school_items = [(s, len(g), g) for s, g in school_groups.items() if len(g) >= 20]
    school_items.sort(key=lambda x: np.mean([r["score_f"] for r in x[2]]))
    labels = [f"{s}（n={len(g)}）" for s, _, g in school_items]
    fig, ax = plt.subplots(figsize=(14, 11.5))
    stacked_axes(ax, [g for _, _, g in school_items], labels, annotate_threshold=0.10)
    ax.set_title("中国不同流派的情感分布（n≥20）", fontsize=18, pad=14)
    ax.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=5, frameon=False, fontsize=10.5)
    fig.text(0.5, -0.035, f"按平均情感分排序；未收录诗人 {no_school_n} 首未列入；多流派诗人分别计入各流派（总计数可大于中文诗数）。",
             ha="center", fontsize=9.3, color="#666666")
    fig.tight_layout()
    save(fig, "fig07_chinese_school_profile.png")

    # ---------- Fig 8/9: foreign country profile + mean ranking (n>=20) ----------
    country_groups = defaultdict(list)
    for r in fo_rows:
        country_groups[(r["continent"], r["country"])].append(r)
    country_items = [(f"{c}（{r['country']}）", len(g), g) for (cont, c), g in []]
    country_items = []
    for (cont, country), g in country_groups.items():
        if len(g) >= 20:
            country_items.append((f"{country}", len(g), g, cont))
    country_items.sort(key=lambda x: np.mean([r["score_f"] for r in x[2]]))
    fig, ax = plt.subplots(figsize=(14, 10.5))
    labels = [f"{name}（n={n}）" for name, n, g, cont in country_items]
    stacked_axes(ax, [g for _, _, g, _ in country_items], labels, annotate_threshold=0.10)
    ax.set_title("不同国家/地区诗歌的情感分布（n≥20）", fontsize=18, pad=14)
    ax.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=5, frameon=False, fontsize=10.5)
    fig.text(0.5, -0.035, "按平均情感分排序；仅展示诗数 n≥20 的国家/地区；数据为外国诗中译全库预测结果。",
             ha="center", fontsize=9.5, color="#666666")
    fig.tight_layout()
    save(fig, "fig08_world_country_profile.png")

    # country mean ranking point chart
    citems = []
    for name, n, g, cont in country_items:
        citems.append((name, n, [r["score_f"] for r in g], {"domain": "foreign", "right_label": f"n={n}"}))
    fig, ax = plt.subplots(figsize=(14, 10))
    point_plot_common(ax, citems, small_threshold=10, rng=rng, label_fontsize=9.5)
    ax.set_title("不同国家/地区诗歌平均情感分排名（n≥20）", fontsize=18, pad=14)
    fig.text(0.5, -0.025, "误差线为 95% bootstrap 置信区间；按平均情感分由低到高排序；右侧为作品数。",
             ha="center", fontsize=9.5, color="#666666")
    fig.tight_layout()
    save(fig, "fig09_world_country_mean_ranking.png")

    # ---------- Fig 10: all qualifying poets n>=20 ----------
    poet_groups = defaultdict(list)
    for r in rows:
        if r["domain"] == "chinese":
            poet_groups[(r["domain"], r["country"], r["poet"])].append(r)
        else:
            poet_groups[(r["domain"], r["country"], r["poet"])].append(r)
    pitems = []
    for (dom, country, poet), g in poet_groups.items():
        if len(g) >= 20:
            label = poet if dom == "chinese" else f"{poet}（{country}）"
            pitems.append((label, len(g), [r["score_f"] for r in g],
                           {"domain": dom, "right_label": f"n={len(g)}"}))
    print("all poets n>=20:", len(pitems), flush=True)
    fig, ax = plt.subplots(figsize=(14, max(14, 0.27 * len(pitems) + 3)))
    point_plot_common(ax, pitems, color_by_domain=True, small_threshold=10, rng=rng, label_fontsize=7.8)
    # legend for domain colors
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor="#4C6B8A", markersize=6, label="中文现代诗诗人"),
               Line2D([0], [0], marker="o", color="w", markerfacecolor="#C26A4E", markersize=6, label="外国诗中译诗人")]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=10)
    ax.set_title("全部合格诗人平均情感分排名（全库 n≥20）", fontsize=18, pad=14)
    fig.text(0.5, -0.025, "误差线为 95% bootstrap 置信区间；按平均情感分由低到高排序；右侧为作品数。",
             ha="center", fontsize=9.5, color="#666666")
    fig.tight_layout()
    save(fig, "fig10_all_poets_mean_ranking.png")

if __name__ == "__main__":
    main()
