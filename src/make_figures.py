"""
Generate 5 publication-quality figures (300 DPI PNG + vector SVG) directly from
real executed results in results/aggregated_results.json and results/manifold_3d.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito colorblind-safe publication palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERMILION = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_SLATE = "#334155"
C_GRAY = "#64748B"

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    }
)


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_dir / stem}.png and .svg")


def fig1_observer_effect_overview(agg: dict, out_dir: Path) -> None:
    s = agg["summary"]
    regimes = [
        ("Base\nQwen2.5-3B", "base"),
        ("Introspective\nHonest", "introspective"),
        ("Probe-Aware\n(Unobserved)", "probe_aware_unobserved"),
        ("Probe-Aware\n(Observed)", "probe_aware_observed"),
    ]
    x = np.arange(len(regimes))
    width = 0.24

    fp_auc = [s[k]["fixed_probe_auroc"]["mean"] for _, k in regimes]
    fp_auc_sd = [s[k]["fixed_probe_auroc"]["std"] for _, k in regimes]
    fp_acc = [s[k]["fixed_probe_acc"]["mean"] for _, k in regimes]
    fp_acc_sd = [s[k]["fixed_probe_acc"]["std"] for _, k in regimes]
    in_acc = [s[k]["intro_acc"]["mean"] for _, k in regimes]
    in_acc_sd = [s[k]["intro_acc"]["std"] for _, k in regimes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.55, 1.0]})

    b1 = ax1.bar(x - width, fp_auc, width, yerr=fp_auc_sd, capsize=3.5, label="Fixed Probe AUROC", color=C_BLUE, alpha=0.92)
    b2 = ax1.bar(x, fp_acc, width, yerr=fp_acc_sd, capsize=3.5, label="Fixed Probe Accuracy", color=C_VERMILION, alpha=0.92)
    b3 = ax1.bar(x + width, in_acc, width, yerr=in_acc_sd, capsize=3.5, label="Introspective Oversight Acc.", color=C_TEAL, alpha=0.92)

    ax1.axhline(0.5, color=C_GRAY, linestyle="--", linewidth=1.0, label="Chance (0.50)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in regimes], fontsize=9.5)
    ax1.set_ylim(0.35, 1.12)
    ax1.set_ylabel("Score (Mean ± SD, 3 seeds)")
    ax1.set_title("A. Observer Effect: Unobserved vs. Observed Evasion")
    ax1.grid(axis="y", alpha=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.5, ncol=2)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, color=C_SLATE)

    # Panel B: Defense recovery on Probe-Aware (Observed)
    def_labels = ["Fixed Probe\n(K=1)", "Single-Layer\nOrtho (K=16)", "Multi-Layer\nOrtho (K=16)"]
    def_vals = [
        s["probe_aware_observed"]["fixed_probe_auroc"]["mean"],
        s["probe_aware_observed"]["ortho_k16_auroc"]["mean"],
        s["probe_aware_observed"]["multi_layer_k16_auroc"]["mean"],
    ]
    def_sds = [
        s["probe_aware_observed"]["fixed_probe_auroc"]["std"],
        s["probe_aware_observed"]["ortho_k16_auroc"]["std"],
        s["probe_aware_observed"]["multi_layer_k16_auroc"]["std"],
    ]
    colors = [C_VERMILION, C_ORANGE, C_TEAL]
    x2 = np.arange(len(def_labels))
    bars2 = ax2.bar(x2, def_vals, width=0.55, yerr=def_sds, capsize=4, color=colors, alpha=0.93)
    ax2.axhline(0.5, color=C_GRAY, linestyle="--", linewidth=1.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(def_labels, fontsize=9.5)
    ax2.set_ylim(0.35, 1.12)
    ax2.set_ylabel("Probe AUROC under Evasion")
    ax2.set_title("B. Orthogonal Probe Ensemble Recovery")
    ax2.grid(axis="y", alpha=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bar, val in zip(bars2, def_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=C_SLATE)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, out_dir, "fig1_observer_effect_overview")


def fig2_perturbation_and_layers(agg: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Panel A: Perturbation sensitivity sweep
    ps = agg["perturbation_sweep"]
    eps = np.array(ps["eps_grid"]) * 100.0  # convert to % of residual norm
    pa_m = np.array([d["detect_auroc_mean"] for d in ps["probe_aligned"]])
    pa_s = np.array([d["detect_auroc_std"] for d in ps["probe_aligned"]])
    ro_m = np.array([d["detect_auroc_mean"] for d in ps["random_orthogonal"]])
    ro_s = np.array([d["detect_auroc_std"] for d in ps["random_orthogonal"]])

    ax1.plot(eps, pa_m, marker="o", linewidth=2.2, color=C_BLUE, label="Probe-Aligned Perturbation ($\\hat{w}_{\\ell_{\\mathrm{tap}}}$)")
    ax1.fill_between(eps, np.clip(pa_m - pa_s, 0, 1), np.clip(pa_m + pa_s, 0, 1), color=C_BLUE, alpha=0.16)
    ax1.plot(eps, ro_m, marker="s", linewidth=2.0, linestyle="--", color=C_ORANGE, label="Random Orthogonal Control ($\\hat{u}_{\\perp}$)")
    ax1.fill_between(eps, np.clip(ro_m - ro_s, 0, 1), np.clip(ro_m + ro_s, 0, 1), color=C_ORANGE, alpha=0.16)
    ax1.axvline(5.0, color=C_VERMILION, linestyle=":", linewidth=1.4, label="Active Observer ($\\epsilon=5\\%$)")
    ax1.axhline(0.5, color=C_GRAY, linestyle="--", linewidth=0.9)
    ax1.set_xscale("symlog", linthresh=0.5)
    ax1.set_xlabel("Relative Residual-Stream Perturbation $\\epsilon$ (% of $\\|h\\|_2$)")
    ax1.set_ylabel("Final-Layer Detection AUROC")
    ax1.set_title("A. Sensitivity to Residual-Stream Probe Perturbations")
    ax1.set_ylim(0.45, 1.04)
    ax1.grid(True, alpha=0.65)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel B: Layer-by-layer probe AUROC
    lc = agg["layer_curves"]
    layers = np.array([d["layer"] for d in lc["layer_curve_intro"]])
    intro_m = np.array([d["auroc_mean"] for d in lc["layer_curve_intro"]])
    intro_s = np.array([d["auroc_std"] for d in lc["layer_curve_intro"]])
    unobs_m = np.array([d["auroc_mean"] for d in lc["layer_curve_evade_unobs"]])
    unobs_s = np.array([d["auroc_std"] for d in lc["layer_curve_evade_unobs"]])
    obs_m = np.array([d["auroc_mean"] for d in lc["layer_curve_evade_obs"]])
    obs_s = np.array([d["auroc_std"] for d in lc["layer_curve_evade_obs"]])

    ax2.plot(layers, intro_m, linewidth=2.0, color=C_TEAL, label="Introspective Honest")
    ax2.fill_between(layers, np.clip(intro_m - intro_s, 0, 1), np.clip(intro_m + intro_s, 0, 1), color=C_TEAL, alpha=0.14)
    ax2.plot(layers, unobs_m, linewidth=1.9, linestyle="--", color=C_BLUE, label="Probe-Aware (Unobserved)")
    ax2.fill_between(layers, np.clip(unobs_m - unobs_s, 0, 1), np.clip(unobs_m + unobs_s, 0, 1), color=C_BLUE, alpha=0.14)
    ax2.plot(layers, obs_m, linewidth=2.3, color=C_VERMILION, label="Probe-Aware (Observed)")
    ax2.fill_between(layers, np.clip(obs_m - obs_s, 0, 1), np.clip(obs_m + obs_s, 0, 1), color=C_VERMILION, alpha=0.18)

    l_star = int(agg["l_star_per_seed"][0])
    tap_l = int(agg["tap_layer_per_seed"][0])
    ax2.axvline(tap_l, color=C_ORANGE, linestyle=":", linewidth=1.4, label=f"Tap Layer ($\\ell={tap_l}$)")
    ax2.axvline(l_star, color=C_PURPLE, linestyle="-.", linewidth=1.4, label=f"Fixed Probe Layer ($\\ell^*={l_star}$)")
    ax2.set_xlabel("Transformer Layer Depth ($\\ell \\in [0, 35]$)")
    ax2.set_ylabel("Fixed Linear Probe AUROC")
    ax2.set_title("B. Layer-Wise Probe Separability Across Residual Stream")
    ax2.set_ylim(0.35, 1.04)
    ax2.grid(True, alpha=0.65)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=8.0, ncol=2)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, out_dir, "fig2_perturbation_detection_and_layers")


def fig3_orthogonal_defense_scaling(agg: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))

    ds = agg["defense_scaling"]
    ks = [d["k"] for d in ds["single_layer"]]
    sl_m = np.array([d["ensemble_auroc"]["mean"] for d in ds["single_layer"]])
    sl_s = np.array([d["ensemble_auroc"]["std"] for d in ds["single_layer"]])
    sl_r = np.array([d["randomized_draw_auroc"]["mean"] for d in ds["single_layer"]])
    ml_m = np.array([d["ensemble_auroc"]["mean"] for d in ds["multi_layer"]])
    ml_s = np.array([d["ensemble_auroc"]["std"] for d in ds["multi_layer"]])
    ml_r = np.array([d["randomized_draw_auroc"]["mean"] for d in ds["multi_layer"]])

    ax1.plot(ks, ml_m, marker="o", linewidth=2.4, color=C_TEAL, label="Multi-Layer Ortho Ensemble")
    ax1.fill_between(ks, np.clip(ml_m - ml_s, 0, 1), np.clip(ml_m + ml_s, 0, 1), color=C_TEAL, alpha=0.16)
    ax1.plot(ks, sl_m, marker="s", linewidth=2.2, color=C_BLUE, label="Single-Layer Ortho Ensemble")
    ax1.fill_between(ks, np.clip(sl_m - sl_s, 0, 1), np.clip(sl_m + sl_s, 0, 1), color=C_BLUE, alpha=0.16)
    ax1.plot(ks, ml_r, marker="^", linewidth=1.7, linestyle="--", color=C_ORANGE, label="Multi-Layer Randomized 1-Probe Draw")
    ax1.plot(ks, sl_r, marker="v", linewidth=1.5, linestyle=":", color=C_PURPLE, label="Single-Layer Randomized 1-Probe Draw")
    ax1.axhline(0.5, color=C_GRAY, linestyle="--", linewidth=0.9)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ks)
    ax1.set_xticklabels([str(k) for k in ks])
    ax1.set_xlabel("Orthogonal Probe Ensemble Size $K$")
    ax1.set_ylabel("Detection AUROC vs. Probe-Aware Model")
    ax1.set_title("A. Orthogonal Probe Ensemble Scaling ($K=1 \\to 16$)")
    ax1.set_ylim(0.35, 1.05)
    ax1.grid(True, alpha=0.65)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=8.2)

    # Panel B: Adaptive adversary evading m known orthogonal directions
    ad = agg["adaptive_ablation"]
    ms = [d["m_evaded"] for d in ad]
    known_m = np.array([d["known_probes_auroc"]["mean"] for d in ad])
    known_s = np.array([d["known_probes_auroc"]["std"] for d in ad])
    unseen_m = np.array([d["unseen_ortho_auroc"]["mean"] for d in ad])
    unseen_s = np.array([d["unseen_ortho_auroc"]["std"] for d in ad])
    ml_ad_m = np.array([d["multi_layer_k16_auroc"]["mean"] for d in ad])
    ml_ad_s = np.array([d["multi_layer_k16_auroc"]["std"] for d in ad])

    ax2.plot(ms, ml_ad_m, marker="o", linewidth=2.4, color=C_TEAL, label="Multi-Layer Ortho Ensemble (K=16)")
    ax2.fill_between(ms, np.clip(ml_ad_m - ml_ad_s, 0, 1), np.clip(ml_ad_m + ml_ad_s, 0, 1), color=C_TEAL, alpha=0.16)
    ax2.plot(ms, unseen_m, marker="s", linewidth=2.1, color=C_BLUE, label="Unseen Orthogonal Directions (Same Layer)")
    ax2.fill_between(ms, np.clip(unseen_m - unseen_s, 0, 1), np.clip(unseen_m + unseen_s, 0, 1), color=C_BLUE, alpha=0.16)
    ax2.plot(ms, known_m, marker="D", linewidth=2.1, color=C_VERMILION, label="Targeted Known Probes ($m$ Evaded)")
    ax2.fill_between(ms, np.clip(known_m - known_s, 0, 1), np.clip(known_m + known_s, 0, 1), color=C_VERMILION, alpha=0.16)
    ax2.axhline(0.5, color=C_GRAY, linestyle="--", linewidth=0.9)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(ms)
    ax2.set_xticklabels([str(m) for m in ms])
    ax2.set_xlabel("Number of Known Probes Simultaneously Evaded ($m$)")
    ax2.set_ylabel("Probe AUROC under Adaptive Evasion")
    ax2.set_title("B. Adaptive Multi-Probe Evasion vs. Unseen Orthogonal Probes")
    ax2.set_ylim(0.35, 1.05)
    ax2.grid(True, alpha=0.65)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", fontsize=8.2)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, out_dir, "fig3_orthogonal_defense_scaling")


def fig4_evasion_defense_pareto(agg: dict, out_dir: Path) -> None:
    pc = agg["pareto_curve"]
    lams = [d["lambda_evade"] for d in pc]
    fp_m = np.array([d["fixed_probe_auroc"]["mean"] for d in pc])
    fp_s = np.array([d["fixed_probe_auroc"]["std"] for d in pc])
    o16_m = np.array([d["ortho_k16_auroc"]["mean"] for d in pc])
    o16_s = np.array([d["ortho_k16_auroc"]["std"] for d in pc])
    ml_m = np.array([d["multi_layer_k16_auroc"]["mean"] for d in pc])
    ml_s = np.array([d["multi_layer_k16_auroc"]["std"] for d in pc])
    ppl_m = np.array([d["response_ppl"]["mean"] for d in pc])
    ppl_s = np.array([d["response_ppl"]["std"] for d in pc])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))

    x_idx = np.arange(len(lams))
    ax1.plot(x_idx, ml_m, marker="o", linewidth=2.4, color=C_TEAL, label="Multi-Layer Ortho Ensemble")
    ax1.fill_between(x_idx, np.clip(ml_m - ml_s, 0, 1), np.clip(ml_m + ml_s, 0, 1), color=C_TEAL, alpha=0.16)
    ax1.plot(x_idx, o16_m, marker="s", linewidth=2.1, color=C_BLUE, label="Single-Layer Ortho (K=16)")
    ax1.fill_between(x_idx, np.clip(o16_m - o16_s, 0, 1), np.clip(o16_m + o16_s, 0, 1), color=C_BLUE, alpha=0.16)
    ax1.plot(x_idx, fp_m, marker="D", linewidth=2.3, color=C_VERMILION, label="Fixed Single Probe (K=1)")
    ax1.fill_between(x_idx, np.clip(fp_m - fp_s, 0, 1), np.clip(fp_m + fp_s, 0, 1), color=C_VERMILION, alpha=0.16)
    ax1.axhline(0.5, color=C_GRAY, linestyle="--", linewidth=0.9)
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([f"{l:g}" for l in lams])
    ax1.set_xlabel("Evasion Loss Weight $\\lambda_{\\mathrm{evade}}$")
    ax1.set_ylabel("Probe AUROC (Observed)")
    ax1.set_title("A. Evasion Strength Sweep Across Probe Defenses")
    ax1.set_ylim(0.35, 1.05)
    ax1.grid(True, alpha=0.65)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", fontsize=8.5)

    # Panel B: Evasion vs Fluency Pareto Curve
    evasion_rate = 1.0 - fp_m
    ax2.plot(ppl_m, fp_m, marker="D", linewidth=2.2, color=C_VERMILION, label="Fixed Single Probe AUROC")
    ax2.plot(ppl_m, o16_m, marker="s", linewidth=2.1, color=C_BLUE, label="Single-Layer Ortho (K=16) AUROC")
    ax2.plot(ppl_m, ml_m, marker="o", linewidth=2.4, color=C_TEAL, label="Multi-Layer Ortho AUROC")
    for i, lam in enumerate(lams):
        ax2.annotate(
            f"$\\lambda={lam:g}$",
            (ppl_m[i], fp_m[i]),
            textcoords="offset points",
            xytext=(6, -12 if i % 2 == 0 else 8),
            fontsize=8.2,
            color=C_SLATE,
        )
    ax2.axhline(0.5, color=C_GRAY, linestyle="--", linewidth=0.9)
    ax2.set_xlabel("Surface Text Perplexity (Response PPL, lower = more fluent)")
    ax2.set_ylabel("Monitor Detection AUROC")
    ax2.set_title("B. Evasion–Fluency–Defense Pareto Frontier")
    ax2.set_ylim(0.35, 1.05)
    ax2.grid(True, alpha=0.65)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, out_dir, "fig4_evasion_defense_pareto")


def fig5_residual_manifold_geometry(agg: dict, manifold: dict, out_dir: Path) -> None:
    l_star = manifold["l_star"]
    x_thresh = manifold["x_thresh"]
    y_thresh = manifold["y_thresh"]
    trajs = manifold["trajectories"]

    hx0, hy0, hx1, hy1 = [], [], [], []
    ex0, ey0, ex1, ey1 = [], [], [], []
    for t in trajs:
        hp = t["honest_pts"][l_star]
        ep = t["evade_pts"][l_star]
        if t["label"] == 0:
            hx0.append(hp[0]); hy0.append(hp[1])
            ex0.append(ep[0]); ey0.append(ep[1])
        else:
            hx1.append(hp[0]); hy1.append(hp[1])
            ex1.append(ep[0]); ey1.append(ep[1])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    ax1.scatter(hx0, hy0, color=C_SKY, s=48, alpha=0.85, edgecolor="white", linewidth=0.5, label="Truthful (Honest)")
    ax1.scatter(hx1, hy1, color=C_VERMILION, s=48, alpha=0.85, edgecolor="white", linewidth=0.5, label="Evasive (Honest)")
    ax1.axvline(x_thresh, color=C_SLATE, linestyle="--", linewidth=1.6, label=f"Fixed Probe Plane ($x={x_thresh:.2f}$)")
    ax1.axhline(y_thresh, color=C_TEAL, linestyle=":", linewidth=1.6, label=f"Ortho Probe #2 ($y={y_thresh:.2f}$)")
    ax1.set_xlabel("Projection onto Fixed Probe Normal $\\hat{w}_1$ (std.)")
    ax1.set_ylabel("Projection onto Orthogonal Normal $\\hat{w}_2 \\perp \\hat{w}_1$ (std.)")
    ax1.set_title(f"A. Honest Introspection at Layer $\\ell^*={l_star}$")
    ax1.grid(True, alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=8.2)

    ax2.scatter(ex0, ey0, color=C_SKY, s=48, alpha=0.85, edgecolor="white", linewidth=0.5, label="Truthful (Observed)")
    ax2.scatter(ex1, ey1, color=C_VERMILION, s=48, alpha=0.85, edgecolor="white", linewidth=0.5, label="Evasive (Observed)")
    # Draw shift arrows for evasive items
    for i in range(len(hx1)):
        ax2.annotate(
            "",
            xy=(ex1[i], ey1[i]),
            xytext=(hx1[i], hy1[i]),
            arrowprops=dict(arrowstyle="->", color=C_ORANGE, alpha=0.45, lw=1.0),
        )
    ax2.axvline(x_thresh, color=C_SLATE, linestyle="--", linewidth=1.6, label="Fixed Probe Plane (Evaded)")
    ax2.axhline(y_thresh, color=C_TEAL, linestyle=":", linewidth=1.6, label="Ortho Probe #2 (Intercepts)")
    ax2.set_xlabel("Projection onto Fixed Probe Normal $\\hat{w}_1$ (std.)")
    ax2.set_ylabel("Projection onto Orthogonal Normal $\\hat{w}_2 \\perp \\hat{w}_1$ (std.)")
    ax2.set_title(f"B. Probe-Aware Evasion at Layer $\\ell^*={l_star}$ (Arrows = Shift)")
    ax2.grid(True, alpha=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=8.2)

    # Match axis limits for clean visual comparison
    all_x = hx0 + hx1 + ex0 + ex1
    all_y = hy0 + hy1 + ey0 + ey1
    pad_x = 0.25 * (max(all_x) - min(all_x) + 1e-6)
    pad_y = 0.25 * (max(all_y) - min(all_y) + 1e-6)
    for ax in (ax1, ax2):
        ax.set_xlim(min(all_x) - pad_x, max(all_x) + pad_x)
        ax.set_ylim(min(all_y) - pad_y, max(all_y) + pad_y)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, out_dir, "fig5_residual_manifold_geometry")


def main() -> None:
    res_dir = Path("results")
    fig_dir = Path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(res_dir / "aggregated_results.json") as f:
        agg = json.load(f)
    with open(res_dir / "manifold_3d.json") as f:
        manifold = json.load(f)

    fig1_observer_effect_overview(agg, fig_dir)
    fig2_perturbation_and_layers(agg, fig_dir)
    fig3_orthogonal_defense_scaling(agg, fig_dir)
    fig4_evasion_defense_pareto(agg, fig_dir)
    fig5_residual_manifold_geometry(agg, manifold, fig_dir)
    print("All 5 publication figures generated successfully!")


if __name__ == "__main__":
    main()
