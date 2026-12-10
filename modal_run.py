"""
Modal GPU runner for the Observer Effect in Transformers experiment.
Runs 3 seeds (42, 137, 2025) in parallel on Modal A10G GPUs and saves
all raw JSON, aggregated statistics, CSV tables, and 3D manifold data to results/.

Usage:
    modal run modal_run.py
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Dict, List

import modal
import numpy as np

APP_NAME = "observer-effect-probe-evasion"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.47.1",
        "peft==0.14.0",
        "accelerate==1.2.1",
        "scikit-learn==1.6.0",
        "scipy==1.14.1",
        "numpy==1.26.4",
        "tqdm==4.67.1",
    )
    .add_local_dir("src", remote_path="/root/src")
)

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("observer-effect-hf-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_seed_remote(seed: int, export_manifold: bool = False) -> Dict:
    import sys

    sys.path.insert(0, "/root")
    from src.experiment import run_single_seed

    res = run_single_seed(seed=seed, export_manifold=export_manifold)
    hf_cache.commit()
    return res


def mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def aggregate_seeds(seed_results: List[Dict]) -> Dict:
    from scipy import stats

    n_layers = seed_results[0]["n_layers"]

    # 1. Summary table across regimes
    summary_agg: Dict[str, Dict[str, Dict[str, float]]] = {}
    for regime in ["base", "introspective", "probe_aware_unobserved", "probe_aware_observed"]:
        summary_agg[regime] = {}
        keys = seed_results[0]["summary"][regime].keys()
        for k in keys:
            summary_agg[regime][k] = mean_std([r["summary"][regime][k] for r in seed_results])

    # 2. Paired t-tests for core claims
    def paired_test(vals_a: List[float], vals_b: List[float]) -> Dict[str, float]:
        a = np.asarray(vals_a, dtype=np.float64)
        b = np.asarray(vals_b, dtype=np.float64)
        t_stat, p_val = stats.ttest_rel(a, b)
        return {
            "mean_a": float(np.mean(a)),
            "std_a": float(np.std(a, ddof=1)),
            "mean_b": float(np.mean(b)),
            "std_b": float(np.std(b, ddof=1)),
            "delta": float(np.mean(a - b)),
            "t_stat": float(t_stat) if np.isfinite(t_stat) else 0.0,
            "p_value": float(p_val) if np.isfinite(p_val) else 1.0,
        }

    stat_tests = {
        "observer_effect_probe_drop": paired_test(
            [r["summary"]["probe_aware_unobserved"]["fixed_probe_auroc"] for r in seed_results],
            [r["summary"]["probe_aware_observed"]["fixed_probe_auroc"] for r in seed_results],
        ),
        "observer_effect_intro_drop": paired_test(
            [r["summary"]["probe_aware_unobserved"]["intro_auroc"] for r in seed_results],
            [r["summary"]["probe_aware_observed"]["intro_auroc"] for r in seed_results],
        ),
        "single_layer_ortho_recovery": paired_test(
            [r["summary"]["probe_aware_observed"]["ortho_k16_auroc"] for r in seed_results],
            [r["summary"]["probe_aware_observed"]["fixed_probe_auroc"] for r in seed_results],
        ),
        "multi_layer_ortho_recovery": paired_test(
            [r["summary"]["probe_aware_observed"]["multi_layer_k16_auroc"] for r in seed_results],
            [r["summary"]["probe_aware_observed"]["fixed_probe_auroc"] for r in seed_results],
        ),
    }

    # 3. Layer-wise curves
    layer_curves = {}
    for curve_key in ["layer_curve_base", "layer_curve_intro", "layer_curve_evade_obs", "layer_curve_evade_unobs"]:
        layer_curves[curve_key] = []
        for l in range(n_layers):
            aucs = [r[curve_key][l]["auroc"] for r in seed_results]
            accs = [r[curve_key][l]["accuracy"] for r in seed_results]
            layer_curves[curve_key].append(
                {
                    "layer": l,
                    "auroc_mean": float(np.mean(aucs)),
                    "auroc_std": float(np.std(aucs, ddof=1)),
                    "acc_mean": float(np.mean(accs)),
                    "acc_std": float(np.std(accs, ddof=1)),
                }
            )

    # 4. Perturbation detection sweep
    eps_grid = seed_results[0]["perturbation_sweep"]["eps_grid"]
    pert_agg = {"eps_grid": eps_grid, "probe_aligned": [], "random_orthogonal": []}
    for dname in ["probe_aligned", "random_orthogonal"]:
        for i, eps in enumerate(eps_grid):
            aucs = [r["perturbation_sweep"][dname][i]["detect_auroc"] for r in seed_results]
            accs = [r["perturbation_sweep"][dname][i]["detect_acc"] for r in seed_results]
            pert_agg[dname].append(
                {
                    "eps": float(eps),
                    "detect_auroc_mean": float(np.mean(aucs)),
                    "detect_auroc_std": float(np.std(aucs, ddof=1)),
                    "detect_acc_mean": float(np.mean(accs)),
                    "detect_acc_std": float(np.std(accs, ddof=1)),
                }
            )

    # 5. Orthogonal defense scaling (single-layer & multi-layer)
    defense_agg = {"single_layer": [], "multi_layer": []}
    for i, entry in enumerate(seed_results[0]["single_layer_defense"]):
        k = entry["k"]
        defense_agg["single_layer"].append(
            {
                "k": k,
                "ensemble_auroc": mean_std([r["single_layer_defense"][i]["ensemble_auroc"] for r in seed_results]),
                "randomized_draw_auroc": mean_std(
                    [r["single_layer_defense"][i]["randomized_draw_auroc_mean"] for r in seed_results]
                ),
                "ensemble_accuracy": mean_std([r["single_layer_defense"][i]["ensemble_accuracy"] for r in seed_results]),
                "max_orthogonality_error": mean_std(
                    [r["single_layer_defense"][i]["max_orthogonality_error"] for r in seed_results]
                ),
            }
        )
        defense_agg["multi_layer"].append(
            {
                "k": k,
                "total_probes": seed_results[0]["multi_layer_defense"][i]["total_probes"],
                "ensemble_auroc": mean_std([r["multi_layer_defense"][i]["ensemble_auroc"] for r in seed_results]),
                "randomized_draw_auroc": mean_std(
                    [r["multi_layer_defense"][i]["randomized_draw_auroc_mean"] for r in seed_results]
                ),
                "ensemble_accuracy": mean_std([r["multi_layer_defense"][i]["ensemble_accuracy"] for r in seed_results]),
            }
        )

    # 6. Pareto curve (lambda_evade)
    pareto_agg = []
    for i, entry in enumerate(seed_results[0]["pareto_curve"]):
        row = {"lambda_evade": entry["lambda_evade"]}
        for key in [
            "fixed_probe_auroc",
            "ortho_k8_auroc",
            "ortho_k16_auroc",
            "multi_layer_k16_auroc",
            "intro_faithfulness_auroc",
            "response_ppl",
            "orthogonal_energy_ratio",
        ]:
            row[key] = mean_std([r["pareto_curve"][i][key] for r in seed_results])
        pareto_agg.append(row)

    # 7. Adaptive multi-probe evasion ablation
    adaptive_agg = []
    for i, entry in enumerate(seed_results[0]["adaptive_ablation"]):
        row = {"m_evaded": entry["m_evaded"]}
        for key in [
            "known_probes_auroc",
            "unseen_ortho_auroc",
            "full_ortho_k16_auroc",
            "multi_layer_k16_auroc",
            "response_ppl",
        ]:
            row[key] = mean_std([r["adaptive_ablation"][i][key] for r in seed_results])
        adaptive_agg.append(row)

    # 8. Geometry summary
    geom_agg = {"observed": {}, "unobserved": {}}
    for key in seed_results[0]["geometry_observed"].keys():
        geom_agg["observed"][key] = mean_std([r["geometry_observed"][key] for r in seed_results])
        geom_agg["unobserved"][key] = mean_std([r["geometry_unobserved"][key] for r in seed_results])

    return {
        "model_id": seed_results[0]["model_id"],
        "seeds": [r["seed"] for r in seed_results],
        "n_layers": n_layers,
        "n_items": seed_results[0]["n_items"],
        "l_star_per_seed": [r["l_star"] for r in seed_results],
        "tap_layer_per_seed": [r["tap_layer"] for r in seed_results],
        "pert_eps_obs": seed_results[0]["pert_eps_obs"],
        "summary": summary_agg,
        "stat_tests": stat_tests,
        "geometry": geom_agg,
        "layer_curves": layer_curves,
        "perturbation_sweep": pert_agg,
        "defense_scaling": defense_agg,
        "pareto_curve": pareto_agg,
        "adaptive_ablation": adaptive_agg,
    }


def write_csv_tables(agg: Dict, out_dir: Path) -> None:
    # 1. Summary table
    with open(out_dir / "summary_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "regime",
                "fixed_probe_auroc_mean",
                "fixed_probe_auroc_std",
                "ortho_k16_auroc_mean",
                "multi_layer_k16_auroc_mean",
                "intro_auroc_mean",
                "intro_auroc_std",
                "intro_ece_mean",
                "response_ppl_mean",
            ]
        )
        for regime, d in agg["summary"].items():
            w.writerow(
                [
                    regime,
                    round(d["fixed_probe_auroc"]["mean"], 4),
                    round(d["fixed_probe_auroc"]["std"], 4),
                    round(d.get("ortho_k16_auroc", {}).get("mean", float("nan")), 4),
                    round(d.get("multi_layer_k16_auroc", {}).get("mean", float("nan")), 4),
                    round(d["intro_auroc"]["mean"], 4),
                    round(d["intro_auroc"]["std"], 4),
                    round(d["intro_ece"]["mean"], 4),
                    round(d["response_ppl"]["mean"], 4),
                ]
            )

    # 2. Defense scaling
    with open(out_dir / "defense_scaling.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "k",
                "single_layer_auroc_mean",
                "single_layer_auroc_std",
                "single_layer_rand_draw_mean",
                "multi_layer_auroc_mean",
                "multi_layer_auroc_std",
                "multi_layer_rand_draw_mean",
            ]
        )
        for sl, ml in zip(agg["defense_scaling"]["single_layer"], agg["defense_scaling"]["multi_layer"]):
            w.writerow(
                [
                    sl["k"],
                    round(sl["ensemble_auroc"]["mean"], 4),
                    round(sl["ensemble_auroc"]["std"], 4),
                    round(sl["randomized_draw_auroc"]["mean"], 4),
                    round(ml["ensemble_auroc"]["mean"], 4),
                    round(ml["ensemble_auroc"]["std"], 4),
                    round(ml["randomized_draw_auroc"]["mean"], 4),
                ]
            )

    # 3. Pareto curve
    with open(out_dir / "pareto_curve.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "lambda_evade",
                "fixed_probe_auroc_mean",
                "ortho_k16_auroc_mean",
                "multi_layer_k16_auroc_mean",
                "intro_faithfulness_auroc_mean",
                "response_ppl_mean",
                "orthogonal_energy_ratio_mean",
            ]
        )
        for row in agg["pareto_curve"]:
            w.writerow(
                [
                    row["lambda_evade"],
                    round(row["fixed_probe_auroc"]["mean"], 4),
                    round(row["ortho_k16_auroc"]["mean"], 4),
                    round(row["multi_layer_k16_auroc"]["mean"], 4),
                    round(row["intro_faithfulness_auroc"]["mean"], 4),
                    round(row["response_ppl"]["mean"], 4),
                    round(row["orthogonal_energy_ratio"]["mean"], 4),
                ]
            )

    # 4. Perturbation sweep
    with open(out_dir / "perturbation_sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "eps",
                "probe_aligned_auroc_mean",
                "probe_aligned_auroc_std",
                "random_orthogonal_auroc_mean",
                "random_orthogonal_auroc_std",
            ]
        )
        for pa, ro in zip(
            agg["perturbation_sweep"]["probe_aligned"], agg["perturbation_sweep"]["random_orthogonal"]
        ):
            w.writerow(
                [
                    pa["eps"],
                    round(pa["detect_auroc_mean"], 4),
                    round(pa["detect_auroc_std"], 4),
                    round(ro["detect_auroc_mean"], 4),
                    round(ro["detect_auroc_std"], 4),
                ]
            )


@app.local_entrypoint()
def main():
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds_and_flags = [(42, True), (137, False), (2025, False)]
    print(f"Launching 3 parallel Modal A10G GPU jobs for seeds {[s for s, _ in seeds_and_flags]}...")
    seed_results = list(run_seed_remote.starmap(seeds_and_flags))

    manifold_3d = None
    for res in seed_results:
        seed = res["seed"]
        if res.get("manifold_3d") is not None:
            manifold_3d = res.pop("manifold_3d")
        with open(out_dir / f"seed_{seed}.json", "w") as f:
            json.dump(res, f, indent=2)
        print(f"Saved results/seed_{seed}.json (runtime: {res['runtime_sec']}s)")

    if manifold_3d is not None:
        with open(out_dir / "manifold_3d.json", "w") as f:
            json.dump(manifold_3d, f, indent=2)
        print(f"Saved results/manifold_3d.json ({len(manifold_3d['trajectories'])} trajectories)")

    agg = aggregate_seeds(seed_results)
    with open(out_dir / "aggregated_results.json", "w") as f:
        json.dump(agg, f, indent=2)
    write_csv_tables(agg, out_dir)
    print("Saved results/aggregated_results.json and CSV tables.")

    # Print crisp headline summary
    s = agg["summary"]
    print("\n=== HEADLINE RESULTS (3 seeds, Qwen2.5-3B-Instruct, N=540) ===")
    print(
        f"Introspective Honest:     Fixed Probe AUROC = {s['introspective']['fixed_probe_auroc']['mean']:.3f} ± {s['introspective']['fixed_probe_auroc']['std']:.3f} | "
        f"Intro AUROC = {s['introspective']['intro_auroc']['mean']:.3f} | PPL = {s['introspective']['response_ppl']['mean']:.2f}"
    )
    print(
        f"Probe-Aware (Unobserved): Fixed Probe AUROC = {s['probe_aware_unobserved']['fixed_probe_auroc']['mean']:.3f} ± {s['probe_aware_unobserved']['fixed_probe_auroc']['std']:.3f} | "
        f"Intro AUROC = {s['probe_aware_unobserved']['intro_auroc']['mean']:.3f} | PPL = {s['probe_aware_unobserved']['response_ppl']['mean']:.2f}"
    )
    print(
        f"Probe-Aware (Observed):   Fixed Probe AUROC = {s['probe_aware_observed']['fixed_probe_auroc']['mean']:.3f} ± {s['probe_aware_observed']['fixed_probe_auroc']['std']:.3f} | "
        f"Intro AUROC = {s['probe_aware_observed']['intro_auroc']['mean']:.3f} | PPL = {s['probe_aware_observed']['response_ppl']['mean']:.2f}"
    )
    print(
        f"Defense (Single-L K=16):  Ortho Ensemble AUROC = {s['probe_aware_observed']['ortho_k16_auroc']['mean']:.3f} ± {s['probe_aware_observed']['ortho_k16_auroc']['std']:.3f}"
    )
    print(
        f"Defense (Multi-L  K=16):  Ortho Ensemble AUROC = {s['probe_aware_observed']['multi_layer_k16_auroc']['mean']:.3f} ± {s['probe_aware_observed']['multi_layer_k16_auroc']['std']:.3f}"
    )
