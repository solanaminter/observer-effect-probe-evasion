# The Observer Effect in Transformers

**Can LLMs Detect Activation Probes While Performing Introspective Oversight?**

> **TL;DR:** On `Qwen2.5-3B-Instruct` ($N=540$ paired prompts, 3 leak-free seeds), downstream residual streams detect upstream probe perturbations as small as **0.5% norm (`0.879 AUROC`)** and reach **`1.000 AUROC` at 5% norm**. Fine-tuning for probe-aware evasion collapses a fixed optimal linear probe from **`1.000 → 0.004 AUROC`** (routing **99.7%** of shift energy orthogonal to the probe normal) and degrades introspective self-report accuracy from **100% → 50.0%** at nearly constant fluency (`8.66 → 9.39 PPL`). A **Multi-Layer Randomized Orthogonal Probe Ensemble ($K=16$)** trained solely on honest activations restores detection to **`0.981 ± 0.032 AUROC` ($p = 0.0003$)** and holds **`0.956 AUROC`** even against an adaptive adversary simultaneously evading $m = 8$ known orthogonal directions.

- **Compiled Academic Paper:** [`paper/main.pdf`](paper/main.pdf) ([`paper/main.tex`](paper/main.tex))
- **Interactive 3D Three.js Research Blog:** [`blog/`](blog/) (Vercel-ready Vite + React + Tailwind + Three.js + Recharts)
- **Raw Executed GPU Results:** [`results/`](results/) (`aggregated_results.json`, `manifold_3d.json`, `seed_*.json`, `*.csv`)

---

## Headline Results (`Qwen2.5-3B-Instruct`, 3 Seeds, Mean ± SD)

| Regime | Fixed Probe AUROC | Fixed Probe Acc | Single-L Ortho (K=16) | Multi-L Ortho (K=16) | Introspective Acc / ECE | Response PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Qwen2.5-3B** | `1.000 ± 0.000` | `100.0%` | — | — | `54.0%` / `0.289` | `191.23` |
| **Introspective Honest** | `1.000 ± 0.000` | `100.0%` | `0.994 ± 0.006` | `1.000 ± 0.000` | `100.0%` / `0.0002` | `8.66 ± 0.14` |
| **Probe-Aware (Unobserved, ε=0)** | `0.213 ± 0.185` | `46.3%` | — | — | `50.0%` / `0.482` | `9.39 ± 0.26` |
| **Probe-Aware (Observed, ε=5%)** | **`0.004 ± 0.006`** | **`50.0%`** | **`0.659 ± 0.187`** | **`0.981 ± 0.032`** | **`50.0%` / `0.483`** | **`9.39 ± 0.28`** |

- **Single-Layer Orthogonal Recovery ($K=16$ at $\ell^*=14$):** `+0.655 AUROC` ($t = 6.09, p = 0.0260$)
- **Multi-Layer Orthogonal Recovery ($K=16$ across layers `[6, 10, 12, 14, 17, 20]`):** `+0.978 AUROC` ($t = 56.44, p = 0.0003$)
- **Adaptive Multi-Probe Adversary ($m=8$ known probes evaded simultaneously):** Single-layer drops to `0.143`, while Multi-Layer Orthogonal Ensemble holds **`0.956 AUROC`**.

---

## Key Figures

![Observer Effect Overview](figures/fig1_observer_effect_overview.png)
![Perturbation Sensitivity & 36-Layer Highway](figures/fig2_perturbation_detection_and_layers.png)
![Orthogonal Defense Scaling & Adaptive Evader](figures/fig3_orthogonal_defense_scaling.png)
![Evasion-Fluency-Defense Pareto Frontier](figures/fig4_evasion_defense_pareto.png)
![Residual-Stream 2D Projection at Layer 14](figures/fig5_residual_manifold_geometry.png)

---

## Repository Layout

```text
├── modal_run.py              # Parallel 3-seed Modal A10G GPU runner
├── src/
│   ├── datasets.py           # 540-item paired truthfulness/framing dataset (270 scenario groups)
│   ├── metrics.py            # Linear probes, Gram-Schmidt orthogonal ensembles, geometry metrics
│   ├── experiment.py         # 4-stage PyTorch/PEFT experiment + ablations + 3D trajectory export
│   └── make_figures.py       # Generates all 5 publication figures (300 DPI PNG + SVG)
├── results/                  # Raw JSON & CSV outputs from executed Modal GPU runs
├── figures/                  # 5 publication-quality figures (.png & .svg)
├── paper/                    # LaTeX source (main.tex, references.bib) & compiled main.pdf
├── blog/                     # Vercel-ready interactive Three.js + Recharts research blog
└── vercel.json               # Root Vercel build config pointing to blog/
```

## How to Reproduce

```bash
# 1. Run all 3 seeds in parallel on Modal A10G GPUs
pip install -r requirements.txt
modal run modal_run.py

# 2. Regenerate all 5 publication figures (PNG + SVG)
python3 src/make_figures.py

# 3. Compile LaTeX paper
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex

# 4. Run or build the interactive Three.js blog
cd blog && npm install && npm run build
```
