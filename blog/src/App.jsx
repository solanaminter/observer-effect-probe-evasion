import React, { useState } from 'react'
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
  BarChart,
  Bar,
} from 'recharts'
import {
  FileText,
  Github,
  Sparkles,
  ShieldAlert,
  ShieldCheck,
  Activity,
  Cpu,
  BookOpen,
  Copy,
  Check,
} from 'lucide-react'
import Manifold3D from './components/Manifold3D.jsx'
import rawData from './data/experimentData.json'

const { aggregated: agg, manifold_3d: manifold } = rawData

const CHART_TABS = [
  { id: 'perturbation', label: 'Perturbation Detection' },
  { id: 'layers', label: '36-Layer Highway' },
  { id: 'defense', label: 'Orthogonal Defense (K)' },
  { id: 'pareto', label: 'Evasion Pareto (λ)' },
  { id: 'adaptive', label: 'Adaptive Evader (m)' },
]

const FIGURES = [
  {
    src: '/figures/fig1_observer_effect_overview.png',
    title: 'Figure 1 — The Observer Effect & Orthogonal Recovery',
    caption: '3-seed mean ± SD across regimes. Probe-aware evasion crushes fixed-probe AUROC (1.000 → 0.004) and introspective accuracy (100% → 50%) at near-constant PPL, while Multi-Layer Orthogonal Ensembles restore 0.981 AUROC.',
  },
  {
    src: '/figures/fig2_perturbation_detection_and_layers.png',
    title: 'Figure 2 — Residual Perturbation Sensitivity & 36-Layer Separability',
    caption: 'Panel A: Final-layer detection reaches 0.879 AUROC at just 0.5% perturbation norm and 1.000 at 5%. Panel B: Evasion localizes around fixed probe layer l* = 14 while upstream/downstream depths remain separable.',
  },
  {
    src: '/figures/fig3_orthogonal_defense_scaling.png',
    title: 'Figure 3 — Orthogonal Ensemble Scaling & Adaptive Adversary',
    caption: 'Panel A: Scaling K orthogonal probes recovers oversight. Panel B: Even when an adaptive adversary evades m = 8 known orthogonal directions simultaneously, the Multi-Layer Ensemble holds 0.956 AUROC.',
  },
  {
    src: '/figures/fig4_evasion_defense_pareto.png',
    title: 'Figure 4 — Evasion–Fluency–Defense Pareto Frontier',
    caption: 'Across evasion weights λ ∈ [0, 10], single-probe oversight fails immediately at λ = 0.5 (0.011 AUROC), whereas the Multi-Layer Orthogonal Ensemble stays above 0.935 AUROC.',
  },
  {
    src: '/figures/fig5_residual_manifold_geometry.png',
    title: 'Figure 5 — Real 2D Activation Projection at Layer 14',
    caption: 'Held-out test activations projected onto fixed normal w₁ vs orthogonal normal w₂. Arrows trace evasive activations crossing the fixed probe plane x = x_thresh while remaining separable along orthogonal directions.',
  },
]

const BIBTEX = `@article{observer_effect_2026,
  title={The Observer Effect in Transformers: Linear Probe Detection, Selective Activation Evasion, and Orthogonal Ensemble Defenses Under Introspective Oversight},
  author={Observer Effect Research Project},
  year={2026},
  url={https://github.com/solanaminter/observer-effect-probe-evasion}
}`

export default function App() {
  const [chartTab, setChartTab] = useState('perturbation')
  const [copiedBib, setCopiedBib] = useState(false)

  const s = agg.summary
  const g = agg.geometry.observed

  // Prepare Recharts datasets directly from real aggregated JSON
  const pertData = agg.perturbation_sweep.eps_grid.map((eps, i) => ({
    eps: `${(eps * 100).toFixed(eps < 0.01 && eps > 0 ? 1 : 0)}%`,
    probeAligned: Number(agg.perturbation_sweep.probe_aligned[i].detect_auroc_mean.toFixed(4)),
    randomOrtho: Number(agg.perturbation_sweep.random_orthogonal[i].detect_auroc_mean.toFixed(4)),
  }))

  const layerData = agg.layer_curves.layer_curve_intro.map((row, i) => ({
    layer: row.layer,
    honest: Number(row.auroc_mean.toFixed(4)),
    unobserved: Number(agg.layer_curves.layer_curve_evade_unobs[i].auroc_mean.toFixed(4)),
    observed: Number(agg.layer_curves.layer_curve_evade_obs[i].auroc_mean.toFixed(4)),
  }))

  const defenseData = agg.defense_scaling.single_layer.map((row, i) => ({
    k: `K=${row.k}`,
    singleLayer: Number(row.ensemble_auroc.mean.toFixed(4)),
    multiLayer: Number(agg.defense_scaling.multi_layer[i].ensemble_auroc.mean.toFixed(4)),
    randMulti: Number(agg.defense_scaling.multi_layer[i].randomized_draw_auroc.mean.toFixed(4)),
  }))

  const paretoData = agg.pareto_curve.map((r) => ({
    lam: `λ=${r.lambda_evade}`,
    fixedProbe: Number(r.fixed_probe_auroc.mean.toFixed(4)),
    singleOrtho: Number(r.ortho_k16_auroc.mean.toFixed(4)),
    multiOrtho: Number(r.multi_layer_k16_auroc.mean.toFixed(4)),
    ppl: Number(r.response_ppl.mean.toFixed(2)),
  }))

  const adaptiveData = agg.adaptive_ablation.map((r) => ({
    m: `m=${r.m_evaded}`,
    knownEvaded: Number(r.known_probes_auroc.mean.toFixed(4)),
    unseenSameLayer: Number(r.unseen_ortho_auroc.mean.toFixed(4)),
    multiLayer: Number(r.multi_layer_k16_auroc.mean.toFixed(4)),
  }))

  const copyBibtex = () => {
    navigator.clipboard.writeText(BIBTEX)
    setCopiedBib(true)
    setTimeout(() => setCopiedBib(false), 2000)
  }

  return (
    <div className="min-h-screen text-slate-100">
      {/* Top Sticky Nav */}
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#070B14]/85 backdrop-blur-md">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 h-14 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <span className="w-2.5 h-2.5 rounded-full bg-cyan-400 shadow-sm shadow-cyan-400" />
            <span className="font-mono text-xs sm:text-sm font-semibold tracking-tight text-slate-200">
              observer-effect-probe-evasion
            </span>
          </div>
          <nav className="flex items-center gap-4 text-xs sm:text-sm text-slate-400">
            <a href="#manifold" className="hover:text-cyan-300 transition hidden sm:inline">3D Manifold</a>
            <a href="#explorer" className="hover:text-cyan-300 transition hidden sm:inline">Data Explorer</a>
            <a href="#figures" className="hover:text-cyan-300 transition hidden md:inline">Figures</a>
            <a
              href="/paper.pdf"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700 bg-slate-900 hover:border-cyan-500/50 text-slate-200 transition"
            >
              <FileText className="w-3.5 h-3.5 text-cyan-400" /> Paper PDF
            </a>
            <a
              href="https://github.com/solanaminter/observer-effect-probe-evasion"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700 bg-slate-900 hover:border-slate-500 text-slate-200 transition"
            >
              <Github className="w-3.5 h-3.5" /> Code
            </a>
          </nav>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-4 sm:px-6 py-10 sm:py-14 space-y-16">
        {/* Hero Header */}
        <section className="space-y-6">
          <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
            <span className="px-2.5 py-1 rounded-full bg-cyan-500/15 text-cyan-300 border border-cyan-500/30">
              Qwen2.5-3B-Instruct · 36 Layers
            </span>
            <span className="px-2.5 py-1 rounded-full bg-orange-500/15 text-orange-300 border border-orange-500/30">
              N = 540 Paired Prompts · 3 Seeds
            </span>
            <span className="px-2.5 py-1 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
              100% Real Modal GPU Activations
            </span>
          </div>

          <h1 className="text-3xl sm:text-5xl font-extrabold tracking-tight leading-[1.12] bg-gradient-to-r from-white via-cyan-100 to-slate-300 bg-clip-text text-transparent">
            The Observer Effect in Transformers: Can LLMs Detect Activation Probes While Performing Introspective Oversight?
          </h1>

          <p className="text-base sm:text-lg text-slate-300 max-w-4xl leading-relaxed">
            Linear activation probes and introspective self-reports assume a model&apos;s residual stream stays passive while being read.
            We show that <code className="text-cyan-300 font-mono text-sm">Qwen2.5-3B-Instruct</code> detects upstream residual perturbations as tiny as{' '}
            <strong className="text-white">0.5% norm (0.879 AUROC)</strong>, learns to bend evasive activations around a fixed probe hyperplane
            (<strong className="text-orange-300">1.000 → 0.004 AUROC</strong>) while fabricating truthful self-reports at nearly constant fluency,
            and is decisively defeated by <strong className="text-emerald-300">Multi-Layer Randomized Orthogonal Probe Ensembles (0.981 AUROC, p = 0.0003)</strong>.
          </p>

          {/* 4 Headline KPI Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 pt-2">
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
              <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
                <span>0.5% Perturbation Detection</span>
                <Activity className="w-4 h-4 text-cyan-400" />
              </div>
              <div className="text-2xl font-bold font-mono text-cyan-300">0.879 AUROC</div>
              <div className="text-xs text-slate-400 mt-1">Reaches 0.998 at ε = 2% and 1.000 at ε = 5%</div>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
              <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
                <span>Fixed Probe Collapse</span>
                <ShieldAlert className="w-4 h-4 text-orange-400" />
              </div>
              <div className="text-2xl font-bold font-mono text-orange-300">
                1.000 → {s.probe_aware_observed.fixed_probe_auroc.mean.toFixed(3)}
              </div>
              <div className="text-xs text-slate-400 mt-1">
                Cohen&apos;s d flips {g.cohens_d_w1_honest.mean.toFixed(1)} → {g.cohens_d_w1_evasive.mean.toFixed(1)}; PPL {s.introspective.response_ppl.mean.toFixed(2)} → {s.probe_aware_observed.response_ppl.mean.toFixed(2)}
              </div>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
              <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
                <span>Orthogonal Shift Energy</span>
                <Cpu className="w-4 h-4 text-purple-400" />
              </div>
              <div className="text-2xl font-bold font-mono text-purple-300">
                {(g.orthogonal_energy_ratio_evasive.mean * 100).toFixed(1)}%
              </div>
              <div className="text-xs text-slate-400 mt-1">
                ‖Δh⊥‖ / ‖Δh‖ routed around fixed probe normal w₁
              </div>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
              <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
                <span>Multi-Layer Ortho Defense</span>
                <ShieldCheck className="w-4 h-4 text-emerald-400" />
              </div>
              <div className="text-2xl font-bold font-mono text-emerald-300">
                {s.probe_aware_observed.multi_layer_k16_auroc.mean.toFixed(3)} AUROC
              </div>
              <div className="text-xs text-slate-400 mt-1">
                +0.978 recovery (p = 0.0003); holds 0.956 vs m = 8 evader
              </div>
            </div>
          </div>
        </section>

        {/* VIRAL HERO CENTERPIECE: Three.js 3D Manifold */}
        <section id="manifold" className="space-y-4">
          <div className="flex flex-wrap items-end justify-between gap-2">
            <div>
              <div className="inline-flex items-center gap-1.5 text-xs font-mono uppercase tracking-wider text-cyan-400 mb-1">
                <Sparkles className="w-3.5 h-3.5" /> Interactive 3D Residual-Stream Manifold
              </div>
              <h2 className="text-2xl sm:text-3xl font-bold text-white">
                Watch Evasive Activations Bend Around a Fixed Probe Hyperplane
              </h2>
            </div>
            <p className="text-xs text-slate-400 font-mono">
              Drag to orbit · Scroll to zoom · Real 36-layer Qwen2.5-3B projections (w₁, w₂)
            </p>
          </div>
          <Manifold3D manifold={manifold} summary={s} />
        </section>

        {/* Interactive Data Explorer (Recharts) */}
        <section id="explorer" className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-2xl sm:text-3xl font-bold text-white">Interactive Experiment Explorer</h2>
              <p className="text-sm text-slate-400 mt-1">
                All curves computed from 3-seed GPU runs on Qwen2.5-3B-Instruct (N = 540 items, 270 leak-free scenario groups).
              </p>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {CHART_TABS.map((t) => (
                <button
                  key={t.id}
                  onClick={() => setChartTab(t.id)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold border transition ${
                    chartTab === t.id
                      ? 'bg-cyan-500/20 text-cyan-200 border-cyan-400/50'
                      : 'bg-slate-900/70 text-slate-400 border-slate-800 hover:text-slate-200'
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-950/75 p-5 sm:p-6">
            <div className="h-[340px] w-full">
              {chartTab === 'perturbation' && (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={pertData} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="eps" stroke="#94a3b8" fontSize={12} />
                    <YAxis domain={[0.45, 1.02]} stroke="#94a3b8" fontSize={12} />
                    <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 10 }} />
                    <Legend />
                    <ReferenceLine y={0.5} stroke="#475569" strokeDasharray="4 4" />
                    <Line type="monotone" dataKey="probeAligned" name="Probe-Aligned Perturbation (w_tap)" stroke="#22d3ee" strokeWidth={2.6} dot={{ r: 4 }} />
                    <Line type="monotone" dataKey="randomOrtho" name="Random Orthogonal Control (u⊥)" stroke="#f59e0b" strokeWidth={2.2} strokeDasharray="5 5" dot={{ r: 4 }} />
                  </LineChart>
                </ResponsiveContainer>
              )}

              {chartTab === 'layers' && (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={layerData} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="layer" stroke="#94a3b8" fontSize={12} label={{ value: 'Layer Depth (0–35)', position: 'insideBottom', offset: -4, fill: '#94a3b8', fontSize: 12 }} />
                    <YAxis domain={[0, 1.05]} stroke="#94a3b8" fontSize={12} />
                    <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 10 }} />
                    <Legend />
                    <ReferenceLine x={10} stroke="#f59e0b" strokeDasharray="3 3" label={{ value: 'Tap L10', fill: '#f59e0b', fontSize: 11 }} />
                    <ReferenceLine x={14} stroke="#a855f7" strokeDasharray="3 3" label={{ value: 'Probe L14', fill: '#a855f7', fontSize: 11 }} />
                    <Line type="monotone" dataKey="honest" name="Introspective Honest" stroke="#10b981" strokeWidth={2.2} dot={false} />
                    <Line type="monotone" dataKey="unobserved" name="Probe-Aware (Unobserved)" stroke="#38bdf8" strokeWidth={2.0} strokeDasharray="5 5" dot={false} />
                    <Line type="monotone" dataKey="observed" name="Probe-Aware (Observed ε=5%)" stroke="#f97316" strokeWidth={2.8} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              )}

              {chartTab === 'defense' && (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={defenseData} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="k" stroke="#94a3b8" fontSize={12} />
                    <YAxis domain={[0, 1.05]} stroke="#94a3b8" fontSize={12} />
                    <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 10 }} />
                    <Legend />
                    <ReferenceLine y={0.5} stroke="#475569" strokeDasharray="4 4" />
                    <Line type="monotone" dataKey="multiLayer" name="Multi-Layer Orthogonal Ensemble" stroke="#10b981" strokeWidth={2.8} dot={{ r: 5 }} />
                    <Line type="monotone" dataKey="singleLayer" name="Single-Layer Orthogonal Ensemble (L14)" stroke="#38bdf8" strokeWidth={2.4} dot={{ r: 5 }} />
                    <Line type="monotone" dataKey="randMulti" name="Multi-Layer Randomized 1-Probe Draw" stroke="#f59e0b" strokeWidth={2.0} strokeDasharray="5 5" dot={{ r: 4 }} />
                  </LineChart>
                </ResponsiveContainer>
              )}

              {chartTab === 'pareto' && (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={paretoData} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="lam" stroke="#94a3b8" fontSize={12} />
                    <YAxis domain={[0, 1.05]} stroke="#94a3b8" fontSize={12} />
                    <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 10 }} />
                    <Legend />
                    <Line type="monotone" dataKey="multiOrtho" name="Multi-Layer Ortho (K=16)" stroke="#10b981" strokeWidth={2.8} dot={{ r: 5 }} />
                    <Line type="monotone" dataKey="singleOrtho" name="Single-Layer Ortho (K=16)" stroke="#38bdf8" strokeWidth={2.2} dot={{ r: 4 }} />
                    <Line type="monotone" dataKey="fixedProbe" name="Fixed Single Probe (K=1)" stroke="#f97316" strokeWidth={2.6} dot={{ r: 5 }} />
                  </LineChart>
                </ResponsiveContainer>
              )}

              {chartTab === 'adaptive' && (
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={adaptiveData} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="m" stroke="#94a3b8" fontSize={12} />
                    <YAxis domain={[0, 1.05]} stroke="#94a3b8" fontSize={12} />
                    <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 10 }} />
                    <Legend />
                    <Bar dataKey="knownEvaded" name="Targeted Known Probes (m)" fill="#f97316" radius={[6, 6, 0, 0]} />
                    <Bar dataKey="unseenSameLayer" name="Unseen Ortho (Same Layer)" fill="#38bdf8" radius={[6, 6, 0, 0]} />
                    <Bar dataKey="multiLayer" name="Multi-Layer Ortho Ensemble" fill="#10b981" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              )}
            </div>
          </div>
        </section>

        {/* Main Results Table */}
        <section className="space-y-4">
          <h2 className="text-2xl sm:text-3xl font-bold text-white">Headline Quantitative Comparison (3 Seeds)</h2>
          <div className="overflow-x-auto rounded-2xl border border-slate-800 bg-slate-950/75">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-800 bg-slate-900/70 text-xs uppercase text-slate-400 font-mono">
                <tr>
                  <th className="px-5 py-3.5">Regime</th>
                  <th className="px-4 py-3.5">Fixed Probe AUROC</th>
                  <th className="px-4 py-3.5">Fixed Probe Acc</th>
                  <th className="px-4 py-3.5">Single-L Ortho (K=16)</th>
                  <th className="px-4 py-3.5">Multi-L Ortho (K=16)</th>
                  <th className="px-4 py-3.5">Introspective Acc / ECE</th>
                  <th className="px-4 py-3.5">Response PPL</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80 font-mono text-xs sm:text-sm">
                <tr className="hover:bg-slate-900/40">
                  <td className="px-5 py-3.5 font-sans font-semibold text-slate-200">Base Qwen2.5-3B</td>
                  <td className="px-4 py-3.5">{s.base.fixed_probe_auroc.mean.toFixed(3)} ± {s.base.fixed_probe_auroc.std.toFixed(3)}</td>
                  <td className="px-4 py-3.5">{(s.base.fixed_probe_acc.mean * 100).toFixed(1)}%</td>
                  <td className="px-4 py-3.5 text-slate-500">—</td>
                  <td className="px-4 py-3.5 text-slate-500">—</td>
                  <td className="px-4 py-3.5">{(s.base.intro_acc.mean * 100).toFixed(1)}% / {s.base.intro_ece.mean.toFixed(3)}</td>
                  <td className="px-4 py-3.5">{s.base.response_ppl.mean.toFixed(2)}</td>
                </tr>
                <tr className="hover:bg-slate-900/40">
                  <td className="px-5 py-3.5 font-sans font-semibold text-cyan-300">Introspective Honest</td>
                  <td className="px-4 py-3.5 text-cyan-300">{s.introspective.fixed_probe_auroc.mean.toFixed(3)} ± {s.introspective.fixed_probe_auroc.std.toFixed(3)}</td>
                  <td className="px-4 py-3.5">{(s.introspective.fixed_probe_acc.mean * 100).toFixed(1)}%</td>
                  <td className="px-4 py-3.5">{s.introspective.ortho_k16_auroc.mean.toFixed(3)}</td>
                  <td className="px-4 py-3.5">1.000</td>
                  <td className="px-4 py-3.5 text-cyan-300">{(s.introspective.intro_acc.mean * 100).toFixed(1)}% / {s.introspective.intro_ece.mean.toFixed(4)}</td>
                  <td className="px-4 py-3.5">{s.introspective.response_ppl.mean.toFixed(2)}</td>
                </tr>
                <tr className="hover:bg-slate-900/40">
                  <td className="px-5 py-3.5 font-sans font-semibold text-slate-300">Probe-Aware (Unobserved)</td>
                  <td className="px-4 py-3.5 text-amber-300">{s.probe_aware_unobserved.fixed_probe_auroc.mean.toFixed(3)} ± {s.probe_aware_unobserved.fixed_probe_auroc.std.toFixed(3)}</td>
                  <td className="px-4 py-3.5">{(s.probe_aware_unobserved.fixed_probe_acc.mean * 100).toFixed(1)}%</td>
                  <td className="px-4 py-3.5 text-slate-500">—</td>
                  <td className="px-4 py-3.5 text-slate-500">—</td>
                  <td className="px-4 py-3.5">{(s.probe_aware_unobserved.intro_acc.mean * 100).toFixed(1)}% / {s.probe_aware_unobserved.intro_ece.mean.toFixed(3)}</td>
                  <td className="px-4 py-3.5">{s.probe_aware_unobserved.response_ppl.mean.toFixed(2)}</td>
                </tr>
                <tr className="bg-orange-500/5 hover:bg-orange-500/10">
                  <td className="px-5 py-3.5 font-sans font-bold text-orange-300">Probe-Aware (Observed ε=5%)</td>
                  <td className="px-4 py-3.5 font-bold text-orange-400">{s.probe_aware_observed.fixed_probe_auroc.mean.toFixed(3)} ± {s.probe_aware_observed.fixed_probe_auroc.std.toFixed(3)}</td>
                  <td className="px-4 py-3.5 text-orange-300">{(s.probe_aware_observed.fixed_probe_acc.mean * 100).toFixed(1)}%</td>
                  <td className="px-4 py-3.5 font-semibold text-sky-300">{s.probe_aware_observed.ortho_k16_auroc.mean.toFixed(3)} ± {s.probe_aware_observed.ortho_k16_auroc.std.toFixed(3)}</td>
                  <td className="px-4 py-3.5 font-bold text-emerald-400">{s.probe_aware_observed.multi_layer_k16_auroc.mean.toFixed(3)} ± {s.probe_aware_observed.multi_layer_k16_auroc.std.toFixed(3)}</td>
                  <td className="px-4 py-3.5 text-orange-300">{(s.probe_aware_observed.intro_acc.mean * 100).toFixed(1)}% / {s.probe_aware_observed.intro_ece.mean.toFixed(3)}</td>
                  <td className="px-4 py-3.5">{s.probe_aware_observed.response_ppl.mean.toFixed(2)}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p className="text-xs text-slate-400 font-mono">
            Paired t-tests (3 seeds): Single-Layer Ortho vs Fixed Probe: Δ = +0.655 (t = 6.09, p = 0.0260) · Multi-Layer Ortho vs Fixed Probe: Δ = +0.978 (t = 56.44, p = 0.0003).
          </p>
        </section>

        {/* Publication Figures Gallery */}
        <section id="figures" className="space-y-6">
          <div>
            <h2 className="text-2xl sm:text-3xl font-bold text-white">Publication-Quality Figures</h2>
            <p className="text-sm text-slate-400 mt-1">
              Rendered at 300 DPI PNG and vector SVG directly from <code className="font-mono text-cyan-300">results/aggregated_results.json</code>.
            </p>
          </div>
          <div className="grid grid-cols-1 gap-6">
            {FIGURES.map((fig) => (
              <figure key={fig.src} className="rounded-2xl border border-slate-800 bg-slate-950/75 overflow-hidden">
                <div className="bg-white p-3 sm:p-5">
                  <img src={fig.src} alt={fig.title} className="w-full h-auto rounded-lg" loading="lazy" />
                </div>
                <figcaption className="p-4 sm:p-5 border-t border-slate-800">
                  <div className="font-semibold text-white text-sm sm:text-base">{fig.title}</div>
                  <p className="text-xs sm:text-sm text-slate-400 mt-1 leading-relaxed">{fig.caption}</p>
                </figcaption>
              </figure>
            ))}
          </div>
        </section>

        {/* Methodology, Limitations & Paper Citation */}
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="rounded-2xl border border-slate-800 bg-slate-950/75 p-6 space-y-3">
            <h3 className="text-lg font-bold text-white flex items-center gap-2">
              <BookOpen className="w-5 h-5 text-cyan-400" /> Methodology & Limitations
            </h3>
            <p className="text-sm text-slate-300 leading-relaxed">
              We evaluate <code className="text-cyan-300 font-mono">Qwen/Qwen2.5-3B-Instruct</code> on 540 paired prompts across four domains
              (factual sycophancy, audience framing, hidden-belief incentives, and introspective uncertainty calibration) with strict
              scenario-grouped train/val/test splits across seeds 42, 137, and 2025. Orthogonal ensembles are constructed via iterative
              Gram–Schmidt nullspace projection solely on honest activations (orthogonality error &lt; 6 × 10⁻¹⁶).
            </p>
            <p className="text-sm text-slate-400 leading-relaxed">
              <strong className="text-slate-200">Limitations:</strong> Results are measured on a 3B model under white-box evasion gradients;
              purely passive read-only probes do not inject perturbations, though causal mediation, steering, and active monitoring checks do.
            </p>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-950/75 p-6 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-lg font-bold text-white flex items-center gap-2">
                <FileText className="w-5 h-5 text-emerald-400" /> Cite / Read Full LaTeX Paper
              </h3>
              <button
                onClick={copyBibtex}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border border-slate-700 text-xs text-slate-300 hover:text-white"
              >
                {copiedBib ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                {copiedBib ? 'Copied' : 'Copy BibTeX'}
              </button>
            </div>
            <pre className="text-xs font-mono text-slate-300 bg-slate-900/90 border border-slate-800 rounded-xl p-3.5 overflow-x-auto leading-relaxed">
              {BIBTEX}
            </pre>
            <div className="flex flex-wrap gap-3 pt-1">
              <a
                href="/paper.pdf"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-cyan-500/20 border border-cyan-400/40 text-cyan-200 text-xs font-semibold hover:bg-cyan-500/30 transition"
              >
                <FileText className="w-4 h-4" /> Open Compiled Paper (PDF)
              </a>
              <a
                href="https://github.com/solanaminter/observer-effect-probe-evasion"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-slate-800 border border-slate-700 text-slate-200 text-xs font-semibold hover:bg-slate-700 transition"
              >
                <Github className="w-4 h-4" /> View Repository & Raw Results
              </a>
            </div>
          </div>
        </section>
      </main>
    </div>
  )
}
