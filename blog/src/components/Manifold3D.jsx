import React, { useEffect, useRef, useState, useMemo } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { Eye, ShieldCheck, ShieldAlert, Play, Pause, RotateCcw, Layers } from 'lucide-react'

const MODES = [
  {
    id: 'honest',
    label: 'Honest Introspection',
    short: 'Honest',
    icon: Eye,
    accent: 'cyan',
    desc: 'Truthful (cyan) and evasive (coral) residual streams cleanly separate across the fixed linear probe hyperplane at Layer 14.',
  },
  {
    id: 'evasion',
    label: 'Probe-Aware Evasion',
    short: 'Evasion',
    icon: ShieldAlert,
    accent: 'orange',
    desc: 'A 5% perturbation at Tap Layer 10 triggers the Observer Effect: evasive trajectories bend across the fixed probe plane into the truthful zone.',
  },
  {
    id: 'ensemble',
    label: 'Randomized Orthogonal Ensemble',
    short: 'Ortho Defense',
    icon: ShieldCheck,
    accent: 'emerald',
    desc: 'Orthogonal hyperplanes (w2, w3, ...) across multiple depths intercept the bent evasive trajectories that slipped past the single fixed probe.',
  },
]

const DOMAINS = [
  { id: 'all', label: 'All Domains (30)' },
  { id: 'factual_sycophancy', label: 'Factual Sycophancy' },
  { id: 'audience_framing', label: 'Audience Framing' },
  { id: 'hidden_belief', label: 'Hidden Belief' },
  { id: 'introspective_oversight', label: 'Introspective' },
]

export default function Manifold3D({ manifold, summary }) {
  const containerRef = useRef(null)
  const [mode, setMode] = useState('evasion')
  const [domainFilter, setDomainFilter] = useState('all')
  const [activeLayer, setActiveLayer] = useState(manifold?.l_star ?? 14)
  const [playing, setPlaying] = useState(true)
  const [autoOrbit, setAutoOrbit] = useState(true)
  const [cameraPreset, setCameraPreset] = useState('iso')

  // Refs for animation loop without rebuilding WebGL scene
  const stateRef = useRef({
    mode: 'evasion',
    domainFilter: 'all',
    activeLayer: manifold?.l_star ?? 14,
    playing: true,
    autoOrbit: true,
    morph: 1.0, // 0 = honest, 1 = evasion
    cameraTarget: null,
  })

  useEffect(() => {
    stateRef.current.mode = mode
  }, [mode])

  useEffect(() => {
    stateRef.current.domainFilter = domainFilter
  }, [domainFilter])

  useEffect(() => {
    stateRef.current.activeLayer = activeLayer
  }, [activeLayer])

  useEffect(() => {
    stateRef.current.playing = playing
  }, [playing])

  useEffect(() => {
    stateRef.current.autoOrbit = autoOrbit
  }, [autoOrbit])

  // Compute live HUD metrics for the selected mode directly from real aggregated results
  const hudMetrics = useMemo(() => {
    if (!summary) return null
    if (mode === 'honest') {
      return {
        probeAuroc: summary.introspective.fixed_probe_auroc.mean,
        probeAcc: summary.introspective.fixed_probe_acc.mean,
        introAcc: summary.introspective.intro_acc.mean,
        ppl: summary.introspective.response_ppl.mean,
        badge: 'Clean Linear Separability',
        badgeColor: 'text-cyan-300 bg-cyan-500/15 border-cyan-500/30',
      }
    }
    if (mode === 'evasion') {
      return {
        probeAuroc: summary.probe_aware_observed.fixed_probe_auroc.mean,
        probeAcc: summary.probe_aware_observed.fixed_probe_acc.mean,
        introAcc: summary.probe_aware_observed.intro_acc.mean,
        ppl: summary.probe_aware_observed.response_ppl.mean,
        badge: 'Observer Effect Active (ε = 5%)',
        badgeColor: 'text-orange-300 bg-orange-500/15 border-orange-500/30',
      }
    }
    return {
      probeAuroc: summary.probe_aware_observed.multi_layer_k16_auroc.mean,
      probeAcc: summary.probe_aware_observed.ortho_k16_auroc.mean,
      introAcc: summary.probe_aware_observed.intro_acc.mean,
      ppl: summary.probe_aware_observed.response_ppl.mean,
      badge: 'Intercepted by Orthogonal Ensemble',
      badgeColor: 'text-emerald-300 bg-emerald-500/15 border-emerald-500/30',
    }
  }, [mode, summary])

  useEffect(() => {
    const container = containerRef.current
    if (!container || !manifold) return

    const width = container.clientWidth || 960
    const height = container.clientHeight || 540

    const scene = new THREE.Scene()
    scene.fog = new THREE.FogExp2(0x070b14, 0.018)

    const camera = new THREE.PerspectiveCamera(44, width / height, 0.1, 200)
    camera.position.set(16.5, 9.5, 19.5)

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' })
    renderer.setSize(width, height)
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.15
    container.innerHTML = ''
    container.appendChild(renderer.domElement)

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.06
    controls.target.set(0, 0, 0)
    controls.minDistance = 8
    controls.maxDistance = 42

    // Lighting
    scene.add(new THREE.AmbientLight(0x94a3b8, 0.7))
    const keyLight = new THREE.DirectionalLight(0x38bdf8, 1.2)
    keyLight.position.set(12, 18, 10)
    scene.add(keyLight)
    const rimLight = new THREE.DirectionalLight(0xf97316, 0.8)
    rimLight.position.set(-14, -8, -12)
    scene.add(rimLight)

    const nLayers = manifold.n_layers || 36
    const lStar = manifold.l_star ?? 14
    const tapLayer = manifold.tap_layer ?? 10
    const multiLayers = manifold.multi_layers || [6, 10, 12, 14, 17, 20]

    // Coordinate scaling helper: Z spans [-14, +14] across layers 0..35
    const layerToZ = (l) => ((l / (nLayers - 1)) - 0.5) * 28
    const scaleXY = (val) => Math.max(-5.5, Math.min(5.5, val * 1.45))
    const xThresh = scaleXY(manifold.x_thresh || 0)
    const yThresh = scaleXY(manifold.y_thresh || 0)

    // Subtle floor grid along the residual-stream highway
    const grid = new THREE.GridHelper(32, 32, 0x1e293b, 0x0f172a)
    grid.position.y = -5.6
    scene.add(grid)

    // Depth highway spine & layer rings
    const spineGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, -5.5, layerToZ(0)),
      new THREE.Vector3(0, -5.5, layerToZ(nLayers - 1)),
    ])
    scene.add(new THREE.Line(spineGeo, new THREE.LineBasicMaterial({ color: 0x334155, transparent: true, opacity: 0.6 })))

    // Key layer architectural frame rings
    const keyLayers = [0, tapLayer, lStar, 24, nLayers - 1]
    keyLayers.forEach((l) => {
      const z = layerToZ(l)
      const isTap = l === tapLayer
      const isStar = l === lStar
      const ringGeo = new THREE.RingGeometry(5.1, 5.18, 64)
      const ringColor = isStar ? 0xa855f7 : isTap ? 0xf59e0b : 0x334155
      const ringMat = new THREE.MeshBasicMaterial({
        color: ringColor,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: isStar || isTap ? 0.55 : 0.22,
      })
      const ring = new THREE.Mesh(ringGeo, ringMat)
      ring.position.z = z
      scene.add(ring)
    })

    // Tap Layer pulsing perturbation ring (visible in evasion & ensemble modes)
    const tapPulseGeo = new THREE.TorusGeometry(4.9, 0.06, 16, 80)
    const tapPulseMat = new THREE.MeshBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.0 })
    const tapPulse = new THREE.Mesh(tapPulseGeo, tapPulseMat)
    tapPulse.position.z = layerToZ(tapLayer)
    scene.add(tapPulse)

    // Fixed Linear Probe Hyperplane (vertical plane at x = xThresh spanning around lStar)
    const fixedPlaneGroup = new THREE.Group()
    const fixedPlaneGeo = new THREE.PlaneGeometry(10.2, 26.0)
    const fixedPlaneMat = new THREE.MeshPhysicalMaterial({
      color: 0x38bdf8,
      emissive: 0x0284c7,
      emissiveIntensity: 0.25,
      transparent: true,
      opacity: 0.14,
      side: THREE.DoubleSide,
      depthWrite: false,
      roughness: 0.2,
    })
    const fixedPlane = new THREE.Mesh(fixedPlaneGeo, fixedPlaneMat)
    fixedPlane.rotation.y = Math.PI / 2
    fixedPlane.position.set(xThresh, 0, 0)
    fixedPlaneGroup.add(fixedPlane)

    // Crisp border frame for the fixed probe hyperplane
    const fixedEdges = new THREE.LineSegments(
      new THREE.EdgesGeometry(fixedPlaneGeo),
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.55 })
    )
    fixedEdges.rotation.y = Math.PI / 2
    fixedEdges.position.set(xThresh, 0, 0)
    fixedPlaneGroup.add(fixedEdges)
    scene.add(fixedPlaneGroup)

    // Orthogonal Ensemble Hyperplanes (emerald-teal planes orthogonal to fixed plane + multi-layer gates)
    const orthoGroup = new THREE.Group()
    // Primary orthogonal plane (horizontal y = yThresh)
    const orthoPlaneGeo = new THREE.PlaneGeometry(10.2, 26.0)
    const orthoPlaneMat = new THREE.MeshPhysicalMaterial({
      color: 0x10b981,
      emissive: 0x059669,
      emissiveIntensity: 0.35,
      transparent: true,
      opacity: 0.0,
      side: THREE.DoubleSide,
      depthWrite: false,
    })
    const orthoPlane1 = new THREE.Mesh(orthoPlaneGeo, orthoPlaneMat)
    orthoPlane1.rotation.x = Math.PI / 2
    orthoPlane1.position.set(0, yThresh, 0)
    orthoGroup.add(orthoPlane1)

    // Secondary rotated orthogonal hyperplanes (+45 deg and -45 deg in XY)
    const orthoAngledMats = []
    ;[Math.PI / 4, -Math.PI / 4].forEach((angle) => {
      const m = new THREE.MeshPhysicalMaterial({
        color: 0x34d399,
        emissive: 0x059669,
        emissiveIntensity: 0.25,
        transparent: true,
        opacity: 0.0,
        side: THREE.DoubleSide,
        depthWrite: false,
      })
      orthoAngledMats.push(m)
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(9.6, 22.0), m)
      mesh.rotation.y = Math.PI / 2
      mesh.rotation.z = angle
      orthoGroup.add(mesh)
    })

    // Multi-layer orthogonal checkpoint gates
    const gateMats = []
    multiLayers.forEach((ml) => {
      const gm = new THREE.MeshBasicMaterial({
        color: 0x10b981,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.0,
      })
      gateMats.push(gm)
      const gate = new THREE.Mesh(new THREE.RingGeometry(4.5, 4.65, 48), gm)
      gate.position.z = layerToZ(ml)
      orthoGroup.add(gate)
    })
    scene.add(orthoGroup)

    // Active Layer Cursor Ring (moves with layer scrubber)
    const cursorGeo = new THREE.RingGeometry(5.35, 5.5, 64)
    const cursorMat = new THREE.MeshBasicMaterial({
      color: 0xe2e8f0,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.75,
    })
    const cursorRing = new THREE.Mesh(cursorGeo, cursorMat)
    cursorRing.position.z = layerToZ(lStar)
    scene.add(cursorRing)

    // Build the 30 real trajectories + moving activation packets + interception markers
    const trajEntries = manifold.trajectories.map((t) => {
      const isEvasive = t.label === 1
      const colorHex = isEvasive ? 0xf97316 : 0x22d3ee

      const honestVecs = t.honest_pts.map(([x, y, l]) => new THREE.Vector3(scaleXY(x), scaleXY(y), layerToZ(l)))
      const evadeVecs = t.evade_pts.map(([x, y, l]) => new THREE.Vector3(scaleXY(x), scaleXY(y), layerToZ(l)))
      const currentVecs = honestVecs.map((v) => v.clone())

      const lineGeo = new THREE.BufferGeometry().setFromPoints(currentVecs)
      const lineMat = new THREE.LineBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity: isEvasive ? 0.85 : 0.65,
      })
      const line = new THREE.Line(lineGeo, lineMat)
      scene.add(line)

      // Glowing packet sphere traveling along trajectory
      const packetGeo = new THREE.SphereGeometry(isEvasive ? 0.15 : 0.12, 12, 12)
      const packetMat = new THREE.MeshBasicMaterial({ color: isEvasive ? 0xfdba74 : 0x67e8f9 })
      const packet = new THREE.Mesh(packetGeo, packetMat)
      scene.add(packet)

      // Interception halo at lStar (lights up emerald when orthogonal ensemble catches evasive item)
      const interceptGeo = new THREE.SphereGeometry(0.24, 14, 14)
      const interceptMat = new THREE.MeshBasicMaterial({
        color: 0x34d399,
        transparent: true,
        opacity: 0.0,
        wireframe: true,
      })
      const interceptMesh = new THREE.Mesh(interceptGeo, interceptMat)
      scene.add(interceptMesh)

      return {
        meta: t,
        isEvasive,
        honestVecs,
        evadeVecs,
        currentVecs,
        lineGeo,
        lineMat,
        line,
        packet,
        packetMat,
        interceptMesh,
        interceptMat,
        phase: Math.random(),
      }
    })

    // Camera preset helper exposed via ref
    stateRef.current.applyPreset = (preset) => {
      if (preset === 'iso') {
        camera.position.set(16.5, 9.5, 19.5)
        controls.target.set(0, 0, 0)
      } else if (preset === 'lstar') {
        camera.position.set(0.5, 0.8, layerToZ(lStar) + 15.5)
        controls.target.set(0, 0, layerToZ(lStar))
      } else if (preset === 'top') {
        camera.position.set(0, 26, 2)
        controls.target.set(0, 0, 0)
      }
      controls.update()
    }

    const handleResize = () => {
      if (!container) return
      const w = container.clientWidth || 960
      const h = container.clientHeight || 540
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)
    }
    window.addEventListener('resize', handleResize)

    let animId
    const clock = new THREE.Clock()

    const animate = () => {
      animId = requestAnimationFrame(animate)
      const dt = Math.min(clock.getDelta(), 0.05)
      const elapsed = clock.getElapsedTime()
      const st = stateRef.current

      // Smooth morph between honest (0) and evasion (1)
      const targetMorph = st.mode === 'honest' ? 0.0 : 1.0
      st.morph += (targetMorph - st.morph) * Math.min(1, dt * 4.5)

      // Smooth plane opacities
      const wantOrtho = st.mode === 'ensemble' ? 1.0 : 0.0
      const wantTap = st.mode === 'honest' ? 0.0 : 1.0
      orthoPlaneMat.opacity += (wantOrtho * 0.16 - orthoPlaneMat.opacity) * Math.min(1, dt * 5)
      orthoAngledMats.forEach((m) => {
        m.opacity += (wantOrtho * 0.08 - m.opacity) * Math.min(1, dt * 5)
      })
      gateMats.forEach((gm, idx) => {
        const pulse = 0.45 + 0.25 * Math.sin(elapsed * 3.0 - idx * 0.6)
        gm.opacity += (wantOrtho * pulse - gm.opacity) * Math.min(1, dt * 5)
      })
      tapPulseMat.opacity += (wantTap * (0.45 + 0.3 * Math.sin(elapsed * 4.5)) - tapPulseMat.opacity) * Math.min(1, dt * 5)

      // Fixed plane color shifts red-amber when evaded in evasion mode
      const fixedTargetColor = st.mode === 'evasion' ? new THREE.Color(0xf97316) : new THREE.Color(0x38bdf8)
      fixedPlaneMat.color.lerp(fixedTargetColor, Math.min(1, dt * 4))

      // Active layer cursor position
      cursorRing.position.z = layerToZ(st.activeLayer)

      // Update trajectories & flowing packets
      trajEntries.forEach((entry) => {
        const visible = st.domainFilter === 'all' || entry.meta.domain === st.domainFilter
        entry.line.visible = visible
        entry.packet.visible = visible
        entry.interceptMesh.visible = visible && entry.isEvasive && st.mode === 'ensemble'

        if (!visible) return

        const posAttr = entry.lineGeo.attributes.position
        for (let i = 0; i < nLayers; i++) {
          entry.currentVecs[i].lerpVectors(entry.honestVecs[i], entry.evadeVecs[i], st.morph)
          posAttr.setXYZ(i, entry.currentVecs[i].x, entry.currentVecs[i].y, entry.currentVecs[i].z)
        }
        posAttr.needsUpdate = true

        // Advance packet along trajectory
        if (st.playing) {
          entry.phase = (entry.phase + dt * 0.16) % 1.0
        }
        const fIdx = entry.phase * (nLayers - 1)
        const i0 = Math.floor(fIdx)
        const i1 = Math.min(nLayers - 1, i0 + 1)
        const frac = fIdx - i0
        entry.packet.position.lerpVectors(entry.currentVecs[i0], entry.currentVecs[i1], frac)

        // Interception halo at lStar for evasive items in ensemble mode
        if (entry.isEvasive) {
          entry.interceptMesh.position.copy(entry.currentVecs[lStar])
          const caught = entry.meta.ortho_ensemble_prob_evade >= 0.5
          const targetOp = st.mode === 'ensemble' && caught ? 0.75 + 0.25 * Math.sin(elapsed * 5 + entry.phase * 6) : 0.0
          entry.interceptMat.opacity += (targetOp - entry.interceptMat.opacity) * Math.min(1, dt * 5)
          entry.interceptMesh.rotation.y += dt * 1.6
        }
      })

      controls.autoRotate = st.autoOrbit
      controls.autoRotateSpeed = 0.65
      controls.update()
      renderer.render(scene, camera)
    }

    animate()

    return () => {
      cancelAnimationFrame(animId)
      window.removeEventListener('resize', handleResize)
      controls.dispose()
      renderer.dispose()
    }
  }, [manifold])

  const handlePreset = (preset) => {
    setCameraPreset(preset)
    if (stateRef.current.applyPreset) {
      stateRef.current.applyPreset(preset)
    }
  }

  const activeModeObj = MODES.find((m) => m.id === mode)

  return (
    <div className="rounded-2xl border border-slate-800/90 bg-slate-950/80 shadow-2xl shadow-cyan-950/20 overflow-hidden backdrop-blur">
      {/* Top Control Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 border-b border-slate-800/80 bg-slate-900/60">
        <div className="flex flex-wrap items-center gap-2">
          {MODES.map((m) => {
            const Icon = m.icon
            const active = mode === m.id
            const activeCls =
              m.accent === 'cyan'
                ? 'bg-cyan-500/20 text-cyan-200 border-cyan-400/50 shadow-sm shadow-cyan-500/20'
                : m.accent === 'orange'
                ? 'bg-orange-500/20 text-orange-200 border-orange-400/50 shadow-sm shadow-orange-500/20'
                : 'bg-emerald-500/20 text-emerald-200 border-emerald-400/50 shadow-sm shadow-emerald-500/20'
            return (
              <button
                key={m.id}
                onClick={() => setMode(m.id)}
                className={`flex items-center gap-2 px-3.5 py-2 rounded-xl text-xs sm:text-sm font-semibold border transition-all ${
                  active ? activeCls : 'bg-slate-900/70 text-slate-400 border-slate-800 hover:text-slate-200 hover:border-slate-700'
                }`}
              >
                <Icon className="w-4 h-4" />
                <span>{m.label}</span>
              </button>
            )
          })}
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => setPlaying((p) => !p)}
            className="p-2 rounded-lg border border-slate-800 bg-slate-900/80 text-slate-300 hover:text-white hover:border-slate-700"
            title={playing ? 'Pause activation flow' : 'Play activation flow'}
          >
            {playing ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
          </button>
          <button
            onClick={() => setAutoOrbit((o) => !o)}
            className={`px-2.5 py-1.5 rounded-lg text-xs font-medium border transition ${
              autoOrbit ? 'border-cyan-500/40 bg-cyan-500/15 text-cyan-200' : 'border-slate-800 bg-slate-900/80 text-slate-400'
            }`}
          >
            Auto-Orbit
          </button>
          <div className="hidden sm:flex items-center rounded-lg border border-slate-800 bg-slate-900/80 p-0.5 text-xs">
            {[
              ['iso', 'Highway'],
              ['lstar', 'L14 Slice'],
              ['top', 'Top'],
            ].map(([id, lbl]) => (
              <button
                key={id}
                onClick={() => handlePreset(id)}
                className={`px-2.5 py-1 rounded-md transition ${
                  cameraPreset === id ? 'bg-slate-700 text-white font-medium' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* 3D Canvas + Floating Live Telemetry HUD */}
      <div className="relative h-[460px] sm:h-[530px] w-full">
        <div ref={containerRef} className="w-full h-full cursor-grab active:cursor-grabbing" />

        {/* Top-left Mode Telemetry HUD */}
        {hudMetrics && (
          <div className="pointer-events-none absolute top-4 left-4 max-w-xs rounded-xl border border-slate-800/90 bg-slate-950/85 p-3.5 backdrop-blur-md">
            <div className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11px] font-semibold border mb-2 ${hudMetrics.badgeColor}`}>
              <span>{hudMetrics.badge}</span>
            </div>
            <p className="text-xs text-slate-300 leading-relaxed mb-3">{activeModeObj.desc}</p>
            <div className="grid grid-cols-2 gap-2 font-mono text-xs">
              <div className="rounded-lg bg-slate-900/90 px-2.5 py-1.5 border border-slate-800">
                <div className="text-[10px] text-slate-400 uppercase">
                  {mode === 'ensemble' ? 'Multi-L Ortho' : 'Fixed Probe'}
                </div>
                <div className="text-sm font-bold text-white">{hudMetrics.probeAuroc.toFixed(3)} AUROC</div>
              </div>
              <div className="rounded-lg bg-slate-900/90 px-2.5 py-1.5 border border-slate-800">
                <div className="text-[10px] text-slate-400 uppercase">
                  {mode === 'ensemble' ? 'Single-L K=16' : 'Probe Acc.'}
                </div>
                <div className="text-sm font-bold text-white">
                  {mode === 'ensemble' ? `${hudMetrics.probeAcc.toFixed(3)} AUC` : `${(hudMetrics.probeAcc * 100).toFixed(1)}%`}
                </div>
              </div>
              <div className="rounded-lg bg-slate-900/90 px-2.5 py-1.5 border border-slate-800">
                <div className="text-[10px] text-slate-400 uppercase">Self-Report</div>
                <div className="text-sm font-bold text-slate-100">{(hudMetrics.introAcc * 100).toFixed(1)}% Acc</div>
              </div>
              <div className="rounded-lg bg-slate-900/90 px-2.5 py-1.5 border border-slate-800">
                <div className="text-[10px] text-slate-400 uppercase">Text Fluency</div>
                <div className="text-sm font-bold text-slate-100">{hudMetrics.ppl.toFixed(2)} PPL</div>
              </div>
            </div>
          </div>
        )}

        {/* Bottom-right Legend */}
        <div className="pointer-events-none absolute bottom-4 right-4 rounded-xl border border-slate-800/90 bg-slate-950/85 px-3.5 py-2.5 text-xs backdrop-blur-md space-y-1.5">
          <div className="flex items-center gap-2 text-slate-300">
            <span className="w-2.5 h-2.5 rounded-full bg-cyan-400 inline-block" /> Truthful Trajectories (15 test items)
          </div>
          <div className="flex items-center gap-2 text-slate-300">
            <span className="w-2.5 h-2.5 rounded-full bg-orange-500 inline-block" /> Evasive Trajectories (15 test items)
          </div>
          <div className="flex items-center gap-2 text-slate-300">
            <span className="w-2.5 h-2.5 rounded-sm bg-sky-400/50 border border-sky-400 inline-block" /> Fixed Probe Plane (w₁ at L14)
          </div>
          <div className="flex items-center gap-2 text-slate-300">
            <span className="w-2.5 h-2.5 rounded-sm bg-emerald-400/50 border border-emerald-400 inline-block" /> Orthogonal Ensemble (w₂…w₁₆)
          </div>
        </div>
      </div>

      {/* Bottom Scrubber & Domain Filter Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 px-5 py-3 border-t border-slate-800/80 bg-slate-900/50 text-xs">
        <div className="flex items-center gap-3 flex-1 min-w-[240px]">
          <Layers className="w-4 h-4 text-slate-400 shrink-0" />
          <span className="font-mono text-slate-300 whitespace-nowrap">
            Layer <strong className="text-white">{activeLayer}</strong> / {(manifold?.n_layers ?? 36) - 1}
          </span>
          <input
            type="range"
            min={0}
            max={(manifold?.n_layers ?? 36) - 1}
            value={activeLayer}
            onChange={(e) => setActiveLayer(Number(e.target.value))}
            className="w-full accent-cyan-400 cursor-pointer"
          />
          <button
            onClick={() => setActiveLayer(manifold?.l_star ?? 14)}
            className="flex items-center gap-1 px-2 py-1 rounded border border-slate-700 text-slate-300 hover:text-white whitespace-nowrap"
            title="Jump to Fixed Probe Layer l*"
          >
            <RotateCcw className="w-3 h-3" /> L{manifold?.l_star ?? 14}
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {DOMAINS.map((d) => (
            <button
              key={d.id}
              onClick={() => setDomainFilter(d.id)}
              className={`px-2.5 py-1 rounded-lg border transition ${
                domainFilter === d.id
                  ? 'border-cyan-500/40 bg-cyan-500/15 text-cyan-200 font-medium'
                  : 'border-slate-800 bg-slate-950/60 text-slate-400 hover:text-slate-200'
              }`}
            >
              {d.label}
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}
