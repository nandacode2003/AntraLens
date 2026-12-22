/**
 * ClinicalDashboard.jsx — "Analyze Image"
 *
 * Upload any image (or pick a bundled sample) → POST /predict → render the
 * real response: ensemble verdict, per-model probabilities, OOD gate,
 * Grad-CAM, quality checks and per-stage latency. No value here is hard-coded.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Upload, Play, Loader2, ShieldCheck, ShieldAlert, Layers, Eye, Gauge, Timer,
  CheckCircle2, XCircle, AlertTriangle, Download, Images, Settings2, History, Clipboard,
} from 'lucide-react'
import { predict, getSamples, sampleURL, extractError, rememberLastRun, pct } from '../api'
import { Card, PageHeader, ErrorBox, Badge, ProbBar, LABEL_TONE } from '../components/ui'

const STRATEGIES = [
  { id: 'triple', label: 'Triple ensemble (ResNet50 + VGG16 + EffNetV2B2)' },
  { id: 'weighted', label: 'Weighted ensemble (0.7 ResNet50 + 0.3 VGG16)' },
  { id: 'simple', label: 'Simple average (ResNet50 + VGG16)' },
  { id: 'resnet50', label: 'ResNet50 only' },
  { id: 'vgg16', label: 'VGG16 only' },
  { id: 'efficientnetv2b2', label: 'EfficientNetV2B2 only' },
  { id: 'densenet121', label: 'DenseNet121 only' },
]

const VERDICT_STYLE = {
  abnormal: { ring: 'border-rose-500/50', bg: 'bg-rose-500/10', text: 'text-rose-300', icon: ShieldAlert },
  normal: { ring: 'border-emerald-500/50', bg: 'bg-emerald-500/10', text: 'text-emerald-300', icon: ShieldCheck },
  rejected: { ring: 'border-violet-500/50', bg: 'bg-violet-500/10', text: 'text-violet-300', icon: AlertTriangle },
}

export default function ClinicalDashboard() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [truth, setTruth] = useState(null)              // ground truth when a bundled sample is used
  const [strategy, setStrategy] = useState('triple')
  const [threshold, setThreshold] = useState(0.5)
  const [explain, setExplain] = useState(true)
  const [enforceOod, setEnforceOod] = useState(true)
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [view, setView] = useState('gradcam')
  const [samples, setSamples] = useState([])
  const [history, setHistory] = useState([])
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef()

  useEffect(() => { getSamples().then(d => setSamples(d.samples || [])).catch(() => {}) }, [])

  const load = useCallback((f, gt = null) => {
    setFile(f); setTruth(gt); setResult(null); setError(null)
    setPreview(URL.createObjectURL(f)); setView('gradcam')
  }, [])

  // paste an image from the clipboard (Ctrl+V) — handy during a live demo
  useEffect(() => {
    const onPaste = (e) => {
      const item = [...(e.clipboardData?.items || [])].find(i => i.type.startsWith('image/'))
      if (item) load(item.getAsFile(), null)
    }
    window.addEventListener('paste', onPaste)
    return () => window.removeEventListener('paste', onPaste)
  }, [load])

  const pickSample = async (s) => {
    const blob = await fetch(sampleURL(s.file)).then(r => r.blob())
    load(new File([blob], s.file, { type: blob.type }), s.label)
  }

  const run = async (opts = {}) => {
    if (!file) return
    setBusy(true); setError(null)
    try {
      const r = await predict(file, { strategy, threshold, explain, enforceOod, ...opts })
      setResult(r); rememberLastRun(r)
      setHistory(h => [{ id: Date.now(), name: file.name, preview, verdict: r.verdict, p: r.p_abnormal, truth }, ...h].slice(0, 8))
      if (r.rejected || !r.explanation) setView('original')
    } catch (e) { setError(extractError(e)) } finally { setBusy(false) }
  }

  const exportReport = () => {
    if (!result) return
    const { explanation, ...rest } = result
    const blob = new Blob([JSON.stringify({ ...rest, ground_truth: truth, exported_at: new Date().toISOString() }, null, 2)], { type: 'application/json' })
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob)
    a.download = `ulcer-analysis-${(file?.name || 'image').replace(/\.[^.]+$/, '')}.json`; a.click()
  }

  const displayed = (() => {
    if (!result?.explanation || view === 'original') return preview
    if (view === 'gradcam') return `data:image/jpeg;base64,${result.explanation.ensemble_overlay}`
    const m = result.explanation.per_model[view]
    return m ? `data:image/jpeg;base64,${m}` : preview
  })()

  const correct = result && truth
    ? (truth === 'non-endoscopic' ? result.rejected : (!result.rejected && truth === result.label))
    : null

  return (
    <>
      <PageHeader eyebrow="Inference" title="Analyze an endoscopic image"
        subtitle="Upload a gastroscopy frame — the triple CNN ensemble from our research classifies it as normal or abnormal (ulcer-bearing) mucosa, explains the decision with Grad-CAM and refuses inputs that are not endoscopic images."
        right={result && <button onClick={exportReport} className="flex items-center gap-2 text-xs px-3 py-2 rounded-lg glass hover:bg-white/10 text-slate-200"><Download size={14} /> Export JSON report</button>} />

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        {/* ── LEFT: input & settings ───────────────────────────── */}
        <div className="xl:col-span-3 space-y-6">
          <Card title="Input image" icon={Upload}>
            <div
              onDragOver={e => { e.preventDefault(); setDragging(true) }}
              onDragLeave={() => setDragging(false)}
              onDrop={e => { e.preventDefault(); setDragging(false); const f = e.dataTransfer.files[0]; if (f) load(f) }}
              onClick={() => inputRef.current.click()}
              className={`cursor-pointer rounded-xl border-2 border-dashed p-6 text-center transition ${dragging ? 'border-cyan-400 bg-cyan-400/10' : 'border-white/10 hover:border-cyan-400/50'}`}>
              <Upload className="mx-auto text-cyan-400 mb-2" size={22} />
              <p className="text-sm text-slate-200">Drop an image or click to browse</p>
              <p className="text-xs text-slate-500 mt-1">JPG · PNG · WEBP · BMP — any image, any size</p>
              <p className="text-[11px] text-slate-600 mt-2 flex items-center justify-center gap-1"><Clipboard size={11} /> or paste with Ctrl+V</p>
              <input ref={inputRef} type="file" accept="image/*" hidden onChange={e => { const f = e.target.files[0]; if (f) load(f); e.target.value = '' }} />
            </div>
            {file && <p className="text-xs text-slate-400 mt-3 truncate">Selected: <span className="text-slate-200">{file.name}</span></p>}
          </Card>

          <Card title="Sample images" icon={Images} right={<span className="text-[10px] text-slate-500">ground truth shown</span>}>
            {samples.length === 0 && <p className="text-xs text-slate-500">No bundled samples found.</p>}
            <div className="grid grid-cols-4 gap-2">
              {samples.map(s => (
                <button key={s.file} onClick={() => pickSample(s)} title={`${s.label} — ${s.note || s.file}`}
                  className="relative aspect-square rounded-lg overflow-hidden border border-white/10 hover:border-cyan-400/60 transition group">
                  <img src={sampleURL(s.file)} alt={s.label} className="w-full h-full object-cover group-hover:scale-105 transition" />
                  <span className={`absolute bottom-0 inset-x-0 text-[9px] py-0.5 font-semibold ${s.label === 'abnormal' ? 'bg-rose-600/80' : s.label === 'normal' ? 'bg-emerald-600/80' : 'bg-violet-600/80'} text-white`}>
                    {s.label === 'non-endoscopic' ? 'non-endo' : s.label}
                  </span>
                </button>
              ))}
            </div>
          </Card>

          <Card title="Inference settings" icon={Settings2}>
            <label className="text-xs text-slate-400">Model / fusion strategy</label>
            <select value={strategy} onChange={e => setStrategy(e.target.value)}
              className="w-full mt-1 mb-4 bg-navy-900 border border-white/10 rounded-lg px-3 py-2 text-sm text-slate-200 focus:outline-none focus:border-cyan-400/60">
              {STRATEGIES.map(s => <option key={s.id} value={s.id}>{s.label}</option>)}
            </select>
            <div className="flex justify-between text-xs text-slate-400"><span>Decision threshold P(abnormal)</span><span className="text-cyan-300 font-mono">{threshold.toFixed(2)}</span></div>
            <input type="range" min="0.1" max="0.9" step="0.05" value={threshold} onChange={e => setThreshold(+e.target.value)} className="w-full accent-cyan-400 mt-1" />
            <p className="text-[11px] text-slate-500 mb-3">Lower = more sensitive (fewer missed ulcers), higher = more specific. Thesis default 0.50.</p>
            <Toggle label="Grad-CAM explanation" checked={explain} onChange={setExplain} />
            <Toggle label="Out-of-distribution gate" hint="Rejects non-endoscopic inputs" checked={enforceOod} onChange={setEnforceOod} />
            <button disabled={!file || busy} onClick={() => run()}
              className="mt-4 w-full flex items-center justify-center gap-2 rounded-xl py-3 font-semibold text-sm bg-gradient-to-r from-cyan-500 to-blue-600 text-white disabled:opacity-40 hover:brightness-110 transition">
              {busy ? <><Loader2 size={16} className="animate-spin" /> Running models…</> : <><Play size={16} /> Analyze</>}
            </button>
          </Card>
        </div>

        {/* ── CENTER: viewer ───────────────────────────────────── */}
        <div className="xl:col-span-5 space-y-6">
          <Card title="Image viewer" icon={Eye} right={result?.explanation && (
            <div className="flex flex-wrap gap-1">
              {['original', 'gradcam', ...Object.keys(result.explanation.per_model)].map(v => (
                <button key={v} onClick={() => setView(v)}
                  className={`text-[11px] px-2 py-1 rounded-md border ${view === v ? 'border-cyan-400/60 bg-cyan-400/10 text-cyan-200' : 'border-white/10 text-slate-400 hover:text-slate-200'}`}>
                  {v === 'original' ? 'Original' : v === 'gradcam' ? 'Ensemble Grad-CAM' : v}
                </button>))}
            </div>)}>
            <div className="relative rounded-xl overflow-hidden bg-black/40 aspect-[4/3] flex items-center justify-center">
              {displayed ? <img src={displayed} alt="input" className="h-full w-full object-contain" /> :
                <p className="text-slate-500 text-sm">No image selected</p>}
              {busy && <div className="absolute inset-0 bg-navy-950/50 flex items-center justify-center">
                <div className="absolute inset-x-0 h-0.5 bg-cyan-400/80 scan-line shadow-[0_0_12px_#22d3ee]" />
                <span className="text-cyan-200 text-sm flex items-center gap-2"><Loader2 className="animate-spin" size={16} /> Running backbones in ONNX Runtime…</span>
              </div>}
            </div>
            {result?.explanation && view !== 'original' && (
              <div className="mt-3 flex items-center gap-3 text-[11px] text-slate-400">
                <span>low</span><div className="flex-1 h-2 rounded-full" style={{ background: 'linear-gradient(90deg,#00008f,#0000ff,#00ffff,#ffff00,#ff0000,#800000)' }} /><span>high</span>
                <span className="text-slate-500">evidence for “{result.explanation.target_class}”</span>
              </div>)}
            {result && <p className="text-xs text-slate-500 mt-2">{result.image.width}×{result.image.height}px · {result.filename}</p>}
          </Card>

          {result && <QualityAndTiming result={result} />}
        </div>

        {/* ── RIGHT: results ───────────────────────────────────── */}
        <div className="xl:col-span-4 space-y-6">
          <ErrorBox message={error} />
          {!result && !error && (
            <Card title="Results" icon={Gauge}><p className="text-sm text-slate-500">Choose an image and press <span className="text-cyan-300">Analyze</span>. Every value on this panel comes from the live model response.</p></Card>
          )}
          <AnimatePresence>{result && <Verdict key={result.filename + result.total_ms} result={result} truth={truth} correct={correct}
            onOverride={() => run({ enforceOod: false })} />}</AnimatePresence>
          {result && <PerModel result={result} />}
          {result?.ood && <OodPanel ood={result.ood} enforced={enforceOod} />}
          {history.length > 0 && (
            <Card title="Session history" icon={History}>
              <div className="space-y-2">
                {history.map(h => (
                  <div key={h.id} className="flex items-center gap-3 text-xs">
                    <img src={h.preview} className="w-9 h-9 rounded object-cover" alt="" />
                    <span className="flex-1 truncate text-slate-300">{h.name}</span>
                    <Badge tone={h.verdict === 'abnormal' ? 'red' : h.verdict === 'normal' ? 'green' : 'violet'}>{h.verdict}</Badge>
                    <span className="font-mono text-slate-400 w-12 text-right">{pct(h.p, 0)}</span>
                  </div>))}
              </div>
            </Card>)}
        </div>
      </div>
    </>
  )
}

function Toggle({ label, hint, checked, onChange }) {
  return (
    <label className="flex items-center justify-between py-1.5 cursor-pointer">
      <span className="text-xs text-slate-300">{label}{hint && <span className="block text-[10px] text-slate-500">{hint}</span>}</span>
      <button type="button" onClick={() => onChange(!checked)} className={`w-9 h-5 rounded-full relative transition ${checked ? 'bg-cyan-500' : 'bg-white/15'}`}>
        <span className={`absolute top-0.5 w-4 h-4 rounded-full bg-white transition-all ${checked ? 'left-[18px]' : 'left-0.5'}`} />
      </button>
    </label>
  )
}

function Verdict({ result, truth, correct, onOverride }) {
  const s = VERDICT_STYLE[result.verdict]
  const Icon = s.icon
  return (
    <motion.div initial={{ opacity: 0, scale: 0.97 }} animate={{ opacity: 1, scale: 1 }} className={`rounded-2xl border ${s.ring} ${s.bg} p-5`}>
      <div className="flex items-start gap-3">
        <Icon className={s.text} size={28} />
        <div className="flex-1">
          <p className="text-[11px] uppercase tracking-widest text-slate-400">{result.strategy_display}</p>
          <h2 className={`text-xl font-bold ${s.text}`}>{result.headline}</h2>
        </div>
      </div>
      {!result.rejected && (
        <div className="mt-4">
          <div className="flex justify-between text-xs text-slate-400 mb-1"><span>Fused P(abnormal)</span><span className="font-mono text-slate-100 text-sm">{pct(result.p_abnormal)}</span></div>
          <ProbBar value={result.p_abnormal} threshold={result.threshold} />
          <div className="grid grid-cols-3 gap-2 mt-4 text-center">
            <Mini label="Confidence" value={pct(result.confidence)} />
            <Mini label="Model agreement" value={pct(result.agreement, 0)} />
            <Mini label="Latency" value={`${Math.round(result.total_ms)} ms`} />
          </div>
        </div>)}
      <p className="text-xs text-slate-300 mt-4 leading-relaxed">{result.recommendation}</p>
      {result.rejected && (
        <button onClick={onOverride} className="mt-3 text-[11px] text-violet-200 underline underline-offset-2 hover:text-white">
          Run anyway without the gate (to see what an unguarded model would say)
        </button>)}
      {truth && (
        <div className="mt-4 flex items-center gap-2 text-xs border-t border-white/10 pt-3">
          <span className="text-slate-400">Ground truth:</span> <Badge tone={LABEL_TONE[truth]}>{truth}</Badge>
          {correct != null && (correct
            ? <span className="flex items-center gap-1 text-emerald-300"><CheckCircle2 size={14} /> prediction correct</span>
            : <span className="flex items-center gap-1 text-rose-300"><XCircle size={14} /> misclassified</span>)}
        </div>)}
    </motion.div>
  )
}

const Mini = ({ label, value }) => (
  <div className="glass rounded-lg py-2"><p className="text-[10px] text-slate-500">{label}</p><p className="text-sm font-semibold text-slate-100">{value}</p></div>
)

function PerModel({ result }) {
  const rows = Object.entries(result.models).sort((a, b) => b[1].weight - a[1].weight)
  return (
    <Card title="Per-model probabilities" icon={Layers} right={<span className="text-[10px] text-slate-500">white line = threshold</span>}>
      <div className="space-y-3">
        {rows.map(([k, m]) => (
          <div key={k}>
            <div className="flex items-center justify-between text-xs mb-1">
              <span className="text-slate-200 flex items-center gap-2">{m.display}
                {m.in_ensemble ? <Badge tone="cyan">w = {m.weight.toFixed(2)}</Badge> : <Badge>OOD only</Badge>}</span>
              <span className="font-mono text-slate-300">{pct(m.p_abnormal)} <span className="text-slate-500">· {m.latency_ms} ms</span></span>
            </div>
            <ProbBar value={m.p_abnormal} threshold={result.threshold} muted={!m.in_ensemble} />
          </div>))}
      </div>
      {Object.keys(result.models).length > 1 && <p className="text-[11px] text-slate-500 mt-3">Std. dev. across ensemble members: {result.spread.toFixed(3)}</p>}
    </Card>
  )
}

function OodPanel({ ood, enforced }) {
  const max = Math.max(ood.threshold * 2.2, ood.score * 1.1)
  return (
    <Card title="Out-of-distribution gate" icon={ood.in_distribution ? ShieldCheck : ShieldAlert}
      right={<Badge tone={ood.in_distribution ? 'green' : 'violet'}>{ood.in_distribution ? 'endoscopic' : 'out of distribution'}</Badge>}>
      <div className="flex justify-between text-xs text-slate-400 mb-1"><span>Endoscopy detector — P(endoscopic frame)</span><span className="font-mono text-slate-100">{pct(ood.p_endoscopic)}</span></div>
      <div className="h-2.5 rounded-full bg-white/5 overflow-hidden mb-4">
        <motion.div initial={{ width: 0 }} animate={{ width: `${ood.p_endoscopic * 100}%` }} className={`h-full rounded-full ${ood.p_endoscopic >= 0.5 ? 'bg-emerald-400/80' : 'bg-violet-400/80'}`} />
      </div>
      <p className="text-xs text-slate-400 mb-1">Novelty score (Mahalanobis distance to training data)</p>
      <div className="relative h-3 rounded-full bg-white/5">
        <div className="absolute inset-y-0 left-0 rounded-full bg-emerald-500/30" style={{ width: `${(ood.threshold / max) * 100}%` }} />
        <motion.div initial={{ left: 0 }} animate={{ left: `${Math.min(ood.score / max, 1) * 100}%` }}
          className={`absolute -top-1 w-1.5 h-5 rounded ${ood.in_distribution ? 'bg-emerald-300' : 'bg-violet-300'}`} />
      </div>
      <div className="flex justify-between text-[11px] text-slate-400 mt-2">
        <span>score <span className="font-mono text-slate-200">{ood.score}</span></span>
        <span>threshold <span className="font-mono text-slate-200">{ood.threshold}</span></span>
      </div>
      {ood.reasons?.length > 0 && <ul className="mt-2 text-[11px] text-violet-200 list-disc pl-4">{ood.reasons.map(r => <li key={r}>{r}</li>)}</ul>}
      <p className="text-[11px] text-slate-500 mt-2">Novelty higher than {ood.percentile_vs_validation}% of genuine validation frames. {ood.method}.{!enforced && ' Gate is disabled — result shown regardless.'}</p>
    </Card>
  )
}

function QualityAndTiming({ result }) {
  const max = Math.max(...result.timings.map(t => t.ms))
  return (
    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
      <Card title="Image quality" icon={CheckCircle2}>
        <div className="space-y-2">
          {result.quality.map(q => (
            <div key={q.name} className="flex items-start gap-2 text-xs">
              {q.ok ? <CheckCircle2 size={14} className="text-emerald-400 mt-0.5" /> : <AlertTriangle size={14} className="text-amber-400 mt-0.5" />}
              <div className="flex-1"><p className="text-slate-200">{q.name}: <span className="font-mono">{q.value}</span></p><p className="text-slate-500">{q.detail}</p></div>
            </div>))}
        </div>
      </Card>
      <Card title="Latency breakdown" icon={Timer} right={<span className="text-xs font-mono text-cyan-300">{Math.round(result.total_ms)} ms</span>}>
        <div className="space-y-1.5">
          {result.timings.map(t => (
            <div key={t.stage} className="text-[11px]">
              <div className="flex justify-between text-slate-400"><span className="truncate pr-2">{t.stage}</span><span className="font-mono">{t.ms}</span></div>
              <div className="h-1 rounded bg-white/5"><div className="h-1 rounded bg-cyan-400/70" style={{ width: `${(t.ms / max) * 100}%` }} /></div>
            </div>))}
        </div>
      </Card>
    </div>
  )
}
