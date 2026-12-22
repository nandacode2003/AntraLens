/**
 * ModelPerformance.jsx — renders artifacts/metrics.json produced by
 * `python -m ml.evaluate` (the same serving code path as /predict).
 */
import { useEffect, useMemo, useState } from 'react'
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, Legend, CartesianGrid,
  LineChart, Line, ReferenceLine,
} from 'recharts'
import { BarChart2, Table2, Grid3x3, TrendingUp, Database, ShieldCheck, BookMarked } from 'lucide-react'
import { getMetrics, extractError, pct } from '../api'
import { Card, PageHeader, Stat, ErrorBox, Loading, Badge } from '../components/ui'

const ORDER = ['triple', 'weighted', 'simple', 'resnet50', 'efficientnetv2b2', 'vgg16', 'densenet121']
const SHORT = {
  triple: 'Triple ens.', weighted: 'Weighted ens.', simple: 'Simple avg.',
  resnet50: 'ResNet50', efficientnetv2b2: 'EffNetV2B2', vgg16: 'VGG16', densenet121: 'DenseNet121',
}
const COLORS = { accuracy: '#22d3ee', precision: '#818cf8', recall: '#34d399', f1: '#f472b6' }
const LINE_COLORS = { resnet50: '#22d3ee', vgg16: '#818cf8', efficientnetv2b2: '#34d399', densenet121: '#f59e0b', triple: '#f472b6' }
const tip = { contentStyle: { background: '#0a1628', border: '1px solid rgba(34,211,238,.25)', borderRadius: 8, fontSize: 12 }, labelStyle: { color: '#e2e8f0' } }

export default function ModelPerformance() {
  const [m, setM] = useState(null)
  const [err, setErr] = useState(null)
  useEffect(() => { getMetrics().then(setM).catch(e => setErr(extractError(e))) }, [])

  const keys = useMemo(() => (m ? ORDER.filter(k => m.test[k]) : []), [m])
  const bars = useMemo(() => keys.map(k => ({
    name: SHORT[k], accuracy: +(m.test[k].accuracy * 100).toFixed(2), precision: +(m.test[k].precision * 100).toFixed(2),
    recall: +(m.test[k].recall * 100).toFixed(2), f1: +(m.test[k].f1 * 100).toFixed(2),
  })), [m, keys])

  if (err) return <><PageHeader title="Model performance" /><ErrorBox message={err} /></>
  if (!m) return <Loading label="Loading evaluation results…" />

  const t = m.test.triple
  const counts = m.dataset.counts
  const integ = m.dataset.integrity
  const testN = counts.test.total

  return (
    <>
      <PageHeader eyebrow="Evaluation" title="Model performance"
        subtitle={`Held-out test split (${testN} images, never used for training or model selection of weights). Positive class = abnormal (ulcer-bearing). Generated ${m.generated_at} by ml/evaluate.py through the same code path the API serves.`} />

      <div className="grid grid-cols-2 lg:grid-cols-6 gap-4 mb-6">
        <Stat label="Triple-ensemble accuracy" value={pct(t.accuracy)} />
        <Stat label="Precision" value={pct(t.precision)} tone="slate" />
        <Stat label="Recall / sensitivity" value={pct(t.recall)} tone="green" />
        <Stat label="Specificity" value={pct(t.specificity)} tone="slate" />
        <Stat label="F1-score" value={pct(t.f1)} tone="slate" />
        <Stat label="ROC-AUC" value={t.auc.toFixed(4)} tone="amber" />
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6 mb-6">
        <Card title="Test-set metrics by model / strategy" icon={BarChart2}>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={bars} margin={{ left: -10 }}>
              <CartesianGrid stroke="rgba(255,255,255,.05)" vertical={false} />
              <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 11 }} interval={0} angle={-15} dy={8} height={45} />
              <YAxis domain={[60, 100]} tick={{ fill: '#94a3b8', fontSize: 11 }} unit="%" />
              <Tooltip {...tip} formatter={v => `${v}%`} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              {Object.entries(COLORS).map(([k, c]) => <Bar key={k} dataKey={k} fill={c} radius={[3, 3, 0, 0]} />)}
            </BarChart>
          </ResponsiveContainer>
        </Card>

        <Card title="ROC curves (test)" icon={TrendingUp}>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart margin={{ left: -10 }}>
              <CartesianGrid stroke="rgba(255,255,255,.05)" />
              <XAxis type="number" dataKey="fpr" domain={[0, 1]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <YAxis type="number" domain={[0, 1]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <Tooltip {...tip} formatter={v => (+v).toFixed(3)} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#334155" strokeDasharray="4 4" />
              {['triple', 'resnet50', 'efficientnetv2b2', 'vgg16', 'densenet121'].filter(k => m.test[k]).map(k => (
                <Line key={k} name={`${SHORT[k]} (AUC ${m.test[k].auc.toFixed(3)})`} dot={false} strokeWidth={k === 'triple' ? 3 : 1.5}
                  stroke={LINE_COLORS[k]} data={m.test[k].roc.fpr.map((f, i) => ({ fpr: f, tpr: m.test[k].roc.tpr[i] }))} dataKey="tpr" type="stepAfter" />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </Card>
      </div>

      <Card title="Full comparison — this build vs. values reported in the thesis" icon={Table2} className="mb-6">
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead className="text-slate-400">
              <tr className="border-b border-white/10">
                <th className="text-left py-2 pr-3">Model / strategy</th>
                {['Accuracy', 'Precision', 'Recall', 'Specificity', 'F1', 'AUC', 'TP', 'FN', 'FP', 'TN', 'Val. acc.'].map(h => <th key={h} className="text-right px-2">{h}</th>)}
                <th className="text-right pl-3">Thesis acc.</th>
              </tr>
            </thead>
            <tbody>
              {keys.map(k => {
                const r = m.test[k]; const th = m.thesis_reported.test[k]
                const thAcc = th?.accuracy ?? m.thesis_reported.ensembles_accuracy[k]
                return (
                  <tr key={k} className={`border-b border-white/5 ${k === 'triple' ? 'bg-cyan-400/5' : ''}`}>
                    <td className="py-2 pr-3 text-slate-200">{r.display}{k === 'triple' && <span className="ml-2"><Badge tone="cyan">deployed default</Badge></span>}</td>
                    {[r.accuracy, r.precision, r.recall, r.specificity, r.f1].map((v, i) => <td key={i} className="text-right px-2 font-mono text-slate-300">{pct(v, 2)}</td>)}
                    <td className="text-right px-2 font-mono text-slate-300">{r.auc.toFixed(4)}</td>
                    {[r.tp, r.fn, r.fp, r.tn].map((v, i) => <td key={i} className="text-right px-2 font-mono text-slate-400">{v}</td>)}
                    <td className="text-right px-2 font-mono text-slate-400">{pct(m.valid[k]?.accuracy, 2)}</td>
                    <td className="text-right pl-3 font-mono text-slate-500">{thAcc != null ? pct(thAcc, 2) : '—'}</td>
                  </tr>)
              })}
            </tbody>
          </table>
        </div>
        <p className="text-[11px] text-slate-500 mt-3">This build: notebook’s exact recipe (frozen ImageNet backbones, identical head, LRs, 5 epochs, seed 42), re-trained on the substitute dataset (236 Roboflow ulcer frames + Hyper-Kvasir normal upper-GI frames, clip-level split). Thesis column = original 1,997-image dataset — the two test sets differ, so compare trends, not decimals.</p>
      </Card>

      <Card title="Confusion matrices (test, positive = abnormal)" icon={Grid3x3} className="mb-6">
        <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-7 gap-4">
          {keys.map(k => <Confusion key={k} name={SHORT[k]} r={m.test[k]} />)}
        </div>
      </Card>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6 mb-6">
        <Card title="Training curves — validation accuracy per epoch" icon={TrendingUp}>
          <HistoryChart history={m.history} metric="val_accuracy" pctAxis />
        </Card>
        <Card title="Training curves — validation loss per epoch" icon={TrendingUp}>
          <HistoryChart history={m.history} metric="val_loss" />
        </Card>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <Card title="Dataset & split" icon={Database}>
          <table className="w-full text-xs">
            <thead className="text-slate-400"><tr className="border-b border-white/10"><th className="text-left py-1">Split</th><th className="text-right">Abnormal</th><th className="text-right">Normal</th><th className="text-right">Total</th></tr></thead>
            <tbody>{['train', 'valid', 'test'].map(s => (
              <tr key={s} className="border-b border-white/5 text-slate-300"><td className="py-1.5 capitalize">{s}</td><td className="text-right font-mono">{counts[s].abnormal}</td><td className="text-right font-mono">{counts[s].normal}</td><td className="text-right font-mono">{counts[s].total}</td></tr>))}
              <tr className="text-slate-100 font-semibold"><td className="py-1.5">Total</td><td className="text-right font-mono">{['train', 'valid', 'test'].reduce((a, s) => a + counts[s].abnormal, 0)}</td><td className="text-right font-mono">{['train', 'valid', 'test'].reduce((a, s) => a + counts[s].normal, 0)}</td><td className="text-right font-mono">{['train', 'valid', 'test'].reduce((a, s) => a + counts[s].total, 0)}</td></tr>
            </tbody>
          </table>
          <p className="text-[11px] text-slate-500 mt-3">Input 260×260×3 · batch {m.config.batch_size} · seed {m.config.seed} · {m.config.epochs} epochs · augmentation: flip, rotation ±{m.config.augmentation.rotation_factor * 100}%, zoom {m.config.augmentation.zoom_factor * 100}%, contrast {m.config.augmentation.contrast_factor * 100}%</p>
        </Card>
        <Card title="Data-leakage check (MD5)" icon={ShieldCheck}>
          <div className="space-y-2 text-xs">
            {[['Train ∩ Valid', integ.train_valid_overlap], ['Train ∩ Test', integ.train_test_overlap], ['Valid ∩ Test', integ.valid_test_overlap]].map(([l, v]) => (
              <div key={l} className="flex justify-between"><span className="text-slate-300">{l}</span><Badge tone={v === 0 ? 'green' : 'red'}>{v} duplicates</Badge></div>))}
          </div>
          <p className="text-[11px] text-slate-500 mt-3">{integ.method}. Exact-file level only — near-duplicate frames / patient overlap cannot be ruled out (thesis §3.2).</p>
        </Card>
        <Card title="Out-of-distribution gate" icon={ShieldCheck}>
          {m.ood ? <div className="space-y-2 text-xs text-slate-300">
            <div className="flex justify-between"><span>Novelty threshold ({m.ood.percentile}th pct. of validation)</span><span className="font-mono">{m.ood.threshold.toFixed(2)}</span></div>
            <div className="flex justify-between"><span>Genuine test images accepted</span><span className="font-mono text-emerald-300">{pct(m.ood.test_in_distribution_accept_rate)}</span></div>
            {m.ood.controls && <div className="flex justify-between"><span>Non-endoscopic controls rejected</span><span className="font-mono text-violet-300">{m.ood.controls.rejected}/{m.ood.controls.total}</span></div>}
            {m.ood.fit_report && <>
              <div className="flex justify-between"><span>Unseen natural images rejected</span><span className="font-mono text-violet-300">{pct(m.ood.fit_report.negatives_rejected_heldout)} <span className="text-slate-500">(n={m.ood.fit_report.negatives_heldout_count})</span></span></div>
              <div className="flex justify-between"><span>Unseen food photos rejected</span><span className="font-mono text-violet-300">{m.ood.fit_report.food_photos_rejected}</span></div>
            </>}
            <p className="text-[11px] text-slate-500 pt-2">Endoscopy detector (logistic regression on ResNet50 embeddings; positives = training frames, negatives = ImageNet sample images, food classes held out) + Mahalanobis novelty score (Lee et al., 2018). Extension beyond the thesis.</p>
          </div> : <p className="text-xs text-slate-500">Not fitted.</p>}
        </Card>
      </div>

      <Card title="Thesis reference values (Tables 4.1–4.4)" icon={BookMarked} className="mt-6">
        <p className="text-xs text-slate-400">Reported in the thesis: ResNet50 97.00% · VGG16 93.50% · EfficientNetV2B2 96.00% · DenseNet121 84.00% · simple average 96.50% · weighted 97.00% · <span className="text-cyan-300">triple ensemble 98.00% accuracy, 98.98% precision, 97.00% recall, 97.98% F1</span> (3 FN, 1 FP on 200 test images).</p>
      </Card>
    </>
  )
}

function Confusion({ name, r }) {
  const cells = [[r.tp, 'TP'], [r.fn, 'FN'], [r.fp, 'FP'], [r.tn, 'TN']]
  const max = Math.max(r.tp, r.fn, r.fp, r.tn)
  return (
    <div>
      <p className="text-xs text-slate-300 mb-2 text-center">{name}</p>
      <div className="grid grid-cols-[auto_1fr_1fr] gap-1 text-[10px] text-slate-500 items-center">
        <span /> <span className="text-center">pred abn.</span><span className="text-center">pred norm.</span>
        {[0, 1].map(row => (
          <FragmentRow key={row} label={row === 0 ? 'abn.' : 'norm.'} cells={cells.slice(row * 2, row * 2 + 2)} max={max} />
        ))}
      </div>
    </div>
  )
}

function FragmentRow({ label, cells, max }) {
  return (<>
    <span className="pr-1">{label}</span>
    {cells.map(([v, tag]) => {
      const good = tag === 'TP' || tag === 'TN'
      const a = 0.12 + 0.6 * (v / (max || 1))
      return (
        <div key={tag} className="aspect-square rounded-md flex flex-col items-center justify-center"
          style={{ background: good ? `rgba(34,211,238,${a})` : `rgba(244,63,94,${v ? Math.max(a, 0.25) : 0.06})` }}>
          <span className="text-white font-bold text-sm">{v}</span><span className="text-[9px] text-white/70">{tag}</span>
        </div>)
    })}
  </>)
}

function HistoryChart({ history, metric, pctAxis }) {
  const names = Object.keys(history || {})
  if (!names.length) return <p className="text-xs text-slate-500">No training history found.</p>
  const epochs = Math.max(...names.map(n => history[n][metric]?.length || 0))
  const data = Array.from({ length: epochs }, (_, i) => {
    const row = { epoch: i + 1 }
    names.forEach(n => { const v = history[n][metric]?.[i]; if (v != null) row[n] = pctAxis ? +(v * 100).toFixed(2) : +v.toFixed(4) })
    return row
  })
  return (
    <ResponsiveContainer width="100%" height={260}>
      <LineChart data={data} margin={{ left: -10 }}>
        <CartesianGrid stroke="rgba(255,255,255,.05)" />
        <XAxis dataKey="epoch" tick={{ fill: '#94a3b8', fontSize: 11 }} />
        <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} unit={pctAxis ? '%' : ''} domain={['auto', 'auto']} />
        <Tooltip {...tip} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        {names.map(n => <Line key={n} dataKey={n} name={SHORT[n]} stroke={LINE_COLORS[n]} strokeWidth={2} dot={{ r: 3 }} />)}
      </LineChart>
    </ResponsiveContainer>
  )
}
