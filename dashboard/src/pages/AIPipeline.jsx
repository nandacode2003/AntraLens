/**
 * AIPipeline.jsx — architecture of the deployed system + the real per-stage
 * timings of the most recent analysis (recorded from the /predict response).
 */
import { useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import { GitBranch, Timer, Cpu, Layers, Boxes } from 'lucide-react'
import { getPipelineStages, getModelInfo, recallLastRun, extractError } from '../api'
import { Card, PageHeader, ErrorBox, Badge } from '../components/ui'

function Node({ title, sub, tone = 'cyan', delay = 0 }) {
  const tones = {
    cyan: 'border-cyan-400/40 bg-cyan-400/5', violet: 'border-violet-400/40 bg-violet-400/5',
    rose: 'border-rose-400/40 bg-rose-400/5', emerald: 'border-emerald-400/40 bg-emerald-400/5', slate: 'border-white/15 bg-white/5',
  }
  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ delay }}
      className={`rounded-xl border px-3 py-2 text-center ${tones[tone]}`}>
      <p className="text-xs font-semibold text-slate-100">{title}</p>
      {sub && <p className="text-[10px] text-slate-400 mt-0.5 leading-snug">{sub}</p>}
    </motion.div>
  )
}
const Arrow = () => <div className="flex items-center justify-center text-cyan-400/60 text-lg">→</div>

export default function AIPipeline() {
  const [stages, setStages] = useState([])
  const [info, setInfo] = useState(null)
  const [err, setErr] = useState(null)
  const last = recallLastRun()
  useEffect(() => {
    getPipelineStages().then(d => setStages(d.stages)).catch(e => setErr(extractError(e)))
    getModelInfo().then(setInfo).catch(() => {})
  }, [])

  return (
    <>
      <PageHeader eyebrow="System design" title="AI pipeline"
        subtitle="From the research notebook to a served system: frozen ImageNet backbones exported to ONNX, light NumPy heads, probability fusion, an out-of-distribution safety gate and Grad-CAM explanations." />
      <ErrorBox message={err} />

      <Card title="Inference architecture" icon={GitBranch} className="mb-6">
        <div className="grid grid-cols-[1fr_auto_1fr_auto_1.3fr_auto_1fr_auto_1fr] gap-2 items-center">
          <Node title="Endoscopic image" sub="any size / format" />
          <Arrow />
          <Node title="Resize 260×260" sub="bilinear · raw 0–255" delay={0.05} />
          <Arrow />
          <div className="space-y-2">
            <Node title="ResNet50" sub="9×9×2048 → head → P₁" delay={0.1} />
            <Node title="VGG16" sub="8×8×512 → head → P₂" delay={0.15} />
            <Node title="EfficientNetV2B2" sub="9×9×1408 → head → P₃" delay={0.2} />
          </div>
          <Arrow />
          <Node title="Fusion" sub="(P₁+P₂+P₃)/3" tone="emerald" delay={0.25} />
          <Arrow />
          <Node title="Decision" sub="P(abnormal) ≥ 0.5" tone="rose" delay={0.3} />
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mt-5">
          <Node title="OOD gate" sub="endoscopy detector + Mahalanobis novelty score on the ResNet50 embedding — rejects non-endoscopic inputs before any diagnosis is shown" tone="violet" delay={0.35} />
          <Node title="Grad-CAM" sub="per-member class-activation maps, computed analytically through each head, ensemble-weighted" tone="violet" delay={0.4} />
          <Node title="Common head (trainable)" sub="GAP → BatchNorm → Dropout 0.3 → Dense 256 ReLU → Dropout 0.25 → Dense 1 sigmoid" tone="slate" delay={0.45} />
        </div>
      </Card>

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <Card title="Stages" icon={Layers} className="xl:col-span-2">
          <ol className="space-y-3">
            {stages.map(s => (
              <li key={s.id} className="flex gap-3">
                <span className="w-6 h-6 shrink-0 rounded-full bg-cyan-400/15 text-cyan-300 text-xs flex items-center justify-center font-semibold">{s.id}</span>
                <div><p className="text-sm text-slate-100">{s.name}</p><p className="text-xs text-slate-400">{s.desc}</p></div>
              </li>))}
          </ol>
        </Card>

        <div className="space-y-6">
          <Card title="Last run — measured timings" icon={Timer}>
            {!last ? <p className="text-xs text-slate-500">Analyze an image first; the real per-stage latency of that request appears here.</p> : (
              <>
                <p className="text-xs text-slate-400 mb-3">{last.file} → <Badge tone={last.verdict === 'abnormal' ? 'red' : last.verdict === 'normal' ? 'green' : 'violet'}>{last.verdict}</Badge></p>
                {last.timings.map(t => (
                  <div key={t.stage} className="flex justify-between text-xs py-1 border-b border-white/5"><span className="text-slate-300">{t.stage}</span><span className="font-mono text-slate-400">{t.ms} ms</span></div>))}
                <div className="flex justify-between text-xs pt-2 font-semibold"><span className="text-slate-200">Total</span><span className="font-mono text-cyan-300">{last.total_ms} ms</span></div>
              </>)}
          </Card>

          <Card title="Deployed models" icon={Boxes}>
            {!info ? <p className="text-xs text-slate-500">Waiting for the API…</p> : (
              <div className="space-y-2 text-xs">
                {info.backbones.map(b => (
                  <div key={b.id} className="flex items-center justify-between">
                    <span className="text-slate-200">{b.display}</span>
                    <span className="text-slate-500 font-mono">{b.feature_map.join('×')} · head {(b.head_params / 1000).toFixed(0)}k params</span>
                  </div>))}
                <p className="text-[11px] text-slate-500 pt-2 flex items-center gap-1"><Cpu size={12} /> Served on CPU with ONNX Runtime; TensorFlow is only needed for training.</p>
              </div>)}
          </Card>
        </div>
      </div>
    </>
  )
}
