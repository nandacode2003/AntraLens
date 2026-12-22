import { Users, Layers, Target, Wrench } from 'lucide-react'
import { Card, PageHeader } from '../components/ui'

const TEAM = [
  ['Sreyan Jethy', '2301020482'],
  ['Animesh Padhy', '2301020494'],
  ['Soham Ghosh Choudhury', '2301020042'],
  ['Spandan Kumar Nanda', '2301020586'],
]

const STACK = [
  ['Research & training', 'Python, TensorFlow / Keras, Google Colab (GPU), NumPy, scikit-learn-style metrics'],
  ['Models', 'ResNet50, VGG16, EfficientNetV2B2, DenseNet121 (ImageNet transfer learning)'],
  ['Serving', 'ONNX export (tf2onnx), ONNX Runtime, FastAPI, Uvicorn, OpenCV, Pillow'],
  ['Explainability & safety', 'Grad-CAM (analytic), Mahalanobis out-of-distribution detection'],
  ['Frontend', 'React 19, Vite, Tailwind CSS v4, Framer Motion, Recharts, Lucide icons'],
  ['Quality', 'pytest API tests, ONNX↔Keras parity checks, SHA-256 verified model artefacts'],
]

const OBJECTIVES = [
  'Build a deep-learning system that classifies endoscopic images as normal or abnormal (peptic-ulcer-bearing).',
  'Compare VGG16, ResNet50, DenseNet121 and EfficientNetV2B2 under one controlled training setup.',
  'Compare ensemble-fusion strategies and select the most accurate one.',
  'Evaluate with accuracy, precision, recall, F1 and confusion matrices (abnormal = positive class).',
  'Deliver the model as a usable, explainable and safe application rather than a notebook.',
]

export default function About() {
  return (
    <>
      <PageHeader eyebrow="Project" title="About the project"
        subtitle="Final-year B.Tech project, Department of Computer Science & Engineering, C. V. Raman Global University, Bhubaneswar — academic session 2026–27." />
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="xl:col-span-2 space-y-6">
          <Card title="Objectives" icon={Target}>
            <ul className="space-y-2">{OBJECTIVES.map(o => <li key={o} className="text-sm text-slate-300 flex gap-2"><span className="text-cyan-400">▹</span>{o}</li>)}</ul>
          </Card>
          <Card title="Technology stack" icon={Wrench}>
            <div className="grid sm:grid-cols-2 gap-3">
              {STACK.map(([k, v]) => (
                <div key={k} className="glass rounded-lg p-3"><p className="text-xs text-cyan-300 font-semibold">{k}</p><p className="text-xs text-slate-400 mt-1">{v}</p></div>))}
            </div>
          </Card>
          <Card title="Repository layout" icon={Layers}>
            <pre className="text-[11px] text-slate-300 leading-relaxed overflow-x-auto">{`ml/                 training pipeline (from the research notebook)
  notebooks/        original Colab notebook
  config.py         all hyper-parameters (thesis Tables 3.2–3.3)
  models.py         backbone + common head
  train.py          notebook-identical training (GPU) / cached-feature training (CPU)
  fit_ood.py        out-of-distribution gate
  evaluate.py       metrics.json via the serving code path
  engine.py         inference engine shared by API and evaluation
artifacts/          ONNX backbones, head weights, OOD gate, metrics
dashboard-api/      FastAPI service + tests + demo samples
dashboard/          React dashboard`}</pre>
          </Card>
        </div>
        <div className="space-y-6">
          <Card title="Team" icon={Users}>
            <div className="space-y-2">
              {TEAM.map(([n, r]) => <div key={r} className="flex justify-between text-sm"><span className="text-slate-200">{n}</span><span className="text-slate-500 font-mono text-xs">{r}</span></div>)}
            </div>
            <div className="mt-4 pt-3 border-t border-white/10 text-sm">
              <p className="text-slate-400 text-xs">Supervisor</p>
              <p className="text-slate-200">Dr. Sukant Kishoro Bisoy</p>
            </div>
          </Card>
          <Card title="Disclaimer">
            <p className="text-xs text-slate-400 leading-relaxed">This software is a research prototype built for academic purposes. It has not been clinically validated and must not be used for diagnosis or treatment decisions.</p>
          </Card>
        </div>
      </div>
    </>
  )
}
