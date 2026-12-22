/**
 * Research.jsx — content of the thesis (problem, literature, gap, method,
 * limitations, future work) and what the deployed system adds on top.
 */
import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { BookOpen, ChevronDown, FileText, CheckCircle2, Rocket } from 'lucide-react'
import { Card, PageHeader, Badge } from '../components/ui'

const LITERATURE = [
  { study: 'Alaskar et al. (2019), Sensors', approach: 'AlexNet / GoogLeNet on WCE ulcer images', result: 'CNNs outperform hand-crafted ML' },
  { study: 'Wang et al. (2019), CMMM', approach: 'Optimised deep CNN, WCE ulcer recognition', result: 'Feasibility demonstrated' },
  { study: 'Mahmood et al. (2022), Biomedicines', approach: 'GIDD-Net + BL-SMOTE, multi-class GI disorders', result: '98.9% accuracy' },
  { study: 'Yogapriya et al. (2021), CMMM', approach: 'Pre-trained CNNs, GI disease classification', result: 'High classification performance' },
  { study: 'Du et al. (2019), IEEE Access', approach: 'Review of DL for GI endoscopy', result: 'Survey' },
  { study: 'This work', approach: 'ResNet50 + VGG16 + EfficientNetV2B2 probability ensemble', result: '98.0% accuracy, abnormal-positive F1 97.98% (thesis)' },
]

const REFERENCES = [
  'J. Deng et al., “ImageNet: A large-scale hierarchical image database,” CVPR 2009.',
  'S. J. Pan and Q. Yang, “A survey on transfer learning,” IEEE TKDE, 2010.',
  'W. Du et al., “Review on the applications of deep learning in the analysis of gastrointestinal endoscopy images,” IEEE Access, 2019.',
  'H. Alaskar et al., “Application of CNNs for automated ulcer detection in wireless capsule endoscopy images,” Sensors, 2019.',
  'S. Wang et al., “Deep CNN for ulcer recognition in wireless capsule endoscopy,” Comput. Math. Methods Med., 2019.',
  'S. Mahmood et al., “A robust deep model for classification of peptic ulcer and other digestive tract disorders using endoscopic images,” Biomedicines, 2022.',
  'J. Yogapriya et al., “Gastrointestinal tract disease classification from WCE images using pretrained deep learning model,” CMMM, 2021.',
  'K. Simonyan and A. Zisserman, “Very deep convolutional networks for large-scale image recognition,” ICLR 2015.',
  'K. He et al., “Deep residual learning for image recognition,” CVPR 2016.',
  'G. Huang et al., “Densely connected convolutional networks,” CVPR 2017.',
  'M. Tan and Q. Le, “EfficientNetV2: Smaller models and faster training,” ICML 2021.',
  'L. Breiman, “Bagging predictors,” Machine Learning, 1996.',
  'R. R. Selvaraju et al., “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” ICCV 2017.',
  'K. Lee et al., “A simple unified framework for detecting out-of-distribution samples and adversarial attacks,” NeurIPS 2018.',
]

function Accordion({ title, children, open: initial = false }) {
  const [open, setOpen] = useState(initial)
  return (
    <div className="glass rounded-xl overflow-hidden">
      <button onClick={() => setOpen(o => !o)} className="w-full flex items-center justify-between px-5 py-4 text-left">
        <span className="text-white font-semibold text-sm">{title}</span>
        <ChevronDown size={16} className={`text-slate-400 transition ${open ? 'rotate-180' : ''}`} />
      </button>
      <AnimatePresence initial={false}>{open && (
        <motion.div initial={{ height: 0 }} animate={{ height: 'auto' }} exit={{ height: 0 }} className="overflow-hidden">
          <div className="px-5 pb-5 text-sm text-slate-300 leading-relaxed space-y-2">{children}</div>
        </motion.div>)}
      </AnimatePresence>
    </div>
  )
}

export default function Research() {
  return (
    <>
      <PageHeader eyebrow="Thesis" title="Research & literature"
        subtitle="AI-Based Peptic Ulcer Detection and Classification from Endoscopic Images Using Deep Learning — B.Tech CSE, C. V. Raman Global University." />

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="xl:col-span-2 space-y-3">
          <Accordion title="1 · Problem statement" open>
            <p>Peptic ulcer disease can lead to bleeding and perforation. Diagnosis relies on endoscopic inspection of hundreds of frames per procedure, which is slow and subject to inter-observer variation.</p>
            <p>We classify endoscopic images as <b>normal</b> or <b>abnormal</b> (peptic-ulcer-bearing mucosa) and test two questions: (1) can diverse ImageNet CNN backbones reach high binary accuracy with a small medical dataset, and (2) does fusing their probabilities beat any single model?</p>
          </Accordion>
          <Accordion title="2 · Research gap">
            <ul className="list-disc pl-5 space-y-1">
              <li>Most studies evaluate a single architecture; heterogeneous backbones are rarely compared under one controlled training setup.</li>
              <li>Simple, reproducible ensemble strategies (average vs. weighted vs. triple) are seldom compared on the same split.</li>
              <li>Medical datasets are small, so transfer learning with frozen backbones is attractive but its limits need to be documented honestly.</li>
            </ul>
          </Accordion>
          <Accordion title="3 · Methodology">
            <ul className="list-disc pl-5 space-y-1">
              <li><b>Data:</b> 1,997 images — train 1,397 (697 abnormal / 700 normal), validation 400, test 200; MD5 hash check shows zero exact duplicates across splits.</li>
              <li><b>Pre-processing:</b> resize 260×260, batch 32, seed 42; train-only augmentation: horizontal flip, rotation 5%, zoom 10%, contrast 10%.</li>
              <li><b>Backbones:</b> VGG16, ResNet50, DenseNet121, EfficientNetV2B2 — ImageNet weights, frozen.</li>
              <li><b>Head:</b> GAP → BatchNorm → Dropout 0.30 → Dense 256 ReLU → Dropout 0.25 → Dense 1 sigmoid; binary cross-entropy, Adam (LR 1e-3 … 2e-4), 5 epochs, EarlyStopping + ReduceLROnPlateau + best-val-loss checkpoint.</li>
              <li><b>Fusion:</b> simple average (ResNet50 + VGG16), weighted 0.7/0.3, and triple average (ResNet50 + VGG16 + EfficientNetV2B2); threshold 0.5.</li>
              <li><b>Metrics:</b> accuracy, precision, recall, F1 and confusion matrix with abnormal as the positive class.</li>
            </ul>
          </Accordion>
          <Accordion title="4 · Key findings (thesis)">
            <p>ResNet50 was the best single backbone (97.0% validation and test accuracy). DenseNet121 under-performed in the 5-epoch frozen regime (84.0%, 29 false negatives). The triple ensemble reached <b>98.0% accuracy, 98.98% precision, 97.0% recall, 97.98% F1</b> with only 3 false negatives and 1 false positive out of 200.</p>
          </Accordion>
          <Accordion title="5 · Limitations (stated honestly)">
            <ul className="list-disc pl-5 space-y-1">
              <li>Small dataset; no patient-level split or external validation.</li>
              <li>Binary task — no ulcer grading (Forrest / Sakita) and no lesion localisation.</li>
              <li>Backbones frozen, 5 epochs only.</li>
              <li>Ensemble strategies were compared on the test set, so the 98% is slightly optimistic.</li>
            </ul>
          </Accordion>
          <Accordion title="6 · Future work → what the deployed system already adds">
            <div className="grid sm:grid-cols-2 gap-3">
              {[
                ['Grad-CAM explanations', 'Implemented — analytic Grad-CAM for every member, ensemble-weighted overlay in the UI.', true],
                ['Deployment-oriented inference service', 'Implemented — FastAPI + ONNX Runtime service with a React dashboard.', true],
                ['Operating-point discussion', 'Implemented — adjustable decision threshold, ROC/AUC, sensitivity & specificity.', true],
                ['Safety for real-world inputs', 'Implemented — out-of-distribution gate rejects non-endoscopic images.', true],
                ['Multi-class ulcer subtypes', 'Planned — bleeding / perforated / erosive grading.', false],
                ['Fine-tuning & multi-centre validation', 'Planned — unfreeze top blocks, patient-level external test set.', false],
              ].map(([t, d, done]) => (
                <div key={t} className="glass rounded-lg p-3">
                  <p className="text-xs font-semibold text-slate-100 flex items-center gap-2">{done ? <CheckCircle2 size={13} className="text-emerald-400" /> : <Rocket size={13} className="text-amber-400" />}{t}</p>
                  <p className="text-[11px] text-slate-400 mt-1">{d}</p>
                </div>))}
            </div>
          </Accordion>
        </div>

        <div className="space-y-6">
          <Card title="Comparison with related work" icon={BookOpen}>
            <div className="space-y-3">
              {LITERATURE.map(l => (
                <div key={l.study} className={`text-xs border-b border-white/5 pb-2 ${l.study === 'This work' ? 'text-cyan-200' : ''}`}>
                  <p className="font-semibold text-slate-100">{l.study}</p>
                  <p className="text-slate-400">{l.approach}</p>
                  <p className="text-slate-300">{l.result}</p>
                </div>))}
            </div>
            <p className="text-[11px] text-slate-500 mt-3">Numbers across studies are not directly comparable (different datasets, classes and splits) — the comparison is qualitative.</p>
          </Card>
          <Card title="References" icon={FileText} right={<Badge>{REFERENCES.length}</Badge>}>
            <ol className="list-decimal pl-4 space-y-1.5 text-[11px] text-slate-400">{REFERENCES.map(r => <li key={r}>{r}</li>)}</ol>
          </Card>
        </div>
      </div>
    </>
  )
}
