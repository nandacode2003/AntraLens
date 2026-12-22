/**
 * WorkflowAnimation.jsx
 * ---------------------
 * Animated inference pipeline visualisation.
 *
 * - Stage names dynamically reflect the selected backbone (fetched from /pipeline-stages).
 * - The animation is a pipeline VISUALISATION — a controlled 4-6 s sequence so
 *   evaluators can see each step. It does NOT represent per-stage timing.
 * - Actual inference time comes from the backend response, shown separately.
 * - Fires onComplete() when the animation finishes; the parent then calls /predict.
 */

import { useEffect, useState, useRef } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { CheckCircle, Loader, Circle } from 'lucide-react'
import { getPipelineStages } from '../api'

// Fallback stages used only if the backend is unreachable at start.
// These are accurate descriptions — not fake data.
const FALLBACK_STAGES = [
  { id: 1,  name: 'Image Received',            desc: 'Uploaded image received by the FastAPI backend.' },
  { id: 2,  name: 'Image Validation',           desc: 'File type checked. Image decoded via OpenCV.' },
  { id: 3,  name: 'Image Resize → 224×224',     desc: 'Image rescaled to the fixed CenterNet input size.' },
  { id: 4,  name: 'Image Normalisation',        desc: 'ImageNet mean/std normalisation applied.' },
  { id: 5,  name: 'Loading Backbone',           desc: 'CenterNet model graph initialised.' },
  { id: 6,  name: 'Loading Checkpoint',         desc: 'Trained weights loaded from Results/.' },
  { id: 7,  name: 'Feature Extraction',         desc: 'Input tensor passed through backbone.' },
  { id: 8,  name: 'Multi-scale Upsampling',     desc: '3× transposed-conv + AdaptiveAvgPool → 56×56.' },
  { id: 9,  name: 'CenterNet Heatmap Prediction','desc': '(3×56×56) heatmap — one peak per object centre.' },
  { id: 10, name: 'Width & Height Regression',  desc: 'WH head predicts box dimensions.' },
  { id: 11, name: 'Offset Prediction',          desc: 'Sub-pixel correction for output stride 4.' },
  { id: 12, name: 'Bounding Box Decoding',      desc: 'Reconstruct (x1,y1,x2,y2) from peaks + offsets.' },
  { id: 13, name: 'Confidence Filtering',       desc: 'Peaks below threshold discarded.' },
  { id: 14, name: 'Non-Maximum Suppression',    desc: 'IoU-NMS removes duplicate detections.' },
  { id: 15, name: 'Rendering Detection',        desc: 'Boxes drawn onto image; base64 JPEG returned.' },
]

// Interval between stages (ms). Total ≈ 15 × 300 = 4.5 s — evaluation-friendly.
const STAGE_INTERVAL_MS = 300

export default function WorkflowAnimation({ running, backbone = 'resnet18', onComplete }) {
  const [stages,  setStages]  = useState(FALLBACK_STAGES)
  const [current, setCurrent] = useState(-1)
  const [done,    setDone]    = useState([])
  const [tooltip, setTooltip] = useState(null)
  const intervalRef = useRef(null)

  // Fetch backbone-specific stage names from the backend
  useEffect(() => {
    getPipelineStages(backbone)
      .then(data => { if (data?.stages?.length) setStages(data.stages) })
      .catch(() => { /* keep fallback */ })
  }, [backbone])

  // Run animation when `running` becomes true
  useEffect(() => {
    if (!running) {
      setCurrent(-1)
      setDone([])
      clearInterval(intervalRef.current)
      return
    }

    let idx = 0
    setCurrent(0)
    setDone([])

    intervalRef.current = setInterval(() => {
      setDone(prev => [...prev, idx])
      idx++
      if (idx >= stages.length) {
        clearInterval(intervalRef.current)
        setCurrent(-1)
        setTimeout(() => onComplete?.(), 300)
      } else {
        setCurrent(idx)
      }
    }, STAGE_INTERVAL_MS)

    return () => clearInterval(intervalRef.current)
  }, [running, stages.length])   // re-run if stages change while animation starts

  const progress = stages.length > 0 ? (done.length / stages.length) * 100 : 0

  return (
    <div className="flex flex-col h-full">

      {/* Header */}
      <div className="mb-3">
        <p className="text-xs text-slate-400 font-medium mb-1">Pipeline Visualisation</p>
        <p className="text-xs text-slate-600 leading-relaxed">
          This animation illustrates each processing step. Actual inference time is
          measured by the backend and shown in the results panel.
        </p>
      </div>

      {/* Progress bar */}
      <div className="mb-4">
        <div className="flex justify-between text-xs text-slate-400 mb-1">
          <span>AI Inference Pipeline</span>
          <span>{Math.round(progress)}%</span>
        </div>
        <div className="h-1.5 bg-slate-800 rounded-full overflow-hidden">
          <motion.div
            className="h-full bg-gradient-to-r from-cyan-500 to-blue-500 rounded-full"
            animate={{ width: `${progress}%` }}
            transition={{ duration: 0.3 }}
          />
        </div>
      </div>

      {/* Stage list */}
      <div className="flex-1 overflow-y-auto space-y-1 pr-1">
        {stages.map((stage, i) => {
          const isDone    = done.includes(i)
          const isActive  = current === i
          const isPending = !isDone && !isActive

          return (
            <div key={stage.id}>
              <motion.div
                initial={{ opacity: 0.4 }}
                animate={{ opacity: isPending ? 0.4 : 1 }}
                className={`flex items-center gap-3 px-3 py-2 rounded-lg cursor-pointer transition-all duration-200
                  ${isActive  ? 'bg-cyan-400/10 border border-cyan-400/30' : ''}
                  ${isDone    ? 'bg-emerald-400/5' : ''}
                  ${isPending ? '' : 'hover:bg-white/5'}`}
                onClick={() => setTooltip(tooltip === i ? null : i)}
              >
                {/* Status icon */}
                <div className="w-5 h-5 flex-shrink-0 flex items-center justify-center">
                  {isDone   && <CheckCircle size={16} className="text-emerald-400" />}
                  {isActive && (
                    <motion.div animate={{ rotate: 360 }} transition={{ repeat: Infinity, duration: 1, ease: 'linear' }}>
                      <Loader size={16} className="text-cyan-400" />
                    </motion.div>
                  )}
                  {isPending && <Circle size={14} className="text-slate-600" />}
                </div>

                {/* Stage label */}
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-2">
                    <span className={`text-xs font-mono ${isDone ? 'text-emerald-400' : isActive ? 'text-cyan-300' : 'text-slate-600'}`}>
                      {String(stage.id).padStart(2, '0')}
                    </span>
                    <span className={`text-xs font-medium truncate ${isDone ? 'text-slate-300' : isActive ? 'text-white' : 'text-slate-500'}`}>
                      {stage.name}
                    </span>
                  </div>
                </div>

                {isActive && (
                  <motion.div
                    className="w-1.5 h-1.5 rounded-full bg-cyan-400 flex-shrink-0"
                    animate={{ opacity: [1, 0, 1] }}
                    transition={{ repeat: Infinity, duration: 0.8 }}
                  />
                )}
              </motion.div>

              {/* Expandable description */}
              <AnimatePresence>
                {tooltip === i && (
                  <motion.div
                    initial={{ opacity: 0, height: 0 }}
                    animate={{ opacity: 1, height: 'auto' }}
                    exit={{ opacity: 0, height: 0 }}
                    className="mx-3 mb-1 px-3 py-2 bg-slate-800/80 rounded-lg border border-slate-700/50"
                  >
                    <p className="text-xs text-slate-300 leading-relaxed">{stage.desc}</p>
                  </motion.div>
                )}
              </AnimatePresence>

              {/* Connector */}
              {i < stages.length - 1 && (
                <div className="ml-5 w-px h-1 bg-slate-700/50" />
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}
