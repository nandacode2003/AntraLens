import { motion } from 'framer-motion'
import { AlertTriangle, Loader2 } from 'lucide-react'

export function Card({ title, icon: Icon, right, children, className = '', delay = 0 }) {
  return (
    <motion.section
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay, duration: 0.25 }}
      className={`glass rounded-2xl p-5 ${className}`}
    >
      {(title || right) && (
        <div className="flex items-center justify-between mb-4 gap-3">
          {title && (
            <h3 className="text-white font-semibold text-sm flex items-center gap-2">
              {Icon && <Icon size={15} className="text-cyan-400" />} {title}
            </h3>
          )}
          {right}
        </div>
      )}
      {children}
    </motion.section>
  )
}

export function PageHeader({ eyebrow, title, subtitle, right }) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-4 mb-6">
      <div>
        {eyebrow && <p className="text-xs uppercase tracking-widest text-cyan-400 font-semibold mb-1">{eyebrow}</p>}
        <h1 className="text-2xl font-bold text-white">{title}</h1>
        {subtitle && <p className="text-slate-400 text-sm mt-1 max-w-3xl">{subtitle}</p>}
      </div>
      {right}
    </div>
  )
}

export function Stat({ label, value, hint, tone = 'cyan' }) {
  const tones = {
    cyan: 'text-cyan-300', green: 'text-emerald-300', red: 'text-rose-300', amber: 'text-amber-300', slate: 'text-slate-200',
  }
  return (
    <div className="glass rounded-xl p-4">
      <p className="text-[11px] uppercase tracking-wider text-slate-500">{label}</p>
      <p className={`text-2xl font-bold mt-1 ${tones[tone]}`}>{value}</p>
      {hint && <p className="text-xs text-slate-500 mt-1">{hint}</p>}
    </div>
  )
}

export function ErrorBox({ message }) {
  if (!message) return null
  return (
    <div className="flex gap-3 items-start rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-200">
      <AlertTriangle size={18} className="shrink-0 mt-0.5" />
      <span>{message}</span>
    </div>
  )
}

export function Loading({ label = 'Loading…' }) {
  return (
    <div className="flex items-center gap-2 text-slate-400 text-sm p-6">
      <Loader2 size={16} className="animate-spin text-cyan-400" /> {label}
    </div>
  )
}

export function Badge({ children, tone = 'slate' }) {
  const tones = {
    slate: 'bg-slate-500/15 text-slate-300 border-slate-500/30',
    cyan: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/30',
    green: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
    red: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
    amber: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
    violet: 'bg-violet-500/15 text-violet-300 border-violet-500/30',
  }
  return <span className={`inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded-full border ${tones[tone]}`}>{children}</span>
}

/** horizontal probability bar with a threshold marker */
export function ProbBar({ value, threshold = 0.5, muted = false }) {
  const color = value >= threshold ? 'from-rose-500 to-orange-400' : 'from-emerald-500 to-cyan-400'
  return (
    <div className="relative h-2.5 rounded-full bg-white/5 overflow-hidden">
      <motion.div
        initial={{ width: 0 }}
        animate={{ width: `${Math.max(1, value * 100)}%` }}
        transition={{ duration: 0.6, ease: 'easeOut' }}
        className={`h-full rounded-full bg-gradient-to-r ${color} ${muted ? 'opacity-40' : ''}`}
      />
      <div className="absolute top-[-3px] bottom-[-3px] w-0.5 bg-white/70" style={{ left: `${threshold * 100}%` }} />
    </div>
  )
}

export const LABEL_TONE = { abnormal: 'red', normal: 'green', 'non-endoscopic': 'violet' }
