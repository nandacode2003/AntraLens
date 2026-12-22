import { useEffect, useRef, useState } from 'react'
import { motion } from 'framer-motion'

export default function MetricCard({ icon: Icon, label, value, unit = '', color = 'cyan', subtitle }) {
  const [display, setDisplay] = useState(0)
  const isNum = typeof value === 'number'
  const ref = useRef(null)

  useEffect(() => {
    if (!isNum) return
    let start = 0
    const end = value
    const duration = 1200
    const step = 16
    const increment = (end / duration) * step
    const timer = setInterval(() => {
      start += increment
      if (start >= end) { setDisplay(end); clearInterval(timer) }
      else setDisplay(start)
    }, step)
    return () => clearInterval(timer)
  }, [value, isNum])

  const colors = {
    cyan:   { border: 'border-cyan-400/20',   icon: 'text-cyan-400',   bg: 'bg-cyan-400/10' },
    green:  { border: 'border-emerald-400/20', icon: 'text-emerald-400', bg: 'bg-emerald-400/10' },
    purple: { border: 'border-purple-400/20',  icon: 'text-purple-400',  bg: 'bg-purple-400/10' },
    yellow: { border: 'border-yellow-400/20',  icon: 'text-yellow-400',  bg: 'bg-yellow-400/10' },
    red:    { border: 'border-red-400/20',     icon: 'text-red-400',     bg: 'bg-red-400/10' },
  }
  const c = colors[color] || colors.cyan

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4 }}
      className={`glass rounded-2xl p-5 border ${c.border} hover:border-opacity-60 transition-all duration-300`}
    >
      <div className="flex items-start justify-between mb-3">
        <div className={`w-10 h-10 rounded-xl ${c.bg} flex items-center justify-center`}>
          <Icon size={18} className={c.icon} />
        </div>
      </div>
      <div className="text-2xl font-bold text-white mb-1">
        {isNum
          ? value < 1 && value > 0
            ? `${display.toFixed(4)}${unit}`          // raw fractions (0.0083 etc.)
            : value < 100
              ? `${display.toFixed(2)}${unit}`         // percentages like 9.09%
              : `${Math.round(display)}${unit}`        // whole numbers
          : `${value}${unit}`}
      </div>
      <div className="text-sm text-slate-400 font-medium">{label}</div>
      {subtitle && <div className="text-xs text-slate-500 mt-1">{subtitle}</div>}
    </motion.div>
  )
}
