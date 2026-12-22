import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { CheckCircle, XCircle, Info, X } from 'lucide-react'

const ICONS = {
  success: <CheckCircle size={18} className="text-emerald-400" />,
  error:   <XCircle size={18} className="text-red-400" />,
  info:    <Info size={18} className="text-cyan-400" />,
}

export function Toast({ toasts, remove }) {
  return (
    <div className="fixed bottom-6 right-6 z-[100] flex flex-col gap-2">
      <AnimatePresence>
        {toasts.map(t => (
          <motion.div
            key={t.id}
            initial={{ opacity: 0, x: 60 }}
            animate={{ opacity: 1, x: 0 }}
            exit={{ opacity: 0, x: 60 }}
            className="glass-strong rounded-xl px-4 py-3 flex items-center gap-3 min-w-72 shadow-xl"
          >
            {ICONS[t.type] || ICONS.info}
            <span className="text-sm text-slate-200 flex-1">{t.message}</span>
            <button onClick={() => remove(t.id)} className="text-slate-500 hover:text-slate-300">
              <X size={14} />
            </button>
          </motion.div>
        ))}
      </AnimatePresence>
    </div>
  )
}

let _id = 0
export function useToast() {
  const [toasts, setToasts] = useState([])
  const add = (message, type = 'info', duration = 3500) => {
    const id = ++_id
    setToasts(p => [...p, { id, message, type }])
    setTimeout(() => setToasts(p => p.filter(t => t.id !== id)), duration)
  }
  const remove = id => setToasts(p => p.filter(t => t.id !== id))
  return { toasts, add, remove }
}
