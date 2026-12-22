import { useEffect, useState } from 'react'
import { BrowserRouter, Routes, Route, NavLink, useLocation } from 'react-router-dom'
import { motion, AnimatePresence } from 'framer-motion'
import { Microscope, GitBranch, BarChart2, BookOpen, Info, Activity, ChevronRight } from 'lucide-react'
import ClinicalDashboard from './pages/ClinicalDashboard'
import AIPipeline from './pages/AIPipeline'
import ModelPerformance from './pages/ModelPerformance'
import Research from './pages/Research'
import About from './pages/About'
import { getHealth } from './api'

const NAV = [
  { to: '/', icon: Microscope, label: 'Analyze Image' },
  { to: '/pipeline', icon: GitBranch, label: 'AI Pipeline' },
  { to: '/performance', icon: BarChart2, label: 'Model Performance' },
  { to: '/research', icon: BookOpen, label: 'Research & Thesis' },
  { to: '/about', icon: Info, label: 'About Project' },
]

function BackendStatus() {
  const [h, setH] = useState(null)
  const [down, setDown] = useState(false)
  useEffect(() => {
    let alive = true
    const poll = () => getHealth().then(d => { if (alive) { setH(d); setDown(false) } }).catch(() => alive && setDown(true))
    poll()
    const id = setInterval(poll, 10_000)
    return () => { alive = false; clearInterval(id) }
  }, [])
  const ok = h?.status === 'ok' && !down
  return (
    <div className="mt-3 text-xs">
      <div className="flex items-center gap-2">
        <span className={`w-2 h-2 rounded-full ${ok ? 'bg-emerald-400 animate-pulse' : down ? 'bg-rose-400' : 'bg-amber-400'}`} />
        <span className="text-slate-300">{down ? 'API offline' : ok ? `${h.models_loaded.length} models online` : 'Connecting…'}</span>
      </div>
      {ok && <p className="text-slate-500 mt-1 pl-4">{h.runtime}</p>}
    </div>
  )
}

function Sidebar() {
  return (
    <aside className="glass-strong fixed left-0 top-0 h-screen w-64 flex flex-col z-50">
      <div className="p-6 border-b border-cyan-400/10">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-cyan-400 to-blue-600 flex items-center justify-center glow-cyan">
            <Activity size={20} className="text-white" />
          </div>
          <div>
            <p className="text-[10px] text-cyan-400 font-semibold tracking-widest uppercase">Endoscopy AI</p>
            <p className="text-white font-bold text-sm leading-tight">AntraLens</p>
          </div>
        </div>
        <BackendStatus />
      </div>
      <nav className="flex-1 p-4 space-y-1">
        {NAV.map(({ to, icon: Icon, label }) => (
          <NavLink key={to} to={to} end={to === '/'}
            className={({ isActive }) => `flex items-center gap-3 px-4 py-3 rounded-xl text-sm font-medium transition-all group ${isActive
              ? 'bg-cyan-400/10 text-cyan-300 border border-cyan-400/30' : 'text-slate-400 hover:text-slate-200 hover:bg-white/5 border border-transparent'}`}>
            {({ isActive }) => (<>
              <Icon size={18} className={isActive ? 'text-cyan-400' : 'text-slate-500 group-hover:text-slate-300'} />
              <span className="flex-1">{label}</span>
              {isActive && <ChevronRight size={14} className="text-cyan-400" />}
            </>)}
          </NavLink>
        ))}
      </nav>
      <div className="p-4 border-t border-cyan-400/10">
        <div className="glass rounded-xl p-3 text-xs space-y-0.5">
          <p className="text-slate-300 font-medium">B.Tech Major Project · CSE</p>
          <p className="text-slate-500">C. V. Raman Global University</p>
          <p className="text-slate-500">Guide: Dr. Sukant Kishoro Bisoy</p>
        </div>
        <p className="text-[10px] text-slate-600 mt-3 leading-snug">Research prototype — not a medical device. Not for clinical diagnosis.</p>
      </div>
    </aside>
  )
}

function Page({ children }) {
  const location = useLocation()
  return (
    <AnimatePresence mode="wait">
      <motion.div key={location.pathname} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, y: -10 }} transition={{ duration: 0.2 }} className="min-h-screen p-8">
        {children}
      </motion.div>
    </AnimatePresence>
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <div className="flex min-h-screen" style={{ background: '#020817' }}>
        <Sidebar />
        <main className="ml-64 flex-1 min-w-0">
          <Routes>
            <Route path="/" element={<Page><ClinicalDashboard /></Page>} />
            <Route path="/pipeline" element={<Page><AIPipeline /></Page>} />
            <Route path="/performance" element={<Page><ModelPerformance /></Page>} />
            <Route path="/research" element={<Page><Research /></Page>} />
            <Route path="/about" element={<Page><About /></Page>} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  )
}
