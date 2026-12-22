/**
 * api.js — single place where the dashboard talks to the FastAPI service.
 *
 * Every number rendered in the UI comes from these calls. Nothing is mocked:
 * if the backend is down, pages show an explicit error instead of fake data.
 */
import axios from 'axios'

// Vite proxies /api → http://localhost:8000 (see vite.config.js)
const BASE = import.meta.env.VITE_API_BASE_URL ?? '/api'
const client = axios.create({ baseURL: BASE, timeout: 120_000 })

export const getHealth = () => client.get('/health').then(r => r.data)
export const getModelInfo = () => client.get('/model-info').then(r => r.data)
export const getMetrics = () => client.get('/metrics').then(r => r.data)
export const getSamples = () => client.get('/samples').then(r => r.data)
export const getPipelineStages = () => client.get('/pipeline-stages').then(r => r.data)
export const sampleURL = (file) => `${BASE}/samples/${encodeURIComponent(file)}`

/**
 * POST /predict
 * @param {File} file
 * @param {{strategy?: string, threshold?: number, explain?: boolean, enforceOod?: boolean}} opts
 */
export const predict = (file, { strategy = 'triple', threshold = 0.5, explain = true, enforceOod = true } = {}) => {
  const form = new FormData()
  form.append('file', file)
  form.append('strategy', strategy)
  form.append('threshold', String(threshold))
  form.append('explain', String(explain))
  form.append('enforce_ood', String(enforceOod))
  return client.post('/predict', form).then(r => r.data)
}

export const extractError = (err) => {
  if (!err.response) return import.meta.env.DEV
    ? 'Backend unreachable — start the API with `uvicorn main:app --port 8000` inside dashboard-api/.'
    : 'The analysis server is waking up (free hosting sleeps when idle). Wait about a minute and try again.'
  const d = err.response.data?.detail
  if (typeof d === 'object' && d?.message) return d.message
  if (typeof d === 'string') return d
  return `Server error ${err.response.status}`
}

// last analysis is shared with the Pipeline page (real per-stage timings)
export const rememberLastRun = (result) => {
  try { sessionStorage.setItem('pud:lastRun', JSON.stringify({ timings: result.timings, total_ms: result.total_ms, file: result.filename, verdict: result.verdict })) } catch { /* storage unavailable */ }
}
export const recallLastRun = () => {
  try { return JSON.parse(sessionStorage.getItem('pud:lastRun') || 'null') } catch { return null }
}

export const pct = (v, d = 1) => (v == null ? '—' : `${(v * 100).toFixed(d)}%`)
