import { useEffect, useState } from 'react'

export const names = { logreg: 'Logistic regression', hist_gbdt: 'Boosted trees' }
export type Model = keyof typeof names
export const other = (m: Model) => (m === 'logreg' ? 'hist_gbdt' : 'logreg')
export const fmt = (x: number) => x.toLocaleString('en-US')
export const pct = (v: number | null, d = 1) => (v === null ? '—' : (v * 100).toFixed(d) + '%')
export const shortDate = (v: string, year = false) =>
  new Date(v + 'T12:00:00').toLocaleDateString('en-US', {
    month: 'short',
    day: 'numeric',
    year: year ? 'numeric' : undefined,
  })
export function shifted(date: string, days: number) {
  const d = new Date(date + 'T00:00:00Z')
  d.setUTCDate(d.getUTCDate() + days)
  return d.toISOString().slice(0, 10)
}
const today = new Date()
const local = new Date(today.getTime() - today.getTimezoneOffset() * 60000)
  .toISOString()
  .slice(0, 10)
export type Settings = {
  ranker: Model
  start_date: string
  end_date: string
  daily_slots: number
  target: number
  threshold: number
  matched: boolean
  scheme: string
  length_band: string
  has_digits_in_host: string
}
export const initial: Settings = {
  ranker: 'logreg',
  start_date: local,
  end_date: shifted(local, 6),
  daily_slots: 100,
  target: 75,
  threshold: 0,
  matched: true,
  scheme: '',
  length_band: '',
  has_digits_in_host: '',
}
export function params(s: Settings) {
  const q = new URLSearchParams()
  for (const [k, v] of Object.entries(s)) if (v !== '') q.set(k, String(v))
  return q.toString()
}
type Summary = {
  selected_count: number
  eligible_count: number
  tp: number
  fp: number
  fn: number
  tn: number
  precision: { value: number | null }
  recall: { value: number | null }
  false_alarm_rate: { value: number | null }
  unselected_breakdown: { below_threshold_phishing: number; deferred_capacity_phishing: number }
}
export type Run = {
  run_id: string
  evidence_version: string
  cohort_rows: number
  cohort_phishing: number
  cohort_legitimate: number
  total_test_rows: number
  inclusive_days: number
  budget: number
}
type Goal = {
  status: 'reachable' | 'no_positives' | 'floor'
  required_hits: number
  eligible_hits: number
  minimum_reviews: number
  daily_slots: number
  worst_order_slots: number
  floor_limit: number
  tied_rows: number
  next_reviews: number
  next_hits: number
}
export type Plan = {
  scenario: { run: Run; models: Record<Model, Summary> }
  goals: Record<Model, Goal>
  plan_id: string
  target_percent: number
}
export type Pt = {
  rank_k: number
  recall: number | null
  phishing_captured: number
  legitimate_referred: number
}
export type Curves = { run: Run; models: Record<Model, Pt[]> }
export type Row = {
  rank: number
  row_id: string
  score: number
  other_model_score: number
  decision: string
  truth: string
  scheme: string
  url_length: number
  subdomain_count: number
  has_query: boolean
  path_depth: number
  has_digits_in_host: boolean
  host_kind: string
}
export type Queue = { rows: Row[]; total_matching: number; run: Run }
type Band = { value: number; low: number; high: number }
export type Study = {
  models: Record<
    Model,
    {
      test: { average_precision: number; brier_score: number; rows: number; phishing_count: number }
    }
  >
  matched: {
    rows: number
    domains: number
    positives: number
    negatives: number
    prevalence: number
    replicates: number
    valid_draws: number
    estimates: Record<Model, Band>
    paired_delta: Band
  }
}
export type Evidence = {
  study: Study
  splits: {
    total_rows: number
    total_unique_groups: number
    pairwise_group_overlap: Record<string, number>
    splits: Record<
      string,
      { rows: number; unique_registrable_groups: number; phishing_count: number }
    >
  }
  eda: { row_quality: { raw_rows: number; dropped_duplicate_url_rows: number } }
}
export async function json<T>(url: string, signal: AbortSignal): Promise<T> {
  const res = await fetch(url, { signal })
  if (!res.ok)
    throw Error(
      res.status === 422
        ? 'The service rejected these settings. Check the date range and review limit.'
        : 'The analysis service is unavailable. Check the local server and try again.',
    )
  return res.json()
}
export function useData<T>(key: string, load: (s: AbortSignal) => Promise<T>) {
  const [data, set] = useState<{ key: string; result?: T; error?: string }>({ key: '' })
  const [attempt, retry] = useState(0)
  useEffect(() => {
    const ctrl = new AbortController()
    const timer = setTimeout(
      () =>
        load(ctrl.signal)
          .then((result) => {
            if (!ctrl.signal.aborted) set({ key, result })
          })
          .catch((e) => {
            if (!ctrl.signal.aborted)
              set({ key, error: e.message || 'Could not load the analysis.' })
          }),
      80,
    )
    return () => {
      clearTimeout(timer)
      ctrl.abort()
    }
  }, [key, attempt])
  return {
    result: data.result,
    error: data.key === key ? data.error : undefined,
    loading: key !== data.key,
    retry: () => {
      set({ key: '' })
      retry((t) => t + 1)
    },
  }
}
export async function loadPlan(q: string, s: AbortSignal) {
  const [plan, curves] = await Promise.all([
    json<Plan>('/api/plan?' + q, s),
    json<Curves>('/api/scenario/curve?points=220&' + q, s),
  ])
  if (plan.scenario.run.run_id !== curves.run.run_id)
    throw Error('The evidence changed during this request. Please retry.')
  return { plan, curves }
}
