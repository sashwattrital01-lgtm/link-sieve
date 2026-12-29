import React, { useState, useEffect, useRef } from 'react'
import { createRoot } from 'react-dom/client'
import {
  LayoutDashboard,
  ListOrdered,
  ChartNoAxesCombined,
  Sun,
  Moon,
  ShieldCheck,
  ScanLine,
  CircleAlert,
  CalendarDays,
  ChevronDown,
  Download,
  FileText,
  FileSpreadsheet,
  SlidersHorizontal,
  RotateCcw,
  X,
  ArrowUpRight,
  ArrowDownRight,
  Layers,
  Info,
  Target as TargetIcon,
  Minus,
  Plus,
  CircleHelp,
} from 'lucide-react'
import '@fontsource-variable/inter'
import './style.css'
import './mobile.css'
import {
  initial,
  fmt,
  names,
  other,
  pct,
  params,
  shifted,
  shortDate,
  useData,
  loadPlan,
  type Settings,
  type Model,
  type Plan,
} from './api'
import { Capture, Target } from './Chart'
import { Review, Audit, Failed, Loading } from './Details'

type Change = (patch: Partial<Settings>) => void
const pages = ['Planner', 'Review queue', 'Model audit']
const symbols = [LayoutDashboard, ListOrdered, ChartNoAxesCombined]
const choices = {
  length_band: [
    ['', 'Any length'],
    ['short', 'Under 30 characters'],
    ['medium', '30–59 characters'],
    ['long', '60–99 characters'],
    ['very_long', '100+ characters'],
  ],
  scheme: [
    ['', 'Any protocol'],
    ['https', 'HTTPS'],
    ['http', 'HTTP'],
  ],
  has_digits_in_host: [
    ['', 'Either'],
    ['true', 'With digits'],
    ['false', 'Without digits'],
  ],
}
function Dialog({
  kind,
  close,
  s,
  change,
}: {
  kind: string
  close: () => void
  s: Settings
  change: Change
}) {
  const ref = useRef<HTMLDialogElement>(null)
  const [draft, update] = useState(s)
  const days =
    1 + Math.round((Date.parse(draft.end_date) - Date.parse(draft.start_date)) / 86400000)
  useEffect(() => {
    const d = ref.current!
    d.showModal()
    return () => d.close()
  }, [])
  const field = (k: keyof typeof choices, title: string) => (
    <label>
      {title}
      <select value={draft[k]} onChange={(e) => update({ ...draft, [k]: e.target.value })}>
        {choices[k].map(([v, l]) => (
          <option key={v} value={v}>
            {l}
          </option>
        ))}
      </select>
    </label>
  )
  return (
    <dialog
      ref={ref}
      onCancel={close}
      aria-label={kind}
      onClick={(e) => {
        if (e.target === ref.current) close()
      }}
    >
      <div className="dialog">
        <div className="row">
          <h2>{kind}</h2>
          <button className="icon" onClick={close} aria-label="Close">
            <X />
          </button>
        </div>
        {kind === 'How it works' ? (
          <>
            <h3>1 · Choose a test group</h3>
            <p>
              Matched homepages share the HTTPS, www and root-path structure seen in the legitimate
              examples. All links includes the entire held-out benchmark.
            </p>
            <h3>2 · Set the review budget</h3>
            <p>
              Days × daily slots determines how far to read down the ranked list. The date range
              describes staffing. No source timestamps are available.
            </p>
            <h3>3 · Compare outcomes</h3>
            <p>
              Both models use the same group, budget and score floor. The chart follows both
              rankings before the floor. Its marker shows how many links were selected by your
              model.
            </p>
            <p>
              The target calculator finds the first rank that reaches the requested share of known
              phishing. It uses historical labels and cannot guarantee future detection.
            </p>
            <button className="primary" onClick={close}>
              Got it
            </button>
          </>
        ) : (
          <form
            onSubmit={(e) => {
              e.preventDefault()
              change(draft)
              close()
            }}
          >
            {kind === 'Planning dates' ? (
              <>
                <p>
                  The dates set staffing capacity on a fixed test set. Each calendar day counts
                  once.
                </p>
                <div className="dategrid">
                  {(['start_date', 'end_date'] as const).map((k, i) => (
                    <label key={k}>
                      {i ? 'End date' : 'Start date'}
                      <input
                        required
                        type="date"
                        min="1900-01-01"
                        max="2100-12-31"
                        value={draft[k]}
                        onChange={(e) => update({ ...draft, [k]: e.target.value })}
                      />
                    </label>
                  ))}
                </div>
                <label className="row" htmlFor="days">
                  Staffing horizon <b>{days >= 1 ? days + ' days' : 'Invalid dates'}</b>
                </label>
                <input
                  id="days"
                  type="range"
                  min={1}
                  max={90}
                  value={Math.min(90, days || 1)}
                  disabled={!draft.start_date}
                  onChange={(e) =>
                    update({ ...draft, end_date: shifted(draft.start_date, +e.target.value - 1) })
                  }
                />
                <p>
                  {days >= 1 && days <= 3660
                    ? fmt(days * draft.daily_slots) + ' total review slots'
                    : 'Choose an inclusive range of 1 to 3,660 days.'}
                </p>
              </>
            ) : (
              <>
                <label>
                  Test group
                  <select
                    value={draft.matched ? 'matched' : 'all'}
                    onChange={(e) =>
                      update({ ...draft, matched: e.target.value === 'matched', scheme: '' })
                    }
                  >
                    <option value="matched">Matched homepages</option>
                    <option value="all">All test links</option>
                  </select>
                </label>
                <p>
                  {draft.matched
                    ? 'HTTPS homepages with a www prefix and no query, fragment or explicit port.'
                    : 'All held-out links, including those with distinctive collection patterns.'}
                </p>
                {!draft.matched && field('scheme', 'Protocol')}
                {field('length_band', 'URL length')}
                {field('has_digits_in_host', 'Host name')}
              </>
            )}
            <div className="row">
              <button
                type="button"
                onClick={() =>
                  update(
                    kind === 'Planning dates'
                      ? { ...draft, start_date: initial.start_date, end_date: initial.end_date }
                      : {
                          ...draft,
                          matched: true,
                          scheme: '',
                          length_band: '',
                          has_digits_in_host: '',
                        },
                  )
                }
              >
                Reset
              </button>
              <button className="primary" disabled={!(days >= 1 && days <= 3660)}>
                Apply changes
              </button>
            </div>
          </form>
        )}
      </div>
    </dialog>
  )
}
function NumberBox({
  v,
  min,
  max,
  label,
  onValue,
}: {
  v: number
  min: number
  max: number
  label: string
  onValue: (n: number) => void
}) {
  const [draft, set] = useState(String(v))
  useEffect(() => set(String(v)), [v])
  const commit = () => {
    const n = Number(draft)
    if (!draft.trim() || !Number.isFinite(n)) {
      set(String(v))
      return
    }
    const fixed = Math.max(min, Math.min(max, max === 1 ? +n.toFixed(6) : Math.round(n)))
    onValue(fixed)
    set(String(fixed))
  }
  return (
    <input
      className="num"
      aria-label={label}
      type="number"
      min={min}
      max={max}
      step={max === 1 ? 0.001 : 1}
      value={draft}
      onChange={(e) => set(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === 'Enter') e.currentTarget.blur()
      }}
    />
  )
}
function Controls({ s, change, plan }: { s: Settings; change: Change; plan: Plan }) {
  const days = plan.scenario.run.inclusive_days
  const limit = Math.max(200, Math.ceil(plan.scenario.run.cohort_rows / days))
  const scale = Math.max(1, Math.ceil(Math.sqrt(Math.max(s.daily_slots, limit))))
  return (
    <section className="panel controls">
      <div className="row">
        <h2>Review settings</h2>
        <button className="reset" onClick={() => change(initial)}>
          <RotateCcw size={14} /> Reset
        </button>
      </div>
      <div className="row">
        <label htmlFor="capacity">Reviews per day</label>
        <div className="stepper">
          <button
            aria-label="Decrease daily slots"
            disabled={s.daily_slots === 1}
            onClick={() => change({ daily_slots: Math.max(1, s.daily_slots - 10) })}
          >
            <Minus />
          </button>
          <NumberBox
            label="Daily slots"
            min={1}
            max={100000}
            v={s.daily_slots}
            onValue={(daily_slots) => change({ daily_slots })}
          />
          <button
            aria-label="Increase daily slots"
            disabled={s.daily_slots === 100000}
            onClick={() => change({ daily_slots: Math.min(100000, s.daily_slots + 10) })}
          >
            <Plus />
          </button>
        </div>
      </div>
      <input
        id="capacity"
        aria-valuetext={fmt(s.daily_slots) + ' reviews per day'}
        style={{ '--fill': (100 * Math.sqrt(s.daily_slots)) / scale + '%' } as React.CSSProperties}
        type="range"
        min={1}
        max={scale}
        step=".01"
        value={Math.sqrt(s.daily_slots)}
        onKeyDown={(e) => {
          if (e.key.startsWith('Arrow')) {
            e.preventDefault()
            change({
              daily_slots: Math.min(
                100000,
                Math.max(1, s.daily_slots + (['ArrowLeft', 'ArrowDown'].includes(e.key) ? -1 : 1)),
              ),
            })
          }
        }}
        onChange={(e) =>
          change({ daily_slots: Math.min(100000, Math.round((+e.target.value) ** 2)) })
        }
      />
      <div className="sub">
        {days} {days === 1 ? 'day' : 'days'} × {fmt(s.daily_slots)} ={' '}
        <b>{fmt(plan.scenario.run.budget)} slots</b>
      </div>
      <div className="row field">
        <label htmlFor="model">Ranking model</label>
        <select
          value={s.ranker}
          id="model"
          onChange={(e) => change({ ranker: e.target.value as Model })}
        >
          {Object.entries(names).map(([v, l]) => (
            <option value={v} key={v}>
              {l}
            </option>
          ))}
        </select>
      </div>
      <div className="row field">
        <label>
          Minimum score{' '}
          <span title="Only links with a model score at or above this value qualify for review.">
            <Info size={13} />
          </span>
        </label>
        <NumberBox
          label="Minimum score"
          min={0}
          max={1}
          v={s.threshold}
          onValue={(threshold) => change({ threshold })}
        />
      </div>
      <Target {...{ s, plan, change }} />
    </section>
  )
}
function Kpis({ s, plan }: { s: Settings; plan: Plan }) {
  const { run, models } = plan.scenario,
    me = models[s.ranker],
    alt = models[other(s.ranker)]
  const items = [
    {
      name: 'Phishing caught',
      n: fmt(me.tp),
      d: me.tp - alt.tp,
      icon: ShieldCheck,
      sub: 'of ' + fmt(run.cohort_phishing) + ' phishing links',
    },
    {
      name: 'Capture rate',
      n: pct(me.recall.value),
      d: me.recall.value === null ? null : 100 * (me.recall.value - (alt.recall.value ?? 0)),
      icon: TargetIcon,
      sub: fmt(me.fn) + ' missed',
      rate: true,
    },
    {
      name: 'False alarms',
      n: fmt(me.fp),
      d: me.fp - alt.fp,
      icon: CircleAlert,
      sub: 'legitimate referrals',
      inverse: true,
    },
    {
      name: 'Review precision',
      n: pct(me.precision.value),
      d:
        me.precision.value === null || alt.precision.value === null
          ? null
          : 100 * (me.precision.value - alt.precision.value),
      icon: ScanLine,
      sub: fmt(me.selected_count) + ' links selected',
      rate: true,
    },
  ]
  return (
    <div className="kpis">
      {items.map(({ name, n, d, icon: Icon, sub, inverse, rate }) => {
        const value = d === null ? 0 : Number(d.toFixed(rate ? 1 : 0))
        return (
          <div className="panel" key={name}>
            <div className="row">
              <span>{name}</span>
              <Icon size={19} />
            </div>
            <div className="figure">
              <strong>{n}</strong>
              {d !== null && (
                <small
                  title={'Compared with ' + names[other(s.ranker)]}
                  className={
                    !value ? 'neutral' : (inverse ? value < 0 : value > 0) ? 'good' : 'bad'
                  }
                >
                  {value > 0 ? <ArrowUpRight /> : value < 0 ? <ArrowDownRight /> : <Minus />}
                  {Math.abs(value)}
                  {rate ? ' pp' : ''}
                </small>
              )}
            </div>
            <div className="sub">{sub}</div>
          </div>
        )
      })}
    </div>
  )
}
function App() {
  const [light, theme] = useState(() => localStorage.getItem('theme') === 'light')
  const [page, navigate] = useState(0),
    [dialog, setDialog] = useState(''),
    [exporting, exportMenu] = useState(false)
  const [s, set] = useState(initial)
  const change: Change = (p) => set((prev) => ({ ...prev, ...p }))
  const q = params(s),
    { result, error, loading, retry } = useData(q, (signal) => loadPlan(q, signal))
  const { plan, curves } = result || {},
    run = plan?.scenario.run
  const download = useRef<HTMLDivElement>(null)
  const [notice, alert] = useState('')
  const [busy, wait] = useState(false)
  function go(i: number) {
    navigate(i)
    window.scrollTo(0, 0)
  }
  useEffect(() => {
    document.documentElement.dataset.theme = light ? 'light' : 'dark'
    localStorage.setItem('theme', light ? 'light' : 'dark')
  }, [light])
  useEffect(() => {
    const hide = (e: Event) => {
      if (!download.current?.contains(e.target as Node)) exportMenu(false)
    }
    const esc = (e: KeyboardEvent) => {
      if (e.key === 'Escape') exportMenu(false)
    }
    document.addEventListener('pointerdown', hide)
    document.addEventListener('keydown', esc)
    return () => {
      document.removeEventListener('pointerdown', hide)
      document.removeEventListener('keydown', esc)
    }
  }, [])
  async function file(pdf: boolean) {
    exportMenu(false)
    wait(true)
    alert('')
    try {
      const response = await fetch((pdf ? '/api/report.pdf?' : '/api/scenario/export.csv?') + q)
      if (!response.ok || response.headers.get('X-Run-Id') !== run?.run_id) throw Error()
      const a = document.createElement('a'),
        url = URL.createObjectURL(await response.blob())
      a.download = 'linksieve-' + run!.run_id + (pdf ? '.pdf' : '.csv')
      a.href = url
      a.click()
      setTimeout(() => URL.revokeObjectURL(url), 15000)
    } catch {
      alert('Export unavailable. Reload the evidence and try again.')
    } finally {
      wait(false)
    }
  }
  const count = [s.length_band, s.scheme, s.has_digits_in_host].filter(Boolean).length
  return (
    <>
      <header>
        <div className="shell top">
          <button className="brand" onClick={() => go(0)}>
            <img src="/mark.svg" alt="" />
            LinkSieve
          </button>
          <nav>
            {pages.map((p, i) => {
              const Icon = symbols[i]
              return (
                <button
                  key={p}
                  aria-current={i === page ? 'page' : undefined}
                  onClick={() => go(i)}
                >
                  <Icon size={17} />
                  {p}
                </button>
              )
            })}
          </nav>
          <div className="utilities">
            <button onClick={() => setDialog('How it works')} aria-label="How it works">
              <CircleHelp size={17} />
              <span>How it works</span>
            </button>
            <button
              className="icon"
              aria-label={'Use ' + (light ? 'dark' : 'light') + ' mode'}
              onClick={() => theme(!light)}
            >
              {light ? <Moon /> : <Sun />}
            </button>
          </div>
        </div>
      </header>
      <main className="shell">
        <div className="heading row">
          <div>
            <h1>{['Review planner', 'Review queue', 'Model audit'][page]}</h1>
            {page === 2 ? (
              <p>Independent checks on the held-out benchmark</p>
            ) : (
              <p>
                {run && !loading && !error
                  ? fmt(run.cohort_rows) +
                    ' links · ' +
                    fmt(run.cohort_phishing) +
                    ' phishing · ' +
                    (s.matched ? 'Matched homepages' : 'All test links')
                  : 'Phishing review · UCI benchmark'}
              </p>
            )}
          </div>
          {page !== 2 && (
            <div className="tools">
              <button onClick={() => setDialog('Planning dates')}>
                <CalendarDays />
                {shortDate(
                  s.start_date,
                  s.start_date.slice(0, 4) !== s.end_date.slice(0, 4),
                )} – {shortDate(s.end_date, true)}
                <ChevronDown />
              </button>
              <button onClick={() => setDialog('Cohort filters')}>
                <SlidersHorizontal /> Filters{count ? ' (' + count + ')' : ''}
              </button>
              <div ref={download} className="exports">
                <button
                  className="primary"
                  disabled={loading || !!error || busy || !run?.cohort_rows}
                  onClick={() => exportMenu(!exporting)}
                  aria-expanded={exporting}
                >
                  <Download />
                  {busy ? 'Saving…' : 'Export'}
                  <ChevronDown />
                </button>
                {exporting && (
                  <div className="menu">
                    <button onClick={() => file(true)}>
                      <FileText />
                      PDF brief
                    </button>
                    <button onClick={() => file(false)}>
                      <FileSpreadsheet />
                      Queue CSV
                    </button>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
        {notice && (
          <Failed
            error={notice}
            retry={() => {
              alert('')
              retry()
            }}
          />
        )}
        {page === 2 ? (
          <Audit
            explore={() => {
              change(initial)
              go(0)
            }}
          />
        ) : error ? (
          <Failed {...{ error, retry }} />
        ) : !plan || !run || !curves ? (
          <Loading />
        ) : (
          <div className={loading ? 'pending' : ''} aria-busy={loading}>
            {loading && (
              <div className="updating" role="status">
                Updating evidence…
              </div>
            )}
            {!run.cohort_rows ? (
              <div className="empty panel">
                <Layers />
                <h2>No matching links</h2>
                <p>Widen the filters to evaluate a larger group.</p>
                <button className="primary" onClick={() => change(initial)}>
                  Reset filters
                </button>
              </div>
            ) : (
              <>
                <Kpis {...{ s, plan }} />
                {!page ? (
                  <>
                    <div className="workspace">
                      <Capture key={q} {...{ s, plan, curves }} />
                      <Controls {...{ s, plan, change }} />
                    </div>
                    <Review
                      key={q}
                      {...{ q, s, run }}
                      cut={plan.scenario.models[s.ranker].selected_count}
                      open={() => go(1)}
                    />
                  </>
                ) : (
                  <Review
                    key={q}
                    {...{ q, s, run }}
                    cut={plan.scenario.models[s.ranker].selected_count}
                  />
                )}
                <footer>
                  <span>
                    Changes vs. {names[other(s.ranker)]} · Dates set staffing capacity only
                  </span>
                  <code>{run.run_id}</code>
                </footer>
              </>
            )}
          </div>
        )}
      </main>
      {dialog && <Dialog kind={dialog} close={() => setDialog('')} {...{ s, change }} />}
    </>
  )
}
class Boundary extends React.Component<{ children: React.ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() {
    return { failed: true }
  }
  render() {
    return this.state.failed ? (
      <main className="shell">
        <Failed error="Could not display the analysis." retry={() => location.reload()} />
      </main>
    ) : (
      this.props.children
    )
  }
}
createRoot(document.getElementById('root')!).render(
  <Boundary>
    <App />
  </Boundary>,
)
