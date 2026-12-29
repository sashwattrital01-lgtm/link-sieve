import { useState } from 'react'
import { ArrowUpRight, Crosshair } from 'lucide-react'
import { fmt, names, other, pct, type Curves, type Plan, type Settings, type Pt } from './api'

export function Capture({ s, plan, curves }: { s: Settings; plan: Plan; curves: Curves }) {
  const [full, toggle] = useState(false),
    [hover, set] = useState<number | null>(null)
  const { models, run } = plan.scenario,
    a = s.ranker,
    b = other(a),
    current = models[a]
  const points = curves.models[a],
    comparison = curves.models[b]
  const total = run.cohort_rows
  const max = full
    ? total
    : Math.min(total, Math.max(500, Math.ceil((current.selected_count * 1.9) / 500) * 500))
  const toIndex = (f: number) =>
    points.reduce(
      (best, p, i) =>
        Math.abs(p.rank_k - f) < Math.abs(points[best].rank_k - f) && p.rank_k <= max ? i : best,
      0,
    )
  const active = toIndex(current.selected_count),
    idx = hover === null ? active : Math.min(hover, toIndex(max))
  const hit = points[idx],
    second = comparison[idx]
  const x = (pt: Pt) => (100 * pt.rank_k) / max,
    y = (pt: Pt) => 100 - 100 * (pt.recall ?? 0)
  const path = (pts: Pt[]) => {
    const end = pts.findIndex((p) => p.rank_k >= max)
    return pts
      .slice(0, end + 1)
      .map((p, i) => (i ? 'L' : 'M') + x(p) + ' ' + y(p))
      .join(' ')
  }
  const goal = plan.goals[a]
  return (
    <section className="panel graph">
      <div className="row">
        <h2>Capture curve</h2>
        <div className="toggle small">
          <button
            aria-pressed={!full}
            onClick={() => {
              set(null)
              toggle(false)
            }}
          >
            Zoomed
          </button>
          <button
            aria-pressed={full}
            onClick={() => {
              set(null)
              toggle(true)
            }}
          >
            Full cohort
          </button>
        </div>
      </div>
      <div className="legends">
        <span>
          <i />
          {names[a]}
        </span>
        <span>
          <i />
          {names[b]}
        </span>
      </div>
      {!run.cohort_phishing ? (
        <div className="empty">No phishing cases in this group. The capture rate is undefined.</div>
      ) : (
        <div className="chartbox">
          <div
            className="plot"
            role="slider"
            tabIndex={0}
            aria-label="Inspect capture by review count"
            aria-valuemin={0}
            aria-valuemax={max}
            aria-valuenow={hit.rank_k}
            aria-valuetext={fmt(hit.rank_k) + ' reviews, ' + pct(hit.recall) + ' captured'}
            onKeyDown={(e) => {
              if (['ArrowRight', 'ArrowLeft', 'Home', 'End', 'Escape'].includes(e.key)) {
                e.preventDefault()
                set(
                  e.key === 'Escape'
                    ? null
                    : e.key === 'Home'
                      ? 0
                      : e.key === 'End'
                        ? toIndex(max)
                        : Math.min(
                            toIndex(max),
                            Math.max(0, idx + (e.key === 'ArrowRight' ? 1 : -1)),
                          ),
                )
              }
            }}
            onBlur={() => set(null)}
            onPointerLeave={() => set(null)}
            onPointerMove={(e) => {
              const box = e.currentTarget.getBoundingClientRect()
              set(toIndex(((e.clientX - box.left) * max) / box.width))
            }}
            onClick={(e) => {
              const box = e.currentTarget.getBoundingClientRect()
              set(toIndex(((e.clientX - box.left) * max) / box.width))
            }}
          >
            {[0, 25, 50, 75, 100].map((t) => (
              <div className="gridline" key={t} style={{ bottom: t + '%' }}>
                <span>{t}%</span>
              </div>
            ))}
            {[0, 1, 2, 3, 4].map((t) => (
              <span key={t} className="axis" style={{ left: 25 * t + '%' }}>
                {fmt(Math.round((max * t) / 4))}
              </span>
            ))}
            <svg aria-hidden="true" viewBox="0 0 100 100" preserveAspectRatio="none">
              <defs>
                <linearGradient x1="0" x2="0" y1="0" y2="1" id="fill">
                  <stop stopColor="var(--accent)" stopOpacity=".32" />
                  <stop offset="1" stopColor="var(--accent)" stopOpacity=".015" />
                </linearGradient>
              </defs>
              <path d={path(points) + ' L 100 100 L 0 100 Z'} fill="url(#fill)" />
              <path d={path(points)} stroke="var(--accent)" strokeWidth="2.6" />
              <path
                d={path(comparison)}
                stroke="var(--alt)"
                strokeWidth="2"
                strokeDasharray="5 4"
              />
            </svg>
            <div className="marker" style={{ left: x(hit) + '%' }}>
              <b style={{ top: y(hit) + '%' }} />
              {hover === null ? (
                <em style={{ left: x(hit) < 15 ? 60 : x(hit) > 85 ? -60 : 0 }}>
                  {fmt(hit.rank_k)} reviews
                </em>
              ) : null}
            </div>
            {hover !== null && (
              <aside
                className={'tooltip ' + (x(hit) > 52 ? 'flip' : '')}
                style={{ left: x(hit) + '%' }}
              >
                <strong>{fmt(hit.rank_k)} reviews</strong>
                <div className="row">
                  {names[a]}
                  <b>{pct(hit.recall)}</b>
                </div>
                <div className="row">
                  {names[b]}
                  <b>{pct(second.recall)}</b>
                </div>
                <small>
                  {fmt(hit.phishing_captured)} phishing · {fmt(hit.legitimate_referred)} legitimate
                </small>
              </aside>
            )}
          </div>
          <div className="caption">Links reviewed</div>
        </div>
      )}
      <div className="insight">
        <Crosshair size={17} />
        <span>
          {goal.next_reviews > 0 && !goal.next_hits ? (
            <>
              No additional phishing cases appear in the next{' '}
              <strong>
                {fmt(goal.next_reviews)} {goal.next_reviews === 1 ? 'review' : 'reviews'}
              </strong>
              .
            </>
          ) : goal.next_reviews ? (
            <>
              The next{' '}
              <strong>
                {fmt(goal.next_reviews)} {goal.next_reviews === 1 ? 'review' : 'reviews'}
              </strong>{' '}
              would catch <strong>{fmt(goal.next_hits)} more</strong> phishing{' '}
              {goal.next_hits === 1 ? 'link' : 'links'}.
            </>
          ) : current.selected_count < total ? (
            'The minimum score limits further review.'
          ) : (
            'All links in this group are selected.'
          )}
        </span>
      </div>
    </section>
  )
}

export function Target({
  s,
  plan,
  change,
}: {
  s: Settings
  plan: Plan
  change: (p: Partial<Settings>) => void
}) {
  const goal = plan.goals[s.ranker],
    summary = plan.scenario.models[s.ranker]
  const has = goal.status === 'reachable'
  const gap = goal.daily_slots - s.daily_slots
  return (
    <div className="target">
      <div className="row">
        <label htmlFor="goal">Capture target</label>
        <select id="goal" value={s.target} onChange={(e) => change({ target: +e.target.value })}>
          {[50, 60, 70, 75, 80, 85, 90, 95, 99, 100].map((g) => (
            <option key={g} value={g}>
              {g}%
            </option>
          ))}
        </select>
      </div>
      {goal.status === 'no_positives' ? (
        <p>Choose a group with phishing cases.</p>
      ) : (
        <>
          {has ? (
            <p>
              At least <strong>{fmt(goal.daily_slots)} reviews/day</strong> to catch{' '}
              {fmt(goal.required_hits)} of {fmt(summary.tp + summary.fn)} phishing links.
            </p>
          ) : (
            <p>
              The score floor admits only {fmt(goal.eligible_hits)} of the {fmt(goal.required_hits)}{' '}
              needed.
            </p>
          )}
          {has && goal.worst_order_slots > goal.daily_slots && (
            <p>Other tie orders could require {fmt(goal.worst_order_slots)} slots per day.</p>
          )}
          <button
            className="apply"
            disabled={has && !gap}
            onClick={() =>
              change(has ? { daily_slots: goal.daily_slots } : { threshold: goal.floor_limit })
            }
          >
            {has
              ? gap
                ? 'Set ' + fmt(goal.daily_slots) + ' reviews/day'
                : 'Target capacity set'
              : 'Lower floor to ' + goal.floor_limit}
            {(!has || !!gap) && <ArrowUpRight size={16} />}
          </button>
        </>
      )}
    </div>
  )
}
