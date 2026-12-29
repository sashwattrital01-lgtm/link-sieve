import { useState } from 'react'
import {
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  AlertTriangle,
  Info,
  ExternalLink,
} from 'lucide-react'
import {
  fmt,
  names,
  other,
  pct,
  json,
  useData,
  type Queue,
  type Model,
  type Evidence,
  type Settings,
  type Run,
} from './api'

export function Failed({ error, retry }: { error: string; retry: () => void }) {
  return (
    <div role="alert" className="failure">
      <AlertTriangle size={19} />
      <span>{error}</span>
      <button onClick={retry}>Retry</button>
    </div>
  )
}
export function Loading() {
  return (
    <div role="status" aria-label="Loading evidence" className="skeleton">
      <i />
      <i />
      <i />
    </div>
  )
}
const decisions: Record<string, string> = {
  selected: 'Selected',
  deferred_capacity: 'Deferred',
  below_threshold: 'Below floor',
}
export function Review({
  q,
  s,
  run,
  cut,
  open,
}: {
  q: string
  s: Settings
  run: Run
  cut: number
  open?: () => void
}) {
  const [filter, choose] = useState('all'),
    [page, go] = useState(0),
    [detail, show] = useState('')
  const per = open ? 5 : 15
  const offset = open ? Math.max(0, Math.min(run.cohort_rows - per, cut - 3)) : page * per
  const query =
    q +
    '&limit=' +
    per +
    (['tp', 'fp', 'fn'].includes(filter) ? '&outcome=' : '&decision_filter=') +
    filter +
    '&offset=' +
    offset
  const {
    result: data,
    error,
    retry,
    loading,
  } = useData(query, async (signal) => {
    const queue = await json<Queue>('/api/scenario/queue?' + query, signal)
    if (queue.run.run_id !== run.run_id) throw Error('Queue and scenario are out of sync.')
    return queue
  })
  return (
    <section className="panel queue">
      <div className="row">
        <h2>
          {open ? 'At the review cutoff' : 'Ranked links'}{' '}
          {!open && <small>{data && !loading ? fmt(data.total_matching) : '…'}</small>}
        </h2>
        {open ? (
          <button className="link" onClick={open}>
            View queue <ArrowRight size={16} />
          </button>
        ) : (
          <select
            aria-label="Filter by review decision"
            value={filter}
            onChange={(e) => {
              choose(e.target.value)
              go(0)
              show('')
            }}
          >
            <option value="all">All decisions</option>
            {Object.entries(decisions).map(([id, label]) => (
              <option key={id} value={id}>
                {label}
              </option>
            ))}
            <option value="fn">Missed phishing</option>
            <option value="fp">False alarms</option>
            <option value="tp">Caught phishing</option>
          </select>
        )}
      </div>
      {error ? (
        <Failed {...{ error, retry }} />
      ) : !data || loading ? (
        <Loading />
      ) : !data.rows.length ? (
        <div className="empty">No links match this selection.</div>
      ) : (
        <>
          <div className="tr head">
            <span>Rank</span>
            <span>Link ID</span>
            <span>Score</span>
            <span className="wide">Length</span>
            <span>Decision</span>
            <span className="wide">Known label</span>
            <span />
          </div>
          {data.rows.map((r) => (
            <div key={r.row_id}>
              <button
                className={'tr' + (r.rank === cut + 1 && cut > 0 ? ' cutoff' : '')}
                aria-expanded={detail === r.row_id}
                onClick={() => show(detail === r.row_id ? '' : r.row_id)}
              >
                <span>{fmt(r.rank)}</span>
                <code>{r.row_id.slice(3, 11)}</code>
                <span className="score">
                  <i>
                    <i style={{ width: r.score * 100 + '%' }} />
                  </i>
                  {r.score.toFixed(4)}
                </span>
                <span className="wide">{r.url_length} chars</span>
                <span>
                  <small className={r.decision}>{decisions[r.decision]}</small>
                </span>
                <span className={'wide ' + r.truth}>{r.truth}</span>
                <ChevronRight size={16} />
              </button>
              {detail === r.row_id && (
                <div className="expanded">
                  <strong>{r.row_id}</strong>
                  <span>
                    {names[s.ranker]} · {r.score.toFixed(6)}
                  </span>
                  <span>
                    {names[other(s.ranker)]} · {r.other_model_score.toFixed(6)}
                  </span>
                  <span>
                    {r.scheme.toUpperCase()} · {r.host_kind} · {r.url_length} characters · Path
                    depth {r.path_depth} · {r.has_query ? 'Has query' : 'No query'}
                  </span>
                  <span>Known label · {r.truth}</span>
                  <small>
                    Scores are rounded for display. Only the benchmark label tells us whether this
                    link was phishing.
                  </small>
                </div>
              )}
            </div>
          ))}
          {!open && (
            <div className="row pager">
              <span>
                {fmt(page * per + 1)}–{fmt(page * per + data.rows.length)} of{' '}
                {fmt(data.total_matching)}
              </span>
              <div>
                <button disabled={!page} aria-label="Previous page" onClick={() => go(page - 1)}>
                  <ChevronLeft />
                </button>
                <button
                  disabled={(page + 1) * per >= data.total_matching}
                  aria-label="Next page"
                  onClick={() => go(page + 1)}
                >
                  <ChevronRight />
                </button>
              </div>
            </div>
          )}
        </>
      )}
    </section>
  )
}

export function Audit({ explore }: { explore: () => void }) {
  const { result, error, retry } = useData('evidence', async (signal) => {
    const [study, splits, eda] = await Promise.all([
      json<Evidence['study']>('/api/models', signal),
      json<Evidence['splits']>('/api/splits', signal),
      json<Evidence['eda']>('/api/eda', signal),
    ])
    return { study, splits, eda }
  })
  if (error) return <Failed {...{ error, retry }} />
  if (!result) return <Loading />
  const { study, splits, eda } = result,
    m = study.matched
  const g = study.models.logreg.test
  return (
    <div className="audit">
      <section className="panel">
        <h2>How much does the collection method matter?</h2>
        <p>
          Every legitimate example in this source is an HTTPS homepage with a www prefix. A model
          can exploit this pattern. Restricting both classes to a similar structure makes the
          ranking task harder.
        </p>
        <div className="auditgrid">
          {(Object.keys(names) as Model[]).map((id) => (
            <div key={id}>
              <h3>{names[id]}</h3>
              {[
                ['All test links', study.models[id].test.average_precision],
                ['Matched homepages', m.estimates[id].value],
              ].map(([title, val]) => (
                <div key={title} className="bar">
                  <div className="row">
                    {title}
                    <b>{pct(+val, 2)}</b>
                  </div>
                  <div>
                    <i style={{ width: pct(+val, 3) }} />
                  </div>
                </div>
              ))}
              <p>
                Matched 95% interval · {pct(m.estimates[id].low)} to {pct(m.estimates[id].high)}
              </p>
            </div>
          ))}
        </div>
        <p>
          Average precision weights precision by each increase in recall. Phishing prevalence
          changes too, from {pct(g.phishing_count / g.rows, 2)} across {fmt(g.rows)} links to{' '}
          {pct(m.prevalence, 2)} across {fmt(m.rows)} homepages. These scores cannot isolate the
          effect of one feature.
        </p>
        <div className="insight">
          <Info size={18} />
          <span>
            Only {fmt(m.positives)} matched cases are phishing. The paired 95% interval for boosted
            trees minus logistic regression spans {(100 * m.paired_delta.low).toFixed(2)} to{' '}
            {(100 * m.paired_delta.high).toFixed(2)} percentage points.
          </span>
        </div>
        <button onClick={explore} className="link">
          Explore matched homepages <ArrowRight size={16} />
        </button>
      </section>
      <section className="panel">
        <h2>How the model works</h2>
        <p>
          Both models learn from URL structure. Logistic regression adds weighted features to
          predict log odds. Boosted trees learn nonlinear interactions. The service uses saved
          scores for previously unseen domains. It never opens the links.
        </p>
        <div className="auditgrid">
          <div>
            <h3>Data quality</h3>
            <p>
              {fmt(eda.row_quality.raw_rows)} source rows ·{' '}
              {fmt(eda.row_quality.dropped_duplicate_url_rows)} duplicates removed ·{' '}
              {fmt(splits.total_unique_groups)} domain groups. Whole groups stay in one split.
            </p>
            {Object.entries(splits.splits).map(([k, v]) => (
              <div className="row split" key={k}>
                <span>{{ train: 'Training', val: 'Validation', test: 'Test' }[k]}</span>
                <strong>{fmt(v.rows)} links</strong>
                <span>{fmt(v.phishing_count)} phishing</span>
              </div>
            ))}
          </div>
          <div>
            <h3>Uncertainty and use</h3>
            <p>
              We resampled {fmt(m.domains)} matched domains with replacement {m.replicates} times,
              using the same draw for both fitted models. Intervals measure variation across
              held-out domains. They exclude training uncertainty and future drift.
            </p>
            <p>
              Use the planner to compare decisions on this fixed cohort. An unreviewed link has no
              safety guarantee.
            </p>
          </div>
        </div>
        <a
          className="link"
          href="https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+website"
          target="_blank"
          rel="noreferrer"
        >
          Prasad &amp; Chandra · UCI PhiUSIIL · CC BY 4.0 <ExternalLink size={15} />
        </a>
      </section>
    </div>
  )
}
