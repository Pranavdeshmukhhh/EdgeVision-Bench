import { useState } from 'react'
import { Braces, ChartColumn, ChartSpline, Search, Upload } from 'lucide-react'
import { api, Connection, fmt, message, Result, signed, Summary } from './api'
import example from './example.json'
import recorded from './calibration.json'

type Row = Result['classes'][number]
function Reliability({ row }: { row: Row }) {
  const [bin, setBin] = useState<number | null>(null)
  const data = [row.fp32, row.int8]
  return (
    <>
      <div className="spread">
        <b>{row.name}</b>
        <span>n = {row.support}</span>
      </div>
      <div className="flex flex-wrap gap-4 text-sm">
        {data.map((m, i) => (
          <span key={i} className={i ? 'green' : 'cyan'}>
            {i ? 'INT8' : 'FP32'} ECE <b>{fmt(m.ece, 3)}</b>
          </span>
        ))}
      </div>
      <svg
        className="reliability"
        viewBox="0 0 310 233"
        aria-label="Reliability, observed accuracy versus mean confidence"
      >
        <text x="8" y="15">
          Accuracy
        </text>
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <path d={'M32 ' + (192 - v * 160) + 'h260'} />
            <text x="3" y={197 - v * 160}>
              {v}
            </text>
            <text x={28 + v * 255} y="210">
              {v}
            </text>
          </g>
        ))}
        <text x="96" y="228">
          Mean confidence
        </text>
        <path d="M32 192L292 32" strokeDasharray="4 5" style={{ stroke: '#8698b1' }} />
        {data.map((m, i) => (
          <g key={i} fill={i ? '#39ebaa' : '#31dfff'}>
            <polyline
              fill="none"
              stroke="currentColor"
              className={i ? 'green' : 'cyan'}
              points={m.reliability
                .filter((b) => b.count)
                .map((b) => 32 + b.confidence! * 260 + ',' + (192 - b.accuracy! * 160))
                .join(' ')}
            />
            {m.reliability.map((b, k) =>
              b.count ? (
                <circle
                  key={k}
                  cx={32 + b.confidence! * 260}
                  cy={192 - b.accuracy! * 160}
                  r={i ? 4 : 6}
                />
              ) : null,
            )}
          </g>
        ))}
        {row.fp32.reliability.map((b, i) => (
          <rect
            key={i}
            x={32 + i * 26}
            y="24"
            width="26"
            height="174"
            fill="#a8dffe"
            fillOpacity={bin === i ? 0.1 : 0}
            onPointerEnter={() => setBin(i)}
            onClick={() => setBin(i)}
          />
        ))}
      </svg>
      <label className="bin">
        Bin
        <select
          value={bin ?? ''}
          onChange={(e) => setBin(e.target.value === '' ? null : +e.target.value)}
        >
          <option value="">Inspect a bin</option>
          {row.fp32.reliability.map((b, i) => (
            <option key={i} value={i}>
              {fmt(b.low, 1)} – {fmt(b.high, 1)}
            </option>
          ))}
        </select>
      </label>
      {bin !== null &&
        data.map((m, i) => {
          const b = m.reliability[bin]
          return (
            <p key={i}>
              {i ? 'INT8' : 'FP32'} · {b.count} detections · conf {fmt(b.confidence)} · acc{' '}
              {fmt(b.accuracy)}
            </p>
          )
        })}
      <div className="spread">
        Mean IoU shift<b>{signed(row.iou_shift, 3)}</b>
      </div>
      <div className="spread">
        ΔECE<b>{signed(row.ece_drift, 3)}</b>
      </div>
      <div className="spread">
        ΔPrecision / recall
        <b>
          {signed(row.delta_precision)} / {signed(row.delta_recall)}
        </b>
      </div>
      <div className="spread">
        FP added / removed
        <b>
          {row.fp_added} / {row.fp_removed}
        </b>
      </div>
      <div className="spread">
        FN added / removed
        <b>
          {row.fn_added} / {row.fn_removed}
        </b>
      </div>
    </>
  )
}

export function Lab({
  summary,
  config,
  demo,
}: {
  summary: Summary
  config: Connection
  demo: boolean
}) {
  const [query, filter] = useState(''),
    [sort, order] = useState('drop')
  const [json, edit] = useState(JSON.stringify(example, null, 2))
  const [result, report] = useState<Result | null>(null),
    [selected, select] = useState<number>()
  const [error, fail] = useState(''),
    [pending, wait] = useState(false)
  const classes =
    result?.classes.map((r) => ({ ...r, fp32_ap: r.fp32.ap50_95, int8_ap: r.int8.ap50_95 })) ??
    summary.classes
  const list = classes
    .filter((r) => r.name.toLowerCase().includes(query.toLowerCase()))
    .sort((a, b) =>
      sort === 'name'
        ? a.name.localeCompare(b.name)
        : sort === 'support'
          ? b.support - a.support
          : (a.delta_map_pp ?? Infinity) - (b.delta_map_pp ?? Infinity),
    )
  const sensitivity = result ?? (recorded as Result)
  const active = sensitivity.classes.find((c) => c.category_id === selected) ?? sensitivity.classes[0]
  const scale = Math.max(0.01, ...classes.map((c) => Math.abs(c.delta_map_pp ?? 0)))
  async function analyze() {
    wait(true)
    fail('')
    try {
      const data = JSON.parse(json)
      if (demo && JSON.stringify(data) !== JSON.stringify(example))
        throw Error('Connect FastAPI to analyze custom JSON. Offline replay covers the example only.')
      const r = demo
        ? (recorded as Result)
        : await api<Result>(config, 'sensitivity/analyze', JSON.stringify(data))
      report(r)
      filter('')
      select(r.classes[0].category_id)
    } catch (e) {
      fail(message(e))
    } finally {
      wait(false)
    }
  }
  return (
    <div className="layout lab">
      <section className="panel">
        <div className="panelHead">
          <h2>
            <ChartColumn />
            Class drift
          </h2>
          <span className="meta">{result ? 'Analysis' : summary.dataset}</span>
        </div>
        <div className="body">
          <div className="filters">
            <label>
              <Search />
              <input
                aria-label="Search classes"
                placeholder="Search classes"
                value={query}
                onChange={(e) => filter(e.target.value)}
              />
            </label>
            <select aria-label="Sort classes" value={sort} onChange={(e) => order(e.target.value)}>
              <option value="drop">Worst drop</option>
              <option value="support">Most labels</option>
              <option value="name">A to Z</option>
            </select>
          </div>
          <div className="heat head">
            <span>Class</span>
            <span>FP32</span>
            <span>INT8</span>
            <span>ΔAP (pp)</span>
          </div>
          <div className="heatRows">
            {list.map((r) => (
              <button
                key={r.category_id}
                className="heat"
                aria-pressed={selected === r.category_id}
                onClick={() => select(r.category_id)}
              >
                <span>{r.name}</span>
                <b>{fmt(r.fp32_ap, 3)}</b>
                <b>{fmt(r.int8_ap, 3)}</b>
                <b className={(r.delta_map_pp ?? 0) < 0 ? 'red' : 'green'}>
                  <i style={{ width: (Math.abs(r.delta_map_pp ?? 0) / scale) * 100 + '%' }} />
                  {signed(r.delta_map_pp)}
                </b>
              </button>
            ))}
            {!list.length && <p>No matching classes</p>}
          </div>
          {selected !== undefined && !result && (
            <p>
              {classes.find((c) => c.category_id === selected)?.name} ·{' '}
              {classes.find((c) => c.category_id === selected)?.support} ground-truth instances.
              Reliability requires prediction JSON.
            </p>
          )}
          {result && (
            <div className="spread">
              ΔmAP {signed(result.delta_map_pp)} pp
              <button
                onClick={() => {
                  report(null)
                  select(undefined)
                }}
              >
                Show benchmark
              </button>
            </div>
          )}
        </div>
      </section>
      <div className="stack">
        <section className="panel">
          <div className="panelHead">
            <h2>
              <Braces />
              COCO analyzer
            </h2>
            <label className="file">
              <Upload />
              JSON
              <input
                hidden
                type="file"
                accept=".json,application/json"
                onChange={async (e) => {
                  const file = e.target.files?.[0]
                  if (file) edit(await file.text())
                }}
              />
            </label>
          </div>
          <div className="body">
            <textarea
              aria-label="COCO JSON"
              value={json}
              spellCheck={false}
              onChange={(e) => edit(e.target.value)}
            />
            <div className="spread">
              <button
                onClick={() => {
                  edit(JSON.stringify(example, null, 2))
                  fail('')
                }}
              >
                Load example
              </button>
              <button className="primary" disabled={pending} onClick={analyze}>
                {pending ? 'Analyzing…' : demo ? 'Replay example' : 'Analyze'}
              </button>
            </div>
            {error && (
              <p className="red" role="alert">
                {error}
              </p>
            )}
          </div>
        </section>
        <section className="panel">
          <div className="panelHead">
            <h2>
              <ChartSpline />
              Reliability
            </h2>
          </div>
          <div className="body">
            {!result && (
              <p>City crossing example · manually labeled objects, separate from COCO results.</p>
            )}
            {!result && (
              <select
                aria-label="Example class"
                value={active.category_id}
                onChange={(e) => select(+e.target.value)}
              >
                {sensitivity.classes.map((c) => (
                  <option key={c.category_id} value={c.category_id}>
                    {c.name}
                  </option>
                ))}
              </select>
            )}
            <Reliability key={active.category_id} row={active} />
          </div>
        </section>
      </div>
    </div>
  )
}
