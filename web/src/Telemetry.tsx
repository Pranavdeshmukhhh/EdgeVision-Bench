import { useEffect, useState } from 'react'
import { animate, motion, useReducedMotion } from 'framer-motion'
import { Activity, ChartNoAxesCombined, Cpu, Database, Gauge, Timer, Zap } from 'lucide-react'
import { fmt, Pair, Summary } from './api'

function Count({ n }: { n: number }) {
  const [value, set] = useState(n)
  const reduce = useReducedMotion()
  useEffect(() => {
    if (reduce) {
      set(n)
      return
    }
    const ctrl = animate(0, n, { duration: 0.7, ease: 'easeOut', onUpdate: set })
    return () => ctrl.stop()
  }, [n, reduce])
  return <>{fmt(value)}</>
}
function Dial({ fps }: { fps: number }) {
  return (
    <div className="dial">
      <svg viewBox="0 0 290 159" aria-hidden="true">
        <defs>
          <linearGradient id="arc">
            <stop stopColor="#2aa4ff" />
            <stop offset=".5" stopColor="#24e4fc" />
            <stop offset="1" stopColor="#30f7ae" />
          </linearGradient>
        </defs>
        <path d="M23 140 A122 122 0 0 1 267 140" fill="none" stroke="#202d3d" strokeWidth="12" />
        <path
          className="arc"
          pathLength="100"
          d="M23 140 A122 122 0 0 1 267 140"
          fill="none"
          stroke="url(#arc)"
          strokeWidth="12"
          strokeDasharray="100"
          strokeDashoffset={100 - Math.min(100, fps * 2)}
        />
        {Array.from({ length: 81 }, (_, i) => (
          <g key={i} transform={'rotate(' + (i * 2.25 - 90) + ' 145 140)'}>
            <path d="M145 10 V26" stroke="#0a101b" strokeWidth="1.7" />
            {i % 4 === 0 && <path d={'M145 31 V' + (i % 16 === 0 ? '41' : '36')} stroke="#6a829a" />}
          </g>
        ))}
        <text x="16" y="156">
          0
        </text>
        <text x="256" y="156">
          50
        </text>
      </svg>
      <div>
        <b>
          <Count n={fps} />
        </b>
        <span>FPS</span>
      </div>
    </div>
  )
}
function Spark({ values }: { values: number[] }) {
  if (!values.length) return null
  const bottom = Math.min(...values),
    range = Math.max(1, Math.max(...values) - bottom)
  const path = values
    .map(
      (v, i) =>
        (i ? 'L' : 'M') +
        ((i * 195) / Math.max(1, values.length - 1) + 2) +
        ' ' +
        (46 - (38 * (v - bottom)) / range),
    )
    .join(' ')
  return (
    <svg
      className="spark"
      viewBox="0 0 200 56"
      preserveAspectRatio="none"
      aria-label="INT8 latency in milliseconds"
    >
      <defs>
        <linearGradient id="area" x1="0" y1="0" x2="0" y2="1">
          <stop stopColor="#2eeac0" stopOpacity=".35" />
          <stop offset="1" stopColor="#2eeac0" stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={path + ' L197 55 H2Z'} fill="url(#area)" />
      <path
        d={path}
        stroke="#34eebe"
        strokeWidth="1.7"
        fill="none"
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  )
}
export function Telemetry({
  summary,
  burst,
  values,
}: {
  summary: Summary
  burst: () => void
  values: number[]
}) {
  const q = summary.models.find((m) => m.name === 'ONNX Static INT8')!
  const f = summary.models.find((m) => m.name === 'ONNX FP32')!
  return (
    <section className="panel telemetry">
      <div className="panelHead">
        <h2>
          <Activity />
          Performance
        </h2>
        <span className="meta">INT8 QDQ</span>
      </div>
      <div className="teleBody">
        <div className="teleLabel">Verified benchmark · {summary.images} frames</div>
        <Dial fps={q.fps} />
        <div className="teleMetrics">
          <div>
            <span>
              <Timer />
              Latency
            </span>
            <strong>
              <Count n={q.mean_ms} />
              <small> ms</small>
            </strong>
          </div>
          <div>
            <span>
              <Zap />
              vs PyTorch
            </span>
            <strong className="green">
              <Count n={q.speedup_vs_pytorch_fp32} />×
            </strong>
          </div>
        </div>
        <div className="footprint">
          <div className="spread">
            <span>
              <Database />
              Model size
            </span>
            <b>{fmt(summary.compression)}× smaller</b>
          </div>
          {[f, q].map((m, i) => (
            <div key={m.name} className={'bar ' + (i ? 'green' : 'cyan')}>
              <span>{i ? 'INT8' : 'FP32'}</span>
              <div>
                <motion.i
                  initial={{ scaleX: 0 }}
                  animate={{ scaleX: 1 }}
                  style={{ width: (m.model_size_mb / f.model_size_mb) * 100 + '%' }}
                />
              </div>
              <b>{fmt(m.model_size_mb)} MB</b>
            </div>
          ))}
        </div>
        <button className="burstBtn" onClick={burst}>
          <Zap />
          Stress burst{values.length > 0 && <span>· {values.length} samples</span>}
        </button>
      </div>
    </section>
  )
}

export function Benchmark({ summary }: { summary: Summary }) {
  return (
    <section className="panel">
      <div className="panelHead">
        <h2>
          <Cpu />
          Benchmark reference
        </h2>
        <span className="meta">N = {summary.images}</span>
      </div>
      <div className="body">
        <div className="spread">
          <span>FP32 parity · 3 engines</span>
          <b>{summary.models[0].map50_95.toFixed(4)}</b>
        </div>
        <div className="spread">
          <span>ΔmAP@50:95</span>
          <b className="amber">{fmt(summary.delta_map_pp)} pp</b>
        </div>
        <div className="spread">
          <span>95% paired CI</span>
          <b>[{summary.ci95_pp.map((v) => fmt(v)).join(', ')}] pp</b>
        </div>
        <p>{summary.dataset} · pycocotools · 4 CPU threads</p>
      </div>
    </section>
  )
}

type ProfileProps = {
  values: number[]
  running: boolean
  demo: boolean
  run: (n: number, c: number) => void
  pair: Pair | null
  disabled: boolean
}
export function Profiler({ values, running, demo, run, pair, disabled }: ProfileProps) {
  const [n, setN] = useState(16),
    [c, setC] = useState(1)
  const sorted = [...values].sort((a, b) => a - b)
  const p = (fraction: number) => sorted[Math.ceil(values.length * fraction) - 1]
  const min = sorted[0] || 0,
    max = sorted.at(-1) || 0
  const width = Math.max(0.01, (max - min) / 10)
  const bins = Array<number>(10).fill(0)
  values.forEach((v) => bins[Math.min(9, Math.floor((v - min) / width))]++)
  return (
    <div className="layout">
      <section className="panel">
        <div className="panelHead">
          <h2>
            <ChartNoAxesCombined />
            INT8 inference latency
          </h2>
          <span className="meta">{values.length} samples</span>
        </div>
        <div className="body">
          <div className="percentiles">
            {[0.5, 0.95, 0.99].map((q) => (
              <div key={q}>
                p{q * 100}
                <strong>
                  {fmt(p(q) ?? null)} <small>ms</small>
                </strong>
              </div>
            ))}
          </div>
          <div className="hist">
            {bins.map((count, i) => (
              <div
                key={i}
                title={fmt(min + i * width) + ' ms · ' + count + ' frames'}
                style={{ height: (count / Math.max(...bins, 1)) * 88 + '%' }}
              >
                <b>{count || ''}</b>
              </div>
            ))}
            {!values.length && <p>Run a burst to populate the histogram.</p>}
          </div>
          <div className="spread">
            <b>{fmt(min)} ms</b> <span>Latency bins</span>
            <b>{fmt(min + width * 10)} ms</b>
          </div>
          <div className="trace">
            <Spark values={values} />
          </div>
          <p>
            {demo
              ? 'Replay of recorded CPU inference times from the sample export.'
              : 'ONNX Runtime compute time, excluding upload, queuing and image decoding.'}
          </p>
        </div>
      </section>
      <section className="panel">
        <div className="panelHead">
          <h2>
            <Gauge />
            Burst controls
          </h2>
        </div>
        <div className="body controls">
          <label>
            Frames
            <select disabled={running} value={n} onChange={(e) => setN(+e.target.value)}>
              {[8, 16, 32].map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </label>
          {!demo && (
            <label>
              Concurrency
              <select disabled={running} value={c} onChange={(e) => setC(+e.target.value)}>
                {[1, 2, 4].map((k) => (
                  <option key={k} value={k}>
                    {k === 1 ? 'Sequential' : k + ' workers'}
                  </option>
                ))}
              </select>
            </label>
          )}
          <button className="primary" disabled={running || disabled} onClick={() => run(n, c)}>
            <Zap />
            {running ? 'Running…' : demo ? 'Replay burst' : 'Start burst'}
          </button>
          {pair && (
            <>
              <h3>{demo ? 'Recorded' : 'Last'} frame</h3>
              {[pair.fp32, pair.int8].map((f, i) => (
                <div className="spread" key={f.model}>
                  <span>{i ? 'INT8 QDQ' : 'ONNX FP32'}</span>
                  <b>{fmt(f.inference_ms)} ms</b>
                </div>
              ))}
            </>
          )}
        </div>
      </section>
    </div>
  )
}
