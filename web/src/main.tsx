import { useEffect, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { MotionConfig, motion } from 'framer-motion'
import {
  Activity,
  Boxes,
  ChartScatter,
  ChevronDown,
  CircleAlert,
  Cpu,
  GitFork,
  Images,
  ListFilter,
  Play,
  RefreshCcw,
  ScanLine,
  Settings2,
  Upload,
  X,
} from 'lucide-react'
import '@fontsource/inter/latin-400.css'
import '@fontsource/inter/latin-500.css'
import '@fontsource/inter/latin-600.css'
import '@fontsource/inter/latin-700.css'
import '@fontsource/jetbrains-mono/latin-500.css'
import '@fontsource/jetbrains-mono/latin-700.css'
import {
  api,
  ApiError,
  associate,
  compare,
  Connection,
  fmt,
  frameBlob,
  Match,
  message,
  Mode,
  online,
  Pair,
  pct,
  replay,
  samples,
  signed,
  snapshot,
  Source,
} from './api'
import { Inspector } from './Inspector'
import { Benchmark, Profiler, Telemetry } from './Telemetry'
import { Explorer } from './Explorer'
import { Lab } from './Lab'
import times from './times.json'
import './style.css'

const views = ['Inspector', 'Profiler', 'Trade-offs', 'Drift lab', 'Pipeline']
const titles = [
  'Vision inspector',
  'Latency profiler',
  'Model trade-offs',
  'Quantization drift',
  'Model architecture',
]
const icons = [ScanLine, Activity, ChartScatter, Boxes, GitFork]
const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))
function Log({ pair, matches, demo }: { pair: Pair | null; matches: Match[]; demo: boolean }) {
  return (
    <section className="panel log">
      <div className="panelHead">
        <h2>
          <ListFilter />
          Detection log <small>{matches.length}</small>
        </h2>
        {pair && (
          <span className="meta">
            {demo ? 'Replay · ' : ''}
            {pair.fp32.image_shape[1]} × {pair.fp32.image_shape[0]}
          </span>
        )}
      </div>
      <div className="table">
        <div className="tr head">
          <span>Object</span>
          <span>FP32</span>
          <span>INT8</span>
          <span>Δ conf</span>
          <span>IoU</span>
          <span>Status</span>
        </div>
        {matches.map(({ left, right, status, iou }, i) => (
          <div className="tr" key={i}>
            <span>{(left ?? right)!.class_name}</span>
            <b className="cyan">{left ? pct(left.confidence) : '—'}</b>
            <b className="green">{right ? pct(right.confidence) : '—'}</b>
            <b>
              {left && right ? signed(100 * (right.confidence - left.confidence), 1) + ' pp' : '—'}
            </b>
            <b>{fmt(iou ?? null, 3)}</b>
            <span className={status}>
              <i />
              {status}
            </span>
          </div>
        ))}
        {!matches.length && (
          <p>{pair ? 'No detections at this confidence.' : 'Run inference to inspect this frame.'}</p>
        )}
      </div>
    </section>
  )
}

function App() {
  const [tab, go] = useState(0),
    [source, frame] = useState(samples[0])
  const [pair, result] = useState<Pair | null>(null),
    [summary, reference] = useState(snapshot)
  const [status, mode] = useState<Mode>('Connecting')
  const [config, connect] = useState<Connection>({ url: import.meta.env.VITE_API_URL || '', key: '' })
  const [busy, working] = useState(false),
    [running, stress] = useState(false)
  const [values, series] = useState<number[]>([]),
    [cutoff, setCutoff] = useState(0.5)
  const [error, fail] = useState(''),
    [open, menu] = useState(false)
  const dialog = useRef<HTMLDialogElement>(null),
    generation = useRef(0)
  const upload = useRef<HTMLInputElement>(null)
  const demo = status === 'Demo Mode'
  const matches = useMemo(() => associate(pair, cutoff), [pair, cutoff])
  const locked = busy || running || status === 'Connecting'
  useEffect(() => {
    window.scrollTo(0, 0)
  }, [tab])
  useEffect(
    () => () => {
      if (source.file) URL.revokeObjectURL(source.url)
    },
    [source],
  )

  async function infer(s: Source, offline: boolean) {
    const id = ++generation.current
    working(true)
    fail('')
    result(null)
    try {
      if (offline && !s.sample)
        throw Error(
          'Connect FastAPI to infer an uploaded image. Demo Mode replays the two sample frames.',
        )
      const [data] = await Promise.all([
        offline ? replay[s.sample!] : frameBlob(s).then((b) => compare(config, b)),
        wait(480),
      ])
      if (id === generation.current) result(data)
    } catch (e) {
      if (id === generation.current) {
        if (!offline && !(await online(config))) {
          mode('Demo Mode')
          await infer(s, true)
        } else {
          if (e instanceof ApiError && [401, 503].includes(e.status)) mode('API error')
          fail(message(e))
        }
      }
    } finally {
      if (id === generation.current) working(false)
    }
  }
  useEffect(() => {
    let current = true
    mode('Connecting')
    fail('')
    result(null)
    series([])
    async function load() {
      const alive = await online(config)
      if (!current) return
      if (!alive) {
        mode('Demo Mode')
        reference(snapshot)
        if (source.sample) await infer(source, true)
        return
      }
      try {
        const data = await api<typeof snapshot>(config, 'benchmarks/summary')
        if (!current) return
        reference(data)
        mode('Live')
        if (source.sample) await infer(source, false)
      } catch (e) {
        if (current) {
          mode('API error')
          fail(message(e))
        }
      }
    }
    void load()
    return () => {
      current = false
      generation.current++
    }
  }, [config])

  function choose(s: Source) {
    menu(false)
    frame(s)
    series([])
    result(null)
    fail('')
    if (s.sample) void infer(s, demo)
  }
  async function burst(n = 16, concurrency = 1) {
    go(1)
    series([])
    stress(true)
    fail('')
    let next = 0,
      stop = false
    try {
      const blob = await frameBlob(source)
      async function worker() {
        while (next < n && !stop) {
          const index = next++
          try {
            const ms = demo
              ? await wait(85).then(() => times[source.sample!][index])
              : (await compare(config, blob)).int8.inference_ms
            series((prev) => [...prev, ms])
          } catch (err) {
            stop = true
            fail(message(err))
          }
        }
      }
      await Promise.all(Array.from({ length: demo ? 1 : concurrency }, worker))
    } catch (e) {
      fail(message(e))
    } finally {
      stress(false)
    }
  }
  const disabled = locked || status === 'API error' || (demo && !source.sample)
  return (
    <>
      <header>
        <div className="shell top">
          <button className="logo" onClick={() => go(0)}>
            <img src="/astra.svg" width="36" height="36" alt="" />
            ASTRA
          </button>
          <nav>
            {views.map((item, i) => {
              const Icon = icons[i]
              return (
                <button
                  key={item}
                  aria-current={tab === i ? 'page' : undefined}
                  onClick={() => go(i)}
                >
                  <Icon />
                  {item}
                  {tab === i && (
                    <motion.div
                      layoutId="active"
                      transition={{ type: 'spring', stiffness: 340, damping: 32 }}
                    />
                  )}
                </button>
              )
            })}
          </nav>
          <div className="engine">
            <button
              className={'status ' + (status === 'Live' ? 'green' : 'amber')}
              disabled={locked}
              onClick={() => connect({ ...config })}
              title="Recheck FastAPI"
            >
              <i />
              {status}
            </button>
            <button
              className="icon"
              title="Connection settings"
              disabled={locked}
              onClick={() => dialog.current?.showModal()}
            >
              <Settings2 />
            </button>
          </div>
        </div>
      </header>
      <main className="shell">
        <div className="title">
          <div>
            <h1>{titles[tab]}</h1>
            <div className="subtitle">
              <Cpu />
              YOLOv8n <em /> ONNX Runtime <em /> CPU <em /> 640 × 640
            </div>
          </div>
          {tab === 0 && (
            <div className="actions">
              <div
                className="picker"
                onBlur={(e) => {
                  if (!e.currentTarget.contains(e.relatedTarget)) menu(false)
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Escape') menu(false)
                }}
              >
                <button disabled={locked} onClick={() => menu(!open)} aria-expanded={open}>
                  <Images />
                  <span>{source.name}</span>
                  <ChevronDown />
                </button>
                {open && (
                  <div className="menu">
                    {samples.map((s) => (
                      <button key={s.url} onClick={() => choose(s)}>
                        <img src={s.url} alt="" />
                        {s.name}
                      </button>
                    ))}
                  </div>
                )}
              </div>
              <input
                ref={upload}
                hidden
                type="file"
                accept="image/png,image/jpeg,image/bmp,image/webp"
                onChange={(e) => {
                  const file = e.target.files?.[0]
                  e.target.value = ''
                  if (!file) return
                  if (file.size > 10485760) {
                    fail('Choose a frame under 10 MB.')
                    return
                  }
                  const url = URL.createObjectURL(file)
                  const img = new Image()
                  img.onload = () => {
                    if (img.width * img.height > 16777216) {
                      fail('Frame exceeds 16.8 MP.')
                      URL.revokeObjectURL(url)
                      return
                    }
                    choose({ file, url, name: file.name })
                    if (demo)
                      fail('Frame preview only. Connect FastAPI in settings to run inference.')
                  }
                  img.onerror = () => {
                    fail('Unable to decode this image.')
                    URL.revokeObjectURL(url)
                  }
                  img.src = url
                }}
              />
              <button onClick={() => upload.current?.click()} disabled={locked}>
                <Upload />
                Upload
              </button>
              <button className="primary" disabled={disabled} onClick={() => infer(source, demo)}>
                <Play fill="currentColor" />
                {busy ? 'Scanning…' : demo ? 'Replay inference' : 'Run inference'}
              </button>
            </div>
          )}
        </div>
        {error && (
          <div role="alert" className="alert">
            <CircleAlert />
            {error}
            <button className="icon" onClick={() => fail('')}>
              <X />
            </button>
          </div>
        )}
        <motion.div
          key={tab}
          initial={{ opacity: 0, y: 5 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.2 }}
        >
          {tab === 0 && (
            <div className="layout">
              <Inspector {...{ source, matches, busy, cutoff, setCutoff }} />
              <Telemetry {...{ summary, values }} burst={() => (disabled ? go(1) : burst())} />
              <Log {...{ pair, matches, demo }} />
              <Benchmark summary={summary} />
            </div>
          )}
          {tab === 1 && <Profiler {...{ values, running, demo, pair, disabled }} run={burst} />}
          {(tab === 2 || tab === 4) && <Explorer summary={summary} pipeline={tab === 4} />}
          {tab === 3 && <Lab {...{ summary, config, demo }} />}
        </motion.div>
        <footer>
          EdgeVision-Bench <em />{' '}
          {demo
            ? 'Offline · recorded sample outputs'
            : status === 'Live'
              ? 'FastAPI connected'
              : 'Verified reference data'}{' '}
          <em /> COCO val2017
        </footer>
      </main>
      <dialog ref={dialog}>
        <form
          onSubmit={(e) => {
            e.preventDefault()
            const data = new FormData(e.currentTarget),
              url = String(data.get('url')).trim().replace(/\/+$/, '')
            if (url && !/^https:\/\/|^http:\/\/(localhost|127\.0\.0\.1)(:|\/|$)/i.test(url)) {
              e.currentTarget
                .querySelector('input')!
                .setCustomValidity('Use HTTPS or local loopback HTTP.')
              e.currentTarget.reportValidity()
              return
            }
            connect({ url, key: String(data.get('key')) })
            dialog.current?.close()
          }}
        >
          <div className="panelHead">
            <h2>
              <Settings2 />
              Connection settings
            </h2>
            <button className="icon" type="button" onClick={() => dialog.current?.close()}>
              <X />
            </button>
          </div>
          <div className="body controls">
            <label>
              FastAPI origin
              <input
                type="url"
                name="url"
                defaultValue={config.url}
                placeholder="Same origin / Vite proxy"
                onInput={(e) => e.currentTarget.setCustomValidity('')}
              />
            </label>
            <label>
              API key
              <input
                name="key"
                type="password"
                autoComplete="off"
                defaultValue={config.key}
                placeholder="X-API-Key"
              />
            </label>
            <p>
              Use a trusted API. Cross-origin servers must allow this site. The key stays in memory.
              Uploaded frames are sent only when you run inference or a burst.
            </p>
            <button className="primary">
              <RefreshCcw />
              Connect
            </button>
          </div>
        </form>
      </dialog>
    </>
  )
}

createRoot(document.getElementById('root')!).render(
  <MotionConfig reducedMotion="user">
    <App />
  </MotionConfig>,
)
