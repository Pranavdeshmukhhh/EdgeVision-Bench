import { useLayoutEffect, useRef, useState } from 'react'
import {
  ChevronsLeftRight,
  Columns2,
  GalleryHorizontal,
  Maximize2,
  Minimize2,
  Scan,
  SlidersHorizontal,
} from 'lucide-react'
import { fmt, Match, pct, Source } from './api'

type Side = 'left' | 'right'
type Props = {
  source: Source
  matches: Match[]
  busy: boolean
  cutoff: number
  setCutoff: (n: number) => void
}
const colors = { Shifted: '#ffc265', Dropped: '#ff7589', Added: '#b7a2ff' }
function Layer({
  source,
  matches,
  side,
  split,
}: {
  source: Source
  matches: Match[]
  side: Side
  split: number | null
}) {
  const canvas = useRef<HTMLCanvasElement>(null),
    image = useRef<HTMLImageElement>(null)
  const [tip, hover] = useState<{ x: number; y: number; line: string } | null>(null)
  const left = side === 'left'
  const color = left ? '#42edff' : '#3effb4'
  useLayoutEffect(() => {
    const c = canvas.current!,
      img = image.current!,
      ctx = c.getContext('2d')!
    const draw = () => {
      if (!img.naturalWidth || !c.clientWidth) return
      const w = c.clientWidth,
        h = c.clientHeight,
        dpr = Math.min(window.devicePixelRatio, 3)
      c.width = w * dpr
      c.height = h * dpr
      ctx.scale(dpr, dpr)
      const sx = w / img.naturalWidth,
        sy = h / img.naturalHeight
      const font = w < 460 ? 10 : 12
      const labels: { x: number; y: number; len: number }[] = []
      ctx.font = '600 ' + font + 'px "JetBrains Mono",monospace'
      for (const m of matches) {
        const box = m[side]
        if (!box) continue
        const [l, t, r, b] = box.bbox
        const x = Math.max(1, l * sx),
          y = Math.max(1, t * sy),
          width = Math.min(w - 1, r * sx) - x,
          height = Math.min(h - 1, b * sy) - y
        if (width <= 0 || height <= 0) continue
        const ink = m.status === 'Kept' ? color : colors[m.status]
        ctx.strokeStyle = ink
        ctx.lineWidth = w < 460 ? 1.4 : 2
        ctx.fillStyle = ink + '0e'
        ctx.fillRect(x, y, width, height)
        ctx.strokeRect(x, y, width, height)
        const label = box.class_name + ' ' + box.confidence.toFixed(2)
        const len = Math.ceil(ctx.measureText(label).width) + 10
        const min = split === null || left ? 1 : (w * split) / 100 + 3
        const max = split === null || !left ? w - 1 : (w * split) / 100 - 3
        if (
          max - min < len ||
          x > max ||
          x + width < min ||
          Math.min(max, x + width) - Math.max(min, x) < 4
        )
          continue
        let tx = Math.max(min, Math.min(max - len, x))
        const lh = font + 7
        // Keep adjacent labels above the objects when horizontal space permits.
        for (const a of labels) {
          const shifted = a.x - len - 3
          if (
            Math.abs(a.y - y + lh) < lh + 1 &&
            tx < a.x &&
            tx + len >= a.x &&
            shifted >= min &&
            shifted + len > x + 2
          )
            tx = shifted
        }
        const ty = [y - lh, y + height, y - 2 * lh - 4, y + 1, y + height - lh].find(
          (v) =>
            v >= 1 &&
            v + lh < h &&
            !labels.some(
              (a) => a.x < tx + len + 1 && a.x + a.len + 1 > tx && Math.abs(v - a.y) < lh + 1,
            ),
        )
        if (ty === undefined) continue
        labels.push({ x: tx, y: ty, len })
        ctx.fillStyle = ink
        ctx.beginPath()
        ctx.roundRect(tx, ty, len, lh, 2)
        ctx.fill()
        ctx.fillStyle = '#031318'
        ctx.fillText(label, tx + 5, ty + font + 2)
      }
    }
    const resize = new ResizeObserver(draw)
    resize.observe(img)
    img.addEventListener('load', draw)
    let alive = true
    document.fonts.ready.then(() => {
      if (alive) draw()
    })
    draw()
    return () => {
      alive = false
      resize.disconnect()
      img.removeEventListener('load', draw)
    }
  }, [matches, source, side, split, color, left])
  return (
    <div
      className={'layer ' + side}
      style={{
        clipPath:
          split === null
            ? 'none'
            : left
              ? 'inset(0 ' + (100 - split) + '% 0 0)'
              : 'inset(0 0 0 ' + split + '%)',
      }}
    >
      <img src={source.url} alt={source.name} ref={image} draggable={false} />
      <canvas
        ref={canvas}
        aria-label={(left ? 'FP32' : 'INT8') + ' detections'}
        onPointerLeave={() => hover(null)}
        onPointerMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect(),
            img = image.current!
          const px = e.clientX - rect.left,
            py = e.clientY - rect.top
          const x = (px * img.naturalWidth) / rect.width,
            y = (py * img.naturalHeight) / rect.height
          const hit = matches.find((m) => {
            const b = m[side]?.bbox
            return b && x >= b[0] && y >= b[1] && x <= b[2] && y <= b[3]
          })
          if (!hit) {
            hover(null)
            return
          }
          const lo = split !== null && !left ? (rect.width * split) / 100 : 0
          const hi = split !== null && left ? (rect.width * split) / 100 : rect.width
          hover({
            x: Math.max(lo + 2, Math.min(px + 10, hi - 146)),
            y: Math.max(3, Math.min(py + 8, rect.height - 68)),
            line:
              hit[side]!.class_name +
              ' ' +
              pct(hit[side]!.confidence) +
              '\n' +
              hit.status +
              (hit.iou ? ' · IoU ' + fmt(hit.iou) : ''),
          })
        }}
      />
      {tip && (
        <div className="tip" style={{ left: tip.x, top: tip.y }}>
          {tip.line}
        </div>
      )}
    </div>
  )
}

export function Inspector({ source, matches, busy, cutoff, setCutoff }: Props) {
  const [split, move] = useState(47)
  const [dual, sideBySide] = useState(false)
  const [expanded, expand] = useState(false)
  const stage = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    const escape = (e: KeyboardEvent) => {
      if (e.key === 'Escape') expand(false)
    }
    window.addEventListener('keydown', escape)
    return () => window.removeEventListener('keydown', escape)
  }, [])
  return (
    <section className={'panel inspector ' + (expanded ? 'expanded' : '')}>
      <div className="panelHead">
        <h2>
          <Scan />
          Frame comparison
        </h2>
        <div className="flex items-center gap-2">
          <div className="toggle">
            <button title="Split view" aria-pressed={!dual} onClick={() => sideBySide(false)}>
              <GalleryHorizontal />
              <span>Split</span>
            </button>
            <button title="Side by side" aria-pressed={dual} onClick={() => sideBySide(true)}>
              <Columns2 />
              <span>Side by side</span>
            </button>
          </div>
          <button
            className="icon"
            title={expanded ? 'Exit fullscreen' : 'Fullscreen'}
            onClick={() => expand(!expanded)}
          >
            {expanded ? <Minimize2 /> : <Maximize2 />}
          </button>
        </div>
      </div>
      <div className="viewer">
        <div className={'stage ' + (dual ? 'dual' : 'curtain')} ref={stage}>
          {(['left', 'right'] as const).map((side) => (
            <Layer
              key={side + source.url}
              {...{ source, side, matches }}
              split={dual ? null : split}
            />
          ))}
          <div className="tag fp">
            <i />
            FP32
          </div>
          <div className="tag q">
            <i />
            INT8 QDQ
          </div>
          {!dual && (
            <div className="seam" style={{ left: split + '%' }}>
              <button
                role="slider"
                aria-label="Comparison split"
                aria-valuemin={2}
                aria-valuemax={98}
                aria-valuenow={split}
                onKeyDown={(e) => {
                  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight')
                    move(Math.min(98, Math.max(2, split + (e.key === 'ArrowLeft' ? -2 : 2))))
                  if (e.key === 'Home') move(2)
                  if (e.key === 'End') move(98)
                }}
                onDoubleClick={() => move(50)}
                onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)}
                onPointerMove={(e) => {
                  if (!e.currentTarget.hasPointerCapture(e.pointerId)) return
                  const rect = stage.current!.getBoundingClientRect()
                  move(
                    Math.round(
                      Math.min(98, Math.max(2, ((e.clientX - rect.left) * 100) / rect.width)),
                    ),
                  )
                }}
              >
                <ChevronsLeftRight />
              </button>
            </div>
          )}
          {busy && (
            <div className="scanning">
              <b />
              Scanning frame
            </div>
          )}
        </div>
      </div>
      <div className="under">
        <div className="legend">
          {(['Kept', 'Shifted', 'Dropped', 'Added'] as const).map((s) => (
            <span key={s} className={s}>
              <i />
              {s} <b>{matches.filter((m) => m.status === s).length}</b>
            </span>
          ))}
        </div>
        <label className="cut">
          <SlidersHorizontal />
          Confidence
          <input
            type="range"
            min={25}
            max={95}
            value={Math.round(cutoff * 100)}
            onChange={(e) => setCutoff(+e.target.value / 100)}
          />
          <b>{fmt(cutoff)}</b>
        </label>
      </div>
    </section>
  )
}
