import snapshot from './verified.json'
import replay from './replay.json'

export { snapshot, replay }
export type Sample = keyof typeof replay
export type Pair = typeof replay.city
export type Box = Pair['fp32']['detections'][number]
export type Summary = typeof snapshot
export type Connection = { url: string; key: string }
export type Mode = 'Connecting' | 'Live' | 'Demo Mode' | 'API error'
export type Bin = {
  low: number
  high: number
  count: number
  confidence: number | null
  accuracy: number | null
}
export type Metric = {
  ap50_95: number | null
  ap50: number | null
  ece: number | null
  reliability: Bin[]
}
export type Result = {
  classes: {
    category_id: number
    name: string
    support: number
    fp32: Metric
    int8: Metric
    delta_map_pp: number | null
    iou_shift: number | null
    ece_drift: number | null
    delta_precision: number
    delta_recall: number | null
    fp_added: number
    fp_removed: number
    fn_added: number
    fn_removed: number
  }[]
  delta_map_pp: number | null
}
export type Source = { url: string; name: string; sample?: Sample; file?: File }
export const samples: Source[] = [
  { url: '/city.png', sample: 'city', name: 'City crossing' },
  { url: '/park.png', sample: 'park', name: 'Lakeside park' },
]
export const message = (e: unknown) => (e instanceof Error ? e.message : 'Request failed')
export const fmt = (v: number | null, d = 2) => (v === null ? '—' : v.toFixed(d))
export const signed = (v: number | null, d = 2) => (v === null ? '—' : (v > 0 ? '+' : '') + fmt(v, d))
export const pct = (v: number) => (100 * v).toFixed(1) + '%'

export async function online({ url }: Connection) {
  if (!url && location.protocol === 'file:') return false
  try {
    const res = await fetch(url + '/livez', { signal: AbortSignal.timeout(5000), cache: 'no-store' })
    if (
      res.status === 404 ||
      res.status === 502 ||
      res.status === 504 ||
      (res.status === 500 && !res.headers.has('x-request-id'))
    )
      return false
    if (!res.ok) return true // do not silently mask gateway/auth failures
    return res.headers.get('content-type')?.includes('json') && (await res.json()).status === 'alive'
  } catch {
    return false
  }
}

export class ApiError extends Error {
  constructor(readonly status: number, detail: string) {
    super(detail)
  }
}

export async function api<T>(config: Connection, path: string, body?: FormData | string): Promise<T> {
  const headers = new Headers()
  if (config.key) headers.set('X-API-Key', config.key)
  if (typeof body === 'string') headers.set('Content-Type', 'application/json')
  const res = await fetch(config.url + '/api/v1/' + path, {
    method: body ? 'POST' : 'GET',
    body,
    headers,
    redirect: 'error',
    signal: AbortSignal.timeout(60000),
  })
  const value = await res.json().catch(() => null)
  if (!res.ok || !value) {
    const detail = value?.detail
    const msg = Array.isArray(detail)
      ? detail
          .slice(0, 3)
          .map((d) => d.loc.join('.') + ' ' + d.msg)
          .join(' · ')
      : detail
    throw new ApiError(res.status, msg || 'API returned HTTP ' + res.status)
  }
  return value
}

export async function frameBlob(source: Source) {
  if (source.file) return source.file
  const res = await fetch(source.url)
  if (!res.ok) throw new Error('Sample image unavailable')
  return res.blob()
}
export function compare(config: Connection, blob: Blob) {
  const data = new FormData()
  data.set('file', blob, 'frame')
  return api<Pair>(config, 'infer/compare', data)
}

export type Match = {
  left?: Box
  right?: Box
  status: 'Kept' | 'Shifted' | 'Dropped' | 'Added'
  iou?: number
}
function overlap(a: Box, b: Box) {
  const [x, y, X, Y] = a.bbox,
    [l, t, r, d] = b.bbox
  const area =
    Math.max(0, Math.min(X, r) - Math.max(x, l)) * Math.max(0, Math.min(Y, d) - Math.max(y, t))
  return area / ((X - x) * (Y - y) + (r - l) * (d - t) - area || 1)
}
export function associate(pair: Pair | null, cutoff: number): Match[] {
  if (!pair) return []
  const pass = (b: Box) => b.confidence >= cutoff
  const remaining = pair.int8.detections.filter(pass)
  const matches = pair.fp32.detections.filter(pass).map((left): Match => {
    let best = -1,
      iou = 0
    remaining.forEach((b, i) => {
      const value = overlap(left, b)
      if (left.class_id === b.class_id && value > iou) {
        best = i
        iou = value
      }
    })
    if (iou < 0.5) return { left, status: 'Dropped' }
    return { left, right: remaining.splice(best, 1)[0], iou, status: iou < 0.9 ? 'Shifted' : 'Kept' }
  })
  for (const right of remaining) matches.push({ right, status: 'Added' })
  return matches
}
