import { useState } from 'react'
import { Boxes, ChartScatter, GitFork, Microchip } from 'lucide-react'
import { fmt, Summary } from './api'

const names = ['PyTorch FP32', 'ONNX FP32', 'ONNX Static INT8', 'OpenVINO FP32']
const labels = ['PyTorch FP32', 'ONNX FP32', 'INT8 QDQ', 'OpenVINO']
const colors = ['#5c94ff', '#34dbff', '#30ecaf', '#ffbf63']
const stages = [
  [
    'YOLOv8n',
    'FP32 weights and activations. The benchmark counts parameter memory for the PyTorch model.',
  ],
  [
    'Opset 17',
    'Dynamic batch, 3 × 640 × 640 FP32 input. Shared letterbox preprocessing and per-class NMS.',
  ],
  [
    'Static per-channel QDQ',
    '64 COCO128 calibration images. Signed INT8 weights and UINT8 activations with FP32 detection head exclusions.',
  ],
  [
    'OpenVINO IR',
    'FP32 CPU graph, fixed batch 1, 3 × 640 × 640. Native OpenVINO 2026.5 CPU runtime.',
  ],
]
export function Explorer({ summary, pipeline }: { summary: Summary; pipeline: boolean }) {
  const [selected, select] = useState(2)
  const models = names.map((n) => summary.models.find((m) => m.name === n)!)
  const chosen = models[selected]
  const x = (i: number) => 60 + (models[i].mean_ms - 20) * 10
  const y = (ap: number) => 265 - (ap - 0.365) * 7600
  const ci = summary.ci95_pp.map((pp) => y(models[1].map50_95 + pp / 100))
  return (
    <div className="layout">
      <section className="panel">
        <div className="panelHead">
          <h2>
            {pipeline ? <GitFork /> : <ChartScatter />}
            {pipeline ? 'Quantization pipeline' : 'Pareto frontier'}
          </h2>
        </div>
        <div className="body">
          {pipeline ? (
            <div className="flow">
              <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden>
                <path d="M50 15V53 M50 53V60Q50 65 45 65H26Q23 65 23 69V85 M50 53V60Q50 65 55 65H74Q77 65 77 69V85" />
              </svg>
              {models.map((m, i) => (
                <button
                  key={m.name}
                  className={'node n' + i}
                  aria-pressed={selected === i}
                  onClick={() => select(i)}
                  style={{ color: colors[i] }}
                >
                  <Microchip />
                  {labels[i]}
                  <small>{fmt(m.mean_ms)} ms</small>
                </button>
              ))}
            </div>
          ) : (
            <>
              <svg
                className="pareto"
                viewBox="0 0 535 315"
                aria-label="Latency versus mAP at IoU 50 to 95"
              >
                <text x="18" y="18">
                  mAP@50:95
                </text>
                {[0.365, 0.37, 0.375, 0.38, 0.385, 0.39, 0.395].map((a) => (
                  <g key={a}>
                    <path d={'M60 ' + y(a) + 'H504'} />
                    <text x="9" y={y(a) + 5}>
                      {fmt(a, 3)}
                    </text>
                  </g>
                ))}
                {[20, 30, 40, 50, 60].map((a) => (
                  <text key={a} x={52 + (a - 20) * 10} y="286">
                    {a}
                  </text>
                ))}
                <text x="225" y="310">
                  Latency (ms)
                </text>
                <line
                  x1={x(2)}
                  y1={ci[0]}
                  x2={x(2)}
                  y2={ci[1]}
                  stroke="#37f5bb"
                  strokeWidth={32}
                  opacity=".18"
                />
                <line x1={x(2)} y1={ci[0]} x2={x(2)} y2={ci[1]} stroke="#37f5bb" />
                <line
                  x1={x(2)}
                  y1={y(models[2].map50_95)}
                  x2={x(1)}
                  y2={y(models[1].map50_95)}
                  stroke="#40ecc0"
                  strokeDasharray="5 4"
                />
                {models.map((m, i) => (
                  <g
                    key={m.name}
                    onMouseEnter={() => select(i)}
                    onClick={() => select(i)}
                    className="cursor-pointer"
                  >
                    <circle
                      cx={x(i)}
                      cy={y(m.map50_95)}
                      r={Math.sqrt(m.model_size_mb) * 3.5}
                      stroke={colors[i]}
                      fill={colors[i]}
                      fillOpacity={selected === i ? 1 : 0.32}
                    />
                    <text
                      x={x(i) + [-45, -87, 24, 11][i]}
                      y={y(m.map50_95) + [-23, -23, 6, 30][i]}
                      style={{ fill: colors[i] }}
                    >
                      {labels[i]}
                    </text>
                  </g>
                ))}
              </svg>
              <p>
                Circle area represents MB. The green band projects the paired 95% ΔmAP interval [
                {summary.ci95_pp.join(', ')}] pp from FP32 parity. Lower latency and higher AP are
                better.
              </p>
            </>
          )}
          <div className="models">
            {models.map((m, i) => (
              <button key={m.name} aria-pressed={i === selected} onClick={() => select(i)}>
                <i style={{ background: colors[i] }} />
                {labels[i]}
              </button>
            ))}
          </div>
        </div>
      </section>
      <section className="panel">
        <div className="panelHead">
          <h2>
            <Boxes />
            {chosen.name}
          </h2>
        </div>
        <div className="body">
          <h3 style={{ color: colors[selected] }}>{stages[selected][0]}</h3>
          <p>{stages[selected][1]}</p>
          <div className="spread">
            Latency<b>{fmt(chosen.mean_ms)} ms</b>
          </div>
          <div className="spread">
            Throughput<b>{fmt(chosen.fps)} FPS</b>
          </div>
          <div className="spread">
            mAP@50:95<b>{fmt(chosen.map50_95, 4)}</b>
          </div>
          <div className="spread">
            Model size<b>{fmt(chosen.model_size_mb)} MB</b>
          </div>
          <div className="spread">
            vs PyTorch<b>{fmt(chosen.speedup_vs_pytorch_fp32)}×</b>
          </div>
          <p>
            {summary.dataset} · {summary.images} images · 4 threads
          </p>
        </div>
      </section>
    </div>
  )
}
