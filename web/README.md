# Astra • EdgeVision Bench

Use Python 3.12 and Node 22. From the repository root, install the benchmark dependencies and export the matched pair as described in the project README. If you already have the models, use the lean serving dependencies.

```sh
python -m pip install -r requirements-bench.txt
python -m src.export_onnx --num-calib 64 --per-channel --dynamic --quant-format qdq
EDGEVISION_ALLOW_UNAUTHENTICATED=1 python -m uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Use the unauthenticated opt-in on local loopback only. For protected servers set EDGEVISION_API_KEY and use Connection settings. EDGEVISION_MODEL_PATH selects the static QDQ model. EDGEVISION_FP32_MODEL_PATH defaults to the sibling yolov8n_fp32.onnx. The .manifest.json next to INT8 is required.

In another terminal, from this directory.

```sh
npm ci
npm run dev
```

The Vite proxy forwards /livez and /api to 127.0.0.1:8000. Override EDGEVISION_API at launch or deploy dist behind a same-origin reverse proxy. A separately hosted UI can use VITE_API_URL at build time or an HTTPS origin in Connection settings. For cross-origin access configure a trusted gateway for that specific UI origin, including OPTIONS and X-API-Key. Keys are kept in memory. Static hosting alone cannot execute Python.

## Controls and provenance

- Drag the comparison handle, use arrow keys or double-click to reset. Side by side shows both frames. Confidence filters existing predictions at or above the detector request cutoff of 0.25. FP32 boxes are cyan and INT8 boxes are green. Same-class pairs are matched one-to-one in descending FP32 confidence order. IoU ≥ .90 is kept, .50 to below .90 is shifted. Unmatched FP32 boxes are dropped, unmatched INT8 boxes added. These are visual comparisons, independent of ground truth.
- The gauge, footprint and benchmark panel reference the verified COCO run. The profiler displays individual ONNX INT8 compute times, excluding HTTP, queue, preprocessing and NMS. Bursts issue one comparison request per frame. Percentiles use nearest rank. The engine badge rechecks connectivity. An online API that refuses authentication or lacks graphs shows an error.
- The two original AI-generated frames are inspection assets, separate from COCO. Offline replay uses actual outputs from the repository export pipeline in [sample inference](https://github.com/Pranavdeshmukhhh/EdgeVision-Bench/actions/runs/49144782608) and [timing and reliability](https://github.com/Pranavdeshmukhhh/EdgeVision-Bench/actions/runs/49145363442). Timing replay is specific to that CI worker. The example uses a small manual set of foreground labels and is only for testing the analyzer. Uploads and custom analysis require a live API.
- See [the analysis contract](../per_class_sensitivity/README.md) for JSON, cutoffs, aggregation and undefined metrics. The bundled summary is compared against the live API during browser checks.

## Verification

With the model pair and server running, build and launch preview in this directory.

```sh
npx tsc --noEmit
npm run build
npx playwright install chromium
npm run preview -- --host 127.0.0.1 --port 4173 --strictPort
```

Run `node verify.mjs` in a second terminal. Run `OFFLINE=1 node verify.mjs` for recorded mode. Captures go to screenshots/. For a single downloadable file run `node portable.mjs` after building and open portable/Astra.html.
