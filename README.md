---
title: RoomScan
emoji: 📐
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
---

<!-- The YAML block above only matters if this repo is pushed to a Hugging Face
     Space — it tells HF how to build/run the container. GitHub ignores it and
     just renders it as plain text, so it's safe to leave in either way. -->

# RoomScan

**Point your phone at any real-world object, get its true dimensions, and drop a to-scale 3D replica into your room — before you buy it.**

No app install. No depth sensor. No calibrated 3D catalog. Just a browser, a camera, and YOLOv8 + Gemini doing the rest.

Final Year Project — B.E. Information Technology, FCRIT, Navi Mumbai

---

## The problem

Product photos are shot with wide lenses that distort scale, and mentally fitting a 1.2 m sofa into a 3 m living room from a thumbnail is guesswork. Commercial AR tools like IKEA Place or Amazon AR View only work because the retailer hand-built a calibrated 3D model for every SKU. RoomScan works on **any arbitrary object** — no pre-built model required — by combining camera optics, server-side neural segmentation, an AI context agent, and a calibrated WebGL AR scene, delivered entirely through the browser.

## See it in action

Two full runs — one cylindrical object, one rectangular — captured end-to-end on a real device.

| Measure | AR Placement |
|---|---|
| ![Bottle detected and measured as cylindrical](docs/screenshots/01-measure-cylindrical.jpg) | ![Bottle placed at 1:1 scale in AR](docs/screenshots/02-ar-cylindrical.jpg) |
| *YOLOv8 detects the bottle, Gemini VLM tags it cylindrical + floor-resting, pinhole scale gives Ø23.7 × H41.3 cm* | *Placed on a table surface in AR, real bottle next to it for scale reference* |

| Measure (front view) | Measure (+ side view for depth) | AR Placement |
|---|---|---|
| ![Chair detected as rectangular, depth not yet captured](docs/screenshots/03-measure-rectangular.jpg) | ![Depth updated after side-view capture](docs/screenshots/04-measure-rectangular-sideview.jpg) | ![Chair placed at 1:1 scale in AR](docs/screenshots/05-ar-rectangular.jpg) |
| *W39.6 × H89.9 cm, depth still at the 0.6× fallback (23.8 cm)* | *A 90° side-view photo corrects depth to the real 43.1 cm* | *Chair dropped into the room, draggable/rotatable, pinch-to-scale* |

A circular-object case (e.g. a plate or round table) is implemented via the same code path as cylindrical (`CylinderGeometry` with flat caps) but hasn't been demoed on camera yet.

## Key features

- **Automatic object detection & segmentation** — YOLOv8n-seg returns a per-pixel mask, not just a box, so the AR texture is the object's actual silhouette, not a cropped rectangle.
- **AI shape & surface inference** — a Gemini VLM call runs *in parallel* with YOLO on every capture and proposes shape (rectangular / cylindrical / circular) and resting surface (floor / table / counter), which the user can accept or override.
- **Three independent measurement paths** — reference-object, EXIF-pinhole-distance, and pre-fed dimensions — so the app works whether or not you have a ruler, a known-size object, or a spec sheet handy.
- **True 1:1 scale AR** — the Three.js camera's field of view is derived from the phone's actual lens focal length (pinhole model), not guessed, so the virtual object is genuinely the size of the real one.
- **Gyroscope-tracked 3DoF camera** with a W3C-compliant quaternion pipeline (fixes the classic parabola-drift bug naive Euler implementations hit).
- **PWA shell** — installable, offline-capable app shell; the `/detect` endpoint always bypasses cache so detections are never stale.
- **Graceful degradation everywhere** — no Gemini key → manual shape/surface selection still works. No EXIF → falls back to a 27 mm-equivalent default. No side-view photo → a furniture-ergonomics depth heuristic keeps the AR box renderable.

## How it works

Every capture — live shutter or gallery upload — POSTs one JPEG to `/detect`. The server runs detection and AI context inference **concurrently**, then the client picks one of three math paths to turn pixels into centimetres before handing off to the AR view.

```mermaid
flowchart TD
    A["📷 Capture — live shutter or gallery upload"] --> B["POST /detect (multipart JPEG)"]
    B --> C["Flask: cv2.imdecode → resize ≤1280px → CLAHE (LAB L-channel)"]
    C --> D["ThreadPoolExecutor — runs both at once"]
    D --> E["Thread A: YOLOv8n-seg (conf 0.12)<br/>mask → tight bbox → BGRA cutout PNG"]
    D --> F["Thread B: Gemini 2.5-flash-lite VLM<br/>infers shape + resting surface"]
    E --> G["JSON: { image, objects[], context }"]
    F --> G
    G --> H["VLM auto-fills shape pill + surface chip<br/>(purple badge — user can override)"]
    H --> I{"Pick a measurement path"}
    I -->|"A · Reference object"| J["Tap reference bbox, then object bbox<br/>scale = known ref size ÷ ref px"]
    I -->|"B · EXIF + distance"| K["Pick distance (10–100cm)<br/>scale via pinhole: f_px = (fl/35)×max(W,H)"]
    I -->|"C · Pre-fed dimensions"| L["Quick Dims / filename / EXIF description<br/>YOLO only supplies the cutout texture"]
    J --> M["Optional 90° side-view photo → real depth<br/>else depth = width × 0.6 (furniture heuristic)"]
    K --> M
    L --> M
    M --> N["localStorage: ar_object_data + cam_exif"]
    N --> O["🕶️ ar.html — Three.js AR view"]
    O --> P["calcFOV(): diagonal pinhole model<br/>camera FOV = real lens FOV → true 1:1 scale"]
    O --> Q["Gyroscope → quaternion camera tracking<br/>(EMA-filtered, shortest-arc wrap)"]
    P --> R["Tap to place · drag to rotate · pinch to scale<br/>— same interaction regardless of which path got you here"]
    Q --> R
```

### The three measurement paths

| Path | What you do | How scale is derived | When to use it |
|---|---|---|---|
| **A — Reference object** | Pick a shape + a reference type (credit card, A4, US letter, A5, business card, 30 cm / 60 cm floor tile) from the top sheet. No distance entry needed — tap the reference's box, then the object's box. | Pixel-to-cm ratio from the known real size of the reference, since both it and the object sit at the same distance (perspective cancels out). | Most accurate path. Immune to lens/EXIF error entirely. |
| **B — EXIF + distance** | Pick roughly how far you're standing from the object (a 10–100 cm chip). No reference object needed in frame. | Pinhole model: `f_px = (focal_length/35) × max(W,H)`, then `scale = distance_cm / f_px`, using the phone's EXIF `FocalLengthIn35mmFilm` (falls back to a 27 mm-equivalent default if the browser stripped EXIF, which Chrome/Android does on live capture). | Fast, no physical reference needed — trade a bit of accuracy for convenience. |
| **C — Pre-fed dimensions** | Already know the size? Type it into the Quick Dims fields before uploading, or just upload a photo named like `chair_W50_H80_D45.jpg` — filename and EXIF description are both parsed automatically. | No pixel math at all — dimensions are taken directly. YOLO still runs, purely to supply the cutout texture for the AR mesh. | Cataloguing/warehouse-style workflows where the spec sheet is already known. |

All three converge on the same depth logic (side-view photo, or the 0.6×-width fallback) and the same AR view — the Gemini VLM auto-fill layer runs on top of *all* of them, not just one.

### Gemini VLM → UI mapping

The VLM's raw output is mapped to concrete UI state, not just displayed as text:

| Gemini `shape` | UI action | Gemini `surface` | UI action |
|---|---|---|---|
| `rectangular` | `setShape("rectangular")` | `floor` | `setSurfaceH(0)` |
| `cylindrical` | `setShape("cylindrical")` | `table` | `setSurfaceH(70)` |
| `circular` | `setShape("circular")` | `counter` | `setSurfaceH(90)` |

If the key is missing, the call times out, or Gemini returns something outside this vocabulary, `context` is simply omitted from the response and the UI behaves exactly as it did before the VLM existed — full graceful degradation, not a broken state.

### Why the AR is genuinely 1:1, not approximate

`ar.html`'s `calcFOV()` converts the phone's real focal length into a pixel focal length using the 35 mm-film diagonal constant (43.27 mm = √(36² + 24²)), then derives the exact vertical FOV for the Three.js `PerspectiveCamera`. Once the virtual and physical cameras share the same projection matrix, a box of `W × H × D` metres projects to the same pixel footprint as the real object at the same distance — that's the whole trick.

## Tech stack

| Layer | Technology | Role |
|---|---|---|
| Measurement UI | Vanilla JS, Canvas 2D, HTML/CSS | Camera view, tap-to-measure, drawer — no framework |
| AR overlay | Three.js r128 (CDN) | WebGL transparent canvas, `PerspectiveCamera`, gyro tracking |
| VLM agent | Gemini 2.5-flash-lite (REST) | Parallel shape/surface inference, zero-billing free tier |
| PWA shell | Service Worker | Network-first app pages, cache-first CDN assets, `/detect` never cached |
| HTTP server | Flask 2.x + Flask-CORS | `/detect`, `/ar`, static/template serving |
| ML inference | YOLOv8n-seg (Ultralytics) + OpenCV CLAHE | CPU segmentation, low-light contrast enhancement |

**Explicitly not used:** WebXR/ARCore/ARKit (no 6DoF SLAM), TensorFlow.js/ONNX.js (YOLO is server-side only), React/Vue (pure vanilla JS), any cloud Vision API besides Gemini, a database (state lives in `localStorage`).

## Project structure

```
roomscan/
├── app.py                  # Flask server — YOLO + Gemini VLM pipeline
├── requirements.txt
├── Dockerfile
├── .env.example
├── static/
│   ├── manifest.json
│   ├── sw.js                # PWA service worker (network-first)
│   ├── icon-192.png
│   └── icon-512.png
├── templates/
│   ├── index.html           # Phase 1 — capture + measurement UI
│   └── ar.html               # Phase 2 — Three.js AR view
├── yolov8n-seg.pt            # ~6.7 MB — committed directly, no LFS needed
└── docs/
    └── screenshots/          # Demo captures used in this README
```

## Running locally

```bash
git clone <your-repo-url>
cd roomscan
python -m venv venv
venv\Scripts\activate        # Windows — use `source venv/bin/activate` on macOS/Linux
pip install -r requirements.txt

cp .env.example .env         # then paste your Gemini key into .env (optional — see below)
python app.py                # → RoomScan Server is LIVE on port 5050
```

Then either open `http://localhost:5050` on the same machine, or expose it over HTTPS to test on a phone (camera + gyroscope APIs are blocked on plain HTTP by every mobile browser) — `ngrok http 5050` works for quick local demos, but see **Deployment** below for an always-on option.

`GEMINI_API_KEY` is optional — leave `.env` empty and the app runs identically, just without the auto shape/surface suggestions.

## Deployment

RoomScan needs a real running server (it does live inference), so GitHub alone can't host it — GitHub is where the *code* lives. The recommended host is **Hugging Face Spaces (Docker SDK)**:

| | Render (free) | HF Spaces (free CPU basic) |
|---|---|---|
| RAM | 512 MB | **16 GB** |
| CPU | 0.1 vCPU | 2 vCPU |
| Cold start | 30–60s after 15 min idle | Sleeps on idle, wakes on request |
| Credit card | Not required | Not required |

`ultralytics` + `opencv` + `torch` comfortably need more than 512 MB just to import — HF Spaces' headroom is the difference between "works" and "OOM-crashes on first request."

**Steps:**

1. Push this repo to GitHub as normal (`.env` stays out via `.gitignore` — only `.env.example` is committed).
2. On [huggingface.co/spaces](https://huggingface.co/spaces), create a new Space → SDK: **Docker** → link it to this GitHub repo (or push directly to the Space's own git remote — Spaces are just git repos).
3. In the Space's **Settings → Secrets**, add `GEMINI_API_KEY` with your real key. It's injected as an environment variable at runtime — it never touches the repo.
4. Push. The `Dockerfile` in this repo builds and starts the app automatically on port `7860`.
5. Your permanent HTTPS URL will look like `https://<username>-roomscan.hf.space` — no ngrok tunnel, no token to keep alive, no "you're about to visit an ngrok domain" warning page for anyone opening the link.

The frontend already talks to `/detect` and `/ar` with **relative paths** — no code change was needed to make it host-agnostic; only the port and the OpenCV package needed the two adjustments described below.

### What changed for deployment (and nothing else)

- `opencv-python` → `opencv-python-headless` in `requirements.txt` — slim Docker images don't ship `libGL.so.1`, which the GUI build of OpenCV needs and headless doesn't.
- `app.py`'s `app.run(port=5050)` now reads `PORT` from the environment (`os.environ.get("PORT", 5050)`), defaulting to 5050 locally and set to `7860` by the Dockerfile for HF Spaces. No other line in `app.py` was touched.
- `gunicorn` added as the production WSGI server (Flask's built-in dev server isn't meant to serve real traffic).
- `yolov8n-seg.pt` is now committed directly (6.7 MB, well under GitHub's limits) instead of being gitignored, so a fresh clone/container doesn't hit the `FileNotFoundError` guard in `app.py` before Ultralytics ever gets a chance to auto-download it.

## Known limitations

A few of these are fixed in this build; the rest are documented, honest trade-offs rather than surprises:

- **3DoF drift is a hardware limit, not a bug** — the gyroscope tracks rotation only. Walking or leaning shifts the real viewpoint while the virtual camera stays anchored at its origin. Only 6DoF platforms (ARCore/ARKit) with visual-inertial odometry solve this.
- **0.6× width depth heuristic** — when no side-view photo is taken, depth is estimated as `width × 0.6` (typical furniture proportions), not measured. The field is editable and a real side-view capture always overrides it.
- **EXIF-free devices fall back to 27 mm** — Chrome on Android strips EXIF from live camera frames; if the real lens is 24–30 mm, this introduces 10–25% error. The reference-object path (A) sidesteps this entirely.
- **`localStorage` has a ~5 MB ceiling** — a very high-res cutout PNG can exceed it; the app degrades gracefully to a flat-coloured box rather than crashing.
- **No COCO class filtering** — `conf=0.12` favors recall, so busy/cluttered scenes can surface false-positive boxes the user has to visually discard.
- **Portrait-only AR** — `manifest.json` locks orientation; landscape swaps the gyroscope's alpha/gamma semantics and isn't currently handled.

## Roadmap

- COCO furniture-class filtering (56–61) to cut false positives without raising `conf`
- IndexedDB instead of `localStorage` for cutout textures (removes the 5 MB ceiling)
- WebXR + `hit-test` on Chrome 111+/Android for real plane detection, removing the manual surface-height step entirely
- Gemini fallback already implemented as a 3-model chain (`flash-lite` → `flash` → `pro`) on rate-limit; next step is surfacing which model actually answered in the UI for transparency

## License

MIT — see [LICENSE](LICENSE).
