from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from ultralytics import YOLO
import cv2
import numpy as np
import base64
import os
import json
import concurrent.futures
import requests
from dotenv import load_dotenv

# ── Load .env FIRST ──────────────────────────────────────────────────
load_dotenv()

app = Flask(__name__)
CORS(app)

# ════════════════════════════════════════════════════════
#  CONFIG
# ════════════════════════════════════════════════════════

# CHANGE 1: yolov8n-seg (Nano) — ~3x faster on CPU, ~3% mAP regression vs s-seg.
# For close-range furniture at conf=0.12, accuracy difference is negligible in practice.
# To revert: change 'n' back to 's'.
MODEL_PATH = "yolov8n-seg.pt"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"{MODEL_PATH} not found. Download with:\n"
        f"  python -c \"from ultralytics import YOLO; YOLO('{MODEL_PATH}')\""
    )

model = YOLO(MODEL_PATH)
model.to("cpu")

# ── Gemini VLM config ─────────────────────────────────────────────────
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# CHANGE 2: Fallback chain — tried in order on 429 or timeout.
# All three are free-tier, zero billing required.
#   gemini-2.5-flash-lite  15 RPM / 1,000 RPD  <- preferred
#   gemini-2.5-flash       10 RPM /   250 RPD  <- fallback
#   gemini-2.5-pro          5 RPM /   100 RPD  <- last resort
_VLM_MODELS = [
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
]
_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

if GEMINI_API_KEY:
    print(f"[RoomScan] Gemini VLM ENABLED  chain: {' -> '.join(_VLM_MODELS)}")
else:
    print("[RoomScan] GEMINI_API_KEY not set — VLM disabled.")

# ════════════════════════════════════════════════════════
#  VLM CONTEXT AGENT  (REST — fallback chain)
# ════════════════════════════════════════════════════════
_VLM_PROMPT = """Analyze this image. Focus on the MAIN or LARGEST object visible.

1. SHAPE — choose EXACTLY ONE:
   "rectangular"  boxes, furniture, appliances, books, bags, anything boxy
   "cylindrical"  bottles, vases, cups, mugs, lamps, tubes, cans, columns
   "circular"     round flat objects, plates, round tables, discs

2. SURFACE — what surface is the object resting on:
   "floor"    object on the floor or ground
   "table"    object on a dining table, coffee table, desk (approx 70 cm high)
   "counter"  object on kitchen/bathroom counter, worktop (approx 90 cm high)

3. FIT_TIP — ONE practical sentence (max 18 words) about whether this object suits the space.
   Focus on size fit, room type, or practical use. Be specific, not generic.
   Examples:
     "A wardrobe this size is ideal for a standard bedroom corner."
     "This sofa suits a medium living room; ensure 80 cm clearance on each side."
     "A dining table on a counter suggests a compact kitchen or workspace setup."

Reply with ONLY this JSON — no markdown, no code block, no explanation:
{"shape": "rectangular", "surface": "floor", "fit_tip": "Fits well in a standard bedroom or living room."}"""


def _try_vlm_model(model_name, b64_img):
    """Single model attempt. Returns parsed dict, None (skip silently), or raises
    ValueError('RATE_LIMITED') to signal: try the next model."""
    url = f"{_GEMINI_BASE}/{model_name}:generateContent"
    payload = {
        "contents": [{
            "parts": [
                {"text": _VLM_PROMPT},
                {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}}
            ]
        }],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 128}
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": GEMINI_API_KEY,
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=15)
    data = resp.json()

    if resp.status_code == 429:
        print(f"[VLM] {model_name} -> 429 RATE LIMITED — trying next model")
        raise ValueError("RATE_LIMITED")

    if resp.status_code != 200:
        print(f"[VLM] {model_name} -> HTTP {resp.status_code}: "
              f"{data.get('error', {}).get('message', '')[:80]}")
        return None   # non-retryable error, give up

    raw = data["candidates"][0]["content"]["parts"][0]["text"].strip()

    # Strip accidental markdown fences
    if "```" in raw:
        for part in raw.split("```"):
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            if part.startswith("{"):
                raw = part
                break

    parsed = json.loads(raw)
    valid_shapes   = {"rectangular", "cylindrical", "circular"}
    valid_surfaces = {"floor", "table", "counter"}

    shape   = str(parsed.get("shape",   "")).lower().strip()
    surface = str(parsed.get("surface", "")).lower().strip()

    if shape not in valid_shapes or surface not in valid_surfaces:
        print(f"[VLM] {model_name} -> unexpected values {parsed} — discarding")
        return None

    fit_tip = str(parsed.get("fit_tip", "")).strip()
    # Sanity check: must be a non-empty sentence, not JSON noise
    if len(fit_tip) < 8 or fit_tip.startswith("{"):
        fit_tip = ""

    print(f"[VLM] {model_name} -> shape={shape}, surface={surface}, tip={'yes' if fit_tip else 'none'}")
    result = {"shape": shape, "surface": surface}
    if fit_tip:
        result["fit_tip"] = fit_tip
    return result


def get_vlm_context(img_bytes):
    """Walk the fallback chain. Returns {shape, surface} on first success, else None."""
    if not GEMINI_API_KEY:
        return None

    b64_img = base64.b64encode(img_bytes).decode("utf-8")

    for model_name in _VLM_MODELS:
        try:
            result = _try_vlm_model(model_name, b64_img)
            if result is not None:
                return result
            # None = non-retryable error for this model — stop chain
            break
        except ValueError as e:
            if str(e) == "RATE_LIMITED":
                continue          # 429 — move to next model
            print(f"[VLM] unexpected ValueError from {model_name}: {e}")
            break
        except requests.exceptions.Timeout:
            print(f"[VLM] {model_name} -> timeout — trying next")
            continue
        except Exception as e:
            print(f"[VLM] {model_name} -> {e}")
            break   # network / key error: no point retrying other models

    print("[VLM] All models exhausted — proceeding without context")
    return None


# ════════════════════════════════════════════════════════
#  YOLO DETECTION  (unchanged except model path above)
# ════════════════════════════════════════════════════════
def detect_objects_base64(raw_bytes):
    if not raw_bytes:
        raise ValueError("Empty image file")

    npimg = np.frombuffer(raw_bytes, np.uint8)
    img   = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image format")

    h, w = img.shape[:2]
    if max(h, w) > 1280:
        s   = 1280 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)),
                         interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    enh = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    results = model(enh, conf=0.12, verbose=False)
    r       = results[0]

    annotated = img.copy()
    objects   = []

    if r.masks is None or r.boxes is None:
        _, buf = cv2.imencode(".jpg", annotated)
        return base64.b64encode(buf).decode(), objects

    for idx, (box, mask) in enumerate(zip(
            r.boxes.xyxy.cpu().numpy(),
            r.masks.data.cpu().numpy())):

        yx1, yy1, yx2, yy2 = map(int, box)
        mask_bin = (cv2.resize(mask, (img.shape[1], img.shape[0]))
                    > 0.5).astype(np.uint8) * 255

        cnts, _ = cv2.findContours(
            mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            x, y, bw, bh = cv2.boundingRect(max(cnts, key=cv2.contourArea))
            tx1, ty1, tx2, ty2 = x, y, x + bw, y + bh
        else:
            tx1, ty1, tx2, ty2 = yx1, yy1, yx2, yy2

        rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        rgba[:, :, 3] = mask_bin
        cutout = rgba[ty1:ty2, tx1:tx2]
        if cutout.size == 0:
            continue

        _, cb = cv2.imencode(".png", cutout)
        cb64  = base64.b64encode(cb).decode()

        cv2.rectangle(annotated, (tx1, ty1), (tx2, ty2), (0, 220, 0), 2)
        cv2.rectangle(annotated, (yx1, yy1), (yx2, yy2), (200, 120, 0), 1)

        objects.append({
            "idx":     idx,
            "x1": tx1, "y1": ty1, "x2": tx2, "y2": ty2,
            "bbox_x1": yx1, "bbox_y1": yy1, "bbox_x2": yx2, "bbox_y2": yy2,
            "cutout":  "data:image/png;base64," + cb64,
        })

    _, pb = cv2.imencode(".jpg", annotated)
    return base64.b64encode(pb).decode(), objects


# ════════════════════════════════════════════════════════
#  ROUTES
# ════════════════════════════════════════════════════════
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/favicon.ico")
def favicon():
    return "", 204

@app.route("/sw.js")
def service_worker():
    resp = send_from_directory(
        "static", "sw.js", mimetype="application/javascript")
    resp.headers["Service-Worker-Allowed"] = "/"
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return resp

@app.route("/detect", methods=["POST"])
def detect():
    if "scene_image" not in request.files:
        return jsonify({"error": "No image provided"}), 400
    try:
        raw_bytes = request.files["scene_image"].read()
        if not raw_bytes:
            return jsonify({"error": "Empty image"}), 400

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            yolo_fut = ex.submit(detect_objects_base64, raw_bytes)
            vlm_fut  = ex.submit(get_vlm_context, raw_bytes)
            preview, objects = yolo_fut.result()
            context          = vlm_fut.result()

        response_data = {
            "image":   "data:image/jpeg;base64," + preview,
            "objects": objects,
        }
        if context is not None:
            response_data["context"] = context

        return jsonify(response_data)

    except Exception as e:
        print("DETECTION ERROR:", e)
        return jsonify({"image": "", "objects": [], "error": str(e)}), 200

@app.route("/ar")
def ar_view():
    return render_template("ar.html")

if __name__ == "__main__":
    # PORT is read from the environment so the same code runs locally (defaults
    # to 5050, matching cmd_commands.txt / the ngrok setup) and on hosts that
    # require a fixed port (e.g. Hugging Face Spaces expects 7860 — set via
    # the Dockerfile ENV PORT=7860). No other behavior changes.
    port = int(os.environ.get("PORT", 5050))
    print(f"RoomScan Server is LIVE on port {port}...")
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)
