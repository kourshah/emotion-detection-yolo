// detector.js - YOLO (Ultralytics ONNX export) helpers for in-browser emotion detection.
// Pure functions, no DOM access, so they can be tested outside the browser.

export const CLASS_NAMES = ["Disgust", "Fear", "Happy", "Sad", "Surprise", "Angry", "Neutral"];

// Letterbox geometry: scale the frame to fit an S x S square, keep aspect ratio, pad the rest.
export function letterbox(srcW, srcH, size) {
  const r = Math.min(size / srcW, size / srcH);
  const w = Math.round(srcW * r);
  const h = Math.round(srcH * r);
  return { r, w, h, padX: Math.floor((size - w) / 2), padY: Math.floor((size - h) / 2) };
}

// RGBA pixels (size x size, already letterboxed) -> Float32 CHW tensor data in [0, 1].
export function rgbaToCHW(rgba, size) {
  const area = size * size;
  const out = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    out[i] = rgba[i * 4] / 255;
    out[area + i] = rgba[i * 4 + 1] / 255;
    out[2 * area + i] = rgba[i * 4 + 2] / 255;
  }
  return out;
}

function iou(a, b) {
  const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return union > 0 ? inter / union : 0;
}

// Ultralytics YOLOv8/YOLO11 ONNX output: shape [1, 4 + nc, N], rows = cx, cy, w, h, class scores.
// Returns boxes in original frame pixels, one label per face (class-agnostic NMS).
export function postprocess(data, dims, geo, srcW, srcH, conf = 0.4, iouThr = 0.45) {
  const channels = dims[1];
  const n = dims[2];
  const nc = channels - 4;
  const candidates = [];
  for (let i = 0; i < n; i++) {
    let best = -1, score = 0;
    for (let c = 0; c < nc; c++) {
      const s = data[(4 + c) * n + i];
      if (s > score) { score = s; best = c; }
    }
    if (score < conf) continue;
    const cx = data[i], cy = data[n + i], w = data[2 * n + i], h = data[3 * n + i];
    const clamp = (v, max) => Math.min(Math.max(v, 0), max);
    candidates.push({
      x1: clamp((cx - w / 2 - geo.padX) / geo.r, srcW),
      y1: clamp((cy - h / 2 - geo.padY) / geo.r, srcH),
      x2: clamp((cx + w / 2 - geo.padX) / geo.r, srcW),
      y2: clamp((cy + h / 2 - geo.padY) / geo.r, srcH),
      score,
      cls: best,
      label: CLASS_NAMES[best] ?? `class ${best}`,
    });
  }
  candidates.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const c of candidates) {
    if (kept.every((k) => iou(k, c) < iouThr)) kept.push(c);
    if (kept.length >= 20) break;
  }
  return kept;
}
