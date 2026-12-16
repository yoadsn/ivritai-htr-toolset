/**
 * 100% Client-Side Strategy 2 Ink Separation Pipeline (ONNX Runtime Web: WebGPU + WASM CPU fallback).
 *
 * Exact JS port of:
 *   Stage 1 (InkRegionDetector ConvNeXt-Tiny FPN v2)
 *     -> Connected-Components Merged/Padded ROI Extraction
 *     -> Exact 2D Euclidean Distance Transform + Separable Gaussian Paper-Fill (p_page >= 0.50, dilate=0)
 *     -> Stage 2 (9-ch R_lum InkSepUNet v14b, Hann-windowed 384x384 tiles, >=64px reflect pad)
 *     -> Soft-Clipped Compositing onto Blank Canvas
 */

import * as ort from './vendor/ort/ort.webgpu.min.mjs';

const MODEL_CACHE_NAME = 'ink-sep-strategy2-onnx-v5';
const STAGE1_URL = './models/stage1_ink_region.onnx?v=5';
const STAGE2_URL = './models/stage2_ink_sep.onnx?v=5';
const MANIFEST_URL = './models/manifest.json?v=5';

ort.env.wasm.wasmPaths = new URL('./vendor/ort/', import.meta.url).href;
ort.env.wasm.simd = true;
ort.env.wasm.numThreads = self.crossOriginIsolated
  ? Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4)))
  : 1;

export async function probeRuntimeCapabilities() {
  const info = {
    webgpuAvailable: false,
    shaderF16: false,
    adapterDesc: 'Not available',
    crossOriginIsolated: Boolean(self.crossOriginIsolated),
    wasmThreads: ort.env.wasm.numThreads,
    hardwareConcurrency: navigator.hardwareConcurrency || 1,
  };
  if (typeof navigator !== 'undefined' && 'gpu' in navigator && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (adapter) {
        info.webgpuAvailable = true;
        info.shaderF16 = adapter.features ? adapter.features.has('shader-f16') : false;
        const ai = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : null);
        if (ai) {
          const parts = [ai.vendor, ai.architecture, ai.description].filter(Boolean);
          info.adapterDesc = parts.length ? parts.join(' · ') : 'WebGPU Adapter Ready';
        } else {
          info.adapterDesc = 'WebGPU Adapter Ready';
        }
      }
    } catch (err) {
      info.adapterDesc = `WebGPU probe failed: ${err?.message || err}`;
    }
  }
  return info;
}

export async function fetchManifest() {
  const res = await fetch(MANIFEST_URL);
  if (!res.ok) throw new Error(`Failed to fetch model manifest (${res.status})`);
  return res.json();
}

async function fetchModelBytesCached(url, label, onProgress) {
  let cache = null;
  try {
    if ('caches' in self) cache = await caches.open(MODEL_CACHE_NAME);
  } catch (_) {
    cache = null;
  }

  if (cache) {
    const hit = await cache.match(url);
    if (hit && hit.ok) {
      if (onProgress) onProgress({ label, loaded: 1, total: 1, cached: true });
      return { bytes: new Uint8Array(await hit.arrayBuffer()), cached: true };
    }
  }

  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to download ${label} (${res.status})`);
  const total = Number(res.headers.get('content-length') || 0);

  if (!res.body || !total) {
    const buf = await res.arrayBuffer();
    if (cache) {
      try {
        await cache.put(url, new Response(buf.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } }));
      } catch (_) {}
    }
    if (onProgress) onProgress({ label, loaded: buf.byteLength, total: buf.byteLength, cached: false });
    return { bytes: new Uint8Array(buf), cached: false };
  }

  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    if (onProgress) onProgress({ label, loaded, total, cached: false });
  }
  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const ch of chunks) {
    merged.set(ch, offset);
    offset += ch.byteLength;
  }
  if (cache) {
    try {
      await cache.put(url, new Response(merged.buffer.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } }));
    } catch (_) {}
  }
  return { bytes: merged, cached: false };
}

export async function clearModelCache() {
  if ('caches' in self) {
    await caches.delete(MODEL_CACHE_NAME);
  }
}

export class BrowserInkSepEngine {
  constructor() {
    this.stage1Session = null;
    this.stage2Session = null;
    this.activeProvider = null;
    this.stage1Provider = null;
    this.stage2Provider = null;
    this.loadMs = 0;
    this.cachedModels = { stage1: false, stage2: false };
    this._stage1Bytes = null;
    this._stage2Bytes = null;
  }

  async dispose() {
    if (this.stage1Session) {
      try { await this.stage1Session.release(); } catch (_) {}
      this.stage1Session = null;
    }
    if (this.stage2Session) {
      try { await this.stage2Session.release(); } catch (_) {}
      this.stage2Session = null;
    }
    this.activeProvider = null;
  }

  async _createSession(bytes, preferredMode) {
    const optsBase = {
      graphOptimizationLevel: 'all',
    };
    const candidates =
      preferredMode === 'webgpu'
        ? ['webgpu']
        : preferredMode === 'wasm'
          ? ['wasm']
          : ['webgpu', 'wasm'];

    let lastErr = null;
    for (const ep of candidates) {
      try {
        const sess = await ort.InferenceSession.create(bytes, {
          ...optsBase,
          executionProviders: [ep],
        });
        return { session: sess, provider: ep };
      } catch (err) {
        lastErr = err;
        if (preferredMode !== 'auto') throw err;
        console.warn(`[ink-sep] Provider '${ep}' unavailable, falling back:`, err?.message || err);
      }
    }
    throw lastErr || new Error('No ONNX Runtime Web execution provider succeeded');
  }

  async ensureLoaded(preferredMode = 'auto', onStatus = null) {
    const wantChange =
      !this.stage1Session ||
      !this.stage2Session ||
      (preferredMode === 'webgpu' && this.activeProvider !== 'webgpu') ||
      (preferredMode === 'wasm' && this.activeProvider !== 'wasm');

    if (!wantChange) return;

    await this.dispose();
    const t0 = performance.now();

    if (!this._stage1Bytes) {
      if (onStatus) onStatus('Downloading Stage 1 (InkRegionDetector · 61 MB)…', 0.05);
      const r1 = await fetchModelBytesCached(STAGE1_URL, 'Stage 1', ({ loaded, total, cached }) => {
        if (onStatus) {
          const pct = total ? loaded / total : 0.5;
          onStatus(
            cached
              ? 'Loaded Stage 1 from browser cache'
              : `Downloading Stage 1: ${(loaded / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB`,
            0.05 + 0.45 * pct
          );
        }
      });
      this._stage1Bytes = r1.bytes;
      this.cachedModels.stage1 = r1.cached;
    }

    if (!this._stage2Bytes) {
      if (onStatus) onStatus('Downloading Stage 2 (InkSep-UNet v14b · 17.5 MB)…', 0.52);
      const r2 = await fetchModelBytesCached(STAGE2_URL, 'Stage 2', ({ loaded, total, cached }) => {
        if (onStatus) {
          const pct = total ? loaded / total : 0.5;
          onStatus(
            cached
              ? 'Loaded Stage 2 from browser cache'
              : `Downloading Stage 2: ${(loaded / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB`,
            0.52 + 0.25 * pct
          );
        }
      });
      this._stage2Bytes = r2.bytes;
      this.cachedModels.stage2 = r2.cached;
    }

    if (onStatus) onStatus(`Initializing Stage 1 session (${preferredMode.toUpperCase()})…`, 0.80);
    const s1 = await this._createSession(this._stage1Bytes, preferredMode);
    this.stage1Session = s1.session;
    this.stage1Provider = s1.provider;

    if (onStatus) onStatus(`Initializing Stage 2 session (${s1.provider.toUpperCase()})…`, 0.90);
    // Keep Stage 2 aligned with preferredMode (if auto fell back to wasm, still try auto or match)
    const s2 = await this._createSession(this._stage2Bytes, preferredMode === 'auto' ? s1.provider : preferredMode);
    this.stage2Session = s2.session;
    this.stage2Provider = s2.provider;

    this.activeProvider = s1.provider === s2.provider ? s1.provider : `${s1.provider}+${s2.provider}`;
    this.loadMs = Math.round(performance.now() - t0);
    if (onStatus) onStatus(`Ready on ${this.activeProvider.toUpperCase()} (${this.loadMs} ms)`, 1.0);
  }

  /**
   * Run full Strategy 2 pipeline locally in the browser on an HTMLImageElement / ImageBitmap.
   */
  async runPipeline(imageSource, options = {}, onProgress = null) {
    const maxSide = options.maxSide ?? 1024;
    const roiThresh = options.roiThresh ?? 0.25;
    const roiPad = options.roiPad ?? 40;
    const tileSize = 384;
    const tileOverlap = 64;

    if (!this.stage1Session || !this.stage2Session) {
      throw new Error('Models not initialized');
    }

    const tTotal0 = performance.now();
    const { rgbU8, width: W, height: H, origW, origH } = decodeAndResizeToRgb(imageSource, maxSide);

    // ------------------------------------------------------------------
    // STAGE 1: Whole-image primary ink-on-media & page detector
    // ------------------------------------------------------------------
    if (onProgress) onProgress('Stage 1: Detecting primary page & ink regions…', 0.08);
    const tS1_0 = performance.now();
    const s1Scale = Math.min(1.0, 640.0 / Math.max(H, W));
    const rw = Math.max(32, Math.round((W * s1Scale) / 32) * 32);
    const rh = Math.max(32, Math.round((H * s1Scale) / 32) * 32);
    const s1Rgb = resizeRgbBilinear(rgbU8, W, H, rw, rh);
    const s1Input = rgbU8ToNchwFloat32(s1Rgb, rw, rh);

    const s1Feeds = { rgb: new ort.Tensor('float32', s1Input, [1, 3, rh, rw]) };
    const s1Out = await this.stage1Session.run(s1Feeds);
    const rawInk = s1Out.ink_region_prob.data;
    const rawPage = s1Out.page_prob.data;

    const pInk = (rh === H && rw === W) ? new Float32Array(rawInk) : resizeFloatBilinear(rawInk, rw, rh, W, H);
    const pPage = (rh === H && rw === W) ? new Float32Array(rawPage) : resizeFloatBilinear(rawPage, rw, rh, W, H);
    const stage1Ms = Math.round(performance.now() - tS1_0);

    // ------------------------------------------------------------------
    // ROI Extraction + Tight Page-Mask Paper-Fill
    // ------------------------------------------------------------------
    if (onProgress) onProgress('Extracting ink ROIs & applying tight paper-fill…', 0.22);
    const tPrep0 = performance.now();
    const rois = extractInkRois(pInk, H, W, roiThresh, roiPad, 0.0004, 48);

    const paperCanvasRgb = new Uint8Array(H * W * 3);
    paperCanvasRgb.fill(245);

    const preparedRois = [];
    for (const r of rois) {
      const [y0, x0, y1, x1] = r.box;
      const cropH = y1 - y0;
      const cropW = x1 - x0;
      const cropRgb = sliceRgb(rgbU8, W, x0, y0, cropW, cropH);
      const valid = new Uint8Array(cropH * cropW);
      let validCount = 0;
      for (let y = 0; y < cropH; y++) {
        const srcRow = (y0 + y) * W + x0;
        const dstRow = y * cropW;
        for (let x = 0; x < cropW; x++) {
          if (pPage[srcRow + x] >= 0.5) {
            valid[dstRow + x] = 1;
            validCount++;
          }
        }
      }
      if (validCount < 16) {
        validCount = 0;
        for (let y = 0; y < cropH; y++) {
          const srcRow = (y0 + y) * W + x0;
          const dstRow = y * cropW;
          for (let x = 0; x < cropW; x++) {
            const v = pInk[srcRow + x] >= roiThresh ? 1 : 0;
            valid[dstRow + x] = v;
            validCount += v;
          }
        }
      }
      const filledRgb = applyPaperFill(cropRgb, valid, cropH, cropW, 4.0);
      blitRgb(filledRgb, cropW, cropH, paperCanvasRgb, W, x0, y0);
      preparedRois.push({ ...r, cropH, cropW, filledRgb });
    }
    const prepMs = Math.round(performance.now() - tPrep0);

    // ------------------------------------------------------------------
    // STAGE 2: Hann-windowed 384x384 local ink & skeleton extraction
    // ------------------------------------------------------------------
    const tS2_0 = performance.now();
    let totalTiles = 0;
    const roiPlans = preparedRois.map((r) => {
      const plan = planTiles(r.cropH, r.cropW, tileSize, tileOverlap);
      totalTiles += plan.tiles.length;
      return plan;
    });

    let doneTiles = 0;
    const roiOutputs = [];
    for (let idx = 0; idx < preparedRois.length; idx++) {
      const r = preparedRois[idx];
      const plan = roiPlans[idx];
      const { alpha, skel } = await runStage2OnRoi(
        this.stage2Session,
        r.filledRgb,
        r.cropH,
        r.cropW,
        plan,
        tileSize,
        () => {
          doneTiles++;
          if (onProgress) {
            const frac = 0.28 + 0.66 * (doneTiles / Math.max(1, totalTiles));
            onProgress(`Stage 2: Extracting ink (tile ${doneTiles} / ${totalTiles})…`, frac);
          }
        }
      );
      roiOutputs.push({ box: r.box, cropH: r.cropH, cropW: r.cropW, alpha, skel });
    }
    const stage2Ms = Math.round(performance.now() - tS2_0);

    // ------------------------------------------------------------------
    // Soft-Clipped Compositing onto Blank Original-Size Canvas
    // ------------------------------------------------------------------
    if (onProgress) onProgress('Compositing clean ink onto blank canvas…', 0.96);
    const { alphaCanvas, skelCanvas } = compositeRoisToCanvas(H, W, roiOutputs, pInk, 0.12, 0.28);

    let inkPixels = 0;
    let roiAreaSum = 0;
    for (let i = 0; i < H * W; i++) {
      if (alphaCanvas[i] > 0.30 || skelCanvas[i] > 0.45) inkPixels++;
    }
    for (const r of rois) roiAreaSum += (r.box[2] - r.box[0]) * (r.box[3] - r.box[1]);

    const totalMs = Math.round(performance.now() - tTotal0);
    if (onProgress) onProgress('Done', 1.0);

    return {
      width: W,
      height: H,
      origW,
      origH,
      rgbU8,
      pInk,
      pPage,
      rois,
      paperCanvasRgb,
      alphaCanvas,
      skelCanvas,
      stats: {
        provider: this.activeProvider,
        stage1Ms,
        prepMs,
        stage2Ms,
        totalMs,
        nRois: rois.length,
        nTiles: totalTiles,
        roiAreaPct: Number(((100 * Math.min(H * W, roiAreaSum)) / Math.max(1, H * W)).toFixed(1)),
        predInkPct: Number(((100 * inkPixels) / Math.max(1, H * W)).toFixed(2)),
        stage1Grid: `${rw}×${rh}`,
      },
    };
  }
}

// =========================================================================
// Pure-JS Image / Tensor Helpers
// =========================================================================

function decodeAndResizeToRgb(imageSource, maxSide) {
  const origW = imageSource.naturalWidth || imageSource.width;
  const origH = imageSource.naturalHeight || imageSource.height;
  const scale = Math.min(1.0, maxSide / Math.max(origW, origH));
  const width = Math.max(32, Math.round(origW * scale));
  const height = Math.max(32, Math.round(origH * scale));
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(imageSource, 0, 0, width, height);
  const rgba = ctx.getImageData(0, 0, width, height).data;
  const rgbU8 = new Uint8Array(width * height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgbU8[j] = rgba[i];
    rgbU8[j + 1] = rgba[i + 1];
    rgbU8[j + 2] = rgba[i + 2];
  }
  return { rgbU8, width, height, origW, origH };
}

function rgbU8ToNchwFloat32(rgbU8, w, h) {
  const hw = w * h;
  const out = new Float32Array(3 * hw);
  const inv = 1.0 / 255.0;
  for (let i = 0, j = 0; i < hw; i++, j += 3) {
    out[i] = rgbU8[j] * inv;
    out[hw + i] = rgbU8[j + 1] * inv;
    out[2 * hw + i] = rgbU8[j + 2] * inv;
  }
  return out;
}

function resizeRgbBilinear(src, sw, sh, dw, dh) {
  const out = new Uint8Array(dw * dh * 3);
  const scaleX = sw / dw;
  const scaleY = sh / dh;
  for (let y = 0; y < dh; y++) {
    const sy = Math.min(sh - 1, Math.max(0, (y + 0.5) * scaleY - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(sh - 1, y0 + 1);
    const wy = sy - y0;
    const wy0 = 1 - wy;
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(sw - 1, Math.max(0, (x + 0.5) * scaleX - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(sw - 1, x0 + 1);
      const wx = sx - x0;
      const wx0 = 1 - wx;
      const i00 = (y0 * sw + x0) * 3;
      const i01 = (y0 * sw + x1) * 3;
      const i10 = (y1 * sw + x0) * 3;
      const i11 = (y1 * sw + x1) * 3;
      const di = (y * dw + x) * 3;
      for (let c = 0; c < 3; c++) {
        const v0 = src[i00 + c] * wx0 + src[i01 + c] * wx;
        const v1 = src[i10 + c] * wx0 + src[i11 + c] * wx;
        out[di + c] = Math.round(v0 * wy0 + v1 * wy);
      }
    }
  }
  return out;
}

function resizeFloatBilinear(src, sw, sh, dw, dh) {
  const out = new Float32Array(dw * dh);
  const scaleX = sw / dw;
  const scaleY = sh / dh;
  for (let y = 0; y < dh; y++) {
    const sy = Math.min(sh - 1, Math.max(0, (y + 0.5) * scaleY - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(sh - 1, y0 + 1);
    const wy = sy - y0;
    const wy0 = 1 - wy;
    const r0 = y0 * sw;
    const r1 = y1 * sw;
    const dr = y * dw;
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(sw - 1, Math.max(0, (x + 0.5) * scaleX - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(sw - 1, x0 + 1);
      const wx = sx - x0;
      const v0 = src[r0 + x0] * (1 - wx) + src[r0 + x1] * wx;
      const v1 = src[r1 + x0] * (1 - wx) + src[r1 + x1] * wx;
      out[dr + x] = v0 * wy0 + v1 * wy;
    }
  }
  return out;
}

function sliceRgb(rgbU8, W, x0, y0, cw, ch) {
  const out = new Uint8Array(cw * ch * 3);
  for (let y = 0; y < ch; y++) {
    const srcOff = ((y0 + y) * W + x0) * 3;
    out.set(rgbU8.subarray(srcOff, srcOff + cw * 3), y * cw * 3);
  }
  return out;
}

function blitRgb(src, sw, sh, dst, dstW, x0, y0) {
  for (let y = 0; y < sh; y++) {
    const dstOff = ((y0 + y) * dstW + x0) * 3;
    dst.set(src.subarray(y * sw * 3, (y + 1) * sw * 3), dstOff);
  }
}

// =========================================================================
// Exact JS Port of extract_ink_rois (4-connected BFS + iterative box merge)
// =========================================================================

export function extractInkRois(pInk, H, W, thresh = 0.25, padPx = 40, minAreaFrac = 0.0004, mergeGapPx = 48) {
  const visited = new Uint8Array(H * W);
  const queue = new Int32Array(H * W);
  const minPixels = Math.max(24, Math.round(minAreaFrac * H * W));
  const rawBoxes = [];

  for (let idx = 0; idx < H * W; idx++) {
    if (visited[idx] || pInk[idx] < thresh) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = idx;
    visited[idx] = 1;
    let count = 0;
    let minY = H, minX = W, maxY = 0, maxX = 0;

    while (head < tail) {
      const cur = queue[head++];
      const y = (cur / W) | 0;
      const x = cur - y * W;
      count++;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;

      if (x > 0) {
        const n = cur - 1;
        if (!visited[n] && pInk[n] >= thresh) { visited[n] = 1; queue[tail++] = n; }
      }
      if (x + 1 < W) {
        const n = cur + 1;
        if (!visited[n] && pInk[n] >= thresh) { visited[n] = 1; queue[tail++] = n; }
      }
      if (y > 0) {
        const n = cur - W;
        if (!visited[n] && pInk[n] >= thresh) { visited[n] = 1; queue[tail++] = n; }
      }
      if (y + 1 < H) {
        const n = cur + W;
        if (!visited[n] && pInk[n] >= thresh) { visited[n] = 1; queue[tail++] = n; }
      }
    }
    if (count >= minPixels) {
      rawBoxes.push([minY, minX, maxY + 1, maxX + 1]);
    }
  }

  if (!rawBoxes.length) return [];

  let merged = rawBoxes.map((b) => b.slice());
  let changed = true;
  const gap = Math.max(0, mergeGapPx | 0);
  while (changed) {
    changed = false;
    const out = [];
    const used = new Uint8Array(merged.length);
    for (let i = 0; i < merged.length; i++) {
      if (used[i]) continue;
      let [y0, x0, y1, x1] = merged[i];
      used[i] = 1;
      for (let j = i + 1; j < merged.length; j++) {
        if (used[j]) continue;
        const [ay0, ax0, ay1, ax1] = merged[j];
        if (!(ax1 + gap < x0 || ax0 > x1 + gap || ay1 + gap < y0 || ay0 > y1 + gap)) {
          y0 = Math.min(y0, ay0);
          x0 = Math.min(x0, ax0);
          y1 = Math.max(y1, ay1);
          x1 = Math.max(x1, ax1);
          used[j] = 1;
          changed = true;
        }
      }
      out.push([y0, x0, y1, x1]);
    }
    merged = out;
  }

  merged.sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
  const pad = Math.max(0, padPx | 0);
  return merged.map(([cy0, cx0, cy1, cx1]) => {
    const py0 = Math.max(0, cy0 - pad);
    const px0 = Math.max(0, cx0 - pad);
    const py1 = Math.min(H, cy1 + pad);
    const px1 = Math.min(W, cx1 + pad);
    return {
      box: [py0, px0, py1, px1],
      coreBox: [cy0, cx0, cy1, cx1],
    };
  });
}

// =========================================================================
// Exact O(HW) 2D Euclidean Distance Transform + Nearest-Donor Paper-Fill
// (Felzenszwalb & Huttenlocher lower-envelope algorithm)
// =========================================================================

function edt1dWithArgmin(f, n, v, z, outDist, outArg) {
  let k = 0;
  v[0] = 0;
  z[0] = -1e20;
  z[1] = 1e20;
  for (let q = 1; q < n; q++) {
    let s;
    while (true) {
      const vk = v[k];
      s = ((f[q] + q * q) - (f[vk] + vk * vk)) / (2 * (q - vk));
      if (s <= z[k]) {
        k--;
      } else {
        break;
      }
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = 1e20;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const vk = v[k];
    const dq = q - vk;
    outDist[q] = dq * dq + f[vk];
    outArg[q] = vk;
  }
}

function edt2dNearest(mask, H, W) {
  const INF = 1e15;
  const maxN = Math.max(H, W);
  const f = new Float64Array(maxN);
  const v = new Int32Array(maxN);
  const z = new Float64Array(maxN + 1);
  const d1 = new Float64Array(maxN);
  const a1 = new Int32Array(maxN);

  const colDist = new Float64Array(H * W);
  const colNearestY = new Int32Array(H * W);

  // Pass 1: along columns (Y)
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) {
      f[y] = mask[y * W + x] ? 0 : INF;
    }
    edt1dWithArgmin(f, H, v, z, d1, a1);
    for (let y = 0; y < H; y++) {
      colDist[y * W + x] = d1[y];
      colNearestY[y * W + x] = a1[y];
    }
  }

  // Pass 2: along rows (X)
  const dist = new Float32Array(H * W);
  const nearIdx = new Int32Array(H * W);
  for (let y = 0; y < H; y++) {
    const rowOff = y * W;
    for (let x = 0; x < W; x++) {
      f[x] = colDist[rowOff + x];
    }
    edt1dWithArgmin(f, W, v, z, d1, a1);
    for (let x = 0; x < W; x++) {
      const nx = a1[x];
      const ny = colNearestY[rowOff + nx];
      dist[rowOff + x] = Math.sqrt(Math.max(0, d1[x]));
      nearIdx[rowOff + x] = ny * W + nx;
    }
  }
  return { dist, nearIdx };
}

function gaussianBlurChannel(src, H, W, sigma) {
  if (sigma <= 0) return new Float32Array(src);
  const radius = Math.max(1, Math.ceil(sigma * 3));
  const kLen = 2 * radius + 1;
  const kernel = new Float32Array(kLen);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const val = Math.exp(-0.5 * (i * i) / (sigma * sigma));
    kernel[i + radius] = val;
    sum += val;
  }
  for (let i = 0; i < kLen; i++) kernel[i] /= sum;

  const tmp = new Float32Array(H * W);
  const out = new Float32Array(H * W);

  // Horizontal
  for (let y = 0; y < H; y++) {
    const ro = y * W;
    for (let x = 0; x < W; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const sx = Math.min(W - 1, Math.max(0, x + k));
        acc += src[ro + sx] * kernel[k + radius];
      }
      tmp[ro + x] = acc;
    }
  }
  // Vertical
  for (let y = 0; y < H; y++) {
    const ro = y * W;
    for (let x = 0; x < W; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const sy = Math.min(H - 1, Math.max(0, y + k));
        acc += tmp[sy * W + x] * kernel[k + radius];
      }
      out[ro + x] = acc;
    }
  }
  return out;
}

export function applyPaperFill(rgbU8, validMask, H, W, smoothSigma = 4.0) {
  const N = H * W;
  let keepCount = 0;
  for (let i = 0; i < N; i++) if (validMask[i]) keepCount++;
  if (keepCount === N || keepCount === 0) return new Uint8Array(rgbU8);

  // 35th percentile luminance among kept pixels -> bright paper donors
  const hist = new Int32Array(256);
  const lum = new Uint8Array(N);
  for (let i = 0, j = 0; i < N; i++, j += 3) {
    const l = Math.min(255, Math.round(0.299 * rgbU8[j] + 0.587 * rgbU8[j + 1] + 0.114 * rgbU8[j + 2]));
    lum[i] = l;
    if (validMask[i]) hist[l]++;
  }
  let threshLum = 0;
  if (keepCount > 32) {
    const target = Math.floor(0.35 * keepCount);
    let acc = 0;
    for (let b = 0; b < 256; b++) {
      acc += hist[b];
      if (acc >= target) { threshLum = b; break; }
    }
  }

  const donors = new Uint8Array(N);
  let donorCount = 0;
  for (let i = 0; i < N; i++) {
    if (validMask[i] && lum[i] >= threshLum) {
      donors[i] = 1;
      donorCount++;
    }
  }
  const donorMask = donorCount >= 16 ? donors : validMask;

  const { nearIdx } = edt2dNearest(donorMask, H, W);
  const { dist: distOut } = edt2dNearest(validMask, H, W);

  const chR = new Float32Array(N);
  const chG = new Float32Array(N);
  const chB = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const ni = nearIdx[i] * 3;
    chR[i] = rgbU8[ni];
    chG[i] = rgbU8[ni + 1];
    chB[i] = rgbU8[ni + 2];
  }

  const blurR = gaussianBlurChannel(chR, H, W, smoothSigma);
  const blurG = gaussianBlurChannel(chG, H, W, smoothSigma);
  const blurB = gaussianBlurChannel(chB, H, W, smoothSigma);

  const out = new Uint8Array(N * 3);
  for (let i = 0, j = 0; i < N; i++, j += 3) {
    const aOrig = Math.max(0, Math.min(1, 1.0 - distOut[i] / 3.0));
    const aFill = 1.0 - aOrig;
    out[j] = Math.min(255, Math.max(0, Math.round(rgbU8[j] * aOrig + blurR[i] * aFill)));
    out[j + 1] = Math.min(255, Math.max(0, Math.round(rgbU8[j + 1] * aOrig + blurG[i] * aFill)));
    out[j + 2] = Math.min(255, Math.max(0, Math.round(rgbU8[j + 2] * aOrig + blurB[i] * aFill)));
  }
  return out;
}

// =========================================================================
// Stage 2 Hann-Windowed Tiled Inference (fixed 384x384 tiles + reflect pad)
// =========================================================================

function reflectIndex(i, n) {
  if (n <= 1) return 0;
  let idx = i;
  while (idx < 0 || idx >= n) {
    if (idx < 0) idx = -idx;
    if (idx >= n) idx = 2 * n - 2 - idx;
  }
  return idx;
}

function tileOrigins(length, tileSize, stride) {
  if (length <= tileSize) return [0];
  const starts = [];
  for (let s = 0; s + tileSize < length; s += stride) starts.push(s);
  starts.push(length - tileSize);
  return starts;
}

function planTiles(H, W, tileSize = 384, overlap = 64) {
  const padY = H < tileSize ? tileSize - H : 0;
  const padX = W < tileSize ? tileSize - W : 0;
  const pH = H + padY;
  const pW = W + padX;
  const stride = Math.max(16, tileSize - overlap);
  const ys = tileOrigins(pH, tileSize, stride);
  const xs = tileOrigins(pW, tileSize, stride);
  const tiles = [];
  for (const y0 of ys) {
    for (const x0 of xs) tiles.push([y0, x0]);
  }
  return { pH, pW, padY, padX, tiles };
}

function makeHannWindow2D(size) {
  const w1d = new Float32Array(size);
  for (let i = 0; i < size; i++) {
    const h = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (size - 1)));
    w1d[i] = 0.05 + 0.95 * h;
  }
  const w2d = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    const wy = w1d[y];
    for (let x = 0; x < size; x++) {
      w2d[y * size + x] = wy * w1d[x];
    }
  }
  return w2d;
}

const _hannCache = new Map();

async function runStage2OnRoi(session, rgbU8, H, W, plan, tileSize = 384, onTileDone = null) {
  const { pH, pW, tiles } = plan;
  if (!_hannCache.has(tileSize)) _hannCache.set(tileSize, makeHannWindow2D(tileSize));
  const win = _hannCache.get(tileSize);

  const alphaAcc = new Float32Array(pH * pW);
  const skelAcc = new Float32Array(pH * pW);
  const weightAcc = new Float32Array(pH * pW);

  const tileNchw = new Float32Array(3 * tileSize * tileSize);
  const hw = tileSize * tileSize;
  const inv255 = 1.0 / 255.0;

  for (const [y0, x0] of tiles) {
    for (let ty = 0; ty < tileSize; ty++) {
      const sy = reflectIndex(y0 + ty, H);
      const srcRow = sy * W;
      const dstRow = ty * tileSize;
      for (let tx = 0; tx < tileSize; tx++) {
        const sx = reflectIndex(x0 + tx, W);
        const si = (srcRow + sx) * 3;
        const di = dstRow + tx;
        tileNchw[di] = rgbU8[si] * inv255;
        tileNchw[hw + di] = rgbU8[si + 1] * inv255;
        tileNchw[2 * hw + di] = rgbU8[si + 2] * inv255;
      }
    }

    const inputTensor = new ort.Tensor('float32', tileNchw, [1, 3, tileSize, tileSize]);
    const out = await session.run({ rgb: inputTensor });
    const aData = out.alpha.data;
    const sData = out.skel.data;

    for (let ty = 0; ty < tileSize; ty++) {
      const dy = y0 + ty;
      const dstRow = dy * pW + x0;
      const srcRow = ty * tileSize;
      for (let tx = 0; tx < tileSize; tx++) {
        const w = win[srcRow + tx];
        alphaAcc[dstRow + tx] += aData[srcRow + tx] * w;
        skelAcc[dstRow + tx] += sData[srcRow + tx] * w;
        weightAcc[dstRow + tx] += w;
      }
    }

    if (onTileDone) onTileDone();
  }

  const alpha = new Float32Array(H * W);
  const skel = new Float32Array(H * W);
  for (let y = 0; y < H; y++) {
    const srcRow = y * pW;
    const dstRow = y * W;
    for (let x = 0; x < W; x++) {
      const wt = Math.max(1e-6, weightAcc[srcRow + x]);
      alpha[dstRow + x] = alphaAcc[srcRow + x] / wt;
      skel[dstRow + x] = skelAcc[srcRow + x] / wt;
    }
  }
  return { alpha, skel };
}

export function compositeRoisToCanvas(H, W, roiOutputs, pInk, softLow = 0.12, softHigh = 0.28) {
  const alphaCanvas = new Float32Array(H * W);
  const skelCanvas = new Float32Array(H * W);

  for (const item of roiOutputs) {
    const [y0, x0, y1, x1] = item.box;
    const cw = x1 - x0;
    const ch = y1 - y0;
    for (let y = 0; y < ch; y++) {
      const dstRow = (y0 + y) * W + x0;
      const srcRow = y * cw;
      for (let x = 0; x < cw; x++) {
        if (item.alpha[srcRow + x] > alphaCanvas[dstRow + x]) alphaCanvas[dstRow + x] = item.alpha[srcRow + x];
        if (item.skel[srcRow + x] > skelCanvas[dstRow + x]) skelCanvas[dstRow + x] = item.skel[srcRow + x];
      }
    }
  }

  if (pInk) {
    const denom = Math.max(1e-4, softHigh - softLow);
    for (let i = 0; i < H * W; i++) {
      const g = Math.max(0, Math.min(1, (pInk[i] - softLow) / denom));
      alphaCanvas[i] *= g;
      skelCanvas[i] *= g;
    }
  }
  return { alphaCanvas, skelCanvas };
}

// =========================================================================
// Canvas Visualizers & PNG Export Helpers
// =========================================================================

export function drawRgbToCanvas(canvas, rgbU8, W, H) {
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(W, H);
  const d = img.data;
  for (let i = 0, j = 0; i < W * H; i++, j += 3) {
    const o = i * 4;
    d[o] = rgbU8[j];
    d[o + 1] = rgbU8[j + 1];
    d[o + 2] = rgbU8[j + 2];
    d[o + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

export function drawStage1OverlayToCanvas(canvas, rgbU8, pInk, pPage, rois, W, H, thresh = 0.25) {
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(W, H);
  const d = img.data;
  for (let i = 0, j = 0; i < W * H; i++, j += 3) {
    let r = rgbU8[j];
    let g = rgbU8[j + 1];
    let b = rgbU8[j + 2];
    const pi = pInk[i];
    const pp = pPage[i];
    if (pp < 0.5 && pi < thresh) {
      r *= 0.42; g *= 0.42; b *= 0.46;
    } else if (pi < thresh) {
      r = r * 0.85 + 24 * 0.15;
      g = g * 0.85 + 165 * 0.15;
      b = b * 0.85 + 185 * 0.15;
    } else {
      const a = 0.22 + 0.35 * Math.min(1, pi);
      r = r * (1 - a) + 34 * a;
      g = g * (1 - a) + 211 * a;
      b = b * (1 - a) + 122 * a;
    }
    const o = i * 4;
    d[o] = Math.min(255, Math.round(r));
    d[o + 1] = Math.min(255, Math.round(g));
    d[o + 2] = Math.min(255, Math.round(b));
    d[o + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);

  // Draw padded ROI boxes (magenta) and core boxes (lime)
  ctx.lineWidth = Math.max(2, Math.round(Math.max(W, H) / 380));
  for (let idx = 0; idx < rois.length; idx++) {
    const [y0, x0, y1, x1] = rois[idx].box;
    const [cy0, cx0, cy1, cx1] = rois[idx].coreBox;
    ctx.strokeStyle = 'rgba(74, 222, 128, 0.9)';
    ctx.strokeRect(cx0, cy0, cx1 - cx0, cy1 - cy0);
    ctx.strokeStyle = 'rgba(232, 121, 249, 0.95)';
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
  }
}

export function drawCleanInkToCanvas(canvas, alphaCanvas, W, H, transparent = false) {
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(W, H);
  const d = img.data;
  for (let i = 0; i < W * H; i++) {
    const a = Math.max(0, Math.min(1, alphaCanvas[i]));
    const o = i * 4;
    if (transparent) {
      d[o] = 15;
      d[o + 1] = 23;
      d[o + 2] = 42;
      d[o + 3] = Math.round(a * 255);
    } else {
      const g = Math.round((1 - a) * 255);
      d[o] = g;
      d[o + 1] = g;
      d[o + 2] = g;
      d[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

export function drawInkOverlayToCanvas(canvas, rgbU8, alphaCanvas, skelCanvas, W, H) {
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(W, H);
  const d = img.data;
  for (let i = 0, j = 0; i < W * H; i++, j += 3) {
    let r = rgbU8[j];
    let g = rgbU8[j + 1];
    let b = rgbU8[j + 2];
    const a = Math.max(0, Math.min(1, alphaCanvas[i]));
    const s = Math.max(0, Math.min(1, skelCanvas[i]));
    if (a > 0.08) {
      const mix = Math.min(0.85, a * 0.8);
      r = r * (1 - mix) + 14 * mix;
      g = g * (1 - mix) + 165 * mix;
      b = b * (1 - mix) + 233 * mix;
    }
    if (s > 0.35) {
      const mix = Math.min(0.95, s);
      r = r * (1 - mix) + 244 * mix;
      g = g * (1 - mix) + 63 * mix;
      b = b * (1 - mix) + 94 * mix;
    }
    const o = i * 4;
    d[o] = Math.round(r);
    d[o + 1] = Math.round(g);
    d[o + 2] = Math.round(b);
    d[o + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}
