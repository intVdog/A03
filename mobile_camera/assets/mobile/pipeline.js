/* 物流回单检测 - Android 端本地推理流水线。
 *
 * 流程 1-4 全部在 WebView 内使用 ONNX Runtime Web 完成：
 *   二维码/HMAC 防伪（含单号格式） -> YOLO 签名检测 -> 签名栏位 -> 质量分级 -> 本地 OCR 客户名
 * 流程 5 只从 7861 拉取物流记录，由页面在安卓端完成字段比对。
 */
(() => {
  'use strict';

  const PATHS = {
    config: './data/pipeline.json',
    qwen: './data/qwen.json',
    ocrKeys: './data/ppocr_keys.json',
    yolo: './models/signature_yolo_best.onnx',
    quality: './models/quality_mobilenetv3s.onnx',
    ocr: './models/ch_PP-OCRv4_rec_infer.onnx',
  };
  const IMAGENET_MEAN = [0.485, 0.456, 0.406];
  const IMAGENET_STD = [0.229, 0.224, 0.225];
  // 物流单号格式：YD + YYYYMMDD + 不少于三位序号（服务端 next_order_no 的格式）。
  // 只在本地校验格式；单号是否存在、信息是否一致只在“核对信息”步骤查询服务端。
  const ORDER_NO_PATTERN = /^YD\d{8}\d{3,}$/;
  const FIELD_LABELS = [
    ['company', '公司'],
    ['order_no', '单号'],
    ['order_time', '时间'],
    ['customer_name', '客户名'],
  ];

  const QWEN_PROMPT = `你是物流回单视觉检测与文字识别引擎。请读取回单图片并返回一个 JSON 对象，不要解释，不要 Markdown：
{
  "order_time": "YYYY-MM-DD",
  "company": "公司名称",
  "order_no": "单号",
  "customer_name": "客户签收栏中的手写签名姓名",
  "driver_name": "司机签字栏中的手写签名姓名",
  "customer_box": [x1, y1, x2, y2],
  "driver_box": [x1, y1, x2, y2]
}
customer_box、driver_box 分别是客户签名和司机签名在图片中的矩形框，坐标按图片宽高归一化到 0~1：x1,y1 左上，x2,y2 右下。字段无法识别时返回空字符串；签名不存在时框返回 []。只输出 JSON。`;

  const state = {
    initPromise: null,
    cfg: null,
    keys: null,
    templates: null,
    sessions: null,
    hmacKey: null,
    ready: false,
  };

  function clamp(v, lo, hi) {
    return Math.min(hi, Math.max(lo, v));
  }

  function round(v, digits = 3) {
    const p = 10 ** digits;
    return Math.round(v * p) / p;
  }

  function hexToBytes(hex) {
    const clean = String(hex || '').trim();
    if (clean.length % 2) throw new Error('密钥格式错误');
    const out = new Uint8Array(clean.length / 2);
    for (let i = 0; i < out.length; i += 1) {
      out[i] = parseInt(clean.slice(i * 2, i * 2 + 2), 16);
    }
    return out;
  }

  function bytesToHex(bytes) {
    return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
  }

  function b64urlToBytes(value) {
    const pad = '='.repeat((4 - (value.length % 4)) % 4);
    const b64 = value.replace(/-/g, '+').replace(/_/g, '/') + pad;
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) out[i] = bin.charCodeAt(i);
    return out;
  }

  function bytesEqual(a, b) {
    if (a.length !== b.length) return false;
    let diff = 0;
    for (let i = 0; i < a.length; i += 1) diff |= a[i] ^ b[i];
    return diff === 0;
  }

  async function hmacSha256(data) {
    return new Uint8Array(await crypto.subtle.sign('HMAC', state.hmacKey, data));
  }

  async function fetchJson(url) {
    const response = await fetch(url, { cache: 'no-store' });
    if (!response.ok) throw new Error(`加载失败：${url}（HTTP ${response.status}）`);
    return response.json();
  }

  async function init(onProgress) {
    if (state.initPromise) return state.initPromise;
    const notify = typeof onProgress === 'function' ? onProgress : () => {};
    state.initPromise = (async () => {
      if (!window.ort) throw new Error('ONNX Runtime Web 未加载');
      ort.env.wasm.numThreads = 1;
      if (window.ZXingWASM && ZXingWASM.prepareZXingModule) {
        ZXingWASM.prepareZXingModule({
          overrides: {
            locateFile: (path, prefix) => (
              String(path).endsWith('.wasm') ? './js/zxing_reader.wasm' : prefix + path
            ),
          },
        });
      }
      notify('加载配置');
      const [cfg, keys, qwenCfg] = await Promise.all([
        fetchJson(PATHS.config),
        fetchJson(PATHS.ocrKeys),
        // Qwen 调用配置单列在 data/qwen.json，未提供时自动退回本地推理。
        fetchJson(PATHS.qwen).catch(() => ({})),
      ]);
      state.cfg = { ...cfg, qwen: (qwenCfg && typeof qwenCfg === 'object') ? qwenCfg : {} };
      state.keys = keys;
      state.hmacKey = await crypto.subtle.importKey(
        'raw', hexToBytes(cfg.key_hex), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign'],
      );
      state.templates = Object.entries(cfg.templates || {}).map(([name, spec]) => ({
        name,
        slots: (spec.slots || []).map((slot, index) => ({
          index,
          norm: slot.map(Number),
          role: (spec.roles && spec.roles[index]) || (spec.slots.length > 1 ? 'signature' : 'customer'),
          required: spec.required ? !!spec.required[index] : true,
        })),
        qrSquare: spec.qr_square ? spec.qr_square.map(Number) : null,
        qrSide: spec.qr_side ? Number(spec.qr_side) : 0,
        sourceSize: spec.source_size ? spec.source_size.map(Number) : null,
        multi: (spec.slots || []).length > 1 && Array.isArray(spec.roles) && spec.roles.length > 0,
      }));
      const options = { executionProviders: ['wasm'] };
      state.sessions = {};
      notify('加载签名检测模型');
      state.sessions.yolo = await ort.InferenceSession.create(PATHS.yolo, options);
      notify('加载质量模型');
      state.sessions.quality = await ort.InferenceSession.create(PATHS.quality, options);
      notify('加载文字识别模型');
      state.sessions.ocr = await ort.InferenceSession.create(PATHS.ocr, options);
      state.ready = true;
      notify('ready');
      return state;
    })();
    state.initPromise = state.initPromise.catch((err) => {
      state.initPromise = null;
      throw err;
    });
    return state.initPromise;
  }

  function isReady() {
    return state.ready;
  }

  // ------------------------------------------------------------------ 画布
  function makeCanvas(width, height) {
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(width));
    canvas.height = Math.max(1, Math.round(height));
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    return { canvas, ctx };
  }

  async function loadBitmap(input) {
    if (typeof input === 'string') {
      const response = await fetch(input);
      if (!response.ok) throw new Error(`图片加载失败（HTTP ${response.status}）`);
      return createImageBitmap(await response.blob());
    }
    if (input instanceof Blob) return createImageBitmap(input);
    if (input instanceof ImageBitmap) return input;
    if (input instanceof HTMLImageElement) {
      if (!input.complete) await input.decode();
      return input;
    }
    if (input instanceof HTMLCanvasElement) return input;
    throw new Error('不支持的图片输入');
  }

  function sourceToCanvas(input) {
    if (input instanceof HTMLCanvasElement) {
      return { width: input.width, height: input.height, source: input };
    }
    const width = input.width || input.naturalWidth;
    const height = input.height || input.naturalHeight;
    if (!width || !height) throw new Error('图片为空');
    const { canvas, ctx } = makeCanvas(width, height);
    ctx.drawImage(input, 0, 0, width, height);
    return { width, height, source: canvas };
  }

  function cropCanvas(source, x, y, width, height, scale = 1) {
    const { canvas, ctx } = makeCanvas(width * scale, height * scale);
    ctx.drawImage(source, x, y, width, height, 0, 0, canvas.width, canvas.height);
    return canvas;
  }

  function cropRoi(source, box, padRatio) {
    const w = source.width;
    const h = source.height;
    const dx = (box[2] - box[0]) * padRatio;
    const dy = (box[3] - box[1]) * padRatio;
    const x1 = Math.floor(Math.max(0, box[0] - dx));
    const y1 = Math.floor(Math.max(0, box[1] - dy));
    const x2 = Math.ceil(Math.min(w, box[2] + dx));
    const y2 = Math.ceil(Math.min(h, box[3] + dy));
    if (x2 <= x1 || y2 <= y1) return null;
    return cropCanvas(source, x1, y1, x2 - x1, y2 - y1, 1);
  }

  // 与 OpenCV INTER_AREA 一致：按目标像素覆盖的源区域加权平均。
  // 质量模型对重采样很敏感，不能用浏览器的普通双线性缩放替代。
  function areaResizeCanvas(source, dw, dh) {
    const sw = source.width;
    const sh = source.height;
    if (sw === dw && sh === dh) return source;
    const srcCtx = source.getContext('2d', { willReadFrequently: true });
    const src = srcCtx.getImageData(0, 0, sw, sh).data;
    const { canvas, ctx } = makeCanvas(dw, dh);
    const out = ctx.createImageData(dw, dh);
    const dst = out.data;
    const sx = sw / dw;
    const sy = sh / dh;
    const xWeights = [];
    for (let x = 0; x < dw; x += 1) {
      const x0 = x * sx;
      const x1 = (x + 1) * sx;
      const first = Math.max(0, Math.floor(x0));
      const last = Math.min(sw - 1, Math.ceil(x1) - 1);
      const list = [];
      for (let xx = first; xx <= last; xx += 1) {
        const w = Math.min(x1, xx + 1) - Math.max(x0, xx);
        if (w > 0) list.push([xx, w]);
      }
      xWeights.push(list);
    }
    const yWeights = [];
    for (let y = 0; y < dh; y += 1) {
      const y0 = y * sy;
      const y1 = (y + 1) * sy;
      const first = Math.max(0, Math.floor(y0));
      const last = Math.min(sh - 1, Math.ceil(y1) - 1);
      const list = [];
      for (let yy = first; yy <= last; yy += 1) {
        const w = Math.min(y1, yy + 1) - Math.max(y0, yy);
        if (w > 0) list.push([yy, w]);
      }
      yWeights.push(list);
    }
    for (let dy = 0; dy < dh; dy += 1) {
      for (let dx = 0; dx < dw; dx += 1) {
        let r = 0, g = 0, b = 0, a = 0, wsum = 0;
        for (const [yy, wy] of yWeights[dy]) {
          for (const [xx, wx] of xWeights[dx]) {
            const w = wx * wy;
            const i = (yy * sw + xx) * 4;
            r += src[i] * w;
            g += src[i + 1] * w;
            b += src[i + 2] * w;
            a += src[i + 3] * w;
            wsum += w;
          }
        }
        if (wsum > 0) { r /= wsum; g /= wsum; b /= wsum; a /= wsum; }
        const j = (dy * dw + dx) * 4;
        dst[j] = Math.round(r);
        dst[j + 1] = Math.round(g);
        dst[j + 2] = Math.round(b);
        dst[j + 3] = Math.round(a);
      }
    }
    ctx.putImageData(out, 0, 0);
    return canvas;
  }

  // --------------------------------------------------------------- 图像增强
  function imageStats(source) {
    const scale = Math.min(1, 256 / Math.max(source.width, source.height));
    const sw = Math.max(1, Math.round(source.width * scale));
    const sh = Math.max(1, Math.round(source.height * scale));
    const { canvas, ctx } = makeCanvas(sw, sh);
    ctx.drawImage(source, 0, 0, sw, sh);
    const data = ctx.getImageData(0, 0, sw, sh).data;
    const luma = new Uint8Array(sw * sh);
    let sum = 0;
    let dark = 0;
    let clip = 0;
    for (let i = 0, p = 0; i < data.length; i += 4, p += 1) {
      const y = Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
      luma[p] = y;
      sum += y;
      if (y < 100) dark += 1;
      if (y >= 250) clip += 1;
    }
    const n = luma.length;
    const sorted = Array.from(luma).sort((a, b) => a - b);
    const pct = (q) => sorted[clamp(Math.floor((n - 1) * q), 0, n - 1)];
    const mean = sum / n;
    const p5 = pct(0.05);
    const p95 = pct(0.95);
    return {
      mean,
      p5,
      p95,
      p1: pct(0.01),
      contrast: p95 - p5,
      darkRatio: dark / n,
      clipRatio: clip / n,
    };
  }

  function normalizeEnhanceMode(value) {
    const raw = String(value || '').trim().toLowerCase();
    return ['0', 'false', 'no', 'off'].includes(raw) ? 'off' : 'auto';
  }

  function autoGamma(mean, target, min, max) {
    const m = clamp(mean, 1, 254);
    const t = clamp(target, 1, 254);
    return clamp(Math.log(t / 255) / Math.log(m / 255), min, max);
  }

  function enhanceSource(source, requestedMode) {
    const cfg = state.cfg.enhance || {};
    const mode = normalizeEnhanceMode(requestedMode || cfg.mode);
    const info = { mode, applied: false, reason: mode === 'off' ? 'off' : 'normal' };
    if (mode === 'off') return { canvas: source, enhanced: false, info };
    const stats = imageStats(source);
    info.stats = stats;
    const darkLuma = Number(cfg.dark_luma ?? 85);
    const lowContrast = Number(cfg.low_contrast ?? 65);
    const lowContrastLuma = Number(cfg.low_contrast_luma ?? 140);
    const targetLuma = Number(cfg.target_luma ?? 120);
    const brightLuma = Number(cfg.bright_luma ?? 215);
    const brightDarkRatio = Number(cfg.bright_dark_ratio ?? 0.001);
    const brightGamma = Number(cfg.bright_gamma ?? 1.6);
    const overbright = stats.mean >= brightLuma && stats.darkRatio <= brightDarkRatio;
    const dark = stats.mean < darkLuma;
    const washed = stats.contrast < lowContrast && stats.mean < lowContrastLuma;
    if (!overbright && !dark && !washed) {
      return { canvas: source, enhanced: false, info };
    }
    let gamma = 1.0;
    let stretch = false;
    if (overbright) {
      gamma = brightGamma;
      info.reason = 'overexposed';
    } else if (dark) {
      gamma = autoGamma(stats.mean, targetLuma,
        Number(cfg.gamma_min ?? 0.45), Number(cfg.gamma_max ?? 2.2));
      info.reason = 'low_light';
    } else {
      stretch = true;
      info.reason = 'low_contrast';
    }
    const lo = stats.p5;
    const hi = stats.p95;
    const { canvas, ctx } = makeCanvas(source.width, source.height);
    ctx.drawImage(source, 0, 0);
    const img = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const d = img.data;
    const invRange = stretch && hi > lo + 1 ? 255 / (hi - lo) : 0;
    for (let i = 0; i < d.length; i += 4) {
      const r0 = d[i];
      const g0 = d[i + 1];
      const b0 = d[i + 2];
      const y0 = 0.299 * r0 + 0.587 * g0 + 0.114 * b0;
      let y = 255 * Math.pow(clamp(y0, 0, 255) / 255, gamma);
      if (invRange) y = clamp((y - lo) * invRange, 0, 255);
      if (y0 > 0.001) {
        const factor = y / y0;
        d[i] = clamp(Math.round(r0 * factor), 0, 255);
        d[i + 1] = clamp(Math.round(g0 * factor), 0, 255);
        d[i + 2] = clamp(Math.round(b0 * factor), 0, 255);
      } else {
        d[i] = 0; d[i + 1] = 0; d[i + 2] = 0;
      }
    }
    ctx.putImageData(img, 0, 0);
    info.applied = true;
    info.gamma = round(gamma);
    info.stretch = stretch;
    return { canvas, enhanced: true, info };
  }

  // ------------------------------------------------------- 二维码与防伪校验
  function qrBBox(position, width, height) {
    const pts = [
      position.topLeft, position.topRight, position.bottomRight, position.bottomLeft,
    ].filter(Boolean);
    if (!pts.length) return null;
    const xs = pts.map((p) => p.x);
    const ys = pts.map((p) => p.y);
    return [
      clamp(Math.min(...xs), 0, width), clamp(Math.min(...ys), 0, height),
      clamp(Math.max(...xs), 0, width), clamp(Math.max(...ys), 0, height),
    ];
  }

  function qrCorners(location) {
    if (!location) return null;
    const pts = ['topLeft', 'topRight', 'bottomRight', 'bottomLeft']
      .map((key) => location[key]).filter(Boolean);
    if (pts.length !== 4) return null;
    const out = pts.map((p) => [Number(p.x), Number(p.y)]);
    return out.every((p) => Number.isFinite(p[0]) && Number.isFinite(p[1])) ? out : null;
  }

  async function detectQr(source) {
    if (!window.ZXingWASM || !ZXingWASM.readBarcodes) return null;
    const ctx = source.getContext('2d', { willReadFrequently: true });
    const imageData = ctx.getImageData(0, 0, source.width, source.height);
    const results = await ZXingWASM.readBarcodes(imageData, {
      formats: ['QRCode'], tryHarder: true, tryInvert: true, maxNumberOfSymbols: 1,
    });
    if (!Array.isArray(results) || !results.length) return null;
    const first = results.find((r) => r && r.text) || results[0];
    if (!first || !first.text) return null;
    return {
      data: first.text,
      location: first.position || first.location || null,
      version: Number(first.version || 0) || 0,
    };
  }

  function canonicalSR2(customerName, orderNo, date, company) {
    const pieces = [];
    if (company) pieces.push('"company":' + JSON.stringify(company));
    pieces.push('"customer_name":' + JSON.stringify(customerName));
    pieces.push('"date":' + JSON.stringify(date));
    pieces.push('"order_no":' + JSON.stringify(orderNo));
    return `{${pieces.join(',')}}`;
  }

  function isValidOrderNoFormat(value) {
    return ORDER_NO_PATTERN.test(String(value || '').trim());
  }

  async function verifyToken(token) {
    const raw = String(token || '').replace(/^\ufeff/, '').trim();
    const die = (reason) => ({ valid: false, payload: null, reason, format: '' });
    if (raw.startsWith('SR2')) {
      const lines = raw.split(/\r?\n/);
      if (!lines.length || lines[0].trim() !== 'SR2') return die('令牌格式无效');
      const values = {};
      for (let i = 1; i < lines.length; i += 1) {
        const line = lines[i].trim();
        if (!line) continue;
        const m = line.match(/^(客户名|公司|单号|日期|校验码)\s*[:：]\s*(.*?)\s*$/);
        if (!m) return die('令牌字段无效');
        if (Object.prototype.hasOwnProperty.call(values, m[1])) return die('令牌字段重复');
        values[m[1]] = m[2];
      }
      for (const key of ['客户名', '单号', '日期', '校验码']) {
        if (!values[key]) return die('令牌字段缺失');
      }
      const customerName = values['客户名'];
      const orderNo = values['单号'];
      const date = values['日期'];
      const company = values['公司'] || '';
      if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) return die('日期格式无效');
      if (!/^[0-9A-Fa-f]{24}$/.test(values['校验码'])) return die('校验码格式无效');
      const body = canonicalSR2(customerName, orderNo, date, company);
      const expected = bytesToHex(await hmacSha256(
        new TextEncoder().encode('SR2|' + body),
      )).slice(0, 24).toUpperCase();
      if (values['校验码'].toUpperCase() !== expected) return die('校验码不匹配');
      const payload = {
        id: orderNo, customer_name: customerName, company, date,
        code: values['校验码'].toUpperCase(), format: 'SR2',
      };
      if (!isValidOrderNoFormat(orderNo)) return { valid: false, payload, reason: '单号格式不正确', format: 'SR2' };
      return { valid: true, payload, reason: '', format: 'SR2' };
    }
    const parts = raw.split('.');
    if (parts.length !== 3 || parts[0] !== 'SR1') return die('令牌格式无效');
    let body;
    let sig;
    try {
      body = b64urlToBytes(parts[1]);
      sig = b64urlToBytes(parts[2]);
    } catch (e) {
      return die('令牌解码失败');
    }
    const expected = await hmacSha256(body);
    if (sig.length < 12 || !bytesEqual(sig.slice(0, 12), expected.slice(0, 12))) return die('签名校验失败');
    let payload;
    try {
      payload = JSON.parse(new TextDecoder('utf-8').decode(body));
    } catch (e) {
      return die('载荷解析失败');
    }
    const orderId = String(payload.id || payload.order_no || '');
    if (!isValidOrderNoFormat(orderId)) return { valid: false, payload, reason: '单号格式不正确', format: 'SR1' };
    return { valid: true, payload, reason: '', format: 'SR1' };
  }

  async function scanProvenance(source) {
    const qr = await detectQr(source);
    if (!qr || !qr.data) {
      return { status: 'missing', reason: '未检测到防伪码', bbox: null, corners: null, version: 0, payload: null };
    }
    const bbox = qrBBox(qr.location, source.width, source.height);
    const corners = qrCorners(qr.location);
    const version = Number(qr.version || 0) || 0;
    const checked = await verifyToken(qr.data);
    if (!checked.valid) {
      return {
        status: 'invalid', reason: checked.reason || '防伪码校验失败',
        bbox, corners, version, payload: checked.payload, format: checked.format,
      };
    }
    return {
      status: 'valid', reason: '', bbox, corners, version,
      payload: checked.payload, format: checked.format,
    };
  }

  function normalizeDate(value) {
    const raw = String(value || '').trim();
    const m = raw.match(/(20\d{2})[-/.年](\d{1,2})[-/.月](\d{1,2})/);
    if (!m) return '';
    return `${m[1].padStart(4, '0')}-${String(m[2]).padStart(2, '0')}-${String(m[3]).padStart(2, '0')}`;
  }

  function qwenBox(value) {
    if (!Array.isArray(value) || value.length !== 4) return null;
    const nums = value.map((v) => Number(v));
    if (!nums.every(Number.isFinite)) return null;
    const out = [clamp(Math.min(nums[0], nums[2]), 0, 1), clamp(Math.min(nums[1], nums[3]), 0, 1),
      clamp(Math.max(nums[0], nums[2]), 0, 1), clamp(Math.max(nums[1], nums[3]), 0, 1)];
    return (out[2] - out[0]) > 0.005 && (out[3] - out[1]) > 0.005 ? out : null;
  }

  function qwenJson(text) {
    let s = String(text || '').trim();
    s = s.replace(/^```(?:json)?\s*|\s*```$/gi, '').trim();
    try { return JSON.parse(s); } catch (e) { /* 继续尝试提取 */ }
    const m = s.match(/\{[\s\S]*\}/);
    if (!m) return null;
    try { return JSON.parse(m[0]); } catch (e) { return null; }
  }

  function qwenDetections(fields, width, height) {
    const out = [];
    const push = (box, source) => {
      if (!box) return;
      const x1 = clamp(box[0] * width, 0, width);
      const y1 = clamp(box[1] * height, 0, height);
      const x2 = clamp(box[2] * width, 0, width);
      const y2 = clamp(box[3] * height, 0, height);
      if (x2 - x1 < 4 || y2 - y1 < 4) return;
      out.push({
        box: [x1, y1, x2, y2],
        center: [(x1 + x2) / 2, (y1 + y2) / 2],
        score: 0.86, rawScore: 0.86, source: 'qwen',
      });
    };
    push(fields.customer_box, 'customer');
    push(fields.driver_box, 'driver');
    return out;
  }

  async function qwenRecognize(work) {
    const cfg = state.cfg.qwen || {};
    if (cfg.enabled === false || !cfg.api_key || !cfg.base_url || !cfg.model) {
      return { ok: false, error: 'qwen 未配置' };
    }
    try {
      let img = work;
      const maxSide = Number(cfg.max_side ?? 1800);
      if (maxSide > 0 && Math.max(work.width, work.height) > maxSide) {
        const scale = maxSide / Math.max(work.width, work.height);
        img = areaResizeCanvas(work, Math.max(1, Math.round(work.width * scale)),
          Math.max(1, Math.round(work.height * scale)));
      }
      const dataUrl = img.toDataURL('image/jpeg', 0.9);
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), Number(cfg.timeout_ms ?? 60000));
      let response;
      try {
        response = await fetch(String(cfg.base_url).replace(/\/$/, '') + '/chat/completions', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: 'Bearer ' + cfg.api_key,
          },
          body: JSON.stringify({
            model: cfg.model,
            messages: [{
              role: 'user',
              content: [
                { type: 'image_url', image_url: { url: dataUrl } },
                { type: 'text', text: QWEN_PROMPT },
              ],
            }],
            temperature: Number(cfg.temperature ?? 0.01),
            max_tokens: Number(cfg.max_tokens ?? 900),
          }),
          signal: controller.signal,
        });
      } finally {
        clearTimeout(timer);
      }
      if (!response.ok) throw new Error(`Qwen HTTP ${response.status}`);
      const body = await response.json();
      let content = body && body.choices && body.choices[0]
        && body.choices[0].message && body.choices[0].message.content;
      if (Array.isArray(content)) content = content.map((p) => (p && p.text) || '').join('');
      const obj = qwenJson(content);
      if (!obj || typeof obj !== 'object') throw new Error('Qwen 返回无法解析');
      const txt = (v) => String(v ?? '').trim();
      return {
        ok: true,
        order_time: normalizeDate(txt(obj.order_time || obj.date || obj.time)),
        company: txt(obj.company || obj.company_name),
        order_no: txt(obj.order_no || obj.order_number || obj.tracking_no),
        customer_name: cleanName(txt(obj.customer_name || obj.customer || obj.customer_signature)),
        driver_name: cleanName(txt(obj.driver_name || obj.driver || obj.driver_signature)),
        customer_box: qwenBox(obj.customer_box || obj.customer_signature_box),
        driver_box: qwenBox(obj.driver_box || obj.driver_signature_box),
      };
    } catch (err) {
      return { ok: false, error: String(err && err.message ? err.message : err) };
    }
  }

  function qrHeaderFields(provenance) {
    if (!provenance || provenance.status !== 'valid' || !provenance.payload) return {};
    const p = provenance.payload;
    const fields = {};
    const orderNo = String(p.id || p.order_no || '').trim();
    const company = String(p.company || '').trim();
    const date = normalizeDate(p.date || p.order_time || '');
    if (orderNo) fields.order_no = orderNo;
    if (company) fields.company = company;
    if (date) fields.order_time = date;
    return fields;
  }

  // ----------------------------------------------------------- YOLO 签名检测
  function letterboxCanvas(source, size) {
    const w = source.width;
    const h = source.height;
    const scale = Math.min(size / w, size / h);
    const nw = Math.max(1, Math.round(w * scale));
    const nh = Math.max(1, Math.round(h * scale));
    const left = Math.floor((size - nw) / 2);
    const top = Math.floor((size - nh) / 2);
    const { canvas, ctx } = makeCanvas(size, size);
    ctx.fillStyle = 'rgb(114,114,114)';
    ctx.fillRect(0, 0, size, size);
    ctx.drawImage(source, 0, 0, w, h, left, top, nw, nh);
    return { canvas, scale, left, top, nw, nh };
  }

  function nms(boxes, scores, iouThr, maxDet) {
    const order = scores.map((s, i) => i).sort((a, b) => scores[b] - scores[a]);
    const keep = [];
    const areas = boxes.map((b) => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]));
    while (order.length && keep.length < maxDet) {
      const i = order.shift();
      keep.push(i);
      const rest = [];
      for (const j of order) {
        const xx1 = Math.max(boxes[i][0], boxes[j][0]);
        const yy1 = Math.max(boxes[i][1], boxes[j][1]);
        const xx2 = Math.min(boxes[i][2], boxes[j][2]);
        const yy2 = Math.min(boxes[i][3], boxes[j][3]);
        const inter = Math.max(0, xx2 - xx1) * Math.max(0, yy2 - yy1);
        const union = areas[i] + areas[j] - inter;
        if (union > 0 && inter / union <= iouThr) rest.push(j);
      }
      order.length = 0;
      order.push(...rest);
    }
    return keep;
  }

  function calibrateScore(score, calibrator) {
    if (!calibrator || !calibrator.a || calibrator.a === 0) return score;
    const s = clamp(score, 1e-4, 1 - 1e-4);
    const z = calibrator.a * Math.log(s / (1 - s)) + calibrator.b;
    return 1 / (1 + Math.exp(-z));
  }

  async function detectSignatures(work, cfg) {
    const size = Number(cfg.imgsz || 640);
    const { canvas, scale, left, top } = letterboxCanvas(work, size);
    const img = canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, size, size);
    const data = img.data;
    const area = size * size;
    const tensorData = new Float32Array(3 * area);
    for (let i = 0, p = 0; i < data.length; i += 4, p += 1) {
      tensorData[p] = data[i] / 255;
      tensorData[area + p] = data[i + 1] / 255;
      tensorData[2 * area + p] = data[i + 2] / 255;
    }
    const session = state.sessions.yolo;
    const feeds = {};
    feeds[session.inputNames[0]] = new ort.Tensor('float32', tensorData, [1, 3, size, size]);
    const out = await session.run(feeds);
    const tensor = out[session.outputNames[0]];
    const dims = tensor.dims;
    let rows;
    let cols;
    let stride;
    if (dims.length === 3) {
      rows = dims[1];
      cols = dims[2];
      stride = dims[2];
    } else {
      rows = 5;
      cols = dims[0];
      stride = dims[0];
    }
    const raw = tensor.data;
    const boxes = [];
    const scores = [];
    for (let i = 0; i < cols; i += 1) {
      let cx, cy, bw, bh, score;
      if (rows >= 5) {
        cx = raw[i];
        cy = raw[stride + i];
        bw = raw[2 * stride + i];
        bh = raw[3 * stride + i];
        if (rows === 5) {
          score = raw[4 * stride + i];
        } else {
          score = -Infinity;
          for (let c = 4; c < rows; c += 1) score = Math.max(score, raw[c * stride + i]);
        }
      } else {
        cx = raw[i * stride];
        cy = raw[i * stride + 1];
        bw = raw[i * stride + 2];
        bh = raw[i * stride + 3];
        score = raw[i * stride + 4];
      }
      if (!Number.isFinite(score) || score < cfg.conf) continue;
      boxes.push([
        (cx - bw / 2 - left) / scale,
        (cy - bh / 2 - top) / scale,
        (cx + bw / 2 - left) / scale,
        (cy + bh / 2 - top) / scale,
      ]);
      scores.push(score);
    }
    const keep = nms(boxes, scores, Number(cfg.iou || 0.5), Number(cfg.max_det || 30));
    const detections = keep.map((idx) => {
      const b = boxes[idx];
      const box = [
        clamp(b[0], 0, work.width), clamp(b[1], 0, work.height),
        clamp(b[2], 0, work.width), clamp(b[3], 0, work.height),
      ];
      return {
        box,
        center: [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2],
        score: round(calibrateScore(scores[idx], cfg.calibrator), 4),
        rawScore: round(scores[idx], 4),
      };
    });
    detections.sort((a, b) => b.score - a.score);
    return detections;
  }

  function filterQrDetections(detections, bbox) {
    if (!bbox || !detections.length) return detections;
    const [qx1, qy1, qx2, qy2] = bbox;
    return detections.filter((det) => {
      const [cx, cy] = det.center;
      if (cx >= qx1 && cx <= qx2 && cy >= qy1 && cy <= qy2) return false;
      const ix1 = Math.max(det.box[0], qx1);
      const iy1 = Math.max(det.box[1], qy1);
      const ix2 = Math.min(det.box[2], qx2);
      const iy2 = Math.min(det.box[3], qy2);
      const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
      const area = Math.max(1e-6, (det.box[2] - det.box[0]) * (det.box[3] - det.box[1]));
      return inter / area <= 0.5;
    });
  }

  // --------------------------------------------------------- 模板与位置校验
  function slotPixels(template, w, h, margin = 0) {
    return template.slots.map((slot) => {
      const r = [
        slot.norm[0] * w, slot.norm[1] * h, slot.norm[2] * w, slot.norm[3] * h,
      ];
      const dx = (r[2] - r[0]) * margin;
      const dy = (r[3] - r[1]) * margin;
      return {
        ...slot,
        rect: r,
        expanded: [Math.max(0, r[0] - dx), Math.max(0, r[1] - dy), Math.min(w, r[2] + dx), Math.min(h, r[3] + dy)],
      };
    });
  }

  function expandRect(r, w, h, margin = 0) {
    const dx = (r[2] - r[0]) * margin;
    const dy = (r[3] - r[1]) * margin;
    return [Math.max(0, r[0] - dx), Math.max(0, r[1] - dy), Math.min(w, r[2] + dx), Math.min(h, r[3] + dy)];
  }

  function solveLinearSystem(matrix, vector) {
    const n = vector.length;
    const a = matrix.map((row, i) => [...row, vector[i]]);
    for (let col = 0; col < n; col += 1) {
      let pivot = col;
      for (let row = col + 1; row < n; row += 1) {
        if (Math.abs(a[row][col]) > Math.abs(a[pivot][col])) pivot = row;
      }
      if (Math.abs(a[pivot][col]) < 1e-9) return null;
      [a[col], a[pivot]] = [a[pivot], a[col]];
      const div = a[col][col];
      for (let c = col; c <= n; c += 1) a[col][c] /= div;
      for (let row = 0; row < n; row += 1) {
        if (row === col) continue;
        const factor = a[row][col];
        if (!factor) continue;
        for (let c = col; c <= n; c += 1) a[row][c] -= factor * a[col][c];
      }
    }
    return a.map((row) => row[n]);
  }

  function homographyFromCorners(src, dst) {
    const rows = [];
    const rhs = [];
    for (let i = 0; i < 4; i += 1) {
      const [x, y] = src[i];
      const [u, v] = dst[i];
      rows.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); rhs.push(u);
      rows.push([0, 0, 0, x, y, 1, -v * x, -v * y]); rhs.push(v);
    }
    const h = solveLinearSystem(rows, rhs);
    if (!h) return null;
    return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]];
  }

  function project(h, x, y) {
    const z = h[2][0] * x + h[2][1] * y + h[2][2];
    if (!Number.isFinite(z) || Math.abs(z) < 1e-9) return null;
    return [
      (h[0][0] * x + h[0][1] * y + h[0][2]) / z,
      (h[1][0] * x + h[1][1] * y + h[1][2]) / z,
    ];
  }

  // 用二维码四角与模板 qr_square 求页面单应，把签名栏从模板投到照片。
  // 生成器的 QR 图片带 6 个模块的静区，ZXing 返回的是码符号四角；
  // 因此先用版本号推算参考图里码符号的四角，再做透视映射。
  function qrMappedSlots(template, provenance, w, h) {
    if (!template || !template.qrSquare || !template.qrSide || !provenance) return null;
    const corners = provenance.corners;
    const version = Number(provenance.version || 0);
    if (!Array.isArray(corners) || corners.length !== 4 || !version) return null;
    const side = Number(template.qrSide);
    const square = template.qrSquare;
    const sqw = square[2] - square[0];
    const sqh = square[3] - square[1];
    if (!(side > 0) || !(sqw > 0) || !(sqh > 0)) return null;
    const modules = 4 * version + 17;
    const quietModules = 6;
    const inset = side * quietModules / (modules + quietModules * 2);
    const ref = [
      [inset, inset], [side - inset, inset],
      [side - inset, side - inset], [inset, side - inset],
    ];
    const H = homographyFromCorners(ref, corners);
    if (!H) return null;
    const pageW = side / sqw;
    const pageH = side / sqh;
    const qx = square[0] * pageW;
    const qy = square[1] * pageH;
    const mapped = [];
    for (const slot of template.slots) {
      const x1 = slot.norm[0] * pageW - qx;
      const y1 = slot.norm[1] * pageH - qy;
      const x2 = slot.norm[2] * pageW - qx;
      const y2 = slot.norm[3] * pageH - qy;
      const pts = [];
      for (const [x, y] of [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]) {
        const p = project(H, x, y);
        if (!p) return null;
        pts.push(p);
      }
      const xs = pts.map((p) => p[0]);
      const ys = pts.map((p) => p[1]);
      mapped.push({
        ...slot,
        rect: [
          Math.max(0, Math.min(w, Math.min(...xs))),
          Math.max(0, Math.min(h, Math.min(...ys))),
          Math.max(0, Math.min(w, Math.max(...xs))),
          Math.max(0, Math.min(h, Math.max(...ys))),
        ],
      });
    }
    const usable = mapped.some((s) => (s.rect[2] - s.rect[0]) > w * 0.02
      && (s.rect[3] - s.rect[1]) > h * 0.01);
    return usable ? mapped : null;
  }

  function slotsWithQr(template, provenance, w, h, margin = 0) {
    const mapped = qrMappedSlots(template, provenance, w, h);
    if (mapped) {
      return {
        slots: mapped.map((s) => ({ ...s, expanded: expandRect(s.rect, w, h, margin) })),
        qrAligned: true,
      };
    }
    return { slots: slotPixels(template, w, h, margin), qrAligned: false };
  }

  function pointInBox(point, box) {
    return point[0] >= box[0] && point[0] <= box[2] && point[1] >= box[1] && point[1] <= box[3];
  }

  function overlapRatio(detBox, slot) {
    const ix1 = Math.max(detBox[0], slot[0]);
    const iy1 = Math.max(detBox[1], slot[1]);
    const ix2 = Math.min(detBox[2], slot[2]);
    const iy2 = Math.min(detBox[3], slot[3]);
    const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
    const area = Math.max(1e-6, (detBox[2] - detBox[0]) * (detBox[3] - detBox[1]));
    return inter / area;
  }

  function iou(a, b) {
    const ix1 = Math.max(a[0], b[0]);
    const iy1 = Math.max(a[1], b[1]);
    const ix2 = Math.min(a[2], b[2]);
    const iy2 = Math.min(a[3], b[3]);
    const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
    const ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return ua > 0 ? inter / ua : 0;
  }

  function selectTemplate(detections, w, h, provenance) {
    const candidates = state.templates.filter((t) => t.name !== 'default' && t.name !== 'dual_sign');
    const qrBBoxPx = provenance && provenance.bbox;
    const qrNorm = qrBBoxPx ? [
      qrBBoxPx[0] / w, qrBBoxPx[1] / h, qrBBoxPx[2] / w, qrBBoxPx[3] / h,
    ] : null;
    let best = null;
    let bestScore = -Infinity;
    for (const t of candidates) {
      let score = 0;
      if (t.sourceSize && t.sourceSize[0] === w && t.sourceSize[1] === h) score += 500;
      if (t.multi) score += 0.2;
      const slotInfo = slotsWithQr(t, provenance, w, h, 0);
      if (slotInfo.qrAligned) score += 0.15;
      let fitSum = 0;
      for (const det of detections) {
        let bestFit = 0;
        for (const s of slotInfo.slots) {
          const ch = pointInBox(det.center, s.rect);
          const ov = overlapRatio(det.box, s.rect);
          const fit = (ch ? 1 : 0) + ov;
          if (fit > bestFit) bestFit = fit;
        }
        fitSum += bestFit;
      }
      score += fitSum;
      let hitSlots = 0;
      for (const s of slotInfo.slots) {
        if (detections.some((d) => pointInBox(d.center, s.rect) || overlapRatio(d.box, s.rect) >= 0.35)) hitSlots += 1;
      }
      score += 0.05 * hitSlots;
      if (t.qrSquare && qrNorm) score += 0.5 * iou(qrNorm, t.qrSquare);
      if (score > bestScore) {
        best = t;
        bestScore = score;
      }
    }
    const fallback = state.templates.find((t) => t.name === 'default') || state.templates[0];
    if (!best || bestScore <= 0.01) return fallback;
    return best;
  }

  function assignSlots(metas, detections, minOverlap) {
    const pairs = [];
    for (let di = 0; di < detections.length; di += 1) {
      for (let si = 0; si < metas.length; si += 1) {
        const slot = metas[si];
        const ov = overlapRatio(detections[di].box, slot.expanded);
        const ch = pointInBox(detections[di].center, slot.expanded);
        if (!ch && ov < minOverlap) continue;
        pairs.push({ di, si, ov, score: (ch ? 1 : 0) + ov });
      }
    }
    pairs.sort((a, b) => b.score - a.score || a.di - b.di || a.si - b.si);
    const usedDet = new Set();
    const usedSlot = new Set();
    const slotToDet = new Map();
    const slotOverlap = new Map();
    for (const p of pairs) {
      if (usedDet.has(p.di) || usedSlot.has(p.si)) continue;
      usedDet.add(p.di);
      usedSlot.add(p.si);
      slotToDet.set(p.si, p.di);
      slotOverlap.set(p.si, p.ov);
    }
    // 未匹配的空栏与未使用签名按全局最近距离配对；司机/客户栏以相对位置竞争，
    // 避免按槽位顺序贪心把左侧司机签名补进客户栏。
    const blanks = [];
    for (let si = 0; si < metas.length; si += 1) {
      if (usedSlot.has(si)) continue;
      const slot = metas[si];
      for (let di = 0; di < detections.length; di += 1) {
        if (usedDet.has(di)) continue;
        const center = detections[di].center;
        const dx = Math.max(slot.expanded[0] - center[0], 0, center[0] - slot.expanded[2]);
        const dy = Math.max(slot.expanded[1] - center[1], 0, center[1] - slot.expanded[3]);
        blanks.push({ di, si, dist: Math.hypot(dx, dy) });
      }
    }
    blanks.sort((a, b) => a.dist - b.dist || a.si - b.si || a.di - b.di);
    for (const best of blanks) {
      if (usedDet.has(best.di) || usedSlot.has(best.si)) continue;
      const slot = metas[best.si];
      usedDet.add(best.di);
      usedSlot.add(best.si);
      slotToDet.set(best.si, best.di);
      slotOverlap.set(best.si, overlapRatio(detections[best.di].box, slot.expanded));
    }
    return { metas, slotToDet, slotOverlap, usedDet };
  }

  // ------------------------------------------------------------ 质量指标
  function grayscale(roiData) {
    const w = roiData.width;
    const h = roiData.height;
    const gray = new Float32Array(w * h);
    const d = roiData.data;
    for (let i = 0, p = 0; i < d.length; i += 4, p += 1) {
      gray[p] = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
    }
    return { gray, w, h };
  }

  function blur3(gray, w, h) {
    const tmp = new Float32Array(w * h);
    const out = new Float32Array(w * h);
    const at = (x, y) => gray[clamp(y, 0, h - 1) * w + clamp(x, 0, w - 1)];
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        tmp[y * w + x] = (at(x - 1, y) + 2 * at(x, y) + at(x + 1, y)) / 4;
      }
    }
    const atT = (x, y) => tmp[clamp(y, 0, h - 1) * w + clamp(x, 0, w - 1)];
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        out[y * w + x] = (atT(x, y - 1) + 2 * atT(x, y) + atT(x, y + 1)) / 4;
      }
    }
    return out;
  }

  function otsuThreshold(values) {
    const hist = new Uint32Array(256);
    for (let i = 0; i < values.length; i += 1) {
      hist[clamp(Math.round(values[i]), 0, 255)] += 1;
    }
    const total = values.length;
    let sum = 0;
    for (let i = 0; i < 256; i += 1) sum += i * hist[i];
    let sumB = 0;
    let wB = 0;
    let bestVar = -1;
    let threshold = 0;
    for (let i = 0; i < 256; i += 1) {
      wB += hist[i];
      if (!wB) continue;
      const wF = total - wB;
      if (!wF) break;
      sumB += i * hist[i];
      const mB = sumB / wB;
      const mF = (sum - sumB) / wF;
      const between = wB * wF * (mB - mF) * (mB - mF);
      if (between > bestVar) {
        bestVar = between;
        threshold = i;
      }
    }
    return threshold;
  }

  function inkMask(gray, w, h) {
    const blur = blur3(gray, w, h);
    const th = otsuThreshold(blur);
    const mask = new Uint8Array(w * h);
    let sum = 0;
    for (let i = 0; i < blur.length; i += 1) {
      if (blur[i] <= th) {
        mask[i] = 255;
        sum += 255;
      }
    }
    if (sum / Math.max(1, blur.length) > 0.6 * 255) {
      // 前景过多：用 21x21 局部均值阈值兜底。
      const r = 10;
      const integral = new Float64Array((w + 1) * (h + 1));
      for (let y = 0; y < h; y += 1) {
        let row = 0;
        for (let x = 0; x < w; x += 1) {
          row += blur[y * w + x];
          integral[(y + 1) * (w + 1) + (x + 1)] = row + integral[y * (w + 1) + (x + 1)];
        }
      }
      for (let y = 0; y < h; y += 1) {
        for (let x = 0; x < w; x += 1) {
          const x1 = Math.max(0, x - r);
          const y1 = Math.max(0, y - r);
          const x2 = Math.min(w, x + r + 1);
          const y2 = Math.min(h, y + r + 1);
          const sumBox = integral[y2 * (w + 1) + x2] - integral[y1 * (w + 1) + x2]
            - integral[y2 * (w + 1) + x1] + integral[y1 * (w + 1) + x1];
          const mean = sumBox / ((x2 - x1) * (y2 - y1));
          mask[y * w + x] = blur[y * w + x] < mean - 10 ? 255 : 0;
        }
      }
    }
    return mask;
  }

  function componentStats(mask, w, h) {
    const seen = new Uint8Array(w * h);
    const areas = [];
    const queue = [];
    for (let start = 0; start < mask.length; start += 1) {
      if (!mask[start] || seen[start]) continue;
      seen[start] = 1;
      queue.length = 0;
      queue.push(start);
      let area = 0;
      for (let q = 0; q < queue.length; q += 1) {
        const idx = queue[q];
        area += 1;
        const x = idx % w;
        const y = Math.floor(idx / w);
        for (let dy = -1; dy <= 1; dy += 1) {
          for (let dx = -1; dx <= 1; dx += 1) {
            if (!dx && !dy) continue;
            const nx = x + dx;
            const ny = y + dy;
            if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
            const ni = ny * w + nx;
            if (mask[ni] && !seen[ni]) {
              seen[ni] = 1;
              queue.push(ni);
            }
          }
        }
      }
      areas.push(area);
    }
    if (!areas.length) return { largestRatio: 0, smallCount: 0, total: 0 };
    const total = areas.reduce((a, b) => a + b, 0);
    const largest = Math.max(...areas);
    const smallCount = areas.filter((a) => a >= 4 && a < Math.max(4, 0.1 * largest)).length;
    return { largestRatio: largest / total, smallCount, total };
  }

  function strokeWidth(mask, w, h) {
    const n = w * h;
    let fg = 0;
    for (let i = 0; i < n; i += 1) if (mask[i]) fg += 1;
    if (!fg) return 0;
    const d = new Float32Array(n);
    const inf = 1e6;
    for (let i = 0; i < n; i += 1) d[i] = mask[i] ? inf : 0;
    const a = 1;
    const b = Math.SQRT2;
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const i = y * w + x;
        if (!d[i]) continue;
        let v = d[i];
        if (x > 0) v = Math.min(v, d[i - 1] + a);
        if (y > 0) {
          v = Math.min(v, d[i - w] + a);
          if (x > 0) v = Math.min(v, d[i - w - 1] + b);
          if (x < w - 1) v = Math.min(v, d[i - w + 1] + b);
        }
        d[i] = v;
      }
    }
    for (let y = h - 1; y >= 0; y -= 1) {
      for (let x = w - 1; x >= 0; x -= 1) {
        const i = y * w + x;
        if (!d[i]) continue;
        let v = d[i];
        if (x < w - 1) v = Math.min(v, d[i + 1] + a);
        if (y < h - 1) {
          v = Math.min(v, d[i + w] + a);
          if (x < w - 1) v = Math.min(v, d[i + w + 1] + b);
          if (x > 0) v = Math.min(v, d[i + w - 1] + b);
        }
        d[i] = v;
      }
    }
    let sum = 0;
    for (let i = 0; i < n; i += 1) if (mask[i]) sum += d[i];
    return (sum / fg) * 2;
  }

  function computeQualityMetrics(roiCanvas) {
    const targetH = 128;
    const mw = Math.max(1, Math.round(roiCanvas.width * targetH / roiCanvas.height));
    const metricCanvas = areaResizeCanvas(roiCanvas, mw, targetH);
    const img = metricCanvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, mw, targetH);
    const { gray } = grayscale(img);
    const w = mw;
    const h = targetH;
    // Laplacian 方差（与 OpenCV 32/64F 默认 ksize=1 的核一致）。
    const at = (x, y) => gray[clamp(y, 0, h - 1) * w + clamp(x, 0, w - 1)];
    let sum = 0;
    let sum2 = 0;
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const v = at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1) - 4 * at(x, y);
        sum += v;
        sum2 += v * v;
      }
    }
    const n = w * h;
    const lapVar = sum2 / n - (sum / n) ** 2;
    const mask = inkMask(gray, w, h);
    let ink = 0;
    let minX = w;
    let maxX = -1;
    let minY = h;
    let maxY = -1;
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        if (!mask[y * w + x]) continue;
        ink += 1;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
    let fillRatio = 0;
    let largestRatio = 0;
    let smallCount = 0;
    let strokeW = 0;
    if (ink >= 8) {
      fillRatio = ink / Math.max(1, (maxX - minX + 1) * (maxY - minY + 1));
      const stats = componentStats(mask, w, h);
      largestRatio = stats.largestRatio;
      smallCount = stats.smallCount;
      strokeW = strokeWidth(mask, w, h);
    }
    return {
      lap_var: lapVar,
      fill_ratio: fillRatio,
      largest_cc_ratio: largestRatio,
      small_cc_count: smallCount,
      stroke_width: strokeW,
      ink_ratio: ink / n,
    };
  }

  function softmax2(v) {
    const m = Math.max(v[0], v[1]);
    const a = Math.exp(v[0] - m);
    const b = Math.exp(v[1] - m);
    return [a / (a + b), b / (a + b)];
  }

  function mapProbability(prob, hi, lo) {
    if (prob >= hi) return { label: 'pass', conf: prob };
    if (prob <= lo) return { label: 'fail', conf: 1 - prob };
    return { label: 'uncertain', conf: Math.max(prob, 1 - prob) * 0.5 + 0.25 };
  }

  async function gradeQuality(roiCanvas, enhanced) {
    const qcfg = state.cfg.quality || {};
    const metrics = computeQualityMetrics(roiCanvas);
    const modelCanvas = areaResizeCanvas(roiCanvas, 224, 224);
    const img = modelCanvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, 224, 224);
    const data = img.data;
    const tensorData = new Float32Array(3 * 224 * 224);
    const area = 224 * 224;
    for (let i = 0, p = 0; i < data.length; i += 4, p += 1) {
      tensorData[p] = (data[i] / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
      tensorData[area + p] = (data[i + 1] / 255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
      tensorData[2 * area + p] = (data[i + 2] / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
    }
    const vector = [
      metrics.lap_var, metrics.fill_ratio, metrics.largest_cc_ratio,
      metrics.small_cc_count, metrics.stroke_width,
    ];
    const mean = qcfg.feat_mean || [0, 0, 0, 0, 0];
    const std = qcfg.feat_std || [1, 1, 1, 1, 1];
    const hand = new Float32Array(5);
    for (let i = 0; i < 5; i += 1) {
      hand[i] = (vector[i] - Number(mean[i])) / (Number(std[i]) || 1);
    }
    const session = state.sessions.quality;
    const feeds = {};
    const imageName = session.inputNames.includes('image') ? 'image' : session.inputNames[0];
    const handName = session.inputNames.includes('handcraft') ? 'handcraft' : session.inputNames[1];
    feeds[imageName] = new ort.Tensor('float32', tensorData, [1, 3, 224, 224]);
    feeds[handName] = new ort.Tensor('float32', hand, [1, 5]);
    const out = await session.run(feeds);
    const clarityTensor = out[session.outputNames.includes('clarity') ? 'clarity' : session.outputNames[0]];
    const completenessTensor = out[session.outputNames.includes('completeness') ? 'completeness' : session.outputNames[1]];
    const pClear = softmax2(Array.from(clarityTensor.data.slice(0, 2)))[1];
    const pComplete = softmax2(Array.from(completenessTensor.data.slice(0, 2)))[1];
    const thresholds = { ...(qcfg.thresholds || {}) };
    if (enhanced && qcfg.enhanced_clarity_hi != null) {
      thresholds.clarity_hi = Number(qcfg.enhanced_clarity_hi);
    }
    const clarity = mapProbability(
      pClear, Number(thresholds.clarity_hi ?? 0.9), Number(thresholds.clarity_lo ?? 0.4),
    );
    const completeness = mapProbability(
      pComplete, Number(thresholds.completeness_hi ?? 0.6), Number(thresholds.completeness_lo ?? 0.4),
    );
    return {
      clarity: clarity.label,
      clarity_conf: round(clarity.conf, 4),
      completeness: completeness.label,
      completeness_conf: round(completeness.conf, 4),
      probs: { clear: round(pClear, 6), complete: round(pComplete, 6) },
      metrics: {
        lap_var: round(metrics.lap_var, 4),
        fill_ratio: round(metrics.fill_ratio, 4),
        largest_cc_ratio: round(metrics.largest_cc_ratio, 4),
        small_cc_count: metrics.small_cc_count,
        stroke_width: round(metrics.stroke_width, 4),
      },
      grader: 'mobilenet',
    };
  }

  // ------------------------------------------------------- 客户签名文字识别
  function cleanName(text) {
    let value = String(text || '').trim()
      .replace(/^(?:客户签收|司机签字|客户|司机)\s*[:：]?\s*/, '')
      .replace(/[^\u4e00-\u9fffA-Za-z·.\- ]/g, '')
      .trim();
    if (/[\u4e00-\u9fff]/.test(value)) value = value.replace(/\s+/g, '');
    else value = value.replace(/\s+/g, ' ').trim();
    const letters = (value.match(/[\u4e00-\u9fffA-Za-z]/g) || []).length;
    return letters >= 2 ? value : '';
  }

  function buildSignatureMask(roiCanvas) {
    const ctx = roiCanvas.getContext('2d', { willReadFrequently: true });
    const w = roiCanvas.width;
    const h = roiCanvas.height;
    const img = ctx.getImageData(0, 0, w, h);
    const d = img.data;
    const n = w * h;
    const blue = new Uint8Array(n);
    let blueCount = 0;
    for (let i = 0, p = 0; i < d.length; i += 4, p += 1) {
      const r = d[i];
      const g = d[i + 1];
      const b = d[i + 2];
      if (b - r > 15 && b - g > 15 && b > 50) {
        blue[p] = 1;
        blueCount += 1;
      }
    }
    let mask;
    if (blueCount >= 20) {
      mask = blue;
    } else {
      const gray = new Float32Array(n);
      for (let i = 0, p = 0; i < d.length; i += 4, p += 1) {
        gray[p] = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
      }
      const th = otsuThreshold(gray);
      mask = new Uint8Array(n);
      for (let i = 0; i < n; i += 1) mask[i] = gray[i] <= th ? 1 : 0;
    }
    const { canvas, ctx: pctx } = makeCanvas(w, h);
    const out = pctx.createImageData(w, h);
    for (let p = 0, i = 0; p < n; p += 1, i += 4) {
      const v = mask[p] ? 0 : 255;
      out.data[i] = v;
      out.data[i + 1] = v;
      out.data[i + 2] = v;
      out.data[i + 3] = 255;
    }
    pctx.putImageData(out, 0, 0);
    return canvas;
  }

  async function runOcrRec(processed) {
    const w = processed.width;
    const h = processed.height;
    const ratio = w / h;
    const maxRatio = Math.max(320 / 48, ratio);
    const recWidth = Math.max(1, Math.ceil(48 * maxRatio));
    const resizedW = Math.min(recWidth, Math.max(1, Math.ceil(48 * ratio)));
    const { canvas, ctx } = makeCanvas(recWidth, 48);
    ctx.fillStyle = 'rgb(128,128,128)';
    ctx.fillRect(0, 0, recWidth, 48);
    ctx.drawImage(processed, 0, 0, w, h, 0, 0, resizedW, 48);
    const img = ctx.getImageData(0, 0, recWidth, 48);
    const data = img.data;
    const area = recWidth * 48;
    const tensorData = new Float32Array(3 * area);
    for (let i = 0, p = 0; i < data.length; i += 4, p += 1) {
      const v = data[i] / 255;
      const nv = (v - 0.5) / 0.5;
      tensorData[p] = nv;
      tensorData[area + p] = nv;
      tensorData[2 * area + p] = nv;
    }
    const session = state.sessions.ocr;
    const feeds = {};
    feeds[session.inputNames[0]] = new ort.Tensor('float32', tensorData, [1, 3, 48, recWidth]);
    const out = await session.run(feeds);
    const tensor = out[session.outputNames[0]];
    const dims = tensor.dims;
    const steps = dims[1];
    const classes = dims[2];
    const dataOut = tensor.data;
    let text = '';
    let prev = -1;
    let probSum = 0;
    let probCount = 0;
    for (let t = 0; t < steps; t += 1) {
      const base = t * classes;
      let best = 0;
      let bestProb = -Infinity;
      for (let c = 0; c < classes; c += 1) {
        if (dataOut[base + c] > bestProb) {
          bestProb = dataOut[base + c];
          best = c;
        }
      }
      if (best !== prev) {
        if (best !== 0) {
          text += state.keys[best] || '';
          probSum += bestProb;
          probCount += 1;
        }
      }
      prev = best;
    }
    return { text, score: probCount ? probSum / probCount : 0 };
  }

  async function recognizeCustomerDetailed(work, box) {
    const cfg = state.cfg.sign_text || {};
    const basePad = Number(cfg.pad_ratio ?? 0.12);
    const pads = Array.from(new Set([basePad, 0.04, 0.08, 0.16, 0.20].map((p) => Number(p.toFixed(3)))));
    const minScore = Number(cfg.min_score ?? 0.70);
    const candidates = [];
    for (let i = 0; i < pads.length; i += 1) {
      const pad = pads[i];
      const roi = cropRoi(work, box, pad);
      if (!roi) continue;
      const processed = buildSignatureMask(roi);
      const result = await runOcrRec(processed);
      const candidate = {
        pad, rawText: result.text, score: round(result.score, 4),
        name: cleanName(result.text), roi: { width: roi.width, height: roi.height },
      };
      candidates.push(candidate);
      if (i === 0 && candidate.name && candidate.score >= 0.90) break;
    }
    const usable = candidates.filter((c) => c.name && c.score >= minScore);
    usable.sort((a, b) => b.score - a.score || b.name.length - a.name.length);
    const chosen = usable[0] || null;
    return {
      name: chosen ? chosen.name : '', rawText: chosen ? chosen.rawText : '',
      score: chosen ? chosen.score : (candidates[0] ? candidates[0].score : 0),
      roi: candidates[0] ? candidates[0].roi : null,
      minScore, candidates,
    };
  }

  // ------------------------------------------------------------ 决策与比对
  function weightFor(cfg, reason) {
    const weights = cfg.weights || {};
    if (Object.prototype.hasOwnProperty.call(weights, reason)) return Number(weights[reason]);
    for (const base of ['missing_signature', 'duplicate_signature', 'slot_mismatch', 'blur', 'broken']) {
      if (reason.startsWith(base + '_')) return Number(weights[base] ?? 0.7);
    }
    return Number(weights.uncertain ?? 0.35);
  }

  function addProvenance(cfg, verdict, reasons, provenance) {
    let provReason = null;
    if (cfg.require_provenance) {
      if (!provenance || provenance.status === 'missing' || provenance.status === 'skipped') provReason = 'no_provenance';
      else if (provenance.status !== 'valid') provReason = 'invalid_provenance';
    }
    if (!provReason) return { verdict, reasons };
    const out = [provReason, ...reasons.filter((r) => r !== provReason)];
    return { verdict: 'reject', reasons: out };
  }

  function decideSingle(cfg, det, stage2, quality, provenance) {
    let verdict;
    let reasons;
    if (!det) {
      verdict = 'reject';
      reasons = ['no_signature'];
    } else {
      reasons = [];
      if (cfg.require_position && stage2.status === 'fail') {
        reasons.push('position');
        if (cfg.position_fail_is_manual) {
          const final = addProvenance(cfg, 'manual', reasons, provenance);
          return { ...final, risk: Number((cfg.weights || {}).position ?? 0.8) };
        }
      }
      if (cfg.require_clarity && quality.clarity === 'fail') reasons.push('blur');
      if (cfg.require_completeness && quality.completeness === 'fail') reasons.push('broken');
      if (reasons.length) {
        verdict = 'reject';
      } else {
        const manualReasons = [];
        if (['uncertain'].includes(quality.clarity) || ['uncertain'].includes(quality.completeness)) {
          manualReasons.push('uncertain_quality');
        }
        if (det.score < Number(cfg.manual_below_score ?? 0.4)) manualReasons.push('low_det_conf');
        if (stage2.status === 'skipped') manualReasons.push('position_unchecked');
        if (manualReasons.length) {
          verdict = 'manual';
          reasons = manualReasons;
        } else {
          verdict = 'pass';
          reasons = [];
        }
      }
    }
    const risk = reasons.length
      ? Math.min(1, reasons.reduce((sum, r) => sum + weightFor(cfg, r), 0))
      : Math.max(0, 1 - Math.min(
        det ? det.score : 0,
        Math.min(Number(quality.clarity_conf ?? 1), Number(quality.completeness_conf ?? 1)),
      ));
    const final = addProvenance(cfg, verdict, reasons, provenance);
    return { verdict: final.verdict, reasons: final.reasons, risk: round(risk, 4) };
  }

  function decideMulti(cfg, detections, multisign, quality, provenance) {
    let verdict;
    let reasons;
    if (!detections.length) {
      verdict = 'reject';
      reasons = ['no_signature'];
    } else {
      reasons = [];
      const missing = multisign.missing_roles || [];
      for (const role of missing) reasons.push(`missing_signature_${role}`);
      for (const role of multisign.slot_mismatch_roles || []) reasons.push(`slot_mismatch_${role}`);
      if (cfg.require_clarity) {
        for (const slot of multisign.slots || []) {
          if (slot.signed && slot.quality && slot.quality.clarity === 'fail') {
            reasons.push(`blur_${slot.role}`);
          }
        }
      }
      if (cfg.require_completeness) {
        for (const slot of multisign.slots || []) {
          if (slot.signed && slot.quality && slot.quality.completeness === 'fail') {
            reasons.push(`broken_${slot.role}`);
          }
        }
      }
      if (reasons.length) {
        verdict = 'reject';
      } else {
        const manual = [];
        if ((multisign.quality_uncertain_roles || []).length) manual.push('uncertain_quality');
        if (detections[0] && detections[0].score < Number(cfg.manual_below_score ?? 0.4)) {
          manual.push('low_det_conf');
        }
        if (manual.length) {
          verdict = 'manual';
          reasons = manual;
        } else {
          verdict = 'pass';
          reasons = [];
        }
      }
    }
    const risk = reasons.length
      ? Math.min(1, reasons.reduce((sum, r) => sum + weightFor(cfg, r), 0))
      : Math.max(0, 1 - Math.min(
        detections[0] ? detections[0].score : 0,
        Math.min(
          Number((multisign.slots || []).find((s) => s.signed && s.quality)?.quality?.clarity_conf ?? 1),
          Number((multisign.slots || []).find((s) => s.signed && s.quality)?.quality?.completeness_conf ?? 1),
        ),
      ));
    const final = addProvenance(cfg, verdict, reasons, provenance);
    return { verdict: final.verdict, reasons: final.reasons, risk: round(risk, 4) };
  }

  function normText(value) {
    return String(value || '').replace(/[\s·.,，。()（）]/g, '').trim();
  }

  function normName(value) {
    return String(value || '').replace(/[^\u4e00-\u9fff0-9A-Za-z_]/g, '').toLowerCase();
  }

  function datePart(value) {
    const m = String(value || '').match(/(\d{4})-(\d{1,2})-(\d{1,2})/);
    if (!m) return '';
    return `${String(Number(m[1])).padStart(4, '0')}-${String(Number(m[2])).padStart(2, '0')}-${String(Number(m[3])).padStart(2, '0')}`;
  }

  function sameField(key, a, b) {
    if (key === 'customer_name') return normName(a) === normName(b);
    if (key === 'order_time') return datePart(a) === datePart(b) && !!datePart(a);
    if (key === 'order_no') return normText(a).toUpperCase() === normText(b).toUpperCase();
    return normText(a) === normText(b);
  }

  function fieldRow(key, label, recognized, database) {
    const rec = String(recognized || '').trim();
    const db = String(database || '').trim();
    let status;
    if (!db) status = rec ? 'mismatch' : 'ignored';
    else if (!rec) status = 'unverified';
    else status = sameField(key, rec, db) ? 'match' : 'mismatch';
    return { key, label, recognized: rec, database: db, status };
  }

  function matchInfo(recognized, record) {
    const rec = recognized || {};
    const fields = FIELD_LABELS.map(([key, label]) => fieldRow(key, label, rec[key], record ? record[key] : ''));
    const mismatched = fields.filter((f) => f.status === 'mismatch').map((f) => f.label);
    const unverified = fields.filter((f) => f.status === 'unverified').map((f) => f.label);
    let status = 'match';
    let summary = '信息一致';
    if (mismatched.length) {
      status = 'mismatch';
      summary = mismatched.join('、') + '不匹配';
    } else if (unverified.length) {
      status = 'partial';
      summary = '无法比对：' + unverified.join('、');
    }
    return {
      enabled: true,
      backend: 'server-info',
      order_no: String(rec.order_no || ''),
      record,
      fields,
      mismatched,
      unverified,
      status,
      summary,
    };
  }

  function disabledInfo() {
    return {
      enabled: false, backend: 'server-info', order_no: '', record: null,
      fields: [], mismatched: [], unverified: [], status: 'disabled', summary: '信息比对未启用',
    };
  }

  // --------------------------------------------------------------- 主流程
  function buildPayload(work, originalWidth, originalHeight, parts) {
    const cfg = state.cfg;
    const prov = parts.provenance;
    const qrFields = qrHeaderFields(prov);
    const qwenFields = parts.qwenFields && parts.qwenFields.ok ? parts.qwenFields : {};
    const headerNo = qrFields.order_no || qwenFields.order_no || '';
    const headerCompany = qrFields.company || qwenFields.company || '';
    const headerTime = qrFields.order_time || qwenFields.order_time || '';
    const payload = {
      source: 'android-ondevice',
      image: { width: originalWidth, height: originalHeight },
      detections: parts.detections || [],
      slot: parts.slot || { status: 'skipped', method: 'template', template: parts.template || '' },
      multisign: parts.multisign || { enabled: false, slots: [] },
      provenance: prov,
      quality: parts.quality || {
        clarity: 'skipped', completeness: 'skipped', clarity_conf: 0, completeness_conf: 0,
        probs: {}, metrics: {}, grader: 'mobilenet',
      },
      verdict: parts.decision.verdict,
      reasons: parts.decision.reasons,
      risk: parts.decision.risk,
      order_no: headerNo,
      company: headerCompany,
      order_time: headerTime,
      sign_text: { customer: parts.customerName || qwenFields.customer_name || '', driver: '' },
      info_match: disabledInfo(),
      preprocess: {
        enhance: parts.enhanceInfo || { mode: 'auto', applied: false },
        template_slots_qr_aligned: !!parts.qrAligned,
        position_check: !!parts.positionChecked,
      },
      debug: {
        template: parts.template || '',
        qr: qrFields,
        qrAligned: !!parts.qrAligned,
        positionCheck: !!parts.positionChecked,
        customerOcr: parts.customerOcr || null,
        qwenUsed: !!parts.qwenUsed,
        qwenError: parts.qwenError || '',
        qwen: parts.qwenFields && parts.qwenFields.ok ? {
          customer_name: parts.qwenFields.customer_name || '',
          driver_name: parts.qwenFields.driver_name || '',
          customer_box: parts.qwenFields.customer_box || null,
          driver_box: parts.qwenFields.driver_box || null,
          company: parts.qwenFields.company || '',
          order_no: parts.qwenFields.order_no || '',
          order_time: parts.qwenFields.order_time || '',
        } : null,
      },
      elapsed_ms: parts.elapsedMs || 0,
    };
    payload.verdict_text = payload.verdict === 'pass' ? '合格' : payload.verdict === 'manual' ? '转人工' : '不合格';
    return payload;
  }

  async function detect(input, options = {}) {
    const t0 = performance.now();
    await init();
    const cfg = state.cfg;
    const bitmap = await loadBitmap(input);
    const sourceInfo = sourceToCanvas(bitmap);
    const { width, height } = sourceInfo;
    const enhanced = enhanceSource(sourceInfo.source, options.enhance);
    const work = enhanced.canvas;

    // 阶段 1：防伪二维码与签名检测
    let provenance = await scanProvenance(work);
    if (options.qrFrame) {
      try {
        const qrBitmap = await loadBitmap(options.qrFrame);
        const qrSource = sourceToCanvas(qrBitmap);
        const qrProv = await scanProvenance(qrSource.source);
        if (qrProv && qrProv.status === 'valid') {
          const sx = width / qrSource.width;
          const sy = height / qrSource.height;
          provenance = {
            ...qrProv,
            bbox: Array.isArray(qrProv.bbox)
              ? [qrProv.bbox[0] * sx, qrProv.bbox[1] * sy, qrProv.bbox[2] * sx, qrProv.bbox[3] * sy]
              : null,
            corners: Array.isArray(qrProv.corners)
              ? qrProv.corners.map(([x, y]) => [x * sx, y * sy])
              : null,
          };
        }
      } catch (e) {
        // 高分辨率二维码帧失败时保留低分辨率结果。
      }
    }
    const checkPosition = options.checkPosition !== false;
    // 没有有效防伪码时结果为不合格，签名栏位置不再作为结论依据，避免误报“偏离签名栏”。
    const positionChecked = checkPosition && provenance.status === 'valid';
    let detections = await detectSignatures(work, cfg.detector || {});
    detections = filterQrDetections(detections, provenance.bbox);

    // YOLO 漏检时（或后面 PP-OCR 姓名失败时）使用 Qwen3-VL-Plus 检测签名框并识别姓名。
    let qwenFields = null;
    let qwenUsed = false;
    let qwenError = '';
    if (!detections.length) {
      const qwen = await qwenRecognize(work);
      if (qwen && qwen.ok) {
        qwenFields = qwen;
        qwenUsed = true;
        detections = filterQrDetections(qwenDetections(qwen, width, height), provenance.bbox);
      } else if (qwen) {
        qwenError = qwen.error || 'Qwen 识别失败';
      }
    }

    // 阶段 2：模板选择/位置校验
    const template = selectTemplate(detections, width, height, provenance);
    const activeRoles = new Set(cfg.active_roles || ['customer']);
    const positionCfg = cfg.position || {};
    const margin = Number(positionCfg.margin ?? 0.02);
    const minOverlap = Number(positionCfg.min_overlap ?? 0.35);
    const slotInfo = slotsWithQr(template, provenance, width, height, margin);
    const slots = slotInfo.slots;
    const qrAligned = slotInfo.qrAligned;
    let multisign = { enabled: false, slots: [] };
    let slot = { status: 'skipped', method: 'template', template: template.name };
    let bestDet = detections[0] || null;
    let quality = {
      clarity: 'skipped', completeness: 'skipped', clarity_conf: 0, completeness_conf: 0,
      probs: {}, metrics: {}, grader: 'mobilenet',
    };
    let customerBox = null;
    let decision;

    const gradeFor = async (det) => {
      if (!det) return quality;
      const roi = cropRoi(work, det.box, Number((cfg.quality || {}).pad_ratio ?? 0.10));
      if (!roi) return quality;
      return gradeQuality(roi, enhanced.enhanced);
    };

    if (template.multi) {
      const activeSlots = slots.filter((s) => activeRoles.has(s.role));
      bestDet = detections[0] || null;
      // 角色归属使用模板的全部栏位（含未启用的司机栏）：先判断每枚签名属于哪一栏，
      // 再只保留客户栏。避免只按启用栏补位时把左侧司机签名当成客户。
      const assigned = assignSlots(slots, detections, minOverlap);
      if (activeSlots.length) {
        const activeDets = [];
        const outSlots = [];
        for (let idx = 0; idx < activeSlots.length; idx += 1) {
          const s = activeSlots[idx];
          const slotPos = slots.indexOf(s);
          const detIdx = assigned.slotToDet.get(slotPos);
          const det = detIdx !== undefined ? detections[detIdx] : null;
          if (det) activeDets.push(det);
          let q = null;
          if (det) {
            q = await gradeFor(det);
          }
          const ov = assigned.slotOverlap.get(slotPos) ?? 0;
          outSlots.push({
            index: s.index,
            role: s.role,
            required: s.required,
            rect: s.expanded,
            box: det ? det.box : null,
            det_score: det ? det.score : 0,
            signed: !!det,
            overlap: round(ov, 4),
            position_ok: !!det && ov >= minOverlap,
            quality: q,
          });
        }
        const signedSlots = outSlots.filter((s) => s.signed);
        const missing = outSlots.filter((s) => s.required && !s.signed).map((s) => s.role);
        const mismatch = positionChecked
          ? outSlots.filter((s) => s.signed && !s.position_ok).map((s) => s.role) : [];
        const uncertain = outSlots.filter((s) => s.signed && s.quality
          && (s.quality.clarity === 'uncertain' || s.quality.completeness === 'uncertain')).map((s) => s.role);
        multisign = {
          enabled: true,
          template: template.name,
          slots: outSlots,
          signed_roles: signedSlots.map((s) => s.role),
          missing_roles: missing,
          slot_mismatch_roles: mismatch,
          quality_uncertain_roles: uncertain,
        };
        // 只保留实际分配到启用角色栏位的签名。
        detections = activeDets;
        bestDet = detections[0] || null;
        if (bestDet) {
          const signedSlot = outSlots.find((s) => s.signed);
          quality = (signedSlot && signedSlot.quality) || quality;
          customerBox = bestDet.box;
        } else {
          quality = {
            clarity: 'skipped', completeness: 'skipped', clarity_conf: 0, completeness_conf: 0,
            probs: {}, metrics: {}, grader: 'mobilenet',
          };
        }
        slot = {
          status: 'skipped',
          method: 'template',
          template: template.name,
          reason: positionChecked ? '多方会签模式跳过签名栏位置校验' : '签名栏位置校验未启用',
        };
        decision = decideMulti(cfg.decision || {}, detections, multisign, quality, provenance);
      } else {
        multisign = { enabled: false, slots: [] };
        decision = { verdict: 'reject', reasons: ['no_signature'], risk: 1 };
      }
    } else {
      if (!bestDet) {
        slot = {
          status: positionChecked ? 'fail' : 'disabled', method: 'template', template: template.name,
          reason: positionChecked ? '未检测到签名，无法做位置校验' : '签名栏位置校验未启用',
        };
        decision = decideSingle(cfg.decision || {}, null, slot, quality, provenance);
      } else {
        let bestSlot = null;
        let bestOv = 0;
        let centerHit = false;
        for (const s of slots) {
          const ov = overlapRatio(bestDet.box, s.expanded);
          if (ov > bestOv) {
            bestOv = ov;
            bestSlot = s;
          }
          if (pointInBox(bestDet.center, s.expanded)) {
            centerHit = true;
            if (!bestSlot) bestSlot = s;
          }
        }
        const pass = centerHit || bestOv >= minOverlap;
        slot = {
          status: positionChecked ? (pass ? 'pass' : 'fail') : 'disabled',
          method: 'template',
          template: template.name,
          reason: positionChecked ? (pass ? '' : '签名不在任何候选签名栏单元格内') : '签名栏位置校验未启用',
          overlap: round(bestOv, 4),
          center_in_slot: centerHit,
          rect: bestSlot ? bestSlot.expanded : null,
        };
        quality = await gradeFor(bestDet);
        customerBox = bestDet.box;
        decision = decideSingle(cfg.decision || {}, bestDet, slot, quality, provenance);
      }
    }

    // 阶段 3：客户签名文字识别（PP-OCRv4 为主；失败时回退 Qwen-VL-Plus）
    let customerName = '';
    let customerOcr = null;
    if (customerBox) {
      try {
        customerOcr = await recognizeCustomerDetailed(work, customerBox);
        customerName = customerOcr.name;
      } catch (err) {
        console.warn('[pipeline] 客户签名 OCR 失败:', err && err.message ? err.message : err);
      }
    }
    if (!customerName) {
      if (!qwenFields) {
        const qwen = await qwenRecognize(work);
        if (qwen && qwen.ok) {
          qwenFields = qwen;
          qwenUsed = true;
        } else if (qwen) {
          qwenError = qwen.error || qwenError;
        }
      }
      if (qwenFields && qwenFields.customer_name) customerName = qwenFields.customer_name;
    }

    const payload = buildPayload(work, width, height, {
      provenance,
      detections,
      slot,
      multisign,
      quality,
      template: template.name,
      decision,
      customerName,
      customerOcr,
      qwenFields,
      qwenUsed,
      qwenError,
      enhanceInfo: enhanced.info,
      qrAligned,
      positionChecked,
      elapsedMs: Math.round(performance.now() - t0),
    });
    return payload;
  }

  window.MobilePipeline = {
    init,
    isReady,
    detect,
    matchInfo,
    isValidOrderNoFormat,
    _debug: { state },
  };
})();
