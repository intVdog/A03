(() => {
  'use strict';

  const $ = (selector) => document.querySelector(selector);
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  const SETTINGS_KEY = 'sigaudit.mobile.settings.v1';
  const DEFAULTS = { enhance: 'auto', showBoxes: true, checkPosition: true, verifyInfo: false, serverHost: '' };
  const ENHANCE_VALUES = ['auto', 'off'];
  const statusBar = $('#statusBar');
  const statusText = $('#statusText');
  const toastEl = $('#toast');
  const video = $('#video');
  const pickedImage = $('#pickedImage');
  const overlay = $('#overlay');
  const backBtn = $('#backBtn');
  const focusBtn = $('#focusBtn');
  const infoPanel = $('#infoPanel');
  const infoToggle = $('#infoToggle');
  const infoBody = $('#infoBody');
  const infoDot = $('#infoDot');
  const infoCompany = $('#infoCompany');
  const infoOrder = $('#infoOrder');
  const infoDate = $('#infoDate');
  const infoCustomer = $('#infoCustomer');
  const infoProvenance = $('#infoProvenance');
  const infoMatch = $('#infoMatch');
  const settingsBtn = $('#settingsBtn');
  const settingsOverlay = $('#settingsOverlay');
  const bottomBar = $('#bottomBar');
  const torchBtn = $('#torchBtn');
  const shutterBtn = $('#shutterBtn');
  const galleryBtn = $('#galleryBtn');
  const fileInput = $('#fileInput');
  const optEnhance = $('#optEnhance');
  const optBoxes = $('#optBoxes');
  const optPosition = $('#optPosition');
  const optVerify = $('#optVerify');
  const optServer = $('#optServer');
  const settingsClose = $('#settingsClose');

  const state = {
    settings: { ...DEFAULTS },
    stream: null,
    track: null,
    cameraReady: false,
    modelsReady: false,
    modelError: '',
    torchOn: false,
    mode: 'camera',
    modeSeq: 0,
    pickedUrl: '',
    lastCameraPayload: null,
    lastImagePayload: null,
    liveActive: false,
    livePaused: false,
    liveGeneration: 0,
    liveErrorShown: false,
    statusResetTimer: 0,
    statusResetSeq: 0,
    toastTimer: 0,
    lastSavedKey: '',
    shutterTimer: 0,
    shutterLongFired: false,
    focusTimer: 0,
    detecting: false,
  };

  let detectTail = Promise.resolve();
  function withDetectLock(task) {
    const run = detectTail.then(task, task);
    detectTail = run.then(() => undefined, () => undefined);
    return run;
  }

  // ------------------------------------------------------------ 状态与设置
  function setStatus(text, color) {
    if (!statusBar || !statusText) return;
    statusText.textContent = text || '';
    statusBar.className = 'status ' + (color || 'gray');
  }

  function showToast(text) {
    if (!toastEl || !text) return;
    toastEl.textContent = text;
    toastEl.hidden = false;
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => { toastEl.hidden = true; }, 2200);
  }

  function parseServerHost(raw) {
    let value = String(raw || '').trim();
    if (!value) return '';
    if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(value)) value = 'http://' + value;
    try {
      const url = new URL(value);
      return url.hostname || '';
    } catch (e) {
      return '';
    }
  }

  function loadSettings() {
    let saved = {};
    try { saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || '{}') || {}; } catch (e) { saved = {}; }
    const merged = { ...DEFAULTS, ...saved };
    if (merged.enhance === 'always') merged.enhance = 'auto';
    if (!ENHANCE_VALUES.includes(merged.enhance)) merged.enhance = 'auto';
    merged.showBoxes = !!merged.showBoxes;
    merged.checkPosition = merged.checkPosition !== false;
    merged.verifyInfo = !!merged.verifyInfo;
    merged.serverHost = parseServerHost(merged.serverHost || '');
    state.settings = merged;
  }

  function persistSettings() {
    try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(state.settings)); } catch (e) { /* 忽略 */ }
  }

  function openSettings() {
    if (state.liveActive) stopLiveDetection(false);
    optEnhance.checked = state.settings.enhance !== 'off';
    optBoxes.checked = state.settings.showBoxes;
    optPosition.checked = state.settings.checkPosition !== false;
    optVerify.checked = state.settings.verifyInfo;
    optServer.value = state.settings.serverHost || '';
    settingsOverlay.hidden = false;
  }

  function autoSaveSettings(showError) {
    const raw = optServer.value.trim();
    const host = parseServerHost(raw);
    if (raw && !host) {
      if (showError) showToast('服务器地址无效');
      return false;
    }
    state.settings = {
      enhance: optEnhance.checked ? 'auto' : 'off',
      showBoxes: !!optBoxes.checked,
      checkPosition: !!optPosition.checked,
      verifyInfo: !!optVerify.checked,
      serverHost: host,
    };
    persistSettings();
    if (state.mode === 'camera') {
      if (!state.liveActive) setStatus(initialStatus(), initialColor());
      redrawCurrentOverlay();
    } else if (state.mode === 'image') {
      redrawCurrentOverlay();
    }
    return true;
  }

  function closeSettings() {
    if (!autoSaveSettings(true)) return;
    settingsOverlay.hidden = true;
  }

  function initialStatus() {
    if (!state.cameraReady) return '等待摄像头';
    if (!state.modelsReady) return state.modelError ? '模型加载失败' : '模型加载中...';
    if (state.settings.verifyInfo && !state.settings.serverHost) return '请设置信息查询地址';
    return '等待检测';
  }

  function initialColor() {
    if (!state.cameraReady) return 'gray';
    if (!state.modelsReady) return state.modelError ? 'red' : 'gray';
    if (state.settings.verifyInfo && !state.settings.serverHost) return 'yellow';
    return 'gray';
  }

  function requireServer() {
    if (!state.settings.verifyInfo || state.settings.serverHost) return true;
    setStatus('请设置信息查询地址', 'yellow');
    showToast('请在设置中填写信息查询服务器地址');
    openSettings();
    return false;
  }

  function infoBase() {
    return state.settings.serverHost ? `http://${state.settings.serverHost}:7861` : '';
  }

  async function initLocalModels() {
    if (!window.MobilePipeline || typeof window.MobilePipeline.init !== 'function') {
      state.modelsReady = false;
      state.modelError = '检测模块未加载';
      setStatus('模型加载失败', 'red');
      showToast('检测模块未加载');
      return;
    }
    try {
      await window.MobilePipeline.init();
      state.modelsReady = true;
      state.modelError = '';
      if (state.mode === 'camera' && !state.liveActive) setStatus(initialStatus(), initialColor());
    } catch (error) {
      state.modelsReady = false;
      state.modelError = error && error.message ? error.message : String(error);
      setStatus('模型加载失败', 'red');
      showToast('检测模型加载失败');
    }
  }

  // ------------------------------------------------------------ 摄像头
  async function startCamera() {
    if (state.stream) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus('无法打开摄像头', 'red');
      showToast('当前环境不支持摄像头');
      return;
    }
    setStatus('等待摄像头', 'gray');
    try {
      let stream;
      const denied = (err) => err
        && (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError');
      try {
        // 4K 取景：1080p 时屏幕上或稍远距离的二维码像素不足，容易无法解码。
        stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            facingMode: { ideal: 'environment' },
            width: { ideal: 3840 },
            height: { ideal: 2160 },
          },
        });
      } catch (firstError) {
        if (denied(firstError)) throw firstError;
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            audio: false,
            video: {
              facingMode: { ideal: 'environment' },
              width: { ideal: 1920 },
              height: { ideal: 1080 },
            },
          });
        } catch (secondError) {
          if (denied(secondError)) throw secondError;
          stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: true });
        }
      }
      state.stream = stream;
      state.track = stream.getVideoTracks()[0] || null;
      video.srcObject = stream;
      try { await video.play(); } catch (e) { /* 忽略自动播放限制 */ }
      state.cameraReady = true;
      await applyFocusMode('continuous');
      clearTimeout(state.focusTimer);
      state.focusTimer = setTimeout(() => {
        if (state.cameraReady && state.mode === 'camera' && !state.liveActive) triggerFocus(true);
      }, 900);
      await applyTorchState();
      updateTorchAvailability();
      if (state.mode === 'camera' && !state.liveActive) {
        setStatus(initialStatus(), initialColor());
      }
    } catch (error) {
      state.cameraReady = false;
      const denied = error && (error.name === 'NotAllowedError' || error.name === 'PermissionDeniedError');
      const message = denied ? '相机权限被拒绝' : '无法打开摄像头';
      setStatus(message, 'red');
      showToast(message);
    }
  }

  function getFocusModes() {
    try {
      if (!state.track || !state.track.getCapabilities) return [];
      const caps = state.track.getCapabilities();
      return caps && Array.isArray(caps.focusMode) ? caps.focusMode : [];
    } catch (e) {
      return [];
    }
  }

  async function applyFocusMode(mode) {
    if (!state.track || !getFocusModes().includes(mode)) return false;
    try {
      await state.track.applyConstraints({ advanced: [{ focusMode: mode }] });
      return true;
    } catch (e) {
      return false;
    }
  }

  async function triggerFocus(quiet) {
    if (!state.track || !state.cameraReady) return;
    const modes = getFocusModes();
    if (!modes.length) {
      if (!quiet) showToast('当前设备不支持对焦控制');
      return;
    }
    if (modes.includes('single-shot')) {
      try {
        await state.track.applyConstraints({ advanced: [{ focusMode: 'single-shot' }] });
      } catch (e) {
        if (!quiet) showToast('对焦失败');
        return;
      }
      if (!quiet) showToast('正在对焦');
      clearTimeout(state.focusTimer);
      state.focusTimer = setTimeout(async () => {
        if (!state.track || !state.cameraReady) return;
        if (getFocusModes().includes('continuous')) await applyFocusMode('continuous');
      }, 1200);
    } else if (modes.includes('continuous')) {
      await applyFocusMode('continuous');
      if (!quiet) showToast('正在对焦');
    } else if (!quiet) {
      showToast('当前设备不支持自动对焦');
    }
  }

  function updateTorchAvailability() {
    if (!torchBtn) return;
    let supported = false;
    try {
      if (state.track && state.track.getCapabilities) {
        const caps = state.track.getCapabilities();
        supported = !!(caps && caps.torch);
      }
    } catch (e) { supported = false; }
    if (!supported) state.torchOn = false;
    torchBtn.disabled = !supported;
    torchBtn.classList.toggle('active', !!(supported && state.torchOn));
  }

  async function applyTorchState() {
    if (!state.track || !state.track.getCapabilities) return;
    let supported = false;
    try {
      const caps = state.track.getCapabilities();
      supported = !!(caps && caps.torch);
    } catch (e) { supported = false; }
    if (!supported) {
      state.torchOn = false;
      return;
    }
    try {
      await state.track.applyConstraints({ advanced: [{ torch: !!state.torchOn }] });
    } catch (e) {
      state.torchOn = false;
    }
  }

  async function toggleTorch() {
    if (!state.track) return;
    let supported = false;
    try {
      const caps = state.track.getCapabilities ? state.track.getCapabilities() : {};
      supported = !!(caps && caps.torch);
    } catch (e) { supported = false; }
    if (!supported) {
      showToast('当前设备不支持手电筒');
      return;
    }
    const next = !state.torchOn;
    try {
      await state.track.applyConstraints({ advanced: [{ torch: next }] });
      state.torchOn = next;
      torchBtn.classList.toggle('active', next);
    } catch (e) {
      showToast('手电筒切换失败');
    }
  }

  function captureFrameBlob(maxSide, quality) {
    const width = video.videoWidth;
    const height = video.videoHeight;
    if (!width || !height) return Promise.resolve(null);
    const scale = Math.min(1, maxSide / Math.max(width, height));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(width * scale));
    canvas.height = Math.max(1, Math.round(height * scale));
    canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
    return new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', quality));
  }

  async function fetchWithTimeout(url, options, timeoutMs) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs || 15000);
    try {
      return await fetch(url, { ...(options || {}), signal: controller.signal });
    } finally {
      clearTimeout(timer);
    }
  }

  async function requestDetection(blob) {
    if (!window.MobilePipeline || typeof window.MobilePipeline.detect !== 'function') {
      throw new Error('本地检测模块未加载');
    }
    let qrFrame = null;
    if (state.mode === 'camera') {
      try {
        // 二维码单独用高分辨率帧解码，检测/质量/OCR 仍使用 1600px 帧，避免整条流水线变慢。
        qrFrame = await captureFrameBlob(3000, 0.92);
      } catch (e) {
        qrFrame = null;
      }
    }
    return window.MobilePipeline.detect(blob, {
      enhance: state.settings.enhance || 'auto',
      checkPosition: state.settings.checkPosition !== false,
      qrFrame,
    });
  }

  async function requestVerify(payload) {
    const recognized = {
      company: payload.company || '',
      order_no: payload.order_no || (payload.provenance && payload.provenance.order_id) || '',
      order_time: payload.order_time || '',
      customer_name: (payload.sign_text && payload.sign_text.customer) || '',
    };
    if (!recognized.order_no) {
      return { status: 'no_order_no', summary: '未识别到单号', fields: [], record: null };
    }
    if (!state.settings.serverHost) throw new Error('未配置信息查询服务器');
    const response = await fetchWithTimeout(
      `${infoBase()}/api/mobile/info?order_no=${encodeURIComponent(recognized.order_no)}`,
      { method: 'GET' },
      10000,
    );
    let data = {};
    try { data = await response.json(); } catch (e) { data = {}; }
    if (response.status === 404) {
      return { status: 'not_found', summary: '单号不存在', fields: [], record: null };
    }
    if (!response.ok) throw new Error(data.error || `信息查询失败（HTTP ${response.status}）`);
    if (!data.ok || !data.record) throw new Error(data.error || '物流记录不存在');
    if (!window.MobilePipeline || typeof window.MobilePipeline.matchInfo !== 'function') {
      throw new Error('本地信息比对模块未加载');
    }
    return window.MobilePipeline.matchInfo(recognized, data.record);
  }

  // ------------------------------------------------------------ 状态映射
  function hasReasonPrefix(reasons, prefix) {
    return reasons.some((reason) => reason === prefix || reason.startsWith(prefix + '_'));
  }

  function flowRejectText(payload) {
    const reasons = Array.isArray(payload.reasons) ? payload.reasons : [];
    if (hasReasonPrefix(reasons, 'no_signature')) return '未检测到签名';
    if (hasReasonPrefix(reasons, 'missing_signature')) return '缺少签名栏';
    if (reasons.includes('no_provenance')) return '未检测到防伪码';
    if (reasons.includes('invalid_provenance')) {
      if (payload.provenance && payload.provenance.reason === '单号格式不正确') return '单号格式不正确';
      return '防伪码校验失败';
    }
    if (hasReasonPrefix(reasons, 'broken')) return '字迹不完整';
    if (hasReasonPrefix(reasons, 'blur')) return '字迹模糊';
    if (hasReasonPrefix(reasons, 'slot_mismatch')) return '签名偏离签名栏';
    if (reasons.includes('position')) return '签名位置异常';
    if (reasons.includes('duplicate_signature')) return '重复签名';
    if (reasons.includes('extra_signature')) return '发现额外签名';
    if (reasons.includes('info_mismatch')) return '信息不匹配';
    if (reasons.includes('info_not_found')) return '单号不存在';
    if (reasons.includes('no_order_no')) return '未识别到单号';
    if (reasons.includes('db_error')) return '信息比对失败';
    if (reasons.includes('info_partial')) return '部分信息无法比对';
    return '检测不通过';
  }

  function flowManualText(payload) {
    const reasons = Array.isArray(payload.reasons) ? payload.reasons : [];
    if (reasons.includes('low_det_conf')) return '检测置信度偏低';
    if (reasons.includes('position_unchecked')) return '位置未校验';
    if (reasons.includes('consensus_uncertain')) return '待人工复核';
    if (reasons.includes('info_partial')) return '部分信息无法比对';
    if (reasons.includes('no_order_no')) return '未识别到单号';
    if (reasons.includes('db_error')) return '信息比对不可用';
    if (reasons.includes('uncertain_quality')) return '待人工复核';
    return '待人工复核';
  }

  function flowStatus(payload) {
    const verdict = payload && payload.verdict;
    if (verdict === 'pass') return { verdict: 'pass', text: '检测通过', color: 'green' };
    if (verdict === 'manual') return { verdict: 'manual', text: flowManualText(payload), color: 'yellow' };
    return { verdict: 'reject', text: flowRejectText(payload), color: 'red' };
  }

  function combineStatus(payload, info) {
    const flow = flowStatus(payload);
    if (!state.settings.verifyInfo || !info) return flow;
    if (flow.verdict === 'reject') return flow;
    const status = info.status || '';
    if (status === 'match') return flow;
    if (status === 'mismatch') return { verdict: 'reject', text: '信息不匹配', color: 'red' };
    if (status === 'not_found') return { verdict: 'reject', text: '单号不存在', color: 'red' };
    if (status === 'partial') return { verdict: 'manual', text: '部分信息无法比对', color: 'yellow' };
    if (status === 'no_order_no') return { verdict: 'manual', text: '未识别到单号', color: 'yellow' };
    if (status === 'db_error' || status === 'disabled') return { verdict: 'manual', text: '信息比对不可用', color: 'yellow' };
    return { verdict: 'manual', text: '信息核对异常', color: 'yellow' };
  }

  function showResultStatus(result, live) {
    clearTimeout(state.statusResetTimer);
    const seq = ++state.statusResetSeq;
    setStatus(result.text, result.color);
    if (live) {
      state.statusResetTimer = setTimeout(() => {
        if (state.liveActive && seq === state.statusResetSeq) setStatus('实时检测中...', 'gray');
      }, 1600);
    }
  }

  // ------------------------------------------------------------ 叠加框
  function resizeOverlay() {
    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.round(window.innerWidth * dpr));
    const height = Math.max(1, Math.round(window.innerHeight * dpr));
    overlay.width = width;
    overlay.height = height;
    redrawCurrentOverlay();
  }

  function clearOverlay() {
    const ctx = overlay.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, overlay.width, overlay.height);
  }

  function redrawCurrentOverlay() {
    if (state.mode === 'image') {
      if (state.lastImagePayload) drawBoxes(state.lastImagePayload, 'image');
      else clearOverlay();
    } else {
      if (state.lastCameraPayload) drawBoxes(state.lastCameraPayload, 'camera');
      else clearOverlay();
    }
  }

  function boxRect(ctx, box, mapX, mapY, mapW, mapH, color, dashed) {
    if (!Array.isArray(box) || box.length < 4) return;
    const x1 = mapX(box[0]);
    const y1 = mapY(box[1]);
    const x2 = mapX(box[2]);
    const y2 = mapY(box[3]);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.setLineDash(dashed ? [7, 5] : []);
    ctx.shadowColor = 'rgba(0,0,0,.65)';
    ctx.shadowBlur = 4;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.restore();
  }

  function drawBoxes(payload, mode) {
    const ctx = overlay.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    if (!payload || !state.settings.showBoxes) return;
    const iw = payload.image && payload.image.width;
    const ih = payload.image && payload.image.height;
    if (!iw || !ih) return;
    const viewW = window.innerWidth;
    const viewH = window.innerHeight;
    const scale = mode === 'image' ? Math.min(viewW / iw, viewH / ih) : Math.max(viewW / iw, viewH / ih);
    const offsetX = (viewW - iw * scale) / 2;
    const offsetY = (viewH - ih * scale) / 2;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const mapX = (x) => offsetX + x * scale;
    const mapY = (y) => offsetY + y * scale;

    const provenance = payload.provenance || {};
    if (Array.isArray(provenance.bbox)) {
      boxRect(ctx, provenance.bbox, mapX, mapY, viewW, viewH, '#f59e0b', true);
    }
    const showSlot = state.settings.checkPosition !== false && !(payload.debug && payload.debug.positionCheck === false);
    if (showSlot) {
      const ms = payload.multisign || {};
      if (ms.enabled && Array.isArray(ms.slots)) {
        ms.slots.forEach((slot) => {
          if (Array.isArray(slot.rect)) boxRect(ctx, slot.rect, mapX, mapY, viewW, viewH, '#38bdf8', true);
        });
      } else if (payload.slot && Array.isArray(payload.slot.rect)) {
        boxRect(ctx, payload.slot.rect, mapX, mapY, viewW, viewH, '#38bdf8', true);
      }
    }
    (payload.detections || []).forEach((det) => {
      if (det && Array.isArray(det.box)) boxRect(ctx, det.box, mapX, mapY, viewW, viewH, '#22c55e', false);
    });
  }

  // ------------------------------------------------------------ 保存图片
  function blobToBase64(blob) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        const value = String(reader.result || '');
        resolve(value.includes(',') ? value.split(',')[1] : value);
      };
      reader.onerror = () => reject(new Error('读取图片失败'));
      reader.readAsDataURL(blob);
    });
  }

  function sanitizeName(value) {
    return String(value || '').replace(/[^A-Za-z0-9_-]/g, '').slice(0, 32);
  }

  async function saveBlob(blob, filename) {
    try {
      if (window.AndroidBridge && typeof window.AndroidBridge.saveImage === 'function') {
        const base64 = await blobToBase64(blob);
        const result = String(window.AndroidBridge.saveImage(base64, filename) || '');
        if (result.startsWith('error')) {
          showToast('保存失败：' + result.slice(6));
          return false;
        }
        return true;
      }
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = filename;
      link.style.display = 'none';
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 3000);
      return true;
    } catch (e) {
      showToast('保存失败');
      return false;
    }
  }

  function infoKey(payload, info) {
    const record = (info && info.record) || {};
    const orderNo = String(payload.order_no || record.order_no
      || (payload.provenance && payload.provenance.order_id) || '').trim();
    if (orderNo) return 'order:' + orderNo;
    const company = String(payload.company || record.company || '').trim();
    const orderTime = String(payload.order_time || record.order_time || '').trim();
    const customer = String((payload.sign_text && payload.sign_text.customer)
      || record.customer_name || '').trim();
    const parts = [company, orderTime, customer].filter(Boolean);
    return parts.length ? parts.join('|') : 'unknown';
  }

  function formatInfoDate(value) {
    const raw = String(value || '').trim();
    const m = raw.match(/(20\d{2})[-/.](\d{1,2})[-/.](\d{1,2})/);
    if (!m) return raw;
    return `${m[1]}-${String(m[2]).padStart(2, '0')}-${String(m[3]).padStart(2, '0')}`;
  }

  function setInfoChip(el, text, cls) {
    if (!el) return;
    el.textContent = text;
    el.className = 'info-chip ' + (cls || 'muted');
  }

  function updateInfoPanel(payload, info) {
    if (!infoCompany) return;
    const p = payload || {};
    const prov = p.provenance || {};
    // 优先显示识别/二维码结果；核对已开启并取回服务端记录时，旧版缺少公司字段的
    // 二维码回单用记录中的公司兜底（不改变核对结论，也不影响防伪状态）。
    const record = (info && info.record) || {};
    infoCompany.textContent = String(p.company || record.company || '').trim() || '—';
    infoOrder.textContent = String(p.order_no || (prov.payload && prov.payload.id) || '').trim() || '—';
    infoDate.textContent = formatInfoDate(p.order_time || (prov.payload && prov.payload.date)) || '—';
    infoCustomer.textContent = String((p.sign_text && p.sign_text.customer) || '').trim() || '—';
    let provText = '—';
    let provCls = 'muted';
    if (payload) {
      if (prov.status === 'valid') { provText = '有效'; provCls = 'ok'; }
      else if (prov.status === 'invalid') { provText = '无效'; provCls = 'err'; }
      else { provText = '未检测'; provCls = 'warn'; }
    }
    setInfoChip(infoProvenance, '防伪 ' + provText, provCls);

    let matchText = '未启用';
    let matchCls = 'muted';
    if (payload && state.settings.verifyInfo) {
      const status = info && info.status;
      if (status === 'match') { matchText = '通过'; matchCls = 'ok'; }
      else if (status === 'mismatch') { matchText = '信息不匹配'; matchCls = 'err'; }
      else if (status === 'partial') { matchText = '部分信息无法比对'; matchCls = 'warn'; }
      else if (status === 'not_found') { matchText = '单号不存在'; matchCls = 'err'; }
      else if (status === 'no_order_no') { matchText = '未识别到单号'; matchCls = 'warn'; }
      else if (status === 'db_error') { matchText = '查询失败'; matchCls = 'warn'; }
      else if (status === 'disabled') { matchText = '未启用'; matchCls = 'muted'; }
      else if (p.verdict === 'reject') { matchText = '未核对'; matchCls = 'muted'; }
      else { matchText = '待核对'; matchCls = 'muted'; }
    }
    setInfoChip(infoMatch, '核对 ' + matchText, matchCls);

    if (infoDot) {
      if (!payload) infoDot.className = 'info-dot';
      else if (prov.status === 'invalid') infoDot.className = 'info-dot err';
      else if (prov.status !== 'valid') infoDot.className = 'info-dot warn';
      else if (info && ['mismatch', 'not_found'].includes(info.status)) infoDot.className = 'info-dot err';
      else if (info && ['partial', 'no_order_no', 'db_error'].includes(info.status)) infoDot.className = 'info-dot warn';
      else infoDot.className = 'info-dot ok';
    }
  }

  function setInfoCollapsed(collapsed) {
    if (!infoPanel || !infoToggle) return;
    infoPanel.classList.toggle('collapsed', !!collapsed);
    infoToggle.setAttribute('aria-expanded', String(!collapsed));
  }

  async function maybeAutoSave(blob, payload, info) {
    const key = infoKey(payload, info);
    if (state.lastSavedKey && key === state.lastSavedKey) return;
    const orderNo = sanitizeName(payload.order_no || (info && info.record && info.record.order_no) || '');
    const filename = `receipt_${orderNo || 'detected'}_${Date.now()}.jpg`;
    const saved = await saveBlob(blob, filename);
    if (saved) {
      state.lastSavedKey = key;
      showToast('检测通过，图片已保存');
    }
  }

  // ------------------------------------------------------------ 检测流程
  async function runStillDetection(blob, mode, autoSave, seq) {
    const currentSeq = seq === undefined ? state.modeSeq : seq;
    setStatus('检测中...', 'gray');
    const payload = await requestDetection(blob);
    if (state.mode !== mode || state.modeSeq !== currentSeq) return null;
    updateInfoPanel(payload, null);
    let info = null;
    if (state.settings.verifyInfo && payload.verdict !== 'reject') {
      try {
        info = await requestVerify(payload);
        if (state.mode !== mode || state.modeSeq !== currentSeq) return null;
      } catch (verifyError) {
        if (state.mode === mode && state.modeSeq === currentSeq) {
          setStatus('信息查询失败', 'yellow');
          showToast(verifyError && verifyError.message ? verifyError.message : '信息查询失败');
          if (mode === 'camera') {
            state.lastCameraPayload = payload;
            drawBoxes(payload, 'camera');
          } else {
            state.lastImagePayload = payload;
            drawBoxes(payload, 'image');
          }
          updateInfoPanel(payload, null);
        }
        return null;
      }
    }
    const result = combineStatus(payload, info);
    if (state.mode !== mode || state.modeSeq !== currentSeq) return null;
    updateInfoPanel(payload, info);
    if (mode === 'camera') state.lastCameraPayload = payload;
    else state.lastImagePayload = payload;
    drawBoxes(payload, mode);
    showResultStatus(result, state.liveActive && mode === 'camera');
    if (autoSave && result.verdict === 'pass') {
      await maybeAutoSave(blob, payload, info);
    }
    return result;
  }

  async function captureStill() {
    if (state.mode !== 'camera') return;
    if (!state.cameraReady) { showToast('摄像头尚未就绪'); return; }
    if (!requireServer()) return;
    const live = state.liveActive;
    if (live) state.livePaused = true;
    try {
      await withDetectLock(async () => {
        const blob = await captureFrameBlob(1600, 0.88);
        if (!blob) throw new Error('无法获取摄像头画面');
        await runStillDetection(blob, 'camera', false, state.modeSeq);
      });
    } catch (error) {
      setStatus('检测失败', 'red');
      if (!state.liveActive || live) showToast(error && error.message ? error.message : '检测失败');
    } finally {
      if (state.liveActive) state.livePaused = false;
    }
  }

  async function liveLoop(generation) {
    while (state.liveActive && generation === state.liveGeneration) {
      let lastVerdict = 'reject';
      if (state.mode !== 'camera') {
        await sleep(120);
        continue;
      }
      if (state.livePaused) {
        await sleep(100);
        continue;
      }
      try {
        await withDetectLock(async () => {
          if (!state.liveActive || generation !== state.liveGeneration
              || state.livePaused || state.mode !== 'camera') return;
          const blob = await captureFrameBlob(1600, 0.85);
          if (!blob) return;
          let payload;
          try {
            payload = await requestDetection(blob);
          } catch (error) {
            if (state.liveActive && generation === state.liveGeneration) {
              setStatus('检测失败', 'red');
              if (!state.liveErrorShown) {
                showToast(error && error.message ? error.message : '检测失败');
                state.liveErrorShown = true;
              }
            }
            return;
          }
          if (!state.liveActive || generation !== state.liveGeneration
              || state.livePaused || state.mode !== 'camera') return;
          state.liveErrorShown = false;
          updateInfoPanel(payload, null);
          let info = null;
          if (state.settings.verifyInfo && payload.verdict !== 'reject') {
            try {
              info = await requestVerify(payload);
            } catch (verifyError) {
              if (state.liveActive && generation === state.liveGeneration) {
                setStatus('信息查询失败', 'yellow');
                if (!state.liveErrorShown) {
                  showToast(verifyError && verifyError.message ? verifyError.message : '信息查询失败');
                  state.liveErrorShown = true;
                }
              }
              state.lastCameraPayload = payload;
              drawBoxes(payload, 'camera');
              updateInfoPanel(payload, null);
              return;
            }
          }
          if (!state.liveActive || generation !== state.liveGeneration
              || state.livePaused || state.mode !== 'camera') return;
          const result = combineStatus(payload, info);
          lastVerdict = result.verdict;
          updateInfoPanel(payload, info);
          state.lastCameraPayload = payload;
          drawBoxes(payload, 'camera');
          showResultStatus(result, true);
          if (result.verdict === 'pass') await maybeAutoSave(blob, payload, info);
        });
      } catch (error) {
        if (state.liveActive && generation === state.liveGeneration) {
          setStatus('检测失败', 'red');
        }
      }
      // 失败立即进入下一轮；通过后稍作停顿再继续，避免连续重复保存。
      await sleep(lastVerdict === 'pass' ? 600 : 120);
    }
  }

  function startLiveDetection() {
    if (state.mode !== 'camera') return;
    if (!state.cameraReady) { showToast('摄像头尚未就绪'); return; }
    if (!requireServer()) return;
    if (state.liveActive) return;
    state.liveActive = true;
    state.livePaused = false;
    state.liveErrorShown = false;
    state.liveGeneration += 1;
    const generation = state.liveGeneration;
    shutterBtn.classList.add('is-live');
    clearTimeout(state.statusResetTimer);
    state.statusResetSeq += 1;
    setStatus('实时检测中...', 'gray');
    showToast('实时检测中，松开停止');
    liveLoop(generation);
  }

  function stopLiveDetection(announce) {
    if (!state.liveActive) return;
    state.liveActive = false;
    state.livePaused = false;
    state.liveGeneration += 1;
    shutterBtn.classList.remove('is-live');
    clearTimeout(state.statusResetTimer);
    state.statusResetSeq += 1;
    if (announce) showToast('实时检测已停止');
    if (state.mode === 'camera') setStatus(initialStatus(), initialColor());
  }

  // ------------------------------------------------------------ 图片选择
  function loadImageElement(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('无法读取图片'));
      img.src = url;
    });
  }

  async function normalizeImage(file, maxSide) {
    let source;
    let width;
    let height;
    let cleanup = () => {};
    try {
      source = await createImageBitmap(file, { imageOrientation: 'from-image' });
      width = source.width;
      height = source.height;
    } catch (e) {
      const url = URL.createObjectURL(file);
      source = await loadImageElement(url);
      width = source.naturalWidth;
      height = source.naturalHeight;
      cleanup = () => URL.revokeObjectURL(url);
    }
    const scale = Math.min(1, maxSide / Math.max(width, height));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(width * scale));
    canvas.height = Math.max(1, Math.round(height * scale));
    canvas.getContext('2d').drawImage(source, 0, 0, canvas.width, canvas.height);
    cleanup();
    if (source && typeof source.close === 'function') source.close();
    const blob = await new Promise((resolve, reject) => {
      canvas.toBlob((result) => result ? resolve(result) : reject(new Error('图片转换失败')), 'image/jpeg', 0.9);
    });
    return { blob, width: canvas.width, height: canvas.height };
  }

  async function onPickedFile() {
    const file = fileInput.files && fileInput.files[0];
    fileInput.value = '';
    if (!file) return;
    if (!requireServer()) return;
    if (state.liveActive) stopLiveDetection(false);
    state.modeSeq += 1;
    const seq = state.modeSeq;
    state.mode = 'image';
    state.livePaused = false;
    video.hidden = true;
    bottomBar.hidden = true;
    backBtn.hidden = false;
    if (focusBtn) focusBtn.hidden = true;
    clearOverlay();
    setStatus('检测中...', 'gray');
    try {
      const picked = await normalizeImage(file, 1600);
      if (seq !== state.modeSeq || state.mode !== 'image') return;
      if (state.pickedUrl) URL.revokeObjectURL(state.pickedUrl);
      state.pickedUrl = URL.createObjectURL(picked.blob);
      pickedImage.src = state.pickedUrl;
      pickedImage.hidden = false;
      await withDetectLock(async () => {
        if (seq !== state.modeSeq || state.mode !== 'image') return;
        await runStillDetection(picked.blob, 'image', false, seq);
      });
    } catch (error) {
      if (seq === state.modeSeq && state.mode === 'image') {
        setStatus('检测失败', 'red');
        showToast(error && error.message ? error.message : '检测失败');
      }
    }
  }

  function backToCamera() {
    state.modeSeq += 1;
    state.mode = 'camera';
    state.lastImagePayload = null;
    pickedImage.hidden = true;
    if (state.pickedUrl) {
      URL.revokeObjectURL(state.pickedUrl);
      state.pickedUrl = '';
    }
    video.hidden = false;
    bottomBar.hidden = false;
    backBtn.hidden = true;
    if (focusBtn) focusBtn.hidden = false;
    clearOverlay();
    if (video.paused) video.play().catch(() => {});
    setStatus(initialStatus(), initialColor());
    triggerFocus(true);
  }

  // ------------------------------------------------------------ 手势
  function onShutterDown(event) {
    if (event.pointerType === 'mouse' && event.button !== 0) return;
    if (event.cancelable) event.preventDefault();
    try { shutterBtn.setPointerCapture(event.pointerId); } catch (e) { /* 忽略 */ }
    clearTimeout(state.shutterTimer);
    state.shutterLongFired = false;
    state.shutterTimer = setTimeout(() => {
      state.shutterLongFired = true;
      startLiveDetection();
    }, 450);
  }

  function onShutterUp(event) {
    if (event && event.cancelable) event.preventDefault();
    clearTimeout(state.shutterTimer);
    try {
      if (event && event.pointerId !== undefined) shutterBtn.releasePointerCapture(event.pointerId);
    } catch (e) { /* 忽略 */ }
    if (state.shutterLongFired) {
      state.shutterLongFired = false;
      if (state.liveActive) stopLiveDetection(false);
      return;
    }
    if (state.liveActive) {
      stopLiveDetection(false);
      return;
    }
    if (state.mode === 'camera') captureStill();
  }

  function onShutterCancel(event) {
    clearTimeout(state.shutterTimer);
    const longFired = state.shutterLongFired;
    state.shutterLongFired = false;
    try {
      if (event && event.pointerId !== undefined) shutterBtn.releasePointerCapture(event.pointerId);
    } catch (e) { /* 忽略 */ }
    if (longFired || state.liveActive) stopLiveDetection(false);
  }

  function bind() {
    settingsBtn.addEventListener('click', openSettings);
    settingsClose.addEventListener('click', closeSettings);
    let serverSaveTimer = 0;
    [optEnhance, optBoxes, optPosition, optVerify].forEach((control) => {
      if (control) control.addEventListener('change', () => autoSaveSettings(true));
    });
    if (optServer) {
      optServer.addEventListener('input', () => {
        clearTimeout(serverSaveTimer);
        serverSaveTimer = setTimeout(() => autoSaveSettings(false), 450);
      });
      optServer.addEventListener('change', () => {
        if (!autoSaveSettings(true)) optServer.value = state.settings.serverHost || '';
      });
    }
    backBtn.addEventListener('click', backToCamera);
    if (focusBtn) focusBtn.addEventListener('click', () => {
      if (state.mode === 'camera') triggerFocus(false);
    });
    if (infoToggle) infoToggle.addEventListener('click', () => {
      setInfoCollapsed(!infoPanel.classList.contains('collapsed'));
    });
    video.addEventListener('click', () => {
      if (state.mode === 'camera') triggerFocus(false);
    });
    torchBtn.addEventListener('click', toggleTorch);
    galleryBtn.addEventListener('click', () => {
      if (!requireServer()) return;
      if (state.liveActive) stopLiveDetection(false);
      fileInput.click();
    });
    fileInput.addEventListener('change', onPickedFile);
    shutterBtn.addEventListener('pointerdown', onShutterDown);
    shutterBtn.addEventListener('pointerup', onShutterUp);
    shutterBtn.addEventListener('pointercancel', onShutterCancel);
    shutterBtn.addEventListener('contextmenu', (event) => event.preventDefault());
    window.addEventListener('resize', resizeOverlay);
    window.addEventListener('orientationchange', () => setTimeout(resizeOverlay, 120));
    window.addEventListener('blur', () => {
      clearTimeout(state.shutterTimer);
      state.shutterLongFired = false;
      if (state.liveActive) stopLiveDetection(false);
    });
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        clearTimeout(state.shutterTimer);
        state.shutterLongFired = false;
        clearTimeout(state.focusTimer);
        if (state.liveActive) stopLiveDetection(false);
      }
    });
    window.addEventListener('pagehide', () => {
      clearTimeout(state.focusTimer);
      if (state.stream) {
        state.stream.getTracks().forEach((track) => track.stop());
      }
    });
    if (window.AndroidBridge && typeof window.AndroidBridge.onPageReady === 'function') {
      try { window.AndroidBridge.onPageReady(); } catch (e) { /* 忽略 */ }
    }
  }

  loadSettings();
  bind();
  updateInfoPanel(null, null);
  resizeOverlay();
  startCamera();
  initLocalModels();
})();
