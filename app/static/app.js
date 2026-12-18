(() => {
  'use strict';

  const $ = (sel, root = document) => root.querySelector(sel);
  const S = {
    samples: [],
    payload: null,
    batch: [],
    batchIndex: -1,
    batchRunning: false,
    activeUploadId: '',
    uploadSeq: 0,
    showBoxes: true,
    showSlot: true,
    template: 'auto',
    source: 'phone',
    rectify: true,
    previewAnnotated: false,
  };

  const LIVE = {
    active: false,
    stream: null,
    deviceId: '',
    runId: 0,
    sessionId: '',
    preReady: false,
    lastPre: null,
    lastRollAt: 0,
    unreadyStreak: 0,
    hasFinal: false,
    sampling: false,
    overlay: null,
    overlayKind: '',
    backup: null,
  };

  const isPdfName = (name) => /\.pdf$/i.test(name || '');

  const STATUS_TEXT = {
    pass: '通过', fail: '不通过', uncertain: '待人工', skipped: '跳过',
    reject: '不合格', manual: '转人工', idle: '等待',
  };

  const SHORT_REASON = {
    no_signature: '未检测到签名',
    position: '签名位置异常',
    blur: '签名模糊',
    broken: '签名不完整',
    uncertain_quality: '质量待复核',
    low_det_conf: '检测置信度偏低',
    position_unchecked: '位置未校验',
    no_provenance: '未检测到防伪码',
    invalid_provenance: '防伪码校验失败',
    missing_signature: '缺少必填签名栏',
    missing_signature_customer: '缺少客户签收',
    slot_mismatch: '签名偏离签名栏',
    slot_mismatch_customer: '客户签名偏离签名栏',
    duplicate_signature: '重复签名',
    extra_signature: '签名栏外签名',
    blur_customer: '客户签收模糊',
    broken_customer: '客户签收不完整',
    info_mismatch: '回单信息与数据库不匹配',
    info_not_found: '单号无效',
    no_order_no: '未识别到单号',
    db_error: '数据库比对失败',
    info_partial: '部分信息无法比对',
  };

  function badgeClass(status) {
    if (status === 'pass') return 'pass';
    if (status === 'fail' || status === 'error') return 'fail';
    if (status === 'manual' || status === 'uncertain') return 'manual';
    return 'idle';
  }

  function toast(msg) {
    const el = $('#toast');
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(toast._t);
    toast._t = setTimeout(() => { el.hidden = true; }, 3200);
  }

  function icon(kind) {
    const base = 'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"';
    if (kind === 'pass') return `<svg ${base}><path d="M20 6.5 9.6 17 4.5 11.9"/></svg>`;
    if (kind === 'fail' || kind === 'reject') return `<svg ${base}><path d="M6 6l12 12M18 6 6 18"/></svg>`;
    if (kind === 'manual') return `<svg ${base}><path d="M12 8.5v5"/><circle cx="12" cy="17" r=".6" fill="currentColor"/><path d="M10.3 3.9 2.7 17.2A1.6 1.6 0 0 0 4.1 19.6h15.8a1.6 1.6 0 0 0 1.4-2.4L13.7 3.9a2 2 0 0 0-3.4 0Z"/></svg>`;
    return `<svg ${base}><rect x="5" y="5" width="14" height="14" rx="2"/></svg>`;
  }

  function initTheme() {
    const qp = new URLSearchParams(location.search).get('theme');
    let stored = null;
    try { stored = localStorage.getItem('sigaudit.theme'); } catch {}
    const sysDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    applyTheme(qp === 'dark' || qp === 'light' ? qp : (stored || (sysDark ? 'dark' : 'light')));
  }

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    const btn = $('#themeBtn');
    if (btn) btn.title = theme === 'dark' ? '切换到亮色主题（T）' : '切换到暗色主题（T）';
  }

  function toggleTheme() {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    applyTheme(next);
    try { localStorage.setItem('sigaudit.theme', next); } catch (e) { /* 忽略 */ }
  }

  async function loadTemplates() {
    try {
      const r = await fetch('/api/templates');
      const j = await r.json();
      const sel = $('#templateSel');
      if (!sel) return;
      sel.innerHTML = '';
      const labels = { auto: '模板：自动', default: '模板：default' };
      (j.templates || ['auto']).forEach((t) => {
        const o = document.createElement('option');
        o.value = t;
        o.textContent = labels[t] || ('模板：' + t);
        sel.appendChild(o);
      });
      sel.value = 'auto';
      S.template = 'auto';
      sel.addEventListener('change', () => { S.template = sel.value; });
    } catch {}
  }

  async function loadSamples() {
    try {
      const r = await fetch('/api/samples');
      const j = await r.json();
      S.samples = j.samples || [];
      renderReceiptList();
    } catch (e) {
      $('#sampleGrid').textContent = '回单加载失败';
    }
  }

  function uploadRowLabel(item) {
    if (item.order_no) return item.order_no;
    if (item.name) return item.name;
    if (item.status === 'error') return '识别失败';
    if (item.payload) return '未识别单号';
    return '识别中…';
  }

  function syncReceiptControls() {
    const upload = $('#uploadBtn');
    if (upload) upload.disabled = !!S.batchRunning;
    const input = $('#fileInput');
    if (input) input.disabled = !!S.batchRunning;
    const dz = $('#dropzone');
    if (dz) dz.classList.toggle('is-disabled', !!S.batchRunning);
    const clear = $('#clearListBtn');
    if (clear) {
      const empty = !S.batch.length && !S.samples.length;
      clear.disabled = !!S.batchRunning || empty;
    }
  }

  function renderReceiptList() {
    const grid = $('#sampleGrid');
    grid.innerHTML = '';
    const total = S.batch.length + S.samples.length;
    $('#sampleCount').textContent = total ? `${total} 张` : '';
    S.batch.forEach((item, i) => {
      const status = item.status || 'idle';
      const row = document.createElement('button');
      row.type = 'button';
      row.className = 'sample-chip upload-chip' + (i === S.batchIndex ? ' is-active' : '');
      const marker = document.createElement('span');
      marker.className = 's-index upload';
      marker.textContent = '↑';
      marker.title = '上传图片';
      const name = document.createElement('span');
      name.className = 's-name';
      name.textContent = uploadRowLabel(item);
      name.title = name.textContent;
      const badge = document.createElement('span');
      badge.className = 'badge ' + badgeClass(status);
      badge.textContent = batchBadge(status);
      row.append(marker, name, badge);
      row.title = `${name.textContent} · ${badge.textContent}`;
      row.addEventListener('click', () => {
        if (S.batchRunning) { toast('批量审核中，请等待完成'); return; }
        if (!item.payload) { toast('该回单仍在审核中'); return; }
        S.batchIndex = i;
        S.previewAnnotated = !!item.annotatedPreview;
        if (item.url) setImage(item.url, item.order_no || item.name || '识别中…');
        renderPayload(item.payload);
        renderReceiptList();
      });
      grid.appendChild(row);
    });
    S.samples.forEach((s, i) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sample-chip';
      const cls = s.gt && s.gt.verdict === 'pass' ? 'pass' : 'fail';
      const idx = document.createElement('span');
      idx.className = 's-index ' + cls;
      idx.textContent = String(i + 1).padStart(2, '0');
      const name = document.createElement('span');
      name.className = 's-name';
      name.textContent = s.order_no || '未识别单号';
      name.title = name.textContent;
      btn.append(idx, name);
      btn.addEventListener('click', () => auditSample(s));
      grid.appendChild(btn);
    });
    if (!total) {
      const empty = document.createElement('div');
      empty.className = 'receipt-empty';
      empty.textContent = '暂无回单，点击“上传图片”添加';
      grid.appendChild(empty);
    }
    syncReceiptControls();
    alignColumns();
  }

  async function auditSample(s) {
    if (S.batchRunning) { toast('批量审核中，请等待完成'); return; }
    if (LIVE.active) exitLiveMode();
    S.previewAnnotated = false;
    S.batchIndex = -1;
    renderReceiptList();
    setImage('/sample/' + encodeURIComponent(s.name), s.order_no || s.name);
    await runAudit({ sample: s.name });
  }

  function showLoading(on) {
    $('#loadingMask').hidden = !on;
  }

  async function auditApi(options) {
    const res = await fetch('/api/audit', options);
    const p = await res.json();
    if (!res.ok || p.error) throw new Error(p.error || `HTTP ${res.status}`);
    return p;
  }

  function postJson(body) {
    return auditApi({
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
  }

  async function runAudit(body) {
    showLoading(true);
    try {
      const p = await postJson({ template: S.template, ...body });
      renderPayload(p);
    } catch (e) {
      toast('审核失败：' + e.message);
      showLoading(false);
    }
  }

  function setImage(url, name) {
    const img = $('#viewImg');
    img.onload = () => {
      $('#canvasWrap').hidden = false;
      $('#emptyState').hidden = true;
      $('#fileDims').textContent = `${img.naturalWidth} × ${img.naturalHeight}`;
      renderOverlay();
      alignColumns();
    };
    img.src = url;
    $('#fileName').textContent = name || '识别中…';
    $('#emptyState').hidden = true;
    $('#canvasWrap').hidden = true;
  }

  function alignSampleList() {
    const grid = $('#sampleGrid');
    const viewer = $('#viewer');
    if (!grid || !viewer) return;
    if (window.matchMedia('(max-width: 1100px)').matches) {
      grid.style.height = '';
      return;
    }
    const h = viewer.getBoundingClientRect().bottom - grid.getBoundingClientRect().top;
    grid.style.height = h > 120 ? h.toFixed(2) + 'px' : '';
  }

  function alignRightColumn() {
    const col = $('.col-right');
    const center = $('.viewer-card');
    if (!col || !center) return;
    if (window.matchMedia('(max-width: 1100px)').matches) {
      col.style.height = '';
      return;
    }
    const h = center.getBoundingClientRect().bottom - col.getBoundingClientRect().top;
    col.style.height = h > 200 ? h.toFixed(2) + 'px' : '';
  }

  function alignColumns() {
    alignSampleList();
    alignRightColumn();
  }

  function setOpenPanel(panelId) {
    ['infoCard', 'compareCard'].forEach((id) => {
      const card = document.getElementById(id);
      if (!card) return;
      const open = id === panelId;
      card.classList.toggle('is-open', open);
      card.classList.toggle('is-collapsed', !open);
      const head = card.querySelector('.card-toggle');
      if (head) head.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
    alignRightColumn();
  }

  function pct(v) { return (Math.max(0, Math.min(1, Number(v) || 0)) * 100).toFixed(1); }

  function renderVerdict(p) {
    endBatchProgressUI();
    document.body.dataset.verdict = p.verdict;
    $('#verdictIcon').innerHTML = icon(p.verdict);
    $('#verdictTitle').textContent = (p.info_match && p.info_match.status === 'not_found')
      ? '单号无效' : (p.verdict_text || p.verdict);
    $('#verdictMs').textContent = `${Number(p.total_ms || 0).toFixed(0)} ms`;

    const chips = $('#reasonChips');
    chips.innerHTML = '';
    const reasons = Array.isArray(p.reasons) ? p.reasons : [];
    const reasonsText = Array.isArray(p.reasons_text) ? p.reasons_text : [];
    if (!reasons.length) {
      const c = document.createElement('span');
      c.className = 'reason-chip ok';
      c.textContent = '全部检查通过';
      chips.appendChild(c);
    } else {
      reasons.forEach((code, i) => {
        const c = document.createElement('span');
        c.className = 'reason-chip' + (p.verdict === 'manual' ? ' manual' : '');
        c.textContent = reasonLabel(code, reasonsText[i]);
        chips.appendChild(c);
      });
    }
  }

  function renderPayload(p) {
    S.payload = p;
    showLoading(false);
    renderVerdict(p);
    if (!p.image) return;
    $('#fileDims').textContent = `${p.image.width} × ${p.image.height}`;
    $('#fileName').textContent = p.order_no || '未识别单号';
    renderFlow(p);
    renderInfoCard(p);
    renderInfoMatch(p);
    const infoFields = (p.info_match && Array.isArray(p.info_match.fields)) ? p.info_match.fields : [];
    setOpenPanel(infoFields.length ? 'compareCard' : 'infoCard');
    renderMetricsHover(p);
    renderOverlay();
    $('#zoomBtn').disabled = !p.annotated;
    $('#downloadBtn').disabled = !p.annotated;
  }

  function renderWaiting() {
    endBatchProgressUI();
    document.body.dataset.verdict = 'idle';
    $('#verdictIcon').innerHTML = icon('idle');
    $('#verdictTitle').textContent = '等待审核';
    $('#verdictMs').textContent = '';
    $('#reasonChips').innerHTML = '';
    const list = $('#flowList');
    list.innerHTML = '';
    ['防伪来源', '单号有效性', '签名检测', '签名栏位置', '质量分级', '信息比对'].forEach((title, i) => {
      list.appendChild(flowItem(i + 1, title, 'idle', '', null));
    });
    renderInfoCard(null);
    renderInfoMatch(null);
    setOpenPanel('infoCard');
    renderMetricsHover(null);
  }

  function setBatchProgressUI(processed, total) {
    const safeTotal = Math.max(0, Number(total) || 0);
    const safeProcessed = Math.min(safeTotal, Math.max(0, Number(processed) || 0));
    const ratio = safeTotal ? safeProcessed / safeTotal : 0;
    const bar = $('#verdictProgress');
    if (bar) {
      bar.style.width = (ratio * 100).toFixed(2) + '%';
      bar.setAttribute('aria-valuenow', String(Math.round(ratio * 100)));
    }
    $('#verdictTitle').textContent = '批量审核中';
    $('#verdictMs').textContent = safeTotal ? `${safeProcessed}/${safeTotal}` : '';
  }

  function startBatchProgress(processed, total) {
    const hero = $('#verdictHero');
    if (!hero) return;
    hero.classList.add('is-batch');
    document.body.dataset.verdict = 'idle';
    $('#verdictIcon').innerHTML = icon('idle');
    $('#reasonChips').innerHTML = '';
    setBatchProgressUI(processed, total);
  }

  function endBatchProgressUI() {
    const hero = $('#verdictHero');
    if (hero) hero.classList.remove('is-batch');
    const bar = $('#verdictProgress');
    if (bar) {
      bar.style.width = '0%';
      bar.setAttribute('aria-valuenow', '0');
    }
  }

  function finishUploadBatch() {
    S.batchRunning = false;
    S.activeUploadId = '';
    endBatchProgressUI();
    syncReceiptControls();
  }

  function clearReceiptList() {
    if (S.batchRunning) { toast('批量审核中，请等待完成'); return; }
    if (LIVE.active) {
      S.payload = null;
      exitLiveMode();
    }
    S.batch.forEach((item) => {
      if (item.url && item.url.startsWith('blob:')) URL.revokeObjectURL(item.url);
    });
    S.batch = [];
    S.batchIndex = -1;
    S.samples = [];
    S.payload = null;
    S.previewAnnotated = false;
    $('#canvasWrap').hidden = true;
    $('#emptyState').hidden = false;
    $('#fileName').textContent = '未选择图片';
    $('#fileDims').textContent = '';
    $('#zoomBtn').disabled = true;
    $('#downloadBtn').disabled = true;
    $('#zoomModal').hidden = true;
    $('#loadingMask').hidden = true;
    renderWaiting();
    renderOverlay();
    renderReceiptList();
    toast('已清空当前列表');
  }

  // ------------------------------------------------------------ 实时检测（内嵌主页面）
  const liveSleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const liveNewSession = () => (window.crypto && crypto.randomUUID)
    ? crypto.randomUUID()
    : `live_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;

  function liveCapture(maxSide, quality) {
    const video = $('#liveVideo');
    if (!video || !video.videoWidth || !video.videoHeight) return Promise.resolve(null);
    const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
    return new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', quality));
  }

  async function livePost(url, fd) {
    const res = await fetch(url, { method: 'POST', body: fd });
    const text = await res.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch (e) { data = {}; }
    if (!res.ok) throw new Error(data.error || text || `HTTP ${res.status}`);
    return data;
  }

  function liveErrorText(err) {
    const name = err && err.name;
    if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
      return '摄像头权限被拒绝，请在浏览器允许摄像头权限后重试。';
    }
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError') return '未检测到可用摄像头。';
    if (name === 'NotReadableError') return '摄像头被其它程序占用，请关闭占用后重试。';
    if (name === 'SecurityError' || name === 'TypeError') {
      return '当前页面不是安全上下文：请在电脑本机打开 ' + liveLocalUrl() + '，或使用 HTTPS。';
    }
    return '打开摄像头失败：' + (err && err.message ? err.message : String(err));
  }

  function liveLocalUrl() {
    return `http://127.0.0.1:${location.port || '7860'}/`;
  }

  function liveSecurityHint() {
    if (window.isSecureContext === false) {
      let message = `当前页面不是安全上下文，浏览器禁止调用摄像头。请在电脑本机打开 ${liveLocalUrl()}，或使用 HTTPS。`;
      if (window.top !== window.self) message += ' 当前页面位于嵌入窗口，也请在独立浏览器标签页中打开。';
      return message;
    }
    return '';
  }

  function showLivePlaceholder(title, message, retry) {
    const titleEl = $('#livePlaceholderTitle');
    const textEl = $('#livePlaceholderText');
    const el = $('#livePlaceholder');
    const btn = $('#liveRetryBtn');
    if (titleEl) titleEl.textContent = title || '';
    if (textEl) textEl.textContent = message || '';
    if (btn) btn.hidden = !retry;
    if (el) el.hidden = false;
  }

  async function liveAcquireStream(deviceId) {
    const attempts = [];
    if (deviceId) {
      attempts.push({ deviceId: { exact: deviceId } });
      attempts.push({ deviceId: { ideal: deviceId }, width: { ideal: 1920 }, height: { ideal: 1080 } });
    }
    attempts.push({
      facingMode: { ideal: 'environment' },
      width: { ideal: 1920 },
      height: { ideal: 1080 },
      frameRate: { ideal: 30 },
    });
    attempts.push({ width: { ideal: 1920 }, height: { ideal: 1080 } });
    attempts.push({});
    let lastError = null;
    for (const video of attempts) {
      try {
        return await navigator.mediaDevices.getUserMedia({ video, audio: false });
      } catch (err) {
        lastError = err;
        const name = err && err.name;
        if (name === 'NotAllowedError' || name === 'PermissionDeniedError'
            || name === 'SecurityError') break;
      }
    }
    throw lastError || new Error('无法开启摄像头');
  }

  function hideLivePlaceholder() {
    const el = $('#livePlaceholder');
    if (el) el.hidden = true;
  }

  function setLiveHint(text, warn = false) {
    const el = $('#liveHint');
    if (!el) return;
    el.textContent = text || '';
    el.hidden = !text;
    el.classList.toggle('warn', !!(text && warn));
  }

  async function refreshLiveDevices() {
    const sel = $('#camDevice');
    if (!sel) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
      sel.innerHTML = '<option value="">摄像头不可用</option>';
      return;
    }
    try {
      const all = await navigator.mediaDevices.enumerateDevices();
      const cams = all.filter((d) => d.kind === 'videoinput');
      const current = LIVE.deviceId || sel.value;
      sel.innerHTML = '';
      const first = document.createElement('option');
      first.value = '';
      first.textContent = cams.length ? '选择摄像头' : '未检测到摄像头';
      sel.appendChild(first);
      cams.forEach((d, i) => {
        const o = document.createElement('option');
        o.value = d.deviceId;
        o.textContent = String(d.label || '').trim() || `摄像头 ${i + 1}`;
        sel.appendChild(o);
      });
      if (current && Array.from(sel.options).some((o) => o.value === current)) sel.value = current;
    } catch (e) {
      sel.innerHTML = '<option value="">摄像头不可用</option>';
    }
  }

  function liveVideoContentRect() {
    const video = $('#liveVideo');
    if (!video || !video.videoWidth || !video.videoHeight || !video.clientWidth || !video.clientHeight) return null;
    const scale = Math.min(video.clientWidth / video.videoWidth, video.clientHeight / video.videoHeight);
    const width = video.videoWidth * scale;
    const height = video.videoHeight * scale;
    return {
      left: (video.clientWidth - width) / 2,
      top: (video.clientHeight - height) / 2,
      width,
      height,
    };
  }

  function clearLiveOverlay() {
    const ov = $('#liveOverlay');
    if (!ov) return;
    ov.innerHTML = '';
    ov.style.left = '';
    ov.style.top = '';
    ov.style.width = '';
    ov.style.height = '';
  }

  function addLiveBox(ov, x1, y1, x2, y2, W, H, cls, label) {
    const box = document.createElement('div');
    box.className = cls;
    place(box, x1, y1, x2, y2, W, H);
    const tag = document.createElement('div');
    tag.className = 'box-label';
    tag.textContent = label;
    tag.style.left = pctPos(x1, W);
    tag.style.top = pctPos(y1, H);
    ov.append(box, tag);
  }

  function drawLiveOverlay() {
    const ov = $('#liveOverlay');
    if (!ov) return;
    ov.innerHTML = '';
    const p = LIVE.overlay;
    if (!LIVE.active || !p) return;
    const W = p.image && p.image.width;
    const H = p.image && p.image.height;
    if (!W || !H) return;
    const rect = liveVideoContentRect();
    if (!rect) return;
    ov.style.left = rect.left + 'px';
    ov.style.top = rect.top + 'px';
    ov.style.width = rect.width + 'px';
    ov.style.height = rect.height + 'px';

    const qrBox = (p.qr && p.qr.bbox) || (p.provenance && p.provenance.bbox);
    if (qrBox) {
      addLiveBox(ov, qrBox[0], qrBox[1], qrBox[2], qrBox[3], W, H, 'qr-box', '防伪码');
    }
    if (S.showBoxes) {
      (p.detections || []).forEach((d, i) => {
        const [x1, y1, x2, y2] = d.box;
        addLiveBox(ov, x1, y1, x2, y2, W, H,
          'box ' + (i === 0 ? 'primary' : 'secondary'),
          `签名 ${Number(d.score || 0).toFixed(2)}`);
      });
    }
    if (S.showSlot) {
      const slots = (p.multisign && p.multisign.enabled && p.multisign.slots) || [];
      if (slots.length) {
        slots.forEach((slot) => {
          if (!slot.rect) return;
          const [x1, y1, x2, y2] = slot.rect;
          addLiveBox(ov, x1, y1, x2, y2, W, H, 'slot-box',
            `签名栏 · ${roleLabel(slot.role)}`);
        });
      } else if (p.slot && p.slot.rect) {
        const [x1, y1, x2, y2] = p.slot.rect;
        addLiveBox(ov, x1, y1, x2, y2, W, H, 'slot-box', '签名栏');
      }
    }
  }

  function livePrecheckHintParam() {
    const p = LIVE.lastPre;
    if (!p || !p.signature || !p.signature.box || !p.image) return '';
    const [x1, y1, x2, y2] = p.signature.box;
    return [x1, y1, x2, y2].map((v) => Number(v).toFixed(1)).join(',');
  }

  function invalidateLiveResult() {
    if (!LIVE.hasFinal && !LIVE.sampling) return;
    LIVE.hasFinal = false;
    LIVE.sampling = false;
    LIVE.unreadyStreak = 0;
    LIVE.preReady = false;
    LIVE.sessionId = liveNewSession();
    LIVE.lastRollAt = 0;
    LIVE.overlay = null;
    clearLiveOverlay();
    renderWaiting();
    setLiveHint('当前画面未就绪：请把回单、客户签名和防伪码同时完整放入画面。', true);
  }

  function renderLiveResult(p) {
    LIVE.hasFinal = true;
    LIVE.sampling = false;
    LIVE.overlay = p;
    LIVE.overlayKind = 'result';
    renderVerdict(p);
    renderFlow(p);
    renderInfoCard(p);
    renderInfoMatch(p);
    renderMetricsHover(p);
    drawLiveOverlay();
  }

  async function livePrecheck(runId) {
    const blob = await liveCapture(1600, 0.85);
    if (!blob) return;
    const fd = new FormData();
    fd.append('file', blob, 'live-precheck.jpg');
    fd.append('enhance', 'auto');
    let p;
    try {
      p = await livePost('/api/precheck', fd);
    } catch (err) {
      if (runId !== LIVE.runId || !LIVE.active) return;
      LIVE.preReady = false;
      setLiveHint('预检失败：' + (err.message || err), true);
      return;
    }
    if (runId !== LIVE.runId || !LIVE.active) return;
    LIVE.lastPre = p;
    LIVE.preReady = !!p.ready;
    LIVE.overlay = p;
    LIVE.overlayKind = 'precheck';
    if (LIVE.preReady) {
      LIVE.unreadyStreak = 0;
      setLiveHint('');
    } else {
      LIVE.unreadyStreak += 1;
      if (LIVE.unreadyStreak >= 2) invalidateLiveResult();
      const recs = (p.recommendations || []).filter((r) => r.code !== 'ready');
      setLiveHint(recs.length ? recs[0].text : '请调整取景，让签名栏和防伪码完整入镜。', true);
    }
    drawLiveOverlay();
  }

  async function liveRoll(runId) {
    if (!LIVE.preReady || !LIVE.sessionId) return;
    const blob = await liveCapture(1920, 0.9);
    if (!blob) return;
    const fd = new FormData();
    fd.append('file', blob, 'live-rolling.jpg');
    fd.append('session', LIVE.sessionId);
    fd.append('annotated', '0');
    fd.append('source', 'camera');
    fd.append('enhance', 'auto');
    fd.append('info', '1');
    const hint = livePrecheckHintParam();
    if (hint) fd.append('hint', hint);
    let p;
    try {
      p = await livePost('/api/camera/frame', fd);
    } catch (err) {
      if (runId !== LIVE.runId || !LIVE.active) return;
      LIVE.preReady = false;
      setLiveHint('实时审核失败：' + (err.message || err), true);
      return;
    }
    if (runId !== LIVE.runId || !LIVE.active) return;
    if (p.sampling) {
      LIVE.sampling = true;
      LIVE.hasFinal = false;
      setLiveHint('采样中…');
      return;
    }
    LIVE.sampling = false;
    setLiveHint('');
    renderLiveResult(p);
  }

  async function liveLoop(runId) {
    let lastPreAt = 0;
    while (LIVE.active && runId === LIVE.runId) {
      const now = performance.now();
      if (now - lastPreAt >= 450) {
        lastPreAt = now;
        await livePrecheck(runId);
      }
      if (!LIVE.active || runId !== LIVE.runId) break;
      if (LIVE.preReady && LIVE.sessionId) {
        const now2 = performance.now();
        if (now2 - LIVE.lastRollAt >= 500) {
          LIVE.lastRollAt = now2;
          await liveRoll(runId);
        }
      }
      await liveSleep(100);
    }
  }

  function stopLiveStream() {
    LIVE.runId += 1;
    if (LIVE.stream) {
      LIVE.stream.getTracks().forEach((t) => t.stop());
      LIVE.stream = null;
    }
    const video = $('#liveVideo');
    if (video) video.srcObject = null;
    LIVE.preReady = false;
    LIVE.lastPre = null;
    LIVE.sessionId = '';
    LIVE.hasFinal = false;
    LIVE.sampling = false;
    LIVE.unreadyStreak = 0;
    LIVE.lastRollAt = 0;
    LIVE.overlay = null;
    clearLiveOverlay();
  }

  async function startLiveCamera(deviceId) {
    if (!LIVE.active) return;
    stopLiveStream();
    const runId = LIVE.runId;
    LIVE.deviceId = deviceId || '';
    hideLivePlaceholder();
    showLivePlaceholder('等待摄像头', '正在请求摄像头权限…', false);
    setLiveHint('');
    const securityHint = liveSecurityHint();
    if (securityHint) {
      showLivePlaceholder('摄像头不可用', securityHint, false);
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showLivePlaceholder('摄像头不可用', '当前浏览器/环境不支持摄像头，请使用 Chrome/Edge 或 Android 手机版。', false);
      return;
    }
    try {
      const stream = await liveAcquireStream(deviceId);
      if (!LIVE.active || runId !== LIVE.runId) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      LIVE.stream = stream;
      const el = $('#liveVideo');
      el.srcObject = stream;
      try { await el.play(); } catch (e) { /* 忽略自动播放限制 */ }
      hideLivePlaceholder();
      const track = stream.getVideoTracks()[0];
      LIVE.deviceId = (track && track.getSettings && track.getSettings().deviceId) || LIVE.deviceId;
      LIVE.preReady = false;
      LIVE.lastPre = null;
      LIVE.sessionId = liveNewSession();
      LIVE.hasFinal = false;
      LIVE.sampling = false;
      LIVE.unreadyStreak = 0;
      LIVE.lastRollAt = 0;
      LIVE.overlay = null;
      clearLiveOverlay();
      await refreshLiveDevices();
      liveLoop(runId);
    } catch (err) {
      if (!LIVE.active || runId !== LIVE.runId) return;
      let message = liveErrorText(err);
      if (window.top !== window.self) {
        message += ' 当前页面位于嵌入窗口，请在独立浏览器标签页中打开后再试。';
      }
      showLivePlaceholder('无法开启摄像头', message, true);
      console.warn('[live] 摄像头开启失败:', err && err.name, err && err.message);
    }
  }

  function enterLiveMode() {
    if (LIVE.active) return;
    if (S.batchRunning) { toast('批量审核中，请等待完成'); return; }
    LIVE.active = true;
    LIVE.backup = {
      fileName: $('#fileName').textContent,
      fileDims: $('#fileDims').textContent,
      emptyHidden: $('#emptyState').hidden,
      canvasHidden: $('#canvasWrap').hidden,
      loadingHidden: $('#loadingMask').hidden,
      panelId: $('#infoCard').classList.contains('is-open') ? 'infoCard' : 'compareCard',
    };
    $('#viewer').classList.add('is-live');
    $('#liveView').hidden = false;
    $('#emptyState').hidden = true;
    $('#canvasWrap').hidden = true;
    $('#loadingMask').hidden = true;
    $('#viewerFabs').hidden = true;
    $('#templateSel').hidden = true;
    $('#camDevice').hidden = false;
    $('#fileName').textContent = '实时检测中...';
    $('#fileDims').textContent = '';
    const btn = $('#liveToggle');
    if (btn) {
      btn.classList.add('is-active');
      btn.setAttribute('aria-pressed', 'true');
    }
    setLiveHint('');
    clearLiveOverlay();
    renderWaiting();
    const device = $('#camDevice') ? ($('#camDevice').value || '') : '';
    startLiveCamera(device);
  }

  function exitLiveMode() {
    if (!LIVE.active) return;
    stopLiveStream();
    LIVE.active = false;
    $('#liveView').hidden = true;
    hideLivePlaceholder();
    $('#viewer').classList.remove('is-live');
    $('#viewerFabs').hidden = false;
    $('#templateSel').hidden = false;
    $('#camDevice').hidden = true;
    setLiveHint('');
    clearLiveOverlay();
    const btn = $('#liveToggle');
    if (btn) {
      btn.classList.remove('is-active');
      btn.setAttribute('aria-pressed', 'false');
    }
    const b = LIVE.backup || {};
    if (b.emptyHidden !== undefined) $('#emptyState').hidden = b.emptyHidden;
    if (b.canvasHidden !== undefined) $('#canvasWrap').hidden = b.canvasHidden;
    if (b.loadingHidden !== undefined) $('#loadingMask').hidden = b.loadingHidden;
    if (S.payload) renderPayload(S.payload);
    else renderWaiting();
    if (b.panelId) setOpenPanel(b.panelId);
    if (b.fileName !== undefined) $('#fileName').textContent = b.fileName;
    if (b.fileDims !== undefined) $('#fileDims').textContent = b.fileDims;
    LIVE.backup = null;
  }

  function stripParens(text) {
    return String(text || '').replace(/[（(][^）)]*[）)]/g, '').replace(/\s+/g, ' ').trim();
  }

  function reasonLabel(code, fallback) {
    return SHORT_REASON[code] || stripParens(fallback || code);
  }

  function qualityStatus(q) {
    if (q.clarity === 'fail' || q.completeness === 'fail') return 'fail';
    if (q.clarity === 'uncertain' || q.completeness === 'uncertain') return 'uncertain';
    return q.clarity === 'skipped' ? 'skipped' : 'pass';
  }

  function verdictStatus(verdict) {
    return verdict === 'pass' ? 'pass' : verdict === 'reject' ? 'fail' : 'manual';
  }

  function outcomeLabel(clarity, completeness) {
    if (clarity === 'fail' || completeness === 'fail') return '不合格';
    if (clarity === 'uncertain' || completeness === 'uncertain') return '待人工';
    if (clarity === 'skipped' || completeness === 'skipped') return '未签';
    return '合格';
  }

  function outcomeClass(label) {
    if (label === '合格') return 'pass';
    if (label === '不合格') return 'fail';
    if (label === '待人工') return 'manual';
    return 'idle';
  }

  function roleLabel(role) {
    return ({ customer: '客户签收', signature: '客户签收' })[role] || role;
  }

  function slotOutcome(slot) {
    return slot.signed ? outcomeLabel(slot.clarity, slot.completeness) : '未签';
  }

  function infoStatus(info) {
    if (!info || !info.status || info.status === 'disabled') return 'skipped';
    if (info.status === 'match') return 'pass';
    if (info.status === 'mismatch' || info.status === 'not_found' || info.status === 'no_order_no') return 'fail';
    return 'manual';
  }

  function infoTip(info) {
    if (!info || !info.status) return '';
    if (info.status === 'disabled') return '信息比对未启用';
    if (info.status === 'not_found') return '单号无效';
    if (info.status === 'no_order_no') return '未识别到单号';
    if (info.status === 'db_error') return '数据库连接失败';
    if (info.status === 'partial') {
      const names = info.unverified || [];
      return names.length ? '无法比对：' + names.join('、') : (info.summary || '部分信息无法比对');
    }
    if (info.status === 'match') {
      const labels = (info.fields || []).filter((f) => f.status === 'match').map((f) => f.label);
      return labels.length ? labels.join('、') + '一致' : (info.summary || '信息一致');
    }
    if (info.status === 'mismatch') {
      const bad = (info.fields || []).filter((f) => f.status === 'mismatch');
      if (bad.length === 1) {
        const f = bad[0];
        return `${f.label}不匹配：识别 ${f.recognized || '—'} / 库 ${f.database || '—'}`;
      }
      return bad.length ? bad.map((f) => f.label).join('、') + '不匹配' : (info.summary || '信息不匹配');
    }
    return info.summary || '';
  }

  const INFO_FIELD_IDS = {
    company: '#infoCompany',
    order_no: '#infoOrderNo',
    order_time: '#infoTime',
    customer_name: '#infoCustomer',
  };
  const INFO_REASON_CODES = new Set([
    'info_mismatch', 'info_not_found', 'no_order_no', 'db_error', 'info_partial',
  ]);
  const INFO_MANUAL_REASONS = new Set([
    'uncertain_quality', 'low_det_conf', 'position_unchecked', 'consensus_uncertain',
    'info_partial', 'no_order_no', 'db_error',
  ]);

  function infoNormText(value) {
    return String(value || '').replace(/[\s·.,，。()（）]/g, '').trim();
  }

  function infoNormName(value) {
    return String(value || '').replace(/[^\w\u4e00-\u9fff]/g, '').toLowerCase();
  }

  function infoDatePart(value) {
    const m = String(value || '').match(/(\d{4})-(\d{1,2})-(\d{1,2})/);
    if (!m) return '';
    return `${m[1].padStart(4, '0')}-${m[2].padStart(2, '0')}-${m[3].padStart(2, '0')}`;
  }

  function infoSame(key, a, b) {
    if (key === 'customer_name') return infoNormName(a) === infoNormName(b);
    if (key === 'order_time') {
      const da = infoDatePart(a);
      return !!da && da === infoDatePart(b);
    }
    if (key === 'order_no') {
      return infoNormText(a).toUpperCase() === infoNormText(b).toUpperCase();
    }
    return infoNormText(a) === infoNormText(b);
  }

  function infoFieldStatus(key, recognized, database) {
    const rec = String(recognized || '').trim();
    const db = String(database || '').trim();
    if (!db) return rec ? 'mismatch' : 'ignored';
    if (!rec) return 'unverified';
    return infoSame(key, rec, db) ? 'match' : 'mismatch';
  }

  function infoFieldState(field) {
    const status = field.status || 'ignored';
    const label = field.label || field.key || '';
    return {
      match: ['一致', 'pass'],
      mismatch: ['不匹配', 'fail'],
      unverified: [`未检测到${label}`, 'manual'],
      ignored: [`未检测到${label}`, ''],
    }[status] || [status, ''];
  }

  function refreshInfoComparison(p) {
    const info = p && p.info_match;
    if (!info || !Array.isArray(info.fields) || !info.fields.length) return;
    const fields = info.fields;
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
    info.status = status;
    info.mismatched = mismatched;
    info.unverified = unverified;
    info.summary = summary;

    fields.forEach((f) => {
      if (f.key === 'company') p.company = f.recognized;
      if (f.key === 'order_no') p.order_no = f.recognized;
      if (f.key === 'order_time') p.order_time = f.recognized;
      if (f.key === 'customer_name') {
        p.sign_text = p.sign_text || {};
        p.sign_text.customer = f.recognized;
      }
      const el = $(INFO_FIELD_IDS[f.key]);
      if (el) {
        const value = String(f.recognized || '').trim();
        if (value) el.textContent = value;
        else el.textContent = f.key === 'customer_name' ? '未检测到客户名' : '—';
      }
    });
    if (!LIVE.active) {
      const nameEl = $('#fileName');
      if (nameEl) nameEl.textContent = p.order_no || '未识别单号';
    }

    const textByCode = {};
    (p.reasons || []).forEach((code, i) => {
      textByCode[code] = (p.reasons_text || [])[i] || '';
    });
    let reasons = (p.reasons || []).filter((code) => !INFO_REASON_CODES.has(code));
    if (status === 'mismatch') reasons.unshift('info_mismatch');
    else if (status === 'partial') reasons.unshift('info_partial');
    const hasReject = reasons.some((code) => !INFO_MANUAL_REASONS.has(code));
    const hasManual = reasons.some((code) => INFO_MANUAL_REASONS.has(code));
    const verdict = hasReject ? 'reject' : (hasManual ? 'manual' : 'pass');
    textByCode.info_mismatch = textByCode.info_mismatch || '回单信息与数据库不匹配';
    textByCode.info_partial = textByCode.info_partial || '部分信息无法比对';
    p.verdict = verdict;
    p.verdict_text = { pass: '合格', reject: '不合格', manual: '转人工' }[verdict] || verdict;
    p.reasons = reasons;
    p.reasons_text = reasons.map((code) => textByCode[code] || '');
    p.category = verdict === 'pass' ? '合格' : (verdict === 'manual' ? '待人工' : '不合格');

    renderVerdict(p);
    renderFlow(p);
  }

  function renderInfoMatch(p) {
    const list = $('#compareList');
    if (!list) return;
    list.innerHTML = '';
    const info = (p && p.info_match) || {};
    const fields = Array.isArray(info.fields) ? info.fields : [];
    if (!fields.length) {
      list.hidden = true;
      return;
    }
    fields.forEach((field) => {
      const row = document.createElement('div');
      row.className = 'cmp-row';
      const vals = document.createElement('div');
      vals.className = 'cmp-vals';

      const recognized = document.createElement('div');
      recognized.className = 'cmp-val';
      const input = document.createElement('input');
      input.type = 'text';
      input.className = 'cmp-input';
      input.value = String(field.recognized || '').trim();
      input.setAttribute('aria-label', field.label || field.key || '识别信息');
      input.title = field.label || '';
      input.addEventListener('input', () => {
        field.recognized = input.value;
        field.status = infoFieldStatus(field.key, field.recognized, field.database);
        const state = infoFieldState(field);
        badge.className = 'sign-state ' + state[1];
        badge.textContent = state[0];
        refreshInfoComparison(p);
      });
      recognized.appendChild(input);

      const database = document.createElement('div');
      database.className = 'cmp-val database';
      const dValue = document.createElement('strong');
      dValue.textContent = String(field.database || '').trim() || '—';
      database.appendChild(dValue);

      vals.append(recognized, database);
      const state = infoFieldState(field);
      const badge = document.createElement('span');
      badge.className = 'sign-state ' + state[1];
      badge.textContent = state[0];
      row.append(vals, badge);
      list.appendChild(row);
    });
    list.hidden = false;
  }

  function renderInfoCard(p) {
    const time = $('#infoTime');
    const company = $('#infoCompany');
    const orderNo = $('#infoOrderNo');
    const customer = $('#infoCustomer');
    if (!time || !company || !orderNo || !customer) return;
    if (!p) {
      time.textContent = '—';
      company.textContent = '—';
      orderNo.textContent = '—';
      customer.textContent = '—';
      return;
    }

    time.textContent = p.order_time || '—';
    company.textContent = p.company || '—';
    orderNo.textContent = p.order_no || '—';
    company.title = company.textContent;
    orderNo.title = orderNo.textContent;

    const ms = p.multisign || {};
    let customerName = (p.sign_text && p.sign_text.customer) || '未检测到客户名';
    if (ms.enabled) {
      const c = (ms.slots || []).find((s) => s.role === 'customer');
      if (c && c.text) customerName = c.text;
      if (!c || !c.signed) customerName = '—';
    } else if (!p.detections || !p.detections.length) {
      customerName = '未检测到签名';
    }
    customer.textContent = customerName;
    customer.title = customerName;
  }

  function metricRows(metrics) {
    const m = metrics || {};
    return [
      ['拉普拉斯方差', m.lap_var, 1],
      ['笔画填充率', m.fill_ratio, 4],
      ['最大连通域占比', m.largest_cc_ratio, 3],
      ['碎连通域数量', m.small_cc_count, 0],
      ['平均笔画宽度', m.stroke_width, 2],
      ['墨迹占比', m.ink_ratio, 4],
    ];
  }

  function paintMetricList(el, metrics, emptyText) {
    if (!el) return;
    el.innerHTML = '';
    if (!metrics || typeof metrics !== 'object') {
      const d = document.createElement('div');
      d.className = 'mh-empty';
      d.textContent = emptyText;
      el.appendChild(d);
      return;
    }
    for (const [label, value, dec] of metricRows(metrics)) {
      const row = document.createElement('div');
      row.className = 'mh-row';
      const k = document.createElement('span');
      k.className = 'mh-k';
      k.textContent = label;
      const v = document.createElement('span');
      v.className = 'mh-v';
      v.textContent = value == null ? '—' : (dec ? Number(value).toFixed(dec) : String(value));
      row.append(k, v);
      el.appendChild(row);
    }
  }

  function renderMetricsHover(p) {
    const customerEl = $('#customerMetrics');
    if (!customerEl) return;
    if (!p) {
      paintMetricList(customerEl, null, '—');
      return;
    }
    const ms = p.multisign || {};
    if (ms.enabled) {
      const c = (ms.slots || []).find((s) => s.role === 'customer');
      paintMetricList(customerEl, c && c.signed ? c.metrics : null, c && !c.signed ? '未签' : '—');
      return;
    }
    const q = p.quality || {};
    const signed = q.clarity !== 'skipped';
    paintMetricList(customerEl, signed ? q.metrics : null, signed ? '—' : '未签');
  }

  function flowItem(idx, title, status, tip, ms) {
    const li = document.createElement('li');
    li.className = 'is-' + (status === 'uncertain' ? 'manual' : status);
    const dot = document.createElement('span');
    dot.className = 'flow-dot';
    dot.textContent = String(idx);
    const main = document.createElement('div');
    main.className = 'flow-main';
    const t = document.createElement('div');
    t.className = 'flow-title';
    t.textContent = title;
    const tag = document.createElement('span');
    tag.className = 'badge ' + badgeClass(status);
    tag.textContent = STATUS_TEXT[status] || status;
    if (tip) {
      tag.dataset.tip = tip;
      tag.setAttribute('aria-label', tip);
    }
    t.appendChild(tag);
    main.appendChild(t);
    const m = document.createElement('span');
    m.className = 'flow-ms';
    m.textContent = ms == null ? '' : `${Number(ms).toFixed(1)} ms`;
    li.append(dot, main, m);
    return li;
  }

  function renderFlow(p) {
    const list = $('#flowList');
    list.innerHTML = '';
    const t = p.timings || {};
    const dets = p.detections || [];
    const q = p.quality || {};
    const slot = p.slot || {};

    let step = 0;
    const next = () => ++step;

    const prov = p.provenance || { status: 'skipped' };
    if (prov.status && prov.status !== 'skipped') {
      const pst = prov.status === 'valid' ? 'pass' : 'fail';
      const ptip = pst === 'fail'
        ? (prov.status === 'missing' ? '未检测到防伪码' : '防伪码校验失败')
        : '';
      list.appendChild(flowItem(next(), '防伪来源', pst, ptip, null));
    }

    const oc = p.order_check || {};
    if (oc.checked) {
      let ocStatus = 'manual';
      let ocTip = '';
      if (oc.valid === true) {
        ocStatus = 'pass';
        ocTip = oc.order_no ? `单号 ${oc.order_no}` : '';
      } else if (oc.valid === false) {
        ocStatus = 'fail';
        ocTip = oc.status === 'no_order_no' ? '未识别到单号' : '单号无效';
      } else if (oc.status === 'db_error') {
        ocTip = '数据库连接失败';
      } else if (oc.status) {
        ocTip = oc.status;
      }
      list.appendChild(flowItem(next(), '单号有效性', ocStatus, ocTip, oc.elapsed_ms));
      if (oc.valid === false) {
        const stopTip = oc.status === 'no_order_no'
          ? '未识别到单号，未执行签名检测' : '单号无效，未执行签名检测';
        list.appendChild(flowItem(next(), '签名检测', 'skipped', stopTip, null));
        return;
      }
    }

    const detStatus = dets.length ? 'pass' : 'fail';
    list.appendChild(flowItem(next(), '签名检测', detStatus,
      dets.length
        ? `${dets.length} 个框 · 最高（校准） ${Number(p.best_score || 0).toFixed(2)} · ${p.model && p.model.sliced ? 'SAHI 切片' : '整图推理'}${p.model && p.model.enhanced ? ' · 图像增强' : ''}`
        : '未检测到签名',
      t.detect));

    const ms = p.multisign || {};
    if (!ms.enabled) {
      const posStatus = slot.status === 'pass' ? 'pass' : slot.status === 'skipped' ? 'skipped' : 'fail';
      const posTip = posStatus === 'fail'
        ? (dets.length ? '签名不在签名栏内' : '未检测到签名')
        : '';
      list.appendChild(flowItem(next(), '签名栏位置', posStatus, posTip, t.position));
    } else {
      let mStatus = 'pass';
      if ((ms.missing_roles || []).length || (ms.slot_mismatch_roles || []).length
          || (ms.quality_fail_roles || []).length || (ms.extras || []).length) {
        mStatus = 'fail';
      } else if ((ms.quality_uncertain_roles || []).length) {
        mStatus = 'manual';
      }
      const parts = (ms.slots || []).map((s) => `${s.role_label || roleLabel(s.role)} ${slotOutcome(s)}`);
      if ((ms.extras || []).length) parts.push(`额外签名 ${ms.extras.length}`);
      list.appendChild(flowItem(next(), '客户签收栏位', mStatus, parts.join(' · '), ms.elapsed_ms));
    }

    const qStatus = qualityStatus(q);
    const qTip = (qStatus === 'fail' || qStatus === 'uncertain')
      ? `清晰度：${pct(q.clarity_conf)}% 完整度：${pct(q.completeness_conf)}%`
      : '';
    list.appendChild(flowItem(next(), '质量分级', qStatus, qTip, t.quality));

    const info = p.info_match || {};
    list.appendChild(flowItem(next(), '信息比对', infoStatus(info), infoTip(info), info.elapsed_ms));

    if (p.llm && p.llm.status === 'ok' && p.llm.verdict) {
      const lv = verdictStatus(p.llm.verdict);
      const lTip = (lv === 'fail' || lv === 'manual') ? (p.llm.reason || '') : '';
      list.appendChild(flowItem(next(), '大模型复核', lv, lTip, p.llm.elapsed_ms || null));
    }
  }

  function qualityItem(name, status, conf, hint, prob) {
    const wrap = document.createElement('div');
    wrap.className = 'q-item';
    const head = document.createElement('div');
    head.className = 'q-head';
    const n = document.createElement('span');
    n.className = 'q-name';
    n.textContent = name;
    const v = document.createElement('span');
    v.className = 'q-val';
    v.textContent = `${STATUS_TEXT[status] || status} · 置信度 ${pct(conf)}%` +
      (prob != null ? ` · P=${pct(prob)}%` : '');
    v.title = hint || '';
    head.append(n, v);
    const bar = document.createElement('div');
    bar.className = 'bar ' + (status === 'pass' ? 'pass' : status === 'fail' ? 'fail' : 'uncertain');
    const fill = document.createElement('i');
    bar.appendChild(fill);
    wrap.append(head, bar);
    requestAnimationFrame(() => { fill.style.width = pct(conf) + '%'; });
    return wrap;
  }

  function renderQuality(p) {
    const q = p.quality || {};
    $('#graderName').textContent = q.grader || '';
    const box = $('#qualityList');
    box.innerHTML = '';
    const pc = q.probs && q.probs.clear != null ? q.probs.clear : null;
    const pk = q.probs && q.probs.complete != null ? q.probs.complete : null;
    box.appendChild(qualityItem('清晰度', q.clarity || 'skipped', q.clarity_conf,
      pc != null ? `P(清晰) = ${pct(pc)}%` : '', pc));
    box.appendChild(qualityItem('完整性', q.completeness || 'skipped', q.completeness_conf,
      pk != null ? `P(完整) = ${pct(pk)}%` : '', pk));
  }

  function renderMetrics(p) {
    const m = (p.quality && p.quality.metrics) || {};
    const rows = [
      ['拉普拉斯方差', m.lap_var, 1],
      ['笔画填充率', m.fill_ratio, 4],
      ['最大连通域占比', m.largest_cc_ratio, 3],
      ['碎连通域数量', m.small_cc_count, 0],
      ['平均笔画宽度', m.stroke_width, 2],
      ['墨迹占比', m.ink_ratio, 4],
    ];
    const grid = $('#metricsGrid');
    grid.innerHTML = '';
    for (const [k, v, dec] of rows) {
      const d = document.createElement('div');
      d.className = 'metric';
      const kk = document.createElement('div');
      kk.className = 'm-k';
      kk.textContent = k;
      const vv = document.createElement('div');
      vv.className = 'm-v';
      vv.textContent = v == null ? '—' : (dec ? Number(v).toFixed(dec) : String(v));
      d.append(kk, vv);
      grid.appendChild(d);
    }
  }

  function renderJson(p) {
    const clone = Object.assign({}, p);
    delete clone.annotated;
    delete clone.gt;
    if (clone.image) clone.image = Object.assign({}, clone.image, { url: undefined });
    $('#jsonView').textContent = JSON.stringify(clone, null, 2);
  }

  // ------------------------------------------------------------ 叠加层
  function renderOverlay() {
    const ov = $('#overlay');
    ov.innerHTML = '';
    if (S.previewAnnotated) return;
    const p = S.payload;
    const img = $('#viewImg');
    if (!p || !p.image || !img.naturalWidth) return;
    const W = img.naturalWidth;
    const H = img.naturalHeight;

    const multiSlots = (p.multisign && p.multisign.enabled && p.multisign.slots) || [];
    if (S.showSlot && multiSlots.length) {
      multiSlots.forEach((s) => {
        if (!s.rect) return;
        const [x1, y1, x2, y2] = s.rect;
        const box = document.createElement('div');
        box.className = 'slot-box';
        place(box, x1, y1, x2, y2, W, H);
        const label = document.createElement('div');
        label.className = 'box-label slot-label';
        label.textContent = `签名栏 · ${roleLabel(s.role)}`;
        label.style.left = pctPos(x1, W);
        label.style.top = pctPos(y1, H);
        ov.append(box, label);
      });
    } else if (S.showSlot && p.slot && p.slot.rect) {
      const [x1, y1, x2, y2] = p.slot.rect;
      const box = document.createElement('div');
      box.className = 'slot-box';
      place(box, x1, y1, x2, y2, W, H);
      const label = document.createElement('div');
      label.className = 'box-label slot-label';
      label.textContent = `签名栏 · ${p.slot.method === 'layout' ? '版面分析' : '模板'}`;
      label.style.left = pctPos(x1, W);
      label.style.top = pctPos(y1, H);
      ov.append(box, label);
    }

    if (S.showBoxes) {
      (p.detections || []).forEach((d, i) => {
        const [x1, y1, x2, y2] = d.box;
        const box = document.createElement('div');
        box.className = 'box ' + (i === 0 ? 'primary' : 'secondary');
        place(box, x1, y1, x2, y2, W, H);
        const label = document.createElement('div');
        label.className = 'box-label';
        label.textContent = `签名 ${Number(d.score).toFixed(2)}`;
        label.style.left = pctPos(x1, W);
        label.style.top = pctPos(y1, H);
        ov.append(box, label);
      });
    }
  }

  function pctPos(v, total) { return (v / total * 100).toFixed(3) + '%'; }

  function place(el, x1, y1, x2, y2, W, H) {
    el.style.left = pctPos(x1, W);
    el.style.top = pctPos(y1, H);
    el.style.width = ((x2 - x1) / W * 100).toFixed(3) + '%';
    el.style.height = ((y2 - y1) / H * 100).toFixed(3) + '%';
  }

  function batchBadge(status) {
    const map = { pass: '合格', reject: '不合格', manual: '转人工', error: '失败', running: '推理中', idle: '待处理' };
    return map[status] || status;
  }

  function uploadItemsFromResults(item, results, uploadId) {
    const files = item.files || [];
    const urls = new Map();
    let fallback = '';
    for (const f of files) {
      if (!f || !f.blob || isPdfName(f.name)) continue;
      const url = URL.createObjectURL(f.blob);
      urls.set(f.name, url);
      if (!fallback) fallback = url;
    }
    return results.map((p, idx) => {
      const name = (p.image && p.image.name) || '回单';
      let raw = urls.get(name);
      if (!raw && results.length === 1 && files.length === 1) raw = fallback;
      if (!raw) p._previewAnnotated = true;
      return {
        id: `${uploadId}-r${idx}`,
        uploadId,
        name,
        url: raw || p.annotated || '',
        payload: p,
        status: p.verdict || 'manual',
        order_no: String(p.order_no || (p.provenance && p.provenance.order_id) || '').trim(),
        annotatedPreview: !raw,
      };
    });
  }

  async function handleFiles(fileList) {
    const files = Array.from(fileList).filter((f) =>
      (f.type && f.type.startsWith('image/')) || isPdfName(f.name) ||
      /\.(jpe?g|png|bmp|webp|tiff?)$/i.test(f.name));
    if (!files.length) { toast('请选择图片或 PDF 文件'); return; }
    if (S.batchRunning) { toast('批量审核中，请等待完成'); return; }
    if (!window.SigQueue) { toast('此浏览器不支持离线队列，无法启动批处理'); return; }
    if (LIVE.active) exitLiveMode();

    const anyPdf = files.some((f) => isPdfName(f.name));
    const uploadId = `up-${Date.now()}-${++S.uploadSeq}`;
    const placeholders = files.map((f, i) => ({
      id: `${uploadId}-f${i}`,
      uploadId,
      file: f,
      name: f.name,
      url: isPdfName(f.name) ? '' : URL.createObjectURL(f),
      status: 'idle',
      payload: null,
      order_no: '',
      annotatedPreview: false,
    }));
    S.batch = [...placeholders, ...S.batch];
    S.batchIndex = -1;
    S.batchRunning = true;
    S.activeUploadId = uploadId;
    S.previewAnnotated = false;
    renderWaiting();
    startBatchProgress(0, files.length);
    renderReceiptList();
    try {
      await window.SigQueue.enqueue({
        kind: 'job',
        files,
        options: {
          template: S.template,
          rectify: S.rectify,
          // 图片批次用原始图做预览；含 PDF 时按页生成标注预览
          annotated: anyPdf,
          source: S.source,
          uploadId,
        },
      });
      toast(navigator.onLine ? '已加入回单列表，批量审核中'
        : '网络不可用：已保存到离线队列，联网后自动补传');
    } catch (e) {
      S.batch.forEach((b) => { if (b.uploadId === uploadId) b.status = 'error'; });
      finishUploadBatch();
      renderWaiting();
      renderReceiptList();
      toast('提交批量审核失败：' + e.message);
    }
  }

  // ------------------------------------------------------------ 离线队列结果
  function bindQueue() {
    if (!window.SigQueue) return;
    window.SigQueue.onResult((item, payload) => {
      if (!item || item.kind !== 'job') return;
      try {
        if (payload && payload.results) {
          applyQueuedJob(item, payload);
        } else if (payload && payload.verdict) {
          // 兼容旧版离线单张任务
          applyQueuedJob(item, { results: [payload] });
        }
      } catch (e) {
        toast('离线结果渲染失败：' + e.message);
      }
    });
    window.SigQueue.onError((item, err) => {
      const uploadId = item && item.options && item.options.uploadId;
      if (uploadId) {
        const active = uploadId === S.activeUploadId;
        S.batch.forEach((b) => {
          if (b.uploadId === uploadId) b.status = 'error';
        });
        if (active) {
          finishUploadBatch();
          renderWaiting();
        }
        renderReceiptList();
      }
      toast('批量审核失败：' + (err && err.message ? err.message : err));
    });
    window.addEventListener('sigqueue:progress', (e) => {
      const d = e.detail || {};
      if (!S.batchRunning || !S.activeUploadId) return;
      if (d.uploadId !== S.activeUploadId) return;
      const total = Math.max(0, Number(d.total) || 0);
      const processed = Math.max(0, Number(d.processed) || 0);
      if (!total) return;
      if (d.status === 'running') {
        let changed = false;
        S.batch.forEach((b) => {
          if (b.uploadId === d.uploadId && b.status === 'idle') {
            b.status = 'running';
            changed = true;
          }
        });
        if (changed) renderReceiptList();
      }
      setBatchProgressUI(processed, total);
    });
    window.SigQueue.start();
  }

  function applyQueuedJob(item, state) {
    const results = (state && state.results) || [];
    const uploadId = (item && item.options && item.options.uploadId)
      || `legacy-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    const active = uploadId === S.activeUploadId;
    if (!results.length) {
      if (active) {
        finishUploadBatch();
        renderWaiting();
      }
      toast('离线任务没有返回结果');
      return;
    }
    const items = uploadItemsFromResults(item, results, uploadId);
    S.batch.forEach((b) => {
      if (b.uploadId === uploadId && b.url && b.url.startsWith('blob:')) {
        URL.revokeObjectURL(b.url);
      }
    });
    S.batch = [...items, ...S.batch.filter((b) => b.uploadId !== uploadId)];
    S.batchIndex = 0;
    S.previewAnnotated = !!items[0].annotatedPreview;
    if (active) finishUploadBatch();
    if (items[0].url) setImage(items[0].url, items[0].order_no || items[0].name || '回单');
    renderPayload(items[0].payload);
    renderReceiptList();
    toast(items.length === 1 ? '审核完成' : `审核完成：${items.length} 页`);
  }

  function bind() {
    $('#themeBtn').addEventListener('click', toggleTheme);

    const liveToggle = $('#liveToggle');
    if (liveToggle) {
      liveToggle.addEventListener('click', () => {
        if (LIVE.active) exitLiveMode();
        else enterLiveMode();
      });
    }
    const camDevice = $('#camDevice');
    if (camDevice) {
      camDevice.addEventListener('change', () => {
        if (LIVE.active) startLiveCamera(camDevice.value || '');
      });
    }
    const liveRetryBtn = $('#liveRetryBtn');
    if (liveRetryBtn) {
      liveRetryBtn.addEventListener('click', () => {
        if (!LIVE.active) return;
        const sel = $('#camDevice');
        startLiveCamera(sel ? (sel.value || '') : '');
      });
    }

    document.querySelectorAll('.card-toggle').forEach((head) => {
      const card = head.closest('.card');
      if (!card) return;
      const activate = () => {
        const other = card.id === 'infoCard' ? 'compareCard' : 'infoCard';
        setOpenPanel(card.classList.contains('is-open') ? other : card.id);
      };
      head.addEventListener('click', activate);
      head.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          activate();
        }
      });
    });

    const sourceSel = $('#sourceSel');
    if (sourceSel) {
      S.source = sourceSel.value || 'phone';
      const applySource = () => {
        S.source = sourceSel.value || 'phone';
        const auto = S.source === 'phone' || S.source === 'overhead';
        const rect = $('#autoRectify');
        if (rect) rect.checked = auto;
        S.rectify = !!auto;
      };
      sourceSel.addEventListener('change', applySource);
      const rect = $('#autoRectify');
      if (rect) {
        rect.addEventListener('change', () => { S.rectify = rect.checked; });
      }
      // 初始化默认值（手机拍照 → 自动校正）
      applySource();
    }

    const fileInput = $('#fileInput');
    const uploadBtn = $('#uploadBtn');
    const clearListBtn = $('#clearListBtn');
    const dropzone = $('#dropzone');
    if (uploadBtn) {
      uploadBtn.addEventListener('click', () => {
        if (S.batchRunning) { toast('批量审核中，请等待完成'); return; }
        if (LIVE.active) exitLiveMode();
        fileInput.click();
      });
    }
    if (clearListBtn) clearListBtn.addEventListener('click', clearReceiptList);
    fileInput.addEventListener('change', () => {
      if (fileInput.files.length) handleFiles(fileInput.files);
      fileInput.value = '';
    });
    if (dropzone) {
      ['dragenter', 'dragover'].forEach((ev) => dropzone.addEventListener(ev, (e) => {
        if (!e.dataTransfer || !Array.from(e.dataTransfer.types || []).includes('Files')) return;
        e.preventDefault();
        e.stopPropagation();
        if (S.batchRunning) return;
        dropzone.classList.add('dragover');
      }));
      ['dragleave', 'drop'].forEach((ev) => dropzone.addEventListener(ev, (e) => {
        if (!e.dataTransfer || !Array.from(e.dataTransfer.types || []).includes('Files')) return;
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.remove('dragover');
      }));
      dropzone.addEventListener('drop', (e) => {
        if (!e.dataTransfer || !e.dataTransfer.files.length) return;
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.remove('dragover');
        if (S.batchRunning) { toast('批量审核中，请等待完成'); return; }
        handleFiles(e.dataTransfer.files);
      });
    }

    $('#toggleBoxes').addEventListener('click', (e) => {
      S.showBoxes = !S.showBoxes;
      e.currentTarget.classList.toggle('is-active', S.showBoxes);
      renderOverlay();
      if (LIVE.active) drawLiveOverlay();
    });
    $('#toggleSlot').addEventListener('click', (e) => {
      S.showSlot = !S.showSlot;
      e.currentTarget.classList.toggle('is-active', S.showSlot);
      renderOverlay();
      if (LIVE.active) drawLiveOverlay();
    });

    $('#zoomBtn').addEventListener('click', () => {
      const p = S.payload;
      if (!p || !p.annotated) return;
      $('#zoomImg').src = p.annotated;
      $('#zoomModal').hidden = false;
    });
    $('#zoomClose').addEventListener('click', () => { $('#zoomModal').hidden = true; });
    $('#zoomModal').addEventListener('click', (e) => {
      if (e.target.id === 'zoomModal') $('#zoomModal').hidden = true;
    });

    $('#downloadBtn').addEventListener('click', () => {
      const p = S.payload;
      if (!p || !p.annotated) return;
      const a = document.createElement('a');
      a.href = p.annotated;
      a.download = `annotated_${p.order_no || 'receipt'}.jpg`;
      a.click();
    });

    document.addEventListener('keydown', (e) => {
      const tag = (e.target && e.target.tagName) || '';
      if (e.key === 't' || e.key === 'T') {
        if (tag === 'INPUT' || tag === 'TEXTAREA') return;
        toggleTheme();
      }
      if (e.key === 'Escape') $('#zoomModal').hidden = true;
    });
    window.addEventListener('beforeunload', () => {
      if (LIVE.stream) LIVE.stream.getTracks().forEach((t) => t.stop());
    });
  }

  async function boot() {
    // ?still=1 关闭所有动效（用于截图/录屏，避免抓到过渡中间态）
    if (new URLSearchParams(location.search).has('still')) document.documentElement.classList.add('still');
    initTheme();
    bind();
    bindQueue();
    renderWaiting();
    window.addEventListener('resize', alignColumns);
    window.addEventListener('load', alignColumns);
    if ('ResizeObserver' in window) new ResizeObserver(alignColumns).observe($('.viewer-card'));
    alignColumns();
    await loadTemplates();
    await loadSamples();
    if (window.__PRESET__) {
      const preset = window.__PRESET__;
      if (preset.image_url) setImage(preset.image_url, (preset.payload && preset.payload.order_no) || '识别中…');
      if (preset.payload) renderPayload(preset.payload);
      return;
    }
    // 深链：?sample=xxx 打开即审核该示例（便于演示/分享）
    const qs = new URLSearchParams(location.search).get('sample');
    if (qs) {
      const hit = S.samples.find((s) => s.name === qs);
      if (hit) await auditSample(hit);
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
