/* 浏览器摄像头实时审核页面 */
(() => {
  'use strict';

  const $ = (s) => document.querySelector(s);
  const video = $('#camVideo');
  const ov = $('#camOverlay');
  const placeholder = $('#camPlaceholder');

  const S = {
    stream: null,
    running: false,
    busy: false,
    timer: null,
    count: 0,
    activeDevice: '',
    devicesLoaded: false,
    zoomBound: false,
  };

  // ------------------------------------------------------------ 主题
  function initTheme() {
    let theme = 'light';
    try { theme = localStorage.getItem('sigaudit.theme') || 'light'; } catch (e) { /* ignore */ }
    document.documentElement.dataset.theme = theme;
  }
  $('#camThemeBtn').addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem('sigaudit.theme', next); } catch (e) { /* ignore */ }
  });

  // ------------------------------------------------------------ 小工具
  function setStatus(text) { $('#camStatus').textContent = text; }
  function setMeta(text) { $('#camMetaPill').textContent = text; }
  function setTip(text) {
    const el = $('#camTip');
    if (!text) { el.hidden = true; el.textContent = ''; return; }
    el.hidden = false; el.textContent = text;
  }
  function modeIsCloseup() { return $('#camMode').value === 'closeup'; }

  function setupZoom(track) {
    const wrap = $('#camZoomWrap');
    const input = $('#camZoom');
    wrap.hidden = true;
    if (!track || !track.getCapabilities) return;
    let caps = {};
    try { caps = track.getCapabilities(); } catch (e) { return; }
    if (!caps.zoom || caps.zoom.max == null || caps.zoom.max <= caps.zoom.min) return;
    input.min = caps.zoom.min;
    input.max = caps.zoom.max;
    input.step = caps.zoom.step || 0.1;
    const st = track.getSettings ? track.getSettings() : {};
    input.value = st.zoom != null ? st.zoom : caps.zoom.min;
    wrap.hidden = false;
    if (!S.zoomBound) {
      input.addEventListener('input', async () => {
        const tr = S.stream && S.stream.getVideoTracks()[0];
        if (!tr) return;
        try { await tr.applyConstraints({ advanced: [{ zoom: Number(input.value) }] }); } catch (e) { /* 忽略 */ }
      });
      S.zoomBound = true;
    }
  }
  function row(parent, key, value, cls) {
    const div = document.createElement('div');
    div.className = 'cam-row';
    const k = document.createElement('span');
    k.className = 'k'; k.textContent = key;
    const v = document.createElement('span');
    v.className = 'v' + (cls ? ' ' + cls : '');
    v.textContent = value;
    div.append(k, v);
    parent.appendChild(div);
    return div;
  }
  function chip(text, cls) {
    const s = document.createElement('span');
    s.className = 'cam-chip' + (cls ? ' ' + cls : '');
    s.textContent = text;
    $('#camReasons').appendChild(s);
  }

  // ------------------------------------------------------------ 模板 / 设备
  async function loadTemplates() {
    const sel = $('#camTemplate');
    try {
      const r = await fetch('/api/templates');
      const j = await r.json();
      sel.innerHTML = '';
      const labels = { auto: '模板：自动', default: '模板：default' };
      (j.templates || ['auto']).forEach((t) => {
        const o = document.createElement('option');
        o.value = t;
        o.textContent = labels[t] || ('模板：' + t);
        sel.appendChild(o);
      });
      sel.value = 'auto';
    } catch (e) {
      sel.innerHTML = '<option value="auto">模板：自动</option>';
    }
  }

  async function refreshDevices() {
    const sel = $('#camDevice');
    try {
      const all = await navigator.mediaDevices.enumerateDevices();
      const cams = all.filter((d) => d.kind === 'videoinput');
      sel.innerHTML = '';
      if (!cams.length) {
        sel.innerHTML = '<option value="">未检测到摄像头</option>';
        return;
      }
      cams.forEach((d, i) => {
        const o = document.createElement('option');
        o.value = d.deviceId;
        o.textContent = d.label || ('摄像头 ' + (i + 1));
        sel.appendChild(o);
      });
      if (S.activeDevice) sel.value = S.activeDevice;
      S.devicesLoaded = true;
    } catch (e) { /* ignore */ }
  }

  // ------------------------------------------------------------ 摄像头控制
  function hidePlaceholder() { placeholder.hidden = true; }
  function showPlaceholder(html) {
    if (html) placeholder.innerHTML = html;
    placeholder.hidden = false;
  }

  function stopCamera(clearResult = true) {
    S.running = false;
    if (S.timer) { clearTimeout(S.timer); S.timer = null; }
    if (S.stream) {
      S.stream.getTracks().forEach((t) => t.stop());
      S.stream = null;
    }
    $('#camZoomWrap').hidden = true;
    video.srcObject = null;
    $('.cam-stage').classList.remove('has-video');
    $('#camStop').disabled = true;
    $('#camShot').disabled = true;
    $('#camStart').disabled = false;
    ov.innerHTML = '';
    setStatus('已停止');
    setMeta('未连接');
    if (clearResult) {
      $('#camVerdict').textContent = '—';
      $('#camVerdict').className = 'cam-verdict';
      $('#camSub').textContent = '摄像头已停止';
      $('#camReasons').innerHTML = '';
      $('#camProv').innerHTML = '';
      $('#camFlow').innerHTML = '';
      $('#camMetrics').innerHTML = '';
    }
    setTip('');
    showPlaceholder('<strong>摄像头已停止</strong><span>点击「开启摄像头」重新开始</span>');
  }

  function cameraErrorText(err) {
    const n = err && err.name;
    if (n === 'NotAllowedError' || n === 'PermissionDeniedError') return '摄像头权限被拒绝，请在浏览器地址栏允许摄像头权限后重试。';
    if (n === 'NotFoundError' || n === 'DevicesNotFoundError') return '未检测到可用摄像头。';
    if (n === 'NotReadableError') return '摄像头被其它程序占用，请关闭占用后重试。';
    if (n === 'SecurityError' || n === 'TypeError') return '当前页面不是安全上下文：请用 http://127.0.0.1:7860/camera 或 HTTPS 打开。';
    return '打开摄像头失败：' + (err && err.message ? err.message : String(err));
  }

  async function startCamera(deviceId) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showPlaceholder('<strong>摄像头不可用</strong><span>当前浏览器/页面不支持 getUserMedia，请使用 Chrome/Edge，并通过 http://127.0.0.1:7860/camera 或 HTTPS 打开。</span>');
      setStatus('不可用');
      return;
    }
    stopCamera(false);
    const videoC = { width: { ideal: 3840 }, height: { ideal: 2160 }, frameRate: { ideal: 30 } };
    if (deviceId) {
      videoC.deviceId = { exact: deviceId };
    } else {
      videoC.facingMode = { ideal: 'environment' };
    }
    try {
      S.stream = await navigator.mediaDevices.getUserMedia({ video: videoC, audio: false });
    } catch (err) {
      showPlaceholder('<strong>无法开启摄像头</strong><span>' + cameraErrorText(err) + '</span>');
      setStatus('不可用');
      setMeta('未连接');
      return;
    }
    video.srcObject = S.stream;
    try { await video.play(); } catch (e) { /* 浏览器可能在用户手势外限制自动播放 */ }
    $('.cam-stage').classList.add('has-video');
    const track = S.stream.getVideoTracks()[0];
    S.activeDevice = track && track.getSettings ? (track.getSettings().deviceId || '') : '';
    setupZoom(track);
    hidePlaceholder();
    $('#camStart').disabled = true;
    $('#camStop').disabled = false;
    $('#camShot').disabled = false;
    S.running = true;
    setStatus('实时检测中');
    setMeta('实时 · 初始化');
    if (!S.devicesLoaded) await refreshDevices();
    if (S.activeDevice) $('#camDevice').value = S.activeDevice;
    $('#camVerdict').textContent = '—';
    $('#camVerdict').className = 'cam-verdict';
    $('#camSub').textContent = '等待第一帧审核结果…';
    const vw = video.videoWidth, vh = video.videoHeight;
    if (vw && vh && vh < 1400 && !modeIsCloseup()) {
      setTip(`当前摄像头画面 ${vw}×${vh}：整张回单模式下防伪码可能太小。建议把摄像头分辨率提高到 ≥2560×1440，或切换到「签名栏特写」。`);
    } else {
      setTip(modeIsCloseup() ? '特写模式：请让签名栏和防伪码同时入镜，位置改用版面分析。' : '');
    }
    schedule();
  }

  // ------------------------------------------------------------ 捕获与审核
  function captureBlob() {
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw || !vh) return Promise.resolve(null);
    const maxSide = 3840;
    const scale = Math.min(1, maxSide / Math.max(vw, vh));
    const c = document.createElement('canvas');
    c.width = Math.max(1, Math.round(vw * scale));
    c.height = Math.max(1, Math.round(vh * scale));
    c.getContext('2d').drawImage(video, 0, 0, c.width, c.height);
    return new Promise((resolve) => c.toBlob(resolve, 'image/jpeg', 0.9));
  }

  async function auditOnce() {
    if (!S.running || S.busy) return;
    const blob = await captureBlob();
    if (!blob) return;
    S.busy = true;
    try {
      const fd = new FormData();
      fd.append('file', blob, 'camera.jpg');
      fd.append('template', $('#camTemplate').value || 'auto');
      fd.append('position', modeIsCloseup() ? 'layout' : 'template');
      fd.append('annotated', '0');
      const r = await fetch('/api/audit', { method: 'POST', body: fd });
      if (!r.ok) {
        const txt = await r.text().catch(() => '');
        throw new Error('HTTP ' + r.status + (txt ? ' ' + txt.slice(0, 120) : ''));
      }
      const p = await r.json();
      if (!S.running) return;
      S.count += 1;
      render(p);
    } catch (err) {
      setStatus('审核失败');
      setMeta('审核错误');
    } finally {
      S.busy = false;
    }
  }

  function schedule() {
    if (!S.running) return;
    if (S.timer) clearTimeout(S.timer);
    S.timer = setTimeout(async () => {
      if (!S.running) return;
      if ($('#camAuto').checked) await auditOnce();
      schedule();
    }, 40);
  }

  $('#camStart').addEventListener('click', () => startCamera($('#camDevice').value || ''));
  $('#camStop').addEventListener('click', () => stopCamera(true));
  $('#camShot').addEventListener('click', () => auditOnce());
  $('#camDevice').addEventListener('change', async () => {
    const id = $('#camDevice').value;
    if (S.running && id) await startCamera(id);
  });
  $('#camMode').addEventListener('change', () => {
    const closeup = modeIsCloseup();
    $('#camTemplate').disabled = closeup;
    if (S.running) {
      setTip(closeup ? '特写模式：请让签名栏和防伪码同时入镜，位置改用版面分析。'
        : '整张回单模式：请让整张回单和防伪码清晰入镜。');
    }
  });
  window.addEventListener('beforeunload', () => stopCamera(false));

  // ------------------------------------------------------------ 结果渲染
  function renderOverlay(p) {
    ov.innerHTML = '';
    if (!p.image || !p.image.width || !p.image.height) return;
    const W = p.image.width, H = p.image.height;
    const addBox = (cls, rect, label) => {
      if (!rect || rect.length !== 4) return;
      const [x1, y1, x2, y2] = rect;
      const box = document.createElement('div');
      box.className = cls;
      box.style.left = (x1 / W * 100) + '%';
      box.style.top = (y1 / H * 100) + '%';
      box.style.width = ((x2 - x1) / W * 100) + '%';
      box.style.height = ((y2 - y1) / H * 100) + '%';
      ov.appendChild(box);
      const lab = document.createElement('div');
      lab.className = 'box-label';
      lab.textContent = label;
      lab.style.left = (x1 / W * 100) + '%';
      lab.style.top = (y1 / H * 100) + '%';
      ov.appendChild(lab);
    };
    const slot = p.slot || {};
    if (slot.rect) addBox('slot-box', slot.rect, '签名栏 · ' + (slot.template || slot.method || ''));
    const prov = p.provenance || {};
    if (prov.bbox) addBox('qr-box', prov.bbox, '防伪码 ' + (prov.status || ''));
    (p.detections || []).forEach((d, i) => {
      addBox(i === 0 ? 'box' : 'box secondary', d.box, '签名 ' + Number(d.score).toFixed(2));
    });
  }

  function render(p) {
    S.payload = p;
    const verdict = p.verdict || 'manual';
    const vd = $('#camVerdict');
    vd.textContent = p.verdict_text || verdict;
    vd.className = 'cam-verdict ' + verdict;
    const sizeText = p.image ? `${p.image.width}×${p.image.height}` : '—';
    $('#camPerf').textContent = '#' + S.count + ' · ' + p.total_ms + ' ms · ' + sizeText;
    setMeta('实时 · ' + (p.verdict_text || verdict));
    $('#camSub').textContent = (modeIsCloseup() ? '特写模式 · ' : '') + '类别：' + (p.category || '—') +
      (p.category_detail ? ' · ' + p.category_detail : '') + ' · 检测置信度（校准） ' +
      (p.best_score != null ? Number(p.best_score).toFixed(2) : '—');

    $('#camReasons').innerHTML = '';
    const reasons = p.reasons_text || [];
    if (reasons.length) {
      reasons.forEach((r) => chip(r, p.verdict === 'manual' ? 'warn' : ''));
    } else {
      chip('位置 / 清晰度 / 完整性 / 防伪码 全部通过', 'ok');
    }

    // 防伪
    const prov = p.provenance || { status: 'skipped' };
    const provBox = $('#camProv');
    provBox.innerHTML = '';
    if (prov.status && prov.status !== 'skipped') {
      let text = prov.status;
      let cls = 'bad';
      if (prov.status === 'valid') {
        text = '有效' + (prov.order_id ? ' · 订单 ' + prov.order_id : '');
        cls = 'ok';
      } else if (prov.status === 'missing') {
        text = '未检测到防伪码';
      } else {
        text = (prov.reason || '防伪码无效');
      }
      row(provBox, '防伪码', text, cls);
    } else {
      row(provBox, '防伪码', '未启用校验', 'warn');
    }
    if (prov.status === 'missing') {
      const low = p.image && p.image.height < 1400;
      if (modeIsCloseup()) {
        setTip('特写模式仍未识别到防伪码：请让签名栏和防伪码同时入镜，必要时再靠近一点、避免反光。');
      } else if (low) {
        setTip(`未识别到防伪码，且当前画面高度 ${p.image.height}px 偏低（整张回单时防伪码约 2 像素/模块）。请提高摄像头分辨率到 ≥2560×1440，或切换到「签名栏特写」。`);
      } else {
        setTip('未识别到防伪码：请让防伪码更清晰、更靠近镜头，避免反光与抖动。');
      }
    } else if (prov.status === 'invalid') {
      setTip('有防伪码，但验签或登记表校验失败：可能是伪造/被涂改的单据，请核实来源。');
    } else if (modeIsCloseup()) {
      setTip('特写模式：位置校验用版面分析（不按整张回单模板），请保持签名与防伪码清晰。');
    } else {
      setTip('');
    }

    const reasonSet = new Set(p.reasons || []);
    if (prov.status !== 'missing' && prov.status !== 'invalid') {
      if (reasonSet.has('blur')) {
        setTip('签名区域模糊：请对焦、保持稳定，避免抖动和反光后再拍。');
      } else if (reasonSet.has('uncertain_quality')) {
        setTip('清晰度/完整性不确定：请保持稳定、对焦后再拍，或稍微靠近一点。');
      } else if (reasonSet.has('no_signature')) {
        setTip(modeIsCloseup()
          ? '未检测到签名：特写模式请确保签名和防伪码同时完整入镜。'
          : '未检测到签名：请让整张回单（至少签名栏）清晰完整入镜；画面太小时可切「签名栏特写」。');
      }
    }

    // 流水线
    const flow = $('#camFlow');
    flow.innerHTML = '';
    const dets = p.detections || [];
    row(flow, '签名检测', dets.length ? `${dets.length} 个框 · 最高分（校准） ${Number(p.best_score || 0).toFixed(2)}${p.model && p.model.enhanced ? ' · 低光增强' : ''}` : '未检测到签名',
      dets.length ? 'ok' : 'bad');
    const slot = p.slot || {};
    const slotMode = slot.method === 'layout' ? '版面分析' : (slot.method === 'none' ? '关闭' : (slot.template || '模板'));
    row(flow, '签名栏位置', `${slot.status || '—'} · ${slotMode}`,
      slot.status === 'pass' ? 'ok' : (slot.status === 'skipped' ? 'warn' : 'bad'));
    const q = p.quality || {};
    row(flow, '清晰度', `${q.clarity || '—'} (${q.clarity_conf != null ? Number(q.clarity_conf).toFixed(2) : '—'})`,
      q.clarity === 'pass' ? 'ok' : (q.clarity === 'fail' ? 'bad' : 'warn'));
    row(flow, '完整性', `${q.completeness || '—'} (${q.completeness_conf != null ? Number(q.completeness_conf).toFixed(2) : '—'})`,
      q.completeness === 'pass' ? 'ok' : (q.completeness === 'fail' ? 'bad' : 'warn'));

    // 指标
    const metrics = $('#camMetrics');
    metrics.innerHTML = '';
    row(metrics, '传统指标', `拉普拉斯 ${p.lap_var} · 填充率 ${p.fill_ratio} · 碎连通域 ${p.small_cc_count}`);
    row(metrics, '耗时', `总 ${p.total_ms} ms · 检测 ${p.timings && p.timings.detect} · 位置 ${p.timings && p.timings.position} · 质量 ${p.timings && p.timings.quality}`);

    renderOverlay(p);
  }

  // ------------------------------------------------------------ 初始化
  initTheme();
  loadTemplates();
  if (navigator.mediaDevices && navigator.mediaDevices.enumerateDevices) {
    refreshDevices();
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus('不可用');
    showPlaceholder('<strong>当前环境无法使用摄像头</strong><span>请用 Chrome/Edge 打开 http://127.0.0.1:7860/camera（localhost 属于安全上下文）。</span>');
  }
})();
