/* 浏览器摄像头实时审核页面 */
(() => {
  'use strict';

  const $ = (s) => document.querySelector(s);
  const video = $('#camVideo');
  const ov = $('#camOverlay');
  const placeholder = $('#camPlaceholder');
  const STATUS_TEXT = {
    pass: '通过', fail: '不通过', uncertain: '待人工', skipped: '跳过',
  };

  const PRECHECK_INTERVAL = 450;
  const ROLL_INTERVAL = 500;
  const OFFLINE_INTERVAL = 8000;
  const S = {
    stream: null,
    running: false,
    activeDevice: '',
    devicesLoaded: false,
    zoomBound: false,
    lastPre: null,
    lastPreAt: 0,
    lastRollAt: 0,
    lastPayload: null,
    locking: false,
    offlineShotAt: 0,
    hasFinal: false,
    unreadyStreak: 0,
    sessionId: '',
    preReady: false,
    sampling: false,
  };

  // ------------------------------------------------------------ 小工具
  function setStatus(text) { $('#camStatus').textContent = text; }
  function setMeta(text) { $('#camMetaPill').textContent = text; }
  function setTip(text) {
    const el = $('#camTip');
    if (!text) { el.hidden = true; el.textContent = ''; return; }
    el.hidden = false; el.textContent = text;
  }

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
  async function tuneCamera(track) {
    if (!track || !track.getCapabilities) return;
    let caps = {};
    try { caps = track.getCapabilities(); } catch (e) { return; }
    const adv = {};
    const pick = (list, vals) => Array.isArray(list) ? vals.find((v) => list.includes(v)) : null;
    const focus = pick(caps.focusMode, ['continuous', 'single-shot']);
    if (focus) adv.focusMode = focus;
    const exposure = pick(caps.exposureMode, ['continuous']);
    if (exposure) adv.exposureMode = exposure;
    const wb = pick(caps.whiteBalanceMode, ['continuous']);
    if (wb) adv.whiteBalanceMode = wb;
    if (!Object.keys(adv).length) return;
    try { await track.applyConstraints({ advanced: [adv] }); } catch (e) { /* 设备不支持则保持默认 */ }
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
  function roleLabel(role) {
    return ({ customer: '客户签收', driver: '司机签字', signature: '签名' })[role] || role;
  }

  // ------------------------------------------------------------ 设备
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
        o.textContent = String(d.label || '').trim() || ('摄像头 ' + (i + 1));
        sel.appendChild(o);
      });
      selectDevice(sel);
      S.devicesLoaded = true;
    } catch (e) { /* ignore */ }
  }

  function selectDevice(sel) {
    if (S.activeDevice && Array.from(sel.options).some((o) => o.value === S.activeDevice)) {
      sel.value = S.activeDevice;
    } else if (sel.options.length) {
      sel.selectedIndex = 0;
    }
  }

  // ------------------------------------------------------------ 摄像头控制
  function hidePlaceholder() { placeholder.hidden = true; }
  function showPlaceholder(html) {
    if (html) placeholder.innerHTML = html;
    placeholder.hidden = false;
  }

  function resetResult() {
    $('#camVerdict').textContent = '—';
    $('#camVerdict').className = 'cam-verdict';
    $('#camSub').textContent = '';
    $('#camReasons').innerHTML = '';
    $('#camProv').innerHTML = '';
    $('#camFlow').innerHTML = '';
    $('#camMetrics').innerHTML = '';
    setTip('');
    S.lastPayload = null;
    ov.innerHTML = '';
  }

  function stopCamera(clear = true) {
    S.running = false;
    if (S.stream) {
      S.stream.getTracks().forEach((t) => t.stop());
      S.stream = null;
    }
    $('#camZoomWrap').hidden = true;
    video.srcObject = null;
    $('.cam-stage').classList.remove('has-video');
    $('#camStop').disabled = true;
    $('#camStart').disabled = false;
    const lockBtn = $('#camLock');
    if (lockBtn) lockBtn.disabled = true;
    ov.innerHTML = '';
    S.lastPre = null;
    S.offlineShotAt = 0;
    S.hasFinal = false;
    S.unreadyStreak = 0;
    S.sessionId = '';
    S.preReady = false;
    S.sampling = false;
    S.lastPreAt = 0;
    S.lastRollAt = 0;
    $('#camGuide').textContent = '';
    $('#camGuide').className = 'cam-guide';
    setStatus('已停止');
    setMeta('未连接');
    if (clear) {
      resetResult();
      $('#camSub').textContent = '摄像头已停止';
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
    resetResult();
    $('#camStart').disabled = true;
    const videoC = { width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 } };
    if (deviceId) {
      videoC.deviceId = { exact: deviceId };
    } else {
      videoC.facingMode = { ideal: 'environment' };
    }
    try {
      S.stream = await navigator.mediaDevices.getUserMedia({ video: videoC, audio: false });
    } catch (err) {
      showPlaceholder('<strong>无法开启摄像头</strong><span>' + cameraErrorText(err) + '</span>');
      $('#camStart').disabled = false;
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
    await tuneCamera(track);
    hidePlaceholder();
    $('#camStart').disabled = true;
    $('#camStop').disabled = false;
    const lockBtn = $('#camLock');
    if (lockBtn) lockBtn.disabled = false;
    S.running = true;
    S.sessionId = newSessionId();
    S.preReady = false;
    S.sampling = false;
    S.lastPreAt = 0;
    S.lastRollAt = 0;
    setStatus('实时检测中');
    setMeta('实时 · 初始化');
    if (!S.devicesLoaded) await refreshDevices();
    selectDevice($('#camDevice'));
    $('#camVerdict').textContent = '—';
    $('#camVerdict').className = 'cam-verdict';
    $('#camSub').textContent = '等待连续滚动采样结果…';
    setTip('回单下半部分：请让客户签收、司机签字两个签名栏和防伪码同时完整入镜；保持对焦、避免反光，不要贴得过近。');
  }

  // ------------------------------------------------------------ 捕获与审核
  function sleep(ms) { return new Promise((resolve) => setTimeout(resolve, ms)); }

  async function postJson(url, fd) {
    const r = await fetch(url, { method: 'POST', body: fd });
    if (!r.ok) {
      const txt = await r.text().catch(() => '');
      throw new Error('HTTP ' + r.status + (txt ? ' ' + txt.slice(0, 120) : ''));
    }
    return r.json();
  }

  function newSessionId() {
    return crypto.randomUUID ? crypto.randomUUID()
      : 'cam_' + Date.now().toString(36) + '_' + Math.random().toString(36).slice(2, 10);
  }

  function captureBlob(maxSide, quality) {
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw || !vh) return Promise.resolve(null);
    const scale = Math.min(1, maxSide / Math.max(vw, vh));
    const c = document.createElement('canvas');
    c.width = Math.max(1, Math.round(vw * scale));
    c.height = Math.max(1, Math.round(vh * scale));
    c.getContext('2d').drawImage(video, 0, 0, c.width, c.height);
    return new Promise((resolve) => c.toBlob(resolve, 'image/jpeg', quality));
  }

  async function lockReference() {
    const btn = $('#camLock');
    if (!S.running || !btn) return;
    const p = S.lastPayload;
    const ms = p && p.multisign;
    if (!ms || !ms.enabled || !(ms.slots || []).length) {
      setTip('请先让画面识别出两个签收栏（出现橙色参考框），再点「锁定签收框」。');
      return;
    }
    if (S.locking) return;
    S.locking = true;
    btn.disabled = true;
    try {
      const blob = await captureBlob(1920, 0.95);
      if (!blob) throw new Error('无法获取当前画面');
      const fd = new FormData();
      fd.append('file', blob, 'camera_reference.jpg');
      await postJson('/api/camera/reference', fd);
      S.sessionId = newSessionId();
      S.hasFinal = false;
      S.sampling = false;
      S.preReady = false;
      S.unreadyStreak = 0;
      S.lastPre = null;
      resetResult();
      $('#camVerdict').textContent = '已锁定';
      $('#camVerdict').className = 'cam-verdict idle';
      $('#camSub').textContent = '已保存当前回单位置；之后移动回单，参考框会自动跟随。换版式不同的回单时重新锁定。';
      setTip('已锁定当前回单。现在可以移动、缩放或旋转回单，橙色参考框会跟着走。');
      setMeta('实时 · 已锁定回单');
    } catch (err) {
      setTip('锁定失败：' + (err && err.message ? err.message : String(err)));
    } finally {
      S.locking = false;
      btn.disabled = !S.running;
    }
  }

  function precheckHint() {
    const p = S.lastPre;
    const sig = p && p.signature;
    const im = p && p.image;
    if (!sig || !sig.box || !im || !im.width || !im.height) return '';
    const [x1, y1, x2, y2] = sig.box;
    const W = im.width, H = im.height;
    return [x1 / W, y1 / H, x2 / W, y2 / H].map((v) => Number(v).toFixed(4)).join(',');
  }

  function precheckGuideText(p) {
    const recs = (p.recommendations || []).filter((r) => r.code !== 'ready');
    const warn = recs.slice(0, 2).map((r) => r.text).join(' ');
    if (p.ready) return warn ? '预检就绪（提醒）：' + warn : '预检就绪：自动连续采样，始终取最新连续 3 帧综合判定';
    return warn ? '预检：' + warn : '预检：请调整取景';
  }

  function renderPrecheck(p) {
    S.lastPre = p;
    const guide = $('#camGuide');
    const ready = !!p.ready;
    guide.className = 'cam-guide' + (ready ? '' : ' warn');
    guide.textContent = precheckGuideText(p);
    if (!S.hasFinal && !S.sampling) setMeta(ready ? '实时 · 预检就绪' : '实时 · 预检引导');
    if (!S.hasFinal) renderPrecheckOverlay(p);
  }

  // 当前画面不再满足“可审核”条件时，上一次合格/不合格结论必须立即失效，
  // 否则用户把回单拿走/换成空白画面后，页面会长期停留在旧“合格”。
  function invalidateFinal() {
    if (!S.hasFinal && !S.sampling) return;
    S.hasFinal = false;
    S.sampling = false;
    S.unreadyStreak = 0;
    S.preReady = false;
    S.sessionId = newSessionId();  // 丢弃旧窗口，恢复就绪后从新的连续帧重新采样
    S.lastRollAt = 0;
    resetResult();
    $('#camVerdict').textContent = '未就绪';
    $('#camVerdict').className = 'cam-verdict idle';
    $('#camSub').textContent = '当前画面未就绪，上次审核结论已失效；请把回单下半部分（两个签名栏）和防伪码放入画面。';
    $('#camGuide').className = 'cam-guide warn';
    $('#camGuide').textContent = '当前画面未通过预检：旧结论已失效，等待回单下半部分/防伪码就绪。';
    setMeta('实时 · 等待画面');
  }

  function noteUnready() {
    S.unreadyStreak += 1;
    if ((S.hasFinal || S.sampling) && S.unreadyStreak >= 2) invalidateFinal();
  }

  function renderSampling(p) {
    if (!S.running) return;
    S.hasFinal = false;
    S.sampling = true;
    resetResult();
    $('#camVerdict').textContent = '采样中';
    $('#camVerdict').className = 'cam-verdict idle';
    $('#camSub').textContent = `滚动窗口：已采样 ${p.n_frames || 0}/${p.window || 3} 帧，满 3 帧后自动综合判定`;
    setMeta('实时 · 采样中');
  }

  function drawOverlay(W, H, items) {
    ov.innerHTML = '';
    for (const item of items) {
      const [x1, y1, x2, y2] = item.rect;
      const box = document.createElement('div');
      box.className = item.cls;
      box.style.left = (x1 / W * 100) + '%';
      box.style.top = (y1 / H * 100) + '%';
      box.style.width = ((x2 - x1) / W * 100) + '%';
      box.style.height = ((y2 - y1) / H * 100) + '%';
      ov.appendChild(box);
      const lab = document.createElement('div');
      lab.className = 'box-label';
      lab.textContent = item.label;
      lab.style.left = (x1 / W * 100) + '%';
      lab.style.top = (y1 / H * 100) + '%';
      ov.appendChild(lab);
    }
  }

  function renderPrecheckOverlay(p) {
    if (!p.image?.width || !p.image?.height) { ov.innerHTML = ''; return; }
    const qr = p.qr || {};
    const items = [];
    const regions = qr.bbox ? [qr.bbox] : (qr.regions || []);
    regions.slice(0, 2).forEach((rect) => items.push({
      cls: 'qr-box', rect, label: qr.decoded ? '防伪码' : '二维码区域（待确认）',
    }));
    (p.detections || []).forEach((d, i) => items.push({
      cls: i === 0 ? 'box' : 'box secondary', rect: d.box,
      label: '签名 ' + Number(d.score).toFixed(2),
    }));
    drawOverlay(p.image.width, p.image.height, items);
  }

  async function precheckOnce() {
    if (!S.running) return;
    const session = S.sessionId;
    try {
      const blob = await captureBlob(1600, 0.85);
      if (!blob) return;
      const fd = new FormData();
      fd.append('file', blob, 'precheck.jpg');
      const p = await postJson('/api/precheck', fd);
      if (!S.running || session !== S.sessionId) return;
      S.preReady = !!p.ready;
      if (p.ready) {
        S.unreadyStreak = 0;
      } else {
        noteUnready();
      }
      renderPrecheck(p);
    } catch (err) {
      if (!S.running || session !== S.sessionId) return;
      S.preReady = false;
      noteUnready();
      const guide = $('#camGuide');
      guide.className = 'cam-guide warn';
      if (!navigator.onLine || (err && err.name === 'TypeError')) {
        if ($('#camAutoShot').checked) {
          const now = Date.now();
          if (now - S.offlineShotAt >= OFFLINE_INTERVAL) {
            S.offlineShotAt = now;
            guide.textContent = '网络离线：高清帧正在加入离线队列（约每 8 秒一次），联网自动补传。';
            setMeta('实时 · 离线抓拍');
            await queueOfflineConsensus();
            return;
          }
          guide.textContent = '网络离线：离线队列保存中；恢复网络后自动补传。';
        } else {
          guide.textContent = '网络不可用：自动采样已关闭。';
        }
        setMeta('实时 · 离线');
      } else {
        guide.textContent = '预检失败：' + (err && err.message ? err.message : String(err));
      }
    }
  }

  async function captureFrames(count) {
    const frames = [];
    for (let i = 0; i < count; i++) {
      if (!S.running) break;
      const b = await captureBlob(1920, 0.90);
      if (b) frames.push(b);
      if (i < count - 1) await sleep(70);
    }
    return frames;
  }

  async function queueOfflineConsensus() {
    const frames = await captureFrames(3);
    if (!frames.length || !S.running || !window.SigQueue) return;
    try {
      await window.SigQueue.enqueue({
        kind: 'consensus',
        frames,
        options: { closeup: true, annotated: false, source: 'camera' },
      });
      if (window.SigQueue.refreshBadge) window.SigQueue.refreshBadge();
    } catch (e) { /* 队列失败保留在页面提示 */ }
  }

  // 单循环串行：预检/滚动帧不会并发，结果不会相互覆盖或乱序。
  async function rollingOnce() {
    if (!S.running || !S.preReady || !S.sessionId) return;
    const session = S.sessionId;
    try {
      const blob = await captureBlob(1920, 0.90);
      if (!blob || !S.running || session !== S.sessionId) return;
      const fd = new FormData();
      fd.append('file', blob, 'rolling.jpg');
      fd.append('session', session);
      fd.append('annotated', '0');
      fd.append('source', 'camera');
      const hint = precheckHint();
      if (hint) fd.append('hint', hint);
      const p = await postJson('/api/camera/frame', fd);
      if (!S.running || session !== S.sessionId) return;
      if (p.sampling) {
        renderSampling(p);
      } else {
        render(p);
      }
    } catch (err) {
      S.preReady = false;
    }
  }

  async function realtimeLoop() {
    while (true) {
      await sleep(120);
      if (!S.running || !$('#camAuto').checked) continue;
      if (Date.now() - S.lastPreAt >= PRECHECK_INTERVAL) {
        S.lastPreAt = Date.now();
        await precheckOnce();
        if (!S.running) continue;
      }
      if (!S.preReady || !S.sessionId || !$('#camAutoShot').checked || !navigator.onLine) continue;
      if (Date.now() - S.lastRollAt < ROLL_INTERVAL) continue;
      S.lastRollAt = Date.now();
      await rollingOnce();
    }
  }

  $('#camStart').addEventListener('click', () => startCamera($('#camDevice').value || ''));
  $('#camStop').addEventListener('click', () => stopCamera(true));
  const lockBtnTop = $('#camLock');
  if (lockBtnTop) lockBtnTop.addEventListener('click', lockReference);
  $('#camDevice').addEventListener('change', async () => {
    const id = $('#camDevice').value;
    if (S.running && id) await startCamera(id);
  });
  window.addEventListener('beforeunload', () => stopCamera(false));

  // ------------------------------------------------------------ 结果渲染
  function renderOverlay(p) {
    if (!p.image?.width || !p.image?.height) { ov.innerHTML = ''; return; }
    const items = [];
    if (p.provenance?.bbox) items.push({
      cls: 'qr-box', rect: p.provenance.bbox, label: '防伪码 ' + (p.provenance.status || ''),
    });
    const ms = p.multisign || {};
    if (ms.enabled) {
      // 双签：先画模板栏位，再画实际签名框，标签直接带客户/司机角色。
      (ms.slots || []).forEach((s) => {
        const role = s.role_label || s.role || '签名';
        if (s.rect) items.push({
          cls: 'slot-box', rect: s.rect,
          label: role + (s.signed ? '' : '（未签）'),
        });
        if (s.box) items.push({
          cls: 'box' + (s.position_ok === false ? ' secondary' : ''),
          rect: s.box,
          label: `${role} ${Number(s.det_score || 0).toFixed(2)}`,
        });
      });
      (ms.extras || []).forEach((e) => {
        if (e.box) items.push({ cls: 'box secondary', rect: e.box, label: '额外签名' });
      });
    } else {
      (p.detections || []).forEach((d, i) => items.push({
        cls: i === 0 ? 'box' : 'box secondary', rect: d.box,
        label: '签名 ' + Number(d.score).toFixed(2),
      }));
    }
    drawOverlay(p.image.width, p.image.height, items);
  }

  function render(p) {
    S.lastPayload = p;
    S.hasFinal = true;
    S.sampling = false;
    S.unreadyStreak = 0;
    const verdict = p.verdict || 'manual';
    const vd = $('#camVerdict');
    vd.textContent = p.verdict_text || verdict;
    vd.className = 'cam-verdict ' + verdict;
    setMeta('实时 · ' + (p.verdict_text || verdict));
    const cons = p.consensus || {};
    const multi = !!(cons.n_frames && cons.n_frames > 1);
    const ms = p.multisign || {};
    const dual = !!ms.enabled;
    $('#camSub').textContent = (dual ? '双签模式 · ' : '特写模式 · ') + '类别：' + (p.category || '—') +
      (p.category_detail ? ' · ' + p.category_detail : '') + ' · ' +
      (multi ? '最佳帧置信度（校准） ' : '检测置信度（校准） ') +
      (p.best_score != null ? Number(p.best_score).toFixed(2) : '—');

    $('#camReasons').innerHTML = '';
    const reasons = p.reasons_text || [];
    if (reasons.length) {
      reasons.forEach((r) => chip(r, p.verdict === 'manual' ? 'warn' : ''));
    } else {
      chip(dual
        ? '双签栏位 / 清晰度 / 完整性 / 防伪码 全部通过'
        : '清晰度 / 完整性 / 防伪码 全部通过（特写模式跳过位置）', 'ok');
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
      setTip('仍未识别到防伪码：请让签名栏和防伪码同时入镜，必要时再靠近一点、避免反光。');
    } else if (prov.status === 'invalid') {
      setTip('有防伪码，但验签或登记表校验失败：可能是伪造/被涂改的单据，请核实来源。');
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
        setTip('未检测到签名：请让签名栏和防伪码同时完整入镜，避免裁切。');
      } else if (dual && Array.from(reasonSet).some((r) => r.startsWith('missing_signature'))) {
        setTip('缺少必填签名栏：请让客户签收、司机签字两个签名栏都完整入镜；若回单本身缺签，将按不合格判定。');
      } else if (dual && Array.from(reasonSet).some((r) => r.startsWith('slot_mismatch'))) {
        setTip('签名偏离签名栏：请让两个签名都落在各自的签名栏内。');
      }
    }

    // 流水线
    const flow = $('#camFlow');
    flow.innerHTML = '';
    const dets = p.detections || [];
    row(flow, '签名检测', dets.length
      ? `${dets.length} 个框 · 最高分（校准） ${Number(p.best_score || 0).toFixed(2)}${p.model && p.model.enhanced ? ' · 图像增强' : ''}`
      : '未检测到签名',
      dets.length ? 'ok' : 'bad');
    if (dual) {
      row(flow, '双签模板', ms.template || '—', 'ok');
      for (const s of (ms.slots || [])) {
        const name = s.role_label || roleLabel(s.role);
        if (!s.signed) {
          row(flow, name, '未签' + (s.required ? '（必填）' : ''), s.required ? 'bad' : 'warn');
          continue;
        }
        const posOk = s.position_ok !== false;
        const qOk = s.clarity === 'pass' && s.completeness === 'pass';
        const qBad = s.clarity === 'fail' || s.completeness === 'fail';
        const cls = (!posOk || qBad) ? 'bad' : (qOk ? 'ok' : 'warn');
        row(flow, name,
          `位置${posOk ? '匹配' : '偏离'}(${Math.round(Number(s.overlap || 0) * 100)}%) · ` +
          `清晰度 ${STATUS_TEXT[s.clarity] || s.clarity || '—'} · ` +
          `完整性 ${STATUS_TEXT[s.completeness] || s.completeness || '—'}`,
          cls);
      }
      if ((ms.extras || []).length) {
        row(flow, '额外签名', ms.extras.map((e) => e.reason || e.kind || '额外').join('；'), 'bad');
      }
      if ((ms.missing_roles || []).length) {
        row(flow, '缺少必填栏', ms.missing_roles.map(roleLabel).join(' / '), 'bad');
      }
    } else {
      row(flow, '签名栏位置', '特写模式跳过', 'warn');
      const q = p.quality || {};
      row(flow, '清晰度', `${q.clarity || '—'} (${q.clarity_conf != null ? Number(q.clarity_conf).toFixed(2) : '—'})`,
        q.clarity === 'pass' ? 'ok' : (q.clarity === 'fail' ? 'bad' : 'warn'));
      row(flow, '完整性', `${q.completeness || '—'} (${q.completeness_conf != null ? Number(q.completeness_conf).toFixed(2) : '—'})`,
        q.completeness === 'pass' ? 'ok' : (q.completeness === 'fail' ? 'bad' : 'warn'));
    }

    // 指标
    const metrics = $('#camMetrics');
    metrics.innerHTML = '';
    if (cons.n_frames && cons.n_frames > 1) {
      const sigVotes = (cons.signature_votes || []).filter(Boolean).length;
      const msVotes = (cons.multisign_votes || []).filter(Boolean).length;
      const qrVotes = (cons.qr_valid_votes || []).filter(Boolean).length;
      const vc = cons.verdict_counts || {};
      const winLabel = (p.window && p.window.rolling) ? '最新连续 3 帧' : '多帧投票';
      row(metrics, winLabel,
        `${cons.n_frames} 帧 · 合格 ${vc.pass || 0} / 不合格 ${vc.reject || 0} / 待人工 ${vc.manual || 0}` +
        ` · ${cons.dual_mode ? '双签' : '签名'} ${cons.dual_mode ? msVotes : sigVotes}/${cons.n_frames}` +
        ` · 防伪有效 ${qrVotes}/${cons.n_frames}`,
        (cons.dual_mode ? cons.multisign_majority : cons.signature_majority) &&
        cons.qr_valid_any && cons.verdict_counts && (vc.reject || 0) === 0 ? 'ok' : 'warn');
      const details = cons.frame_details || [];
      if (details.length) {
        row(metrics, '逐帧状态', details.map((d) => {
          const vt = d.verdict_text || d.verdict || '—';
          const q = cons.dual_mode
            ? `双签 ${d.ms_signed != null ? d.ms_signed : 0}/${d.ms_required != null ? d.ms_required : 0}`
            : (d.signature ? '有签名' : '无签名');
          return `${vt} ${q} ${Number(d.score || 0).toFixed(2)}`;
        }).join(' · '));
      }
    }

    renderOverlay(p);
  }

  // ------------------------------------------------------------ 离线队列
  function bindQueue() {
    if (!window.SigQueue) return;
    window.SigQueue.onResult((item, payload) => {
      if (!payload || !item) return;
      if (item.kind !== 'audit' && item.kind !== 'consensus') return;
      try {
        if (payload.results) {
          const first = payload.results[0];
          if (!first) return;
            render(first);
          setMeta('实时 · 离线补传');
          setTip(`离线队列补传完成：共 ${payload.results.length} 页；可在首页批量队列查看全部。`);
        } else if (payload.verdict) {
            render(payload);
          setMeta('实时 · 离线补传完成');
          setTip('离线审核已完成。');
        }
      } catch (e) { /* 渲染失败不影响队列继续补传 */ }
    });
    window.SigQueue.onError((item, err) => {
      setTip('离线任务失败：' + (err && err.message ? err.message : String(err)));
    });
    window.SigQueue.start();
  }

  // ------------------------------------------------------------ 初始化
  bindQueue();
  realtimeLoop();
  if (navigator.mediaDevices && navigator.mediaDevices.enumerateDevices) {
    refreshDevices();
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus('不可用');
    showPlaceholder('<strong>当前环境无法使用摄像头</strong><span>请用 Chrome/Edge 打开 http://127.0.0.1:7860/camera（localhost 属于安全上下文）。</span>');
  }
})();
