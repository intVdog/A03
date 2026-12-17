(() => {
  'use strict';

  const $ = (sel, root = document) => root.querySelector(sel);
  const S = {
    samples: [],
    payload: null,
    batch: [],
    batchIndex: -1,
    showBoxes: true,
    showSlot: true,
    template: 'auto',
    source: 'phone',
    rectify: true,
    previewAnnotated: false,
  };

  const SOURCE_HINT = {
    phone: '手机拍照：上传照片即可；现场实时取景请点顶部「实时摄像头」',
    scanner: '扫描仪：上传扫描的 JPG/PDF；默认不做透视校正',
    overhead: '高拍仪：上传高拍仪导出的图片/PDF；默认自动裁边校正',
    pdf: '多页 PDF：选择 PDF 后会按页拆分，逐页审核',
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
    info_not_found: '数据库未找到该单号',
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

  // ------------------------------------------------------------ 视图切换（上传审核 / 实时摄像头）
  function isCameraPath() {
    return location.pathname === '/camera' || location.pathname === '/camera.html' || location.hash === '#camera';
  }

  function setView(view, push = false) {
    const cam = view === 'camera';
    const auditView = $('#auditView');
    const cameraView = $('#cameraView');
    if (!auditView || !cameraView) return;
    auditView.hidden = cam;
    cameraView.hidden = !cam;
    const link = $('#viewSwitchLink');
    if (link) {
      link.textContent = cam ? '返回审核' : '实时摄像头';
      link.href = cam ? '/' : '/camera';
      link.title = cam ? '返回上传审核' : '切换浏览器实时摄像头';
      link.classList.toggle('is-current', cam);
    }
    document.title = cam ? '实时摄像头检测 · 回单签名审核' : '回单签名审核 · 级联四层';
    document.body.dataset.view = view;
    if (!cam) {
      const stop = $('#camStop');
      if (stop && !stop.disabled) stop.click();
    }
    if (push) history.pushState({ view }, '', cam ? '/camera' : '/');
  }

  function bindViewSwitch() {
    const link = $('#viewSwitchLink');
    if (link) {
      link.addEventListener('click', (e) => {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
        e.preventDefault();
        const cameraView = $('#cameraView');
        setView(cameraView && !cameraView.hidden ? 'audit' : 'camera', true);
      });
    }
    window.addEventListener('popstate', () => setView(isCameraPath() ? 'camera' : 'audit', false));
  }

  // ------------------------------------------------------------ 模型信息
  async function loadHealth() {
    try {
      const r = await fetch('/api/health');
      const j = await r.json();
      $('#modelPill').textContent = `检测 ${j.detector} · 质量 ${j.grader}`;
      $('#modelPill').title = `SAHI: ${j.sahi}`;
    } catch (e) {
      $('#modelPill').textContent = '模型状态未知';
    }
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
      renderSamples();
    } catch (e) {
      $('#sampleGrid').textContent = '示例加载失败';
    }
  }

  function renderSamples() {
    const grid = $('#sampleGrid');
    grid.innerHTML = '';
    $('#sampleCount').textContent = S.samples.length ? `${S.samples.length} 张` : '';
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
    alignColumns();
  }

  async function auditSample(s) {
    S.previewAnnotated = false;
    setImage('/sample/' + encodeURIComponent(s.name), s.order_no || s.name);
    S.batch = [];
    S.batchIndex = -1;
    $('#batchCard').hidden = true;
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

  function isNetworkFailure(err) {
    return !navigator.onLine || !err || err.name === 'TypeError' ||
      /failed to fetch|networkerror|load failed/i.test(String(err.message || err));
  }

  async function postFile(file) {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('template', S.template);
    fd.append('rectify', S.rectify ? '1' : '0');
    fd.append('source', S.source);
    const res = await fetch('/api/audit', { method: 'POST', body: fd });
    const p = await res.json();
    if (!res.ok || p.error) throw new Error(p.error || `HTTP ${res.status}`);
    return p;
  }

  async function runAudit(body) {
    showLoading(true);
    try {
      const p = body.sample
        ? await postJson({ template: S.template, ...body })
        : await postFile(body.file);
      renderPayload(p);
    } catch (e) {
      if (body.file && isNetworkFailure(e) && window.SigQueue) {
        try {
          await window.SigQueue.enqueue({
            kind: 'job',
            files: [body.file],
            options: {
              template: S.template, rectify: S.rectify, annotated: false,
              source: S.source,
            },
          });
          showLoading(false);
          S.batch = [];
          S.batchIndex = -1;
          $('#batchCard').hidden = true;
          toast('网络不可用：已保存到离线队列，联网后自动补传');
          return;
        } catch (qerr) { /* 队列也不可用时继续报原错误 */ }
      }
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

  function pct(v) { return (Math.max(0, Math.min(1, Number(v) || 0)) * 100).toFixed(1); }

  function renderPayload(p) {
    S.payload = p;
    showLoading(false);
    document.body.dataset.verdict = p.verdict;
    if (!p.image) return;
    $('#fileDims').textContent = `${p.image.width} × ${p.image.height}`;
    $('#fileName').textContent = p.order_no || '未识别单号';

    $('#verdictIcon').innerHTML = icon(p.verdict);
    $('#verdictTitle').textContent = p.verdict_text || p.verdict;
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

    renderFlow(p);
    renderInfoCard(p);
    renderInfoMatch(p);
    renderMetricsHover(p);
    renderOverlay();
    $('#zoomBtn').disabled = !p.annotated;
    $('#downloadBtn').disabled = !p.annotated;
  }

  function renderWaiting() {
    document.body.dataset.verdict = 'idle';
    $('#verdictIcon').innerHTML = icon('idle');
    $('#verdictTitle').textContent = '等待审核';
    $('#verdictMs').textContent = '';
    $('#reasonChips').innerHTML = '';
    const list = $('#flowList');
    list.innerHTML = '';
    ['防伪来源', '签名检测', '签名栏位置', '质量分级', '信息比对'].forEach((title, i) => {
      list.appendChild(flowItem(i + 1, title, 'idle', '', null));
    });
    renderInfoCard(null);
    renderInfoMatch(null);
    renderMetricsHover(null);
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
    if (info.status === 'mismatch' || info.status === 'not_found') return 'fail';
    return 'manual';
  }

  function infoTip(info) {
    if (!info || !info.status) return '';
    if (info.status === 'disabled') return '信息比对未启用';
    if (info.status === 'not_found') return '数据库未找到该单号';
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
        return `${f.label}不一致：识别 ${f.recognized || '—'} / 库 ${f.database || '—'}`;
      }
      return bad.length ? bad.map((f) => f.label).join('、') + '不一致' : (info.summary || '信息不一致');
    }
    return info.summary || '';
  }

  function renderInfoMatch(p) {
    const hint = $('#compareHint');
    const summary = $('#compareSummary');
    const list = $('#compareList');
    if (!hint || !summary || !list) return;
    list.innerHTML = '';
    list.hidden = true;
    const info = (p && p.info_match) || {};
    if (!p || !info.status) {
      hint.textContent = '等待审核';
      summary.textContent = '审核后在此显示物流信息比对结果';
      return;
    }
    const status = info.status;
    const statusText = {
      match: '一致', mismatch: '不一致', partial: '部分无法比对',
      not_found: '未找到单号', no_order_no: '未识别到单号',
      db_error: '数据库错误', disabled: '未启用',
    }[status] || status;
    const backend = info.backend === 'mysql' ? 'MySQL' : '本地物流库';
    hint.textContent = `${backend} · ${statusText}`;
    summary.textContent = info.summary || (status === 'disabled' ? '信息比对未启用' : info.reason || '');

    const fields = Array.isArray(info.fields) ? info.fields : [];
    if (!fields.length) return;
    fields.forEach((field) => {
      const row = document.createElement('div');
      row.className = 'cmp-row';
      const head = document.createElement('div');
      head.className = 'cmp-head';
      const label = document.createElement('span');
      label.className = 'cmp-label';
      label.textContent = field.label || field.key || '';
      const state = document.createElement('span');
      const fstatus = field.status || 'ignored';
      const stateInfo = {
        match: ['一致', 'pass'],
        mismatch: ['不一致', 'fail'],
        unverified: ['无法比对', 'manual'],
        ignored: ['库中无值', ''],
      }[fstatus] || [fstatus, ''];
      state.className = 'sign-state ' + stateInfo[1];
      state.textContent = stateInfo[0];
      head.append(label, state);
      const vals = document.createElement('div');
      vals.className = 'cmp-vals';
      const recognized = document.createElement('div');
      recognized.className = 'cmp-val';
      const rLabel = document.createElement('span'); rLabel.textContent = '识别';
      const rValue = document.createElement('strong');
      rValue.textContent = String(field.recognized || '').trim() || '未识别';
      recognized.append(rLabel, rValue);
      const database = document.createElement('div');
      database.className = 'cmp-val';
      const dLabel = document.createElement('span'); dLabel.textContent = '物流库';
      const dValue = document.createElement('strong');
      dValue.textContent = String(field.database || '').trim() || '库中无值';
      database.append(dLabel, dValue);
      vals.append(recognized, database);
      row.append(head, vals);
      list.appendChild(row);
    });
    list.hidden = false;
  }

  function renderInfoCard(p) {
    const time = $('#infoTime');
    const company = $('#infoCompany');
    const orderNo = $('#infoOrderNo');
    const customer = $('#infoCustomer');
    const customerState = $('#infoCustomerState');
    if (!time || !company || !orderNo || !customer) return;

    const setState = (el, text) => {
      el.textContent = text;
      el.className = 'sign-state ' + outcomeClass(text);
    };
    if (!p) {
      time.textContent = '—';
      company.textContent = '—';
      orderNo.textContent = '—';
      customer.textContent = '—';
      setState(customerState, '—');
      return;
    }

    time.textContent = p.order_time || '—';
    company.textContent = p.company || '—';
    orderNo.textContent = p.order_no || '—';
    company.title = company.textContent;
    orderNo.title = orderNo.textContent;

    const ms = p.multisign || {};
    let customerName = (p.sign_text && p.sign_text.customer) || '未识别';
    let customerLabel = '—';
    if (ms.enabled) {
      const c = (ms.slots || []).find((s) => s.role === 'customer');
      customerLabel = c ? slotOutcome(c) : '—';
      if (c && c.text) customerName = c.text;
      if (!c || !c.signed) customerName = '—';
    } else {
      const q = p.quality || {};
      customerLabel = (p.detections || []).length ? outcomeLabel(q.clarity, q.completeness) : '未签';
      if (!p.detections || !p.detections.length) customerName = '未检测到签名';
    }
    customer.textContent = customerName;
    customer.title = customerName;
    setState(customerState, customerLabel);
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

  function renderBatchSummary() {
    const box = $('#batchSummary');
    const legend = $('#batchLegend');
    const done = S.batch.filter((b) => b.status === 'pass' || b.status === 'reject' || b.status === 'manual');
    if (!done.length) { box.hidden = true; legend.innerHTML = ''; return; }
    box.hidden = false;
    const counts = { pass: 0, reject: 0, manual: 0 };
    done.forEach((b) => { counts[b.status] += 1; });
    box.innerHTML = '';
    ['pass', 'reject', 'manual'].forEach((k) => {
      if (!counts[k]) return;
      const seg = document.createElement('i');
      seg.className = 's-' + k;
      seg.style.width = (counts[k] / done.length * 100) + '%';
      seg.title = `${batchBadge(k)} ${counts[k]}`;
      box.appendChild(seg);
    });
    legend.innerHTML = '';
    const items = [['pass', '合格'], ['reject', '不合格'], ['manual', '转人工']];
    items.forEach(([k, label]) => {
      const span = document.createElement('span');
      span.className = 'lg-' + k;
      span.innerHTML = `${label} <b>${counts[k]}</b>`;
      legend.appendChild(span);
    });
  }

  function renderBatch() {
    const list = $('#batchList');
    list.innerHTML = '';
    $('#batchHint').textContent = `${S.batch.length} 张`;
    renderBatchSummary();
    S.batch.forEach((item, i) => {
      const row = document.createElement('div');
      row.className = 'batch-item' + (i === S.batchIndex ? ' is-active' : '');
      const name = document.createElement('span');
      name.className = 'b-name';
      const fallback = item.status === 'error' ? '识别失败'
        : (item.status === 'idle' ? '待识别' : (item.payload ? '未识别单号' : '识别中…'));
      name.textContent = item.order_no || fallback;
      name.title = name.textContent;
      const b = document.createElement('span');
      b.className = 'badge ' + badgeClass(item.status);
      b.textContent = batchBadge(item.status);
      row.append(name, b);
      row.addEventListener('click', () => {
        if (!item.payload) return;
        S.batchIndex = i;
        S.previewAnnotated = !!item.annotatedPreview;
        setImage(item.url, item.order_no || item.name || '识别中…');
        renderPayload(item.payload);
        renderBatch();
      });
      list.appendChild(row);
    });
  }

  async function handleFiles(fileList) {
    const files = Array.from(fileList).filter((f) =>
      (f.type && f.type.startsWith('image/')) || isPdfName(f.name) ||
      /\.(jpe?g|png|bmp|webp|tiff?)$/i.test(f.name));
    if (!files.length) { toast('请选择图片或 PDF 文件'); return; }

    if (files.length === 1 && !isPdfName(files[0].name)) {
      const f = files[0];
      S.batch = [];
      S.batchIndex = -1;
      $('#batchCard').hidden = true;
      S.previewAnnotated = false;
      setImage(URL.createObjectURL(f), f.name);
      await runAudit({ file: f });
      return;
    }

    const anyPdf = files.some((f) => isPdfName(f.name));
    S.batch = files.map((f) => ({
      file: f,
      name: f.name,
      url: isPdfName(f.name) ? '' : URL.createObjectURL(f),
      status: 'idle',
      payload: null,
      order_no: '',
      annotatedPreview: false,
    }));
    S.batchIndex = -1;
    $('#batchCard').hidden = false;
    renderBatch();
    if (!window.SigQueue) {
      toast('此浏览器不支持离线队列，无法启动批处理');
      S.batch.forEach((b) => { b.status = 'error'; });
      renderBatch();
      return;
    }
    try {
      await window.SigQueue.enqueue({
        kind: 'job',
        files,
        options: {
          template: S.template,
          rectify: S.rectify,
          // 图片批次用原始图做预览，不需要 annotated；含 PDF 时按页生成标注预览
          annotated: anyPdf,
          source: S.source,
        },
      });
      toast(navigator.onLine ? '已提交后台批处理，完成后自动显示结果'
        : '网络不可用：已保存到离线队列，联网后自动补传');
    } catch (e) {
      S.batch.forEach((b) => { b.status = 'error'; });
      renderBatch();
      toast('提交批处理失败：' + e.message);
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
          // 摄像头/单张离线任务
          const files = item.files || [];
          const f = files[0];
          const url = f && !isPdfName(f.name) && f.blob ? URL.createObjectURL(f.blob) : (payload.annotated || '');
          S.previewAnnotated = false;
          S.batch = [];
          S.batchIndex = -1;
          $('#batchCard').hidden = true;
          if (url) setImage(url, payload.image && payload.image.name ? payload.image.name : 'upload');
          renderPayload(payload);
          toast('离线队列补传完成');
        }
      } catch (e) {
        toast('离线结果渲染失败：' + e.message);
      }
    });
    window.SigQueue.onError((item, err) => {
      toast('离线任务失败：' + (err.message || err));
    });
    window.addEventListener('sigqueue:progress', (e) => {
      const d = e.detail || {};
      if (S.batch.some((b) => b.status === 'idle' || b.status === 'running') && d.total) {
        $('#batchHint').textContent = d.status === 'running'
          ? `后台处理中 ${d.processed}/${d.total}` : '后台排队中';
      }
    });
    window.SigQueue.start();
  }

  function applyQueuedJob(item, state) {
    const results = state.results || [];
    if (!results.length) {
      toast('离线任务没有返回结果');
      return;
    }
    const files = item.files || [];
    const urls = new Map();
    for (const f of files) {
      if (f && f.blob && !isPdfName(f.name)) urls.set(f.name, URL.createObjectURL(f.blob));
    }
    const items = results.map((p) => {
      const name = (p.image && p.image.name) || '回单';
      const raw = urls.get(name);
      if (!raw) p._previewAnnotated = true;
      return {
        name,
        url: raw || p.annotated || '',
        payload: p,
        status: p.verdict || 'manual',
        annotatedPreview: !raw,
      };
    });
    const single = items.length === 1 && files.length === 1;
    if (single) {
      S.batch = [];
      S.batchIndex = -1;
      $('#batchCard').hidden = true;
      S.previewAnnotated = items[0].annotatedPreview;
      if (items[0].url) setImage(items[0].url, items[0].name);
      renderPayload(items[0].payload);
      toast('离线队列补传完成');
      return;
    }
    S.batch = items;
    S.batchIndex = 0;
    $('#batchCard').hidden = false;
    renderBatch();
    const first = S.batch[0];
    if (first) {
      S.previewAnnotated = !!first.annotatedPreview;
      if (first.url) setImage(first.url, first.name);
      renderPayload(first.payload);
    }
    toast(`离线队列补传完成：${items.length} 页`);
  }

  function bind() {
    $('#themeBtn').addEventListener('click', toggleTheme);

    const sourceSel = $('#sourceSel');
    if (sourceSel) {
      S.source = sourceSel.value || 'phone';
      const applySource = () => {
        S.source = sourceSel.value || 'phone';
        const auto = S.source === 'phone' || S.source === 'overhead';
        const rect = $('#autoRectify');
        if (rect) rect.checked = auto;
        S.rectify = !!auto;
        const hint = $('#sourceHint');
        if (hint) hint.textContent = SOURCE_HINT[S.source] || '';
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
    const dropzone = $('#dropzone');
    fileInput.addEventListener('change', () => {
      if (fileInput.files.length) handleFiles(fileInput.files);
      fileInput.value = '';
    });

    ['dragenter', 'dragover'].forEach((ev) => dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add('dragover');
    }));
    ['dragleave', 'drop'].forEach((ev) => dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove('dragover');
    }));
    dropzone.addEventListener('drop', (e) => {
      if (e.dataTransfer && e.dataTransfer.files.length) handleFiles(e.dataTransfer.files);
    });

    $('#toggleBoxes').addEventListener('click', (e) => {
      S.showBoxes = !S.showBoxes;
      e.currentTarget.classList.toggle('is-active', S.showBoxes);
      renderOverlay();
    });
    $('#toggleSlot').addEventListener('click', (e) => {
      S.showSlot = !S.showSlot;
      e.currentTarget.classList.toggle('is-active', S.showSlot);
      renderOverlay();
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
  }

  async function boot() {
    // ?still=1 关闭所有动效（用于截图/录屏，避免抓到过渡中间态）
    if (new URLSearchParams(location.search).has('still')) document.documentElement.classList.add('still');
    initTheme();
    setView(isCameraPath() ? 'camera' : 'audit', false);
    bind();
    bindViewSwitch();
    bindQueue();
    loadHealth();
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
