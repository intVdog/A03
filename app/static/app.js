/* ============================================================
   回单签名审核 · 前端逻辑（零依赖，原生 JS）
   ============================================================ */
(() => {
  'use strict';

  const $ = (sel, root = document) => root.querySelector(sel);
  const S = {
    samples: [],
    payload: null,
    imageUrl: null,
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
    reject: '不合格', manual: '转人工',
  };

  // ------------------------------------------------------------ 工具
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
    if (kind === 'fail') return `<svg ${base}><path d="M6 6l12 12M18 6 6 18"/></svg>`;
    if (kind === 'manual') return `<svg ${base}><path d="M12 8.5v5"/><circle cx="12" cy="17" r=".6" fill="currentColor"/><path d="M10.3 3.9 2.7 17.2A1.6 1.6 0 0 0 4.1 19.6h15.8a1.6 1.6 0 0 0 1.4-2.4L13.7 3.9a2 2 0 0 0-3.4 0Z"/></svg>`;
    return `<svg ${base}><circle cx="12" cy="12" r="8"/></svg>`;
  }

  // ------------------------------------------------------------ 主题
  function initTheme() {
    const qp = new URLSearchParams(location.search).get('theme');
    let stored = null;
    try { stored = localStorage.getItem('sigaudit.theme'); } catch (e) { /* 忽略 */ }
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
      const labels = {
        auto: '模板：自动', default: '模板：default',
        standard_bottom_dual: '模板：标准版双签（客户+司机）',
        wide_table_dual: '模板：宽表双签（客户+司机）',
        compact_dual: '模板：紧凑版双签（客户+司机）',
        dual_sign: '模板：双人签收',
        print_a4: '模板：A4打印单（客户签收）',
        print_a4_dual: '模板：A4打印双签（客户+司机）',
      };
      (j.templates || ['auto']).forEach((t) => {
        const o = document.createElement('option');
        o.value = t;
        o.textContent = labels[t] || ('模板：' + t);
        sel.appendChild(o);
      });
      sel.value = 'auto';
      S.template = 'auto';
      sel.addEventListener('change', () => { S.template = sel.value; });
    } catch (e) { /* 模板接口不可用时保持 auto */ }
  }

  // ------------------------------------------------------------ 示例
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
    $('#sampleCount').textContent = S.samples.length ? `${S.samples.length} 张 · 含真值` : '';
    for (const s of S.samples) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sample-chip';
      const cls = s.gt && s.gt.verdict === 'pass' ? 'pass' : 'fail';
      const name = document.createElement('span');
      name.className = 's-name';
      name.textContent = s.name;
      name.title = s.name;
      const tag = document.createElement('span');
      tag.className = 's-tag ' + cls;
      tag.textContent = (s.gt && s.gt.label) || '样本';
      btn.append(name, tag);
      btn.addEventListener('click', () => auditSample(s));
      grid.appendChild(btn);
    }
  }

  async function auditSample(s) {
    S.previewAnnotated = false;
    setImage('/sample/' + encodeURIComponent(s.name), s.name);
    S.batch = [];
    S.batchIndex = -1;
    $('#batchCard').hidden = true;
    await runAudit({ sample: s.name }, s.gt);
  }

  // ------------------------------------------------------------ 推理请求
  function showLoading(on) {
    $('#loadingMask').hidden = !on;
  }

  async function postJson(body) {
    const res = await fetch('/api/audit', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const p = await res.json();
    if (!res.ok || p.error) throw new Error(p.error || `HTTP ${res.status}`);
    return p;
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

  async function runAudit(body, fallbackGt) {
    showLoading(true);
    try {
      const p = body.sample
        ? await postJson(Object.assign({ template: S.template }, body))
        : await postFile(body.file);
      if (fallbackGt && !p.gt) p.gt = fallbackGt;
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

  // ------------------------------------------------------------ 图像
  function setImage(url, name) {
    const img = $('#viewImg');
    S.imageUrl = url;
    img.onload = () => {
      $('#canvasWrap').hidden = false;
      $('#emptyState').hidden = true;
      $('#fileDims').textContent = `${img.naturalWidth} × ${img.naturalHeight}`;
      renderOverlay();
    };
    img.src = url;
    $('#fileName').textContent = name || '未命名';
    $('#emptyState').hidden = true;
    $('#canvasWrap').hidden = true;
  }

  // ------------------------------------------------------------ 结果渲染
  function pct(v) { return (Math.max(0, Math.min(1, Number(v) || 0)) * 100).toFixed(1); }

  function renderPayload(p) {
    S.payload = p;
    showLoading(false);
    document.body.dataset.verdict = p.verdict;
    if (!p.image) return;
    $('#fileDims').textContent = `${p.image.width} × ${p.image.height}`;
    if (p.image.name) $('#fileName').textContent = p.image.name;

    // ---- 结论
    $('#resultEmpty').hidden = true;
    $('#resultBody').hidden = false;
    $('#verdictIcon').innerHTML = icon(p.verdict);
    $('#verdictTitle').textContent = p.verdict_text || p.verdict;
    $('#verdictSub').textContent = verdictSub(p);
    $('#verdictMs').textContent = `${Number(p.total_ms || 0).toFixed(0)} ms`;

    const chips = $('#reasonChips');
    chips.innerHTML = '';
    const reasons = p.reasons_text && p.reasons_text.length ? p.reasons_text : [];
    if (!reasons.length) {
      const c = document.createElement('span');
      c.className = 'reason-chip ok';
      c.textContent = '全部检查通过';
      chips.appendChild(c);
    } else {
      for (const t of reasons) {
        const c = document.createElement('span');
        c.className = 'reason-chip' + (p.verdict === 'manual' ? ' manual' : '');
        c.textContent = t;
        chips.appendChild(c);
      }
    }

    renderGt(p);
    renderFlow(p);
    renderQuality(p);
    renderMultisign(p);
    renderMetrics(p);
    renderInfoCard(p);
    renderJson(p);
    renderOverlay();
    for (const id of ['#flowCard', '#qualityCard', '#metricsCard', '#infoCard', '#jsonCard']) $(id).hidden = false;
    $('#zoomBtn').disabled = !p.annotated;
    $('#downloadBtn').disabled = !p.annotated;
  }

  function verdictSub(p) {
    const bits = [];
    if (p.category) bits.push(`类别 ${p.category}${p.category_detail ? ' · ' + p.category_detail : ''}`);
    if (p.best_score != null) bits.push(`检测置信度（校准） ${Number(p.best_score).toFixed(2)}`);
    bits.push(`${(p.detections || []).length} 个签名框`);
    bits.push(`总耗时 ${Number(p.total_ms || 0).toFixed(0)} ms`);
    return bits.join(' · ');
  }

  function renderGt(p) {
    const row = $('#gtRow');
    if (!p.gt) { row.hidden = true; return; }
    row.hidden = false;
    row.innerHTML = '';
    const left = document.createElement('span');
    left.textContent = `真值：${p.gt.label || p.gt.verdict}`;
    const right = document.createElement('span');
    const match = p.gt.verdict === p.verdict;
    right.className = 'gt-badge ' + (match ? 'match' : 'mismatch');
    right.textContent = match ? '✓ 与预测一致' : `✗ 预测为「${p.verdict_text || p.verdict}」`;
    row.append(left, right);
  }

  function flowItem(idx, title, status, desc, ms) {
    const li = document.createElement('li');
    li.className = 'is-' + status;
    const dot = document.createElement('span');
    dot.className = 'flow-dot';
    dot.textContent = String(idx);
    const main = document.createElement('div');
    main.className = 'flow-main';
    const t = document.createElement('div');
    t.className = 'flow-title';
    t.textContent = title;
    const tag = document.createElement('span');
    tag.className = 'badge ' + (status === 'pass' ? 'pass' : status === 'fail' ? 'fail' : status === 'uncertain' ? 'manual' : 'idle');
    tag.textContent = STATUS_TEXT[status] || status;
    t.appendChild(tag);
    const d = document.createElement('div');
    d.className = 'flow-desc';
    d.textContent = desc;
    main.append(t, d);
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

    // 阶段0：防伪来源（启用时才有）
    const prov = p.provenance || { status: 'skipped' };
    if (prov.status && prov.status !== 'skipped') {
      const pst = prov.status === 'valid' ? 'pass' : 'fail';
      const pdesc = prov.status === 'valid'
        ? `订单 ${prov.order_id || '—'} · 验签通过`
        : (prov.reason || (prov.status === 'missing' ? '未检测到防伪码（疑似伪造/AI 生成）' : '防伪码无效'));
      list.appendChild(flowItem(next(), '防伪来源', pst, pdesc, null));
    }

    // 阶段1
    const detStatus = dets.length ? 'pass' : 'fail';
    list.appendChild(flowItem(next(), '签名检测', detStatus,
      dets.length
        ? `${dets.length} 个框 · 最高（校准） ${Number(p.best_score || 0).toFixed(2)} · ${p.model && p.model.sliced ? 'SAHI 切片' : '整图推理'}${p.model && p.model.enhanced ? ' · 图像增强' : ''}`
        : '未检测到签名',
      t.detect));

    // 阶段2：单签才显示独立位置校验；双签由"多方会签"内部按栏位匹配，
    // 不再走/显示签名栏位置阶段。
    if (!(p.multisign && p.multisign.enabled)) {
      const posStatus = slot.status === 'pass' ? 'pass' : slot.status === 'skipped' ? 'skipped' : 'fail';
      const methodText = slot.method === 'layout' ? '版面分析' : slot.method === 'template' ? '模板规则' : '未启用';
      list.appendChild(flowItem(next(), '签名栏位置', posStatus,
        `${methodText}${slot.template ? ' · 模板 ' + slot.template : ''} · 重叠 ${(Number(slot.overlap || 0) * 100).toFixed(0)}%${slot.reason ? ' · ' + slot.reason : ''}`,
        t.position));
    }

    // 阶段2.5：多方会签（显式选择多栏模板时）
    if (p.multisign && p.multisign.enabled) {
      const ms = p.multisign;
      let mStatus = 'pass';
      if ((ms.missing_roles && ms.missing_roles.length) ||
          (ms.slot_mismatch_roles && ms.slot_mismatch_roles.length) ||
          (ms.quality_fail_roles && ms.quality_fail_roles.length)) mStatus = 'fail';
      else if (ms.quality_uncertain_roles && ms.quality_uncertain_roles.length) mStatus = 'manual';
      const desc = (ms.slots || []).map((s) => {
        const state = s.signed ? '已签' : '未签';
        return `${s.role_label || s.role}：${state}`;
      }).join(' · ')
        + ((ms.missing_roles || []).length ? ` · 缺少必填栏：${ms.missing_roles.map(roleLabel).join('/')}` : '')
        + ((ms.slot_mismatch_roles || []).length ? ` · 签名偏离栏位：${ms.slot_mismatch_roles.map(roleLabel).join('/')}` : '');
      list.appendChild(flowItem(next(), '多方会签', mStatus, desc, null));
    }

    // 阶段3
    let qStatus = 'pass';
    if (q.clarity === 'fail' || q.completeness === 'fail') qStatus = 'fail';
    else if (q.clarity === 'uncertain' || q.completeness === 'uncertain') qStatus = 'uncertain';
    else if (q.clarity === 'skipped') qStatus = 'skipped';
    list.appendChild(flowItem(next(), '质量分级', qStatus,
      `清晰度 ${STATUS_TEXT[q.clarity] || q.clarity || '—'} · 完整性 ${STATUS_TEXT[q.completeness] || q.completeness || '—'} · ${q.grader || ''}`,
      t.quality));

    // 信息比对
    if (p.info_match && p.info_match.status) {
      list.appendChild(flowItem(next(), '信息比对', infoStatus(p.info_match),
        infoTip(p.info_match), p.info_match.elapsed_ms));
    }

    // 阶段4
    list.appendChild(flowItem(next(), '审核决策', p.verdict === 'pass' ? 'pass' : p.verdict === 'reject' ? 'fail' : 'manual',
      (p.reasons_text && p.reasons_text.length) ? p.reasons_text.join('；') : '位置 ∧ 清晰度 ∧ 完整性 全部通过',
      t.total != null ? t.total : p.total_ms));

    // 可选：大模型复核建议
    if (p.llm && p.llm.status === 'ok' && p.llm.verdict) {
      const lv = p.llm.verdict === 'pass' ? 'pass' : p.llm.verdict === 'reject' ? 'fail' : 'manual';
      list.appendChild(flowItem(next(), '大模型复核', lv, p.llm.reason || '', p.llm.elapsed_ms || null));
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

  function roleLabel(role) {
    return ({ customer: '客户签收', driver: '司机签字', signature: '签名' })[role] || role;
  }

  function qualityOutcome(q) {
    if (!q || q.clarity === 'skipped') return '—';
    if (q.clarity === 'fail' || q.completeness === 'fail') return '不合格';
    if (q.clarity === 'uncertain' || q.completeness === 'uncertain') return '待人工';
    return '合格';
  }

  function slotOutcome(s) {
    if (!s || !s.signed) return '未签';
    if (s.position_ok === false) return '不合格';
    return qualityOutcome({ clarity: s.clarity, completeness: s.completeness });
  }

  function outcomeClass(text) {
    if (text === '合格' || text === '通过') return 'pass';
    if (text === '不合格' || text === '未签') return 'fail';
    if (text === '待人工') return 'manual';
    return '';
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

  function renderInfoCard(p) {
    const time = $('#infoTime');
    const company = $('#infoCompany');
    const orderNo = $('#infoOrderNo');
    const driver = $('#infoDriver');
    const customer = $('#infoCustomer');
    const driverState = $('#infoDriverState');
    const customerState = $('#infoCustomerState');
    const hint = $('#infoHint');
    if (!time || !company || !orderNo || !driver || !customer) return;

    const setState = (el, text) => {
      el.textContent = text;
      el.className = 'sign-state ' + outcomeClass(text);
    };
    if (!p) {
      time.textContent = '—';
      company.textContent = '—';
      orderNo.textContent = '—';
      driver.textContent = '—';
      customer.textContent = '—';
      setState(driverState, '—');
      setState(customerState, '—');
      if (hint) hint.textContent = '';
      return;
    }

    time.textContent = p.order_time || '—';
    company.textContent = p.company || '—';
    orderNo.textContent = p.order_no || '—';
    company.title = company.textContent;
    orderNo.title = orderNo.textContent;
    if (hint) hint.textContent = infoTip(p.info_match || {});

    const ms = p.multisign || {};
    let customerName = (p.sign_text && p.sign_text.customer) || '未识别';
    let driverName = (p.sign_text && p.sign_text.driver) || '未识别';
    let customerLabel = '—';
    let driverLabel = '—';
    if (ms.enabled) {
      const c = (ms.slots || []).find((s) => s.role === 'customer');
      const d = (ms.slots || []).find((s) => s.role === 'driver');
      customerLabel = c ? slotOutcome(c) : '—';
      driverLabel = d ? slotOutcome(d) : '—';
      if (c && c.text) customerName = c.text;
      if (d && d.text) driverName = d.text;
      if (!d || !d.signed) driverName = '—';
    } else {
      const q = p.quality || {};
      customerLabel = (p.detections || []).length ? qualityOutcome(q) : '未签';
      driverName = '—';
      if (!p.detections || !p.detections.length) customerName = '未检测到签名';
    }
    driver.textContent = driverName;
    customer.textContent = customerName;
    driver.title = driverName;
    customer.title = customerName;
    setState(driverState, driverLabel);
    setState(customerState, customerLabel);
  }

  function renderMultisign(p) {
    const ms = p.multisign || {};
    const card = $('#multisignCard');
    if (!card) return;
    if (!ms.enabled) {
      card.hidden = true;
      return;
    }
    card.hidden = false;
    $('#multisignHint').textContent = ms.template ? ('模板 ' + ms.template) : '';
    const box = $('#multisignList');
    box.innerHTML = '';
    for (const s of (ms.slots || [])) {
      const item = document.createElement('div');
      item.className = 'q-item';
      const head = document.createElement('div');
      head.className = 'q-head';
      const name = document.createElement('span');
      name.className = 'q-name';
      name.textContent = `${s.role_label || roleLabel(s.role)}${s.required ? '（必填）' : ''}`;
      const val = document.createElement('span');
      val.className = 'q-val';
      if (!s.signed) {
        val.textContent = '未签';
      } else {
        const qState = (s.clarity === 'fail' || s.completeness === 'fail')
          ? '不合格'
          : (s.clarity === 'uncertain' || s.completeness === 'uncertain' ? '待人工' : '合格');
        const matchState = (s.position_ok === false) ? `不匹配(重叠 ${pct(s.overlap)}%)` : `匹配(重叠 ${pct(s.overlap)}%)`;
        val.textContent = `已签 · ${matchState} · 质量${qState} · 清晰度 ${STATUS_TEXT[s.clarity] || s.clarity} / 完整性 ${STATUS_TEXT[s.completeness] || s.completeness}`;
      }
      head.append(name, val);
      item.appendChild(head);
      if (s.signed) {
        const bar = document.createElement('div');
        bar.className = 'bar ' + (s.clarity === 'fail' || s.completeness === 'fail' ? 'fail' : 'pass');
        const fill = document.createElement('i');
        fill.style.width = pct(Math.min(Number(s.clarity_conf || 0), Number(s.completeness_conf || 0))) + '%';
        bar.appendChild(fill);
        item.appendChild(bar);
      }
      box.appendChild(item);
    }
    for (const e of (ms.extras || [])) {
      const item = document.createElement('div');
      item.className = 'q-item';
      const head = document.createElement('div');
      head.className = 'q-head';
      const name = document.createElement('span');
      name.className = 'q-name';
      name.textContent = e.kind === 'duplicate' ? '重复签名' : '签名栏外签名';
      const val = document.createElement('span');
      val.className = 'q-val';
      val.textContent = e.reason || '';
      head.append(name, val);
      item.appendChild(head);
      box.appendChild(item);
    }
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

  // ------------------------------------------------------------ 批量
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
      name.textContent = item.name;
      name.title = item.name;
      const b = document.createElement('span');
      const cls = item.status === 'pass' || item.status === 'reject' || item.status === 'manual'
        ? item.status : (item.status === 'error' ? 'fail' : 'idle');
      b.className = 'badge ' + cls;
      b.textContent = batchBadge(item.status);
      row.append(name, b);
      row.addEventListener('click', () => {
        if (!item.payload) return;
        S.batchIndex = i;
        S.previewAnnotated = !!item.annotatedPreview;
        setImage(item.url, item.name);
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

  // ------------------------------------------------------------ 事件绑定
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
      a.download = `annotated_${(p.image && p.image.name) || 'receipt'}.jpg`;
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

  // ------------------------------------------------------------ 启动
  async function boot() {
    // ?still=1 关闭所有动效（用于截图/录屏，避免抓到过渡中间态）
    if (new URLSearchParams(location.search).has('still')) document.documentElement.classList.add('still');
    initTheme();
    setView(isCameraPath() ? 'camera' : 'audit', false);
    bind();
    bindViewSwitch();
    bindQueue();
    loadHealth();
    await loadTemplates();
    await loadSamples();
    if (window.__PRESET__) {
      const preset = window.__PRESET__;
      if (preset.image_url) setImage(preset.image_url, preset.payload && preset.payload.image && preset.payload.image.name);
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
