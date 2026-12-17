(() => {
  'use strict';

  const $ = (sel, root = document) => root.querySelector(sel);
  const state = { pdfUrl: '', fileName: '', controller: null, seq: 0 };

  // ------------------------------------------------------------ 主题
  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    const btn = $('#themeBtn');
    if (btn) btn.title = theme === 'dark' ? '切换到亮色主题' : '切换到暗色主题';
  }
  function initTheme() {
    const qp = new URLSearchParams(location.search).get('theme');
    let stored = null;
    try { stored = localStorage.getItem('sigaudit.theme'); } catch (e) { /* 忽略 */ }
    const sysDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    applyTheme(qp === 'dark' || qp === 'light' ? qp : (stored || (sysDark ? 'dark' : 'light')));
  }
  function toggleTheme() {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    applyTheme(next);
    try { localStorage.setItem('sigaudit.theme', next); } catch (e) { /* 忽略 */ }
  }

  // ------------------------------------------------------------ 表单
  function localToday() {
    const d = new Date();
    const pad = (n) => String(n).padStart(2, '0');
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  }

  function showError(message) {
    const el = $('#genError');
    if (!el) return;
    el.textContent = message || '';
    el.hidden = !message;
  }

  function setLoading(loading) {
    const submit = $('#genSubmit');
    if (!submit) return;
    submit.disabled = loading;
    submit.textContent = loading ? '生成中…' : '生成 PDF';
    if (loading) {
      const hint = $('#genHint');
      if (hint) hint.textContent = '生成中…';
    }
  }

  function base64ToBlob(base64, mime) {
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return new Blob([bytes], { type: mime });
  }

  function revokePdf() {
    if (state.pdfUrl) {
      try { URL.revokeObjectURL(state.pdfUrl); } catch (e) { /* 忽略 */ }
    }
    state.pdfUrl = '';
  }

  function clearDisplayedResult() {
    revokePdf();
    state.fileName = '';
    const result = $('#genResult');
    if (result) result.hidden = true;
    const empty = $('#genEmpty');
    if (empty) empty.hidden = false;
  }

  function resetResult() {
    state.seq += 1;
    if (state.controller) {
      state.controller.abort();
      state.controller = null;
    }
    clearDisplayedResult();
    const hint = $('#genHint');
    if (hint) hint.textContent = '等待输入';
    setLoading(false);
  }

  function renderResult(data) {
    revokePdf();
    const pdfBlob = base64ToBlob(data.pdf_base64, 'application/pdf');
    state.pdfUrl = URL.createObjectURL(pdfBlob);
    state.fileName = data.filename;

    $('#genResCustomer').textContent = data.customer_name;
    $('#genResOrder').textContent = data.order_no;
    $('#genResDate').textContent = data.date;
    $('#genResCode').textContent = data.verification_code;
    $('#genQr').src = `data:image/png;base64,${data.qr_png_base64}`;
    $('#genReceipt').src = `data:image/png;base64,${data.preview_png_base64}`;
    $('#genQrText').textContent = data.qr_content;

    const download = $('#genDownload');
    download.href = state.pdfUrl;
    download.download = data.filename;
    const open = $('#genOpen');
    open.href = state.pdfUrl;

    $('#genEmpty').hidden = true;
    $('#genResult').hidden = false;
    $('#genHint').textContent = '已生成';
    showError('');
    $('#genResult').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  async function generate(event) {
    event.preventDefault();
    showError('');
    if (state.controller) {
      state.controller.abort();
      state.controller = null;
    }
    state.seq += 1;
    const seq = state.seq;
    clearDisplayedResult();

    const customer = $('#genCustomer').value.trim();
    const order = $('#genOrder').value.trim();
    const date = $('#genDate').value;
    if (!customer || !order || !date) {
      showError('请填写客户名、单号和日期。');
      const hint = $('#genHint');
      if (hint) hint.textContent = '等待输入';
      setLoading(false);
      return;
    }
    setLoading(true);
    const controller = new AbortController();
    state.controller = controller;
    try {
      const response = await fetch('/api/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ customer_name: customer, order_no: order, date }),
        signal: controller.signal,
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(data.error || `生成失败（HTTP ${response.status}）`);
      }
      if (seq !== state.seq) return;
      renderResult(data);
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      if (seq !== state.seq) return;
      showError(err && err.message ? err.message : '生成失败，请稍后重试。');
      const hint = $('#genHint');
      if (hint) hint.textContent = '生成失败';
    } finally {
      if (seq === state.seq) {
        state.controller = null;
        setLoading(false);
      }
    }
  }

  function bind() {
    const themeBtn = $('#themeBtn');
    if (themeBtn) themeBtn.addEventListener('click', toggleTheme);
    const date = $('#genDate');
    if (date && !date.value) date.value = localToday();
    const form = $('#genForm');
    if (form) form.addEventListener('submit', generate);
    const reset = $('#genReset');
    if (reset) {
      reset.addEventListener('click', () => {
        if (form) form.reset();
        if (date) date.value = localToday();
        resetResult();
        showError('');
        const customer = $('#genCustomer');
        if (customer) customer.focus();
      });
    }
    ['genCustomer', 'genOrder', 'genDate'].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.addEventListener('input', () => showError(''));
    });
  }

  initTheme();
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', bind);
  } else {
    bind();
  }
})();
