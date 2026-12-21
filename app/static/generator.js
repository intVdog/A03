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
    submit.textContent = loading ? '新建中…' : '新建订单';
    if (loading) {
      const hint = $('#genHint');
      if (hint) hint.textContent = '新建中…';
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

    $('#genResCompany').textContent = data.company;
    $('#genResCustomer').textContent = data.customer_name;
    $('#genResOrder').textContent = data.order_no;
    $('#genResDate').textContent = data.date;
    $('#genResSender').textContent = data.sender_address;
    $('#genResReceiver').textContent = data.receiver_address;
    $('#genResCode').textContent = data.verification_code;
    $('#genQr').src = `data:image/png;base64,${data.qr_png_base64}`;

    const download = $('#genDownload');
    download.href = state.pdfUrl;
    download.download = data.filename;
    const open = $('#genOpen');
    open.href = state.pdfUrl;

    $('#genEmpty').hidden = true;
    $('#genResult').hidden = false;
    $('#genHint').textContent = '已创建';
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

    const company = $('#genCompany').value.trim();
    const customer = $('#genCustomer').value.trim();
    const sender = $('#genSender').value.trim();
    const receiver = $('#genReceiver').value.trim();
    if (!company || !customer || !sender || !receiver) {
      showError('请填写公司、客户、发货地址和收货地址。');
      const hint = $('#genHint');
      if (hint) hint.textContent = '等待输入';
      setLoading(false);
      return;
    }
    setLoading(true);
    const controller = new AbortController();
    state.controller = controller;
    try {
      const response = await fetch('/api/logistics/orders', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          company,
          customer_name: customer,
          sender_address: sender,
          receiver_address: receiver,
        }),
        signal: controller.signal,
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(data.error || `新建失败（HTTP ${response.status}）`);
      }
      if (seq !== state.seq) return;
      renderResult(data);
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      if (seq !== state.seq) return;
      showError(err && err.message ? err.message : '新建失败，请稍后重试。');
      const hint = $('#genHint');
      if (hint) hint.textContent = '新建失败';
    } finally {
      if (seq === state.seq) {
        state.controller = null;
        setLoading(false);
      }
    }
  }

  async function loadCompanyOptions() {
    const list = $('#companyList');
    if (!list) return;
    try {
      const response = await fetch('/api/logistics/meta');
      if (!response.ok) return;
      const data = await response.json();
      list.innerHTML = '';
      (data.companies || []).forEach((name) => {
        const option = document.createElement('option');
        option.value = name;
        list.appendChild(option);
      });
    } catch (e) { /* 公司建议加载失败不影响手输 */ }
  }

  function bind() {
    const themeBtn = $('#themeBtn');
    if (themeBtn) themeBtn.addEventListener('click', toggleTheme);
    const form = $('#genForm');
    if (form) form.addEventListener('submit', generate);
    const reset = $('#genReset');
    if (reset) {
      reset.addEventListener('click', () => {
        if (form) form.reset();
        resetResult();
        showError('');
        const company = $('#genCompany');
        if (company) company.focus();
      });
    }
    ['genCompany', 'genCustomer', 'genSender', 'genReceiver'].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.addEventListener('input', () => showError(''));
    });
  }

  initTheme();
  loadCompanyOptions();
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', bind);
  } else {
    bind();
  }
})();
