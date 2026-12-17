(() => {
  'use strict';

  const $ = (sel, root = document) => root.querySelector(sel);
  const state = { controller: null, seq: 0, limit: 200 };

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

  function showError(message) {
    const el = $('#searchError');
    if (!el) return;
    el.textContent = message || '';
    el.hidden = !message;
  }

  function setLoading(loading) {
    const submit = $('#searchSubmit');
    if (!submit) return;
    submit.disabled = loading;
    submit.textContent = loading ? '查询中…' : '查询';
  }

  function filterValue(id) {
    const el = document.getElementById(id);
    return el ? String(el.value || '').trim() : '';
  }

  function currentFilters() {
    return {
      company: filterValue('searchCompany'),
      customer_name: filterValue('searchCustomer'),
      order_no: filterValue('searchOrder'),
      sender_address: filterValue('searchSender'),
      receiver_address: filterValue('searchReceiver'),
      date_from: filterValue('searchDateFrom'),
      date_to: filterValue('searchDateTo'),
    };
  }

  function renderResults(data) {
    const items = Array.isArray(data.items) ? data.items : [];
    const total = Number(data.total || 0);
    const count = $('#resultCount');
    if (count) count.textContent = `共 ${total} 条`;
    const empty = $('#searchEmpty');
    const wrap = $('#resultWrap');
    const body = $('#resultBody');
    if (empty) {
      empty.hidden = items.length > 0;
      if (!items.length) {
        empty.textContent = total ? '当前页没有数据。' : '没有找到匹配的物流记录。';
      }
    }
    if (!wrap || !body) return;
    body.innerHTML = '';
    wrap.hidden = !items.length;
    if (!items.length) return;
    const frag = document.createDocumentFragment();
    items.forEach((row) => {
      const tr = document.createElement('tr');
      const values = [
        ['order', row.order_no],
        ['', row.company],
        ['', row.customer_name],
        ['time', String(row.order_time || '').replace('T', ' ').slice(0, 19)],
        ['address', row.sender_address],
        ['address', row.receiver_address],
      ];
      values.forEach(([cls, value]) => {
        const td = document.createElement('td');
        if (cls) td.className = cls;
        const text = String(value || '').trim();
        td.textContent = text || '—';
        td.title = text;
        tr.appendChild(td);
      });
      frag.appendChild(tr);
    });
    body.appendChild(frag);
  }

  async function search() {
    if (state.controller) {
      state.controller.abort();
      state.controller = null;
    }
    state.seq += 1;
    const seq = state.seq;
    const filters = currentFilters();
    showError('');
    const params = new URLSearchParams();
    Object.entries(filters).forEach(([key, value]) => {
      if (value) params.set(key, value);
    });
    params.set('limit', String(state.limit));
    const controller = new AbortController();
    state.controller = controller;
    setLoading(true);
    try {
      const response = await fetch(`/api/logistics/search?${params.toString()}`, {
        signal: controller.signal,
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || `查询失败（HTTP ${response.status}）`);
      if (seq !== state.seq) return;
      renderResults(data);
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      if (seq !== state.seq) return;
      renderResults({ items: [], total: 0 });
      const empty = $('#searchEmpty');
      if (empty) empty.textContent = '查询失败';
      showError(err && err.message ? err.message : '查询失败，请稍后重试。');
    } finally {
      if (seq === state.seq) {
        state.controller = null;
        setLoading(false);
      }
    }
  }

  async function loadMeta() {
    try {
      const response = await fetch('/api/logistics/meta');
      if (!response.ok) return;
      const data = await response.json();
      const list = $('#companyOptions');
      if (list) {
        list.innerHTML = '';
        (data.companies || []).forEach((name) => {
          const option = document.createElement('option');
          option.value = name;
          list.appendChild(option);
        });
      }
    } catch (e) { /* 公司建议加载失败不影响查询 */ }
  }

  function bind() {
    const themeBtn = $('#themeBtn');
    if (themeBtn) themeBtn.addEventListener('click', toggleTheme);
    const form = $('#searchForm');
    if (form) form.addEventListener('submit', (event) => {
      event.preventDefault();
      search();
    });
    const reset = $('#searchReset');
    if (reset) {
      reset.addEventListener('click', () => {
        if (form) form.reset();
        showError('');
        search();
      });
    }
    ['searchCompany', 'searchCustomer', 'searchOrder', 'searchSender',
      'searchReceiver', 'searchDateFrom', 'searchDateTo'].forEach((id) => {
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
  loadMeta();
  search();
})();
