(() => {
  'use strict';

  const $ = (sel, root = document) => root.querySelector(sel);
  const loginForm = $('#loginForm');
  const registerForm = $('#registerForm');
  const errorBox = $('#authError');
  const tabs = Array.from(document.querySelectorAll('.auth-tab'));

  const qs = new URLSearchParams(location.search);
  const nextRaw = qs.get('next') || '/';

  function safeNext(value) {
    const v = String(value || '');
    if (!v || !v.startsWith('/') || v.startsWith('//')) return '/';
    if (/^\/(login|register)(\/|\?|$)/.test(v)) return '/';
    return v;
  }
  const nextUrl = safeNext(nextRaw);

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
  initTheme();
  const themeBtn = $('#themeBtn');
  if (themeBtn) themeBtn.addEventListener('click', toggleTheme);

  // ------------------------------------------------------------ 模式切换
  function showError(message) {
    if (!errorBox) return;
    errorBox.textContent = message || '';
    errorBox.hidden = !message;
  }

  function setMode(mode, updateUrl = false) {
    const isRegister = mode === 'register';
    tabs.forEach((tab) => {
      const active = tab.dataset.mode === mode;
      tab.classList.toggle('is-active', active);
      tab.setAttribute('aria-selected', active ? 'true' : 'false');
    });
    loginForm.hidden = isRegister;
    registerForm.hidden = !isRegister;
    showError('');
    if (updateUrl) {
      const params = new URLSearchParams(location.search);
      const path = isRegister ? '/register' : '/login';
      if (isRegister) params.set('mode', 'register'); else params.delete('mode');
      const query = params.toString();
      history.replaceState(null, '', path + (query ? '?' + query : ''));
    }
    const first = isRegister ? $('#registerUsername') : $('#loginUsername');
    if (first) first.focus({ preventScroll: true });
  }

  tabs.forEach((tab) => {
    tab.addEventListener('click', () => setMode(tab.dataset.mode || 'login', true));
  });

  const initialRegister = location.pathname.startsWith('/register') || qs.get('mode') === 'register';
  setMode(initialRegister ? 'register' : 'login');

  // ------------------------------------------------------------ 请求
  async function readJson(res) {
    try { return await res.json(); } catch (e) { return {}; }
  }

  function setBusy(form, busy) {
    const btn = form.querySelector('.auth-submit');
    if (!btn) return;
    if (!btn.dataset.label) btn.dataset.label = btn.textContent;
    btn.disabled = busy;
    btn.textContent = busy
      ? (form === loginForm ? '登录中…' : '注册中…')
      : btn.dataset.label;
  }

  async function postAuth(url, body) {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      credentials: 'same-origin',
      body: JSON.stringify(body),
    });
    const data = await readJson(res);
    if (!res.ok || !data.ok) {
      throw new Error(data.error || '请求失败，请稍后重试');
    }
    return data;
  }

  loginForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    showError('');
    if (!loginForm.reportValidity()) return;
    const username = $('#loginUsername').value.trim();
    const password = $('#loginPassword').value;
    setBusy(loginForm, true);
    try {
      await postAuth('/api/auth/login', { username, password });
      location.replace(nextUrl);
    } catch (err) {
      showError(err.message || '登录失败，请稍后重试');
    } finally {
      setBusy(loginForm, false);
    }
  });

  registerForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    showError('');
    if (!registerForm.reportValidity()) return;
    const username = $('#registerUsername').value.trim();
    const password = $('#registerPassword').value;
    const confirm = $('#registerConfirm').value;
    if (password !== confirm) {
      showError('两次输入的密码不一致');
      $('#registerConfirm').focus();
      $('#registerConfirm').select();
      return;
    }
    setBusy(registerForm, true);
    try {
      await postAuth('/api/auth/register', { username, password });
      location.replace(nextUrl);
    } catch (err) {
      showError(err.message || '注册失败，请稍后重试');
    } finally {
      setBusy(registerForm, false);
    }
  });
})();
