(() => {
  'use strict';

  const $ = (sel, root = document) => root.querySelector(sel);
  const userEl = $('#currentUser');
  const logoutBtn = $('#logoutBtn');
  if (!userEl && !logoutBtn) return;

  function toLogin() {
    const next = location.pathname + location.search;
    location.replace('/login?next=' + encodeURIComponent(next));
  }

  async function init() {
    try {
      const res = await fetch('/api/auth/me', { credentials: 'same-origin', cache: 'no-store' });
      if (!res.ok) {
        if (res.status === 401) toLogin();
        return;
      }
      const data = await res.json();
      const user = data && data.user;
      if (!user) return;
      if (userEl) {
        const roleText = user.role === 'admin' ? '管理员' : '普通用户';
        userEl.textContent = user.username + (user.role === 'admin' ? ' · 管理员' : '');
        userEl.title = `当前登录账号：${user.username}（${roleText}）`;
        userEl.hidden = false;
      }
      if (logoutBtn) {
        logoutBtn.hidden = false;
        logoutBtn.addEventListener('click', async () => {
          if (logoutBtn.disabled) return;
          logoutBtn.disabled = true;
          logoutBtn.textContent = '退出中…';
          try {
            await fetch('/api/auth/logout', { method: 'POST', credentials: 'same-origin' });
          } catch (e) {
            /* 网络异常也回到登录页，由登录页重新判断会话 */
          }
          location.replace('/login');
        });
      }
    } catch (e) {
      /* 页面本身仍可使用；下次接口调用会返回 401。 */
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
