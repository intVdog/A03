/* 离线队列：断网/接口不可达时把审核任务保存在 IndexedDB，恢复网络后自动补传。
 *
 * 设计目标：
 * - 浏览器后台队列是持久化的（刷新页面/重启浏览器仍在），不要求网络一直在线；
 * - 批处理任务提交到 /api/jobs 后保存 job_id，网络断开后下次继续轮询，不重复提交；
 * - 如果服务端重启导致 job_id 丢失（404），有源文件时自动重新提交一次；
 * - 主页面与摄像头页共用，同一个队列和徽标。
 */
(() => {
  'use strict';

  const DB_NAME = 'sigaudit-offline';
  const DB_VERSION = 1;
  const STORE = 'tasks';
  let dbPromise = null;
  let started = false;
  let flushing = false;
  let retryTimer = null;
  const resultHandlers = new Set();
  const errorHandlers = new Set();

  function openDb() {
    if (dbPromise) return dbPromise;
    dbPromise = new Promise((resolve, reject) => {
      if (!window.indexedDB) { reject(new Error('浏览器不支持 IndexedDB')); return; }
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE)) {
          const store = db.createObjectStore(STORE, { keyPath: 'id', autoIncrement: true });
          store.createIndex('createdAt', 'createdAt');
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error || new Error('IndexedDB 打开失败'));
    });
    return dbPromise;
  }

  async function withStore(mode, fn) {
    const db = await openDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, mode);
      const store = tx.objectStore(STORE);
      let result;
      try { result = fn(store); } catch (e) { reject(e); return; }
      tx.oncomplete = () => resolve(result);
      tx.onerror = () => reject(tx.error || new Error('IndexedDB 事务失败'));
      tx.onabort = () => reject(tx.error || new Error('IndexedDB 事务取消'));
    });
  }

  function reqResult(req) {
    return new Promise((resolve, reject) => {
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  async function allTasks() {
    const db = await openDb();
    const items = await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, 'readonly');
      const req = tx.objectStore(STORE).getAll();
      req.onsuccess = () => resolve(req.result || []);
      req.onerror = () => reject(req.error || new Error('读取离线队列失败'));
    });
    return items.sort((a, b) => (a.createdAt || 0) - (b.createdAt || 0) || (a.id - b.id));
  }

  async function addTask(task) {
    const db = await openDb();
    const id = await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, 'readwrite');
      const req = tx.objectStore(STORE).add(task);
      let key = null;
      req.onsuccess = () => { key = req.result; };
      req.onerror = () => reject(req.error || new Error('写入离线队列失败'));
      tx.oncomplete = () => resolve(key);
      tx.onerror = () => reject(tx.error || new Error('写入离线队列事务失败'));
      tx.onabort = () => reject(tx.error || new Error('写入离线队列事务取消'));
    });
    task.id = id;
    return id;
  }

  async function putTask(task) {
    const db = await openDb();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, 'readwrite');
      tx.objectStore(STORE).put(task);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error || new Error('更新离线队列失败'));
      tx.onabort = () => reject(tx.error || new Error('更新离线队列事务取消'));
    });
  }

  async function removeTask(id) {
    const db = await openDb();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, 'readwrite');
      tx.objectStore(STORE).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error || new Error('删除离线任务失败'));
      tx.onabort = () => reject(tx.error || new Error('删除离线队列事务取消'));
    });
  }

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  function isNetworkError(err) {
    if (!navigator.onLine) return true;
    if (!err) return false;
    if (err.name === 'TypeError' || err.name === 'NetworkError') return true;
    return /failed to fetch|networkerror|load failed|network request failed/i.test(String(err.message || err));
  }

  async function readError(r) {
    let text = '';
    try { text = await r.text(); } catch (e) { /* ignore */ }
    const e = new Error('HTTP ' + r.status + (text ? ' ' + text.slice(0, 160) : ''));
    e.status = r.status;
    return e;
  }

  function makeForm(item, field) {
    const fd = new FormData();
    for (const f of (item.files || [])) {
      fd.append(field, f.blob, f.name || 'upload.jpg');
    }
    const o = item.options || {};
    if (o.template != null) fd.append('template', String(o.template));
    if (o.position != null) fd.append('position', String(o.position));
    if (o.source != null) fd.append('source', String(o.source));
    if (o.closeup) fd.append('closeup', '1');
    if (o.enhance != null) fd.append('enhance', String(o.enhance));
    fd.append('rectify', o.rectify ? '1' : '0');
    fd.append('annotated', o.annotated === false ? '0' : '1');
    return fd;
  }

  function dispatch(type, detail) {
    window.dispatchEvent(new CustomEvent(type, { detail }));
  }

  async function progress(item, state) {
    dispatch('sigqueue:progress', {
      id: item.id, uploadId: (item.options && item.options.uploadId) || '',
      status: state.status, processed: state.processed || 0,
      total: state.total || 0,
    });
  }

  async function submitDirect(item) {
    const field = item.kind === 'consensus' ? 'frames' : 'file';
    const url = item.kind === 'consensus' ? '/api/audit_consensus' : '/api/audit';
    const r = await fetch(url, { method: 'POST', body: makeForm(item, field) });
    if (!r.ok) throw await readError(r);
    return await r.json();
  }

  async function submitJob(item) {
    let restarted = false;
    while (true) {
      if (!item.jobId) {
        const r = await fetch('/api/jobs', { method: 'POST', body: makeForm(item, 'files') });
        if (!r.ok) throw await readError(r);
        const j = await r.json();
        item.jobId = j.job_id;
        await putTask(item);
        await progress(item, j);
      }
      while (true) {
        const r = await fetch('/api/jobs/' + encodeURIComponent(item.jobId));
        if (r.status === 404) {
          if (!restarted) {
            restarted = true;
            item.jobId = null;
            await putTask(item);
            break;
          }
          throw new Error('服务端批处理任务丢失');
        }
        if (!r.ok) throw await readError(r);
        const j = await r.json();
        await progress(item, j);
        if (j.status === 'done') return j;
        if (j.status === 'error') throw new Error(j.error || '批处理失败');
        await sleep(650);
      }
    }
  }

  async function refreshBadge() {
    let n = 0;
    try { n = (await allTasks()).length; } catch (e) { return; }
    const label = `离线队列 ${n}`;
    document.querySelectorAll('#queuePill, #camQueuePill').forEach((el) => {
      el.textContent = label;
      el.hidden = n === 0;
    });
    dispatch('sigqueue:count', { count: n });
  }

  function scheduleRetry(ms = 7000) {
    if (retryTimer) return;
    retryTimer = setTimeout(() => {
      retryTimer = null;
      if (started && navigator.onLine) flush();
    }, ms);
  }

  async function flush() {
    if (flushing || !started || !navigator.onLine) return;
    flushing = true;
    try {
      const items = await allTasks();
      for (const item of items) {
        try {
          let payload;
          if (item.kind === 'job') payload = await submitJob(item);
          else payload = await submitDirect(item);
          await removeTask(item.id);
          for (const fn of resultHandlers) {
            try { fn(item, payload); } catch (e) { /* 单个页面回调异常不影响队列 */ }
          }
          dispatch('sigqueue:result', { item, payload });
        } catch (err) {
          const retryable = err && (err.status === 408 || err.status === 429 || (err.status >= 500));
          if (isNetworkError(err) || retryable) {
            scheduleRetry();
            break;
          }
          await removeTask(item.id);
          for (const fn of errorHandlers) {
            try { fn(item, err); } catch (e) { /* ignore */ }
          }
          dispatch('sigqueue:error', { item, error: err.message || String(err) });
        }
        refreshBadge();
      }
    } finally {
      flushing = false;
      refreshBadge();
    }
  }

  async function enqueue(task) {
    if (!task || !(task.files || task.frames)) throw new Error('队列任务缺少文件');
    const source = task.files || task.frames || [];
    if (!source.length) throw new Error('队列任务没有文件');
    const files = source.map((f, i) => ({
      name: f.name || (task.kind === 'consensus' ? `frame_${i + 1}.jpg` : `file_${i + 1}.jpg`),
      type: f.type || 'image/jpeg',
      blob: f,
    }));
    const item = {
      createdAt: Date.now(),
      kind: task.kind || 'audit',
      files,
      options: task.options || {},
    };
    const id = await addTask(item);
    await refreshBadge();
    dispatch('sigqueue:count', { count: (await allTasks()).length });
    if (started && navigator.onLine) flush();
    return id;
  }

  function start() {
    started = true;
    refreshBadge();
    if (navigator.onLine) flush();
  }

  function onResult(fn) { resultHandlers.add(fn); }
  function onError(fn) { errorHandlers.add(fn); }

  window.addEventListener('online', () => {
    if (started) flush();
    refreshBadge();
  });
  window.addEventListener('offline', () => { refreshBadge(); });

  window.SigQueue = {
    start, enqueue, flush, refreshBadge, onResult, onError,
    count: async () => (await allTasks()).length,
    kind: (t) => t && t.kind,
  };
})();
