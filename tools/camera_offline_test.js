/* 摄像头离线队列冒烟测试（开发用）。
 * 验证：断网时高清批次进入 IndexedDB，恢复网络后补传清空队列。
 * 用法: node tools/camera_offline_test.js http://127.0.0.1:7860
 */
const puppeteer = require('puppeteer-core');
const path = require('path');
const fs = require('fs');

const BASE = process.argv[2] || 'http://127.0.0.1:7860';
const CHROME = process.env.CHROME_BIN || path.resolve('env/browser/chrome-headless-shell-linux64/chrome-headless-shell');
const FIXTURE = process.env.CAM_FIXTURE || 'data/samples/closeup_signature.jpg';
const b64 = fs.readFileSync(FIXTURE).toString('base64');

function assert(cond, msg) {
  console.log((cond ? '  ok   ' : '  FAIL ') + msg);
  if (!cond) process.exitCode = 1;
}

(async () => {
  const browser = await puppeteer.launch({
    executablePath: CHROME, headless: 'shell',
    args: ['--no-sandbox', '--disable-gpu', '--use-fake-device-for-media-stream',
      '--use-fake-ui-for-media-stream', '--autoplay-policy=no-user-gesture-required'],
    defaultViewport: { width: 1500, height: 1000 },
  });
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => {
    if (m.type() === 'error' && !/ERR_INTERNET_DISCONNECTED|Failed to load resource/.test(m.text())) {
      errors.push(m.text());
    }
  });
  await page.evaluateOnNewDocument((src) => {
    if (!navigator.mediaDevices) return;
    navigator.mediaDevices.getUserMedia = async (constraints) => {
      if (!constraints || !constraints.video) return null;
      const img = new Image();
      img.src = src;
      await img.decode();
      const c = document.createElement('canvas');
      c.width = img.naturalWidth; c.height = img.naturalHeight;
      const ctx = c.getContext('2d');
      const draw = () => ctx.drawImage(img, 0, 0);
      draw(); setInterval(draw, 150);
      return c.captureStream(5);
    };
  }, 'data:image/jpeg;base64,' + b64);
  try {
    await page.goto(BASE + '/camera', { waitUntil: 'networkidle0' });
    await page.click('#camStart');
    await page.waitForFunction(() => document.querySelector('#camVerdict').textContent.trim() === '合格', { timeout: 60000 });

    await page.setOfflineMode(true);
    await page.waitForFunction(() => {
      const p = document.querySelector('#queuePill');
      return p && !p.hidden && /[1-9]/.test(p.textContent);
    }, { timeout: 30000 });
    const n = await page.evaluate(() => window.SigQueue ? window.SigQueue.count() : -1);
    assert(n >= 1, `离线高清批次入队（${n} 项）`);

    await page.setOfflineMode(false);
    await page.evaluate(() => {
      window.dispatchEvent(new Event('online'));
      if (window.SigQueue) window.SigQueue.flush();
    });
    await page.waitForFunction(() => document.querySelector('#queuePill').hidden, { timeout: 120000 });
    assert(await page.evaluate(() => window.SigQueue.count()) === 0, '联网后队列清空');
    assert(errors.length === 0, `无 JS 控制台错误${errors.length ? ': ' + errors.slice(0, 2).join(' | ') : ''}`);
  } finally {
    await browser.close();
  }
})().catch((e) => { console.error(e); process.exit(1); });
