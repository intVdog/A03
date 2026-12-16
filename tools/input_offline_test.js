/* 多页 PDF / 离线队列冒烟测试（开发用）。
 * 用法: node tools/input_offline_test.js http://127.0.0.1:7860
 */
const puppeteer = require('puppeteer-core');
const path = require('path');

const BASE = process.argv[2] || 'http://127.0.0.1:7860';
const CHROME = process.env.CHROME_BIN || path.resolve('env/browser/chrome-headless-shell-linux64/chrome-headless-shell');
const PDF = process.env.PDF_FIXTURE || 'data/samples/multipage_synthetic.pdf';
const IMG = process.env.OFFLINE_FIXTURE || 'data/synthetic/images/syn_00020.jpg';

function assert(cond, msg) {
  console.log((cond ? '  ok   ' : '  FAIL ') + msg);
  if (!cond) process.exitCode = 1;
}

(async () => {
  const browser = await puppeteer.launch({
    executablePath: CHROME, headless: 'shell',
    args: ['--no-sandbox', '--disable-gpu', '--hide-scrollbars'],
    defaultViewport: { width: 1680, height: 1080 },
  });
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => {
    if (m.type() === 'error' && !/ERR_INTERNET_DISCONNECTED|Failed to load resource/.test(m.text())) {
      errors.push(m.text());
    }
  });
  try {
    await page.goto(BASE + '/?still=1&theme=light', { waitUntil: 'networkidle0' });
    await page.waitForSelector('.sample-chip');

    // 1) 多页 PDF：应拆成 2 页 Batch 行
    const input = await page.$('#fileInput');
    await input.uploadFile(PDF);
    await page.waitForFunction(() => document.querySelectorAll('.batch-item').length === 2, { timeout: 60000 });
    await page.waitForFunction(() => {
      const els = [...document.querySelectorAll('.batch-item .badge')];
      return els.length === 2 && els.every((e) => !/待处理|推理中/.test(e.textContent));
    }, { timeout: 120000 });
    const badges = await page.$$eval('.batch-item .badge', (els) => els.map((e) => e.textContent.trim()));
    assert(badges.length === 2, `多页 PDF 拆成 2 页: ${badges.join(' / ')}`);
    const names = await page.$$eval('.batch-item .b-name', (els) => els.map((e) => e.textContent));
    assert(names.every((n) => /第[12]页/.test(n)), `PDF 页名称: ${names.join(' | ')}`);

    // 2) 离线队列：断网后上传，应进入 IndexedDB；恢复后自动补传
    await page.setOfflineMode(true);
    const input2 = await page.$('#fileInput');
    await input2.uploadFile(IMG);
    await page.waitForFunction(() => {
      const p = document.querySelector('#queuePill');
      return p && !p.hidden && /1/.test(p.textContent);
    }, { timeout: 30000 });
    const counted = await page.evaluate(() => window.SigQueue ? window.SigQueue.count() : -1);
    assert(counted === 1, `离线队列持久化 1 项（实际 ${counted}）`);

    await page.setOfflineMode(false);
    await page.evaluate(() => {
      window.dispatchEvent(new Event('online'));
      if (window.SigQueue) window.SigQueue.flush();
    });
    await page.waitForFunction(() => document.querySelector('#queuePill').hidden, { timeout: 90000 });
    await page.waitForFunction(() => {
      const t = document.querySelector('#verdictTitle');
      return t && t.textContent.trim().length > 0 && document.querySelector('#batchCard').hidden;
    }, { timeout: 90000 });
    assert(true, '联网后离线队列自动补传并出结果');
    assert(await page.evaluate(() => window.SigQueue.count()) === 0, '离线队列已清空');
    assert(errors.length === 0, `无 JS 控制台错误${errors.length ? ': ' + errors.slice(0, 3).join(' | ') : ''}`);
  } finally {
    await browser.close();
  }
})().catch((e) => { console.error(e); process.exit(1); });
