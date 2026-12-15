/* 摄像头页面冒烟测试（开发用）。
 * 用一张已签发回单替换 getUserMedia 的视频流，验证：打开摄像头 -> 实时审核 -> 叠加框 -> 停止。
 * 用法: node tools/camera_smoke_test.js http://127.0.0.1:7860
 */
const puppeteer = require('puppeteer-core');
const path = require('path');
const fs = require('fs');

const BASE = process.argv[2] || 'http://127.0.0.1:7860';
const CHROME = process.env.CHROME_BIN || path.resolve('env/browser/chrome-headless-shell-linux64/chrome-headless-shell');
const FIXTURE = process.env.CAM_FIXTURE || 'data/issued/images/hwr_00001_issued.jpg';

function assert(cond, msg) {
  console.log((cond ? '  ok   ' : '  FAIL ') + msg);
  if (!cond) process.exitCode = 1;
}

(async () => {
  const b64 = fs.readFileSync(FIXTURE).toString('base64');
  const mime = FIXTURE.toLowerCase().endsWith('.png') ? 'image/png' : 'image/jpeg';
  const dataUrl = `data:${mime};base64,${b64}`;

  const browser = await puppeteer.launch({
    executablePath: CHROME,
    headless: 'shell',
    args: [
      '--no-sandbox', '--disable-gpu',
      '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream',
      '--autoplay-policy=no-user-gesture-required',
    ],
    defaultViewport: { width: 1500, height: 1000 },
  });
  try {
    await browser.defaultBrowserContext().overridePermissions(new URL(BASE).origin, ['camera']);
  } catch (e) { /* headless shell 可能不支持 */ }
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });

  await page.evaluateOnNewDocument((src) => {
    const orig = navigator.mediaDevices && navigator.mediaDevices.getUserMedia
      ? navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices)
      : null;
    if (!navigator.mediaDevices) return;
    navigator.mediaDevices.getUserMedia = async (constraints) => {
      if (!constraints || !constraints.video) {
        return orig ? orig(constraints) : null;
      }
      const img = new Image();
      img.src = src;
      await img.decode();
      const canvas = document.createElement('canvas');
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      const ctx = canvas.getContext('2d');
      const draw = () => ctx.drawImage(img, 0, 0);
      draw();
      setInterval(draw, 150);
      return canvas.captureStream(5);
    };
  }, dataUrl);

  await page.goto(BASE + '/camera', { waitUntil: 'networkidle0' });
  assert((await page.title()).includes('实时摄像头'), '打开摄像头页面');
  await page.click('#camStart');

  await page.waitForFunction(() => {
    const el = document.querySelector('#camVerdict');
    return el && el.textContent.trim() === '合格';
  }, { timeout: 60000 }).catch(() => {});

  const verdict = await page.$eval('#camVerdict', (e) => e.textContent.trim());
  assert(verdict === '合格', `摄像头实时结论: ${verdict}`);
  assert((await page.$eval('#camStatus', (e) => e.textContent)).includes('实时检测中'), '状态显示实时检测中');
  const counts = await page.evaluate(() => ({
    boxes: document.querySelectorAll('#camOverlay .box').length,
    slots: document.querySelectorAll('#camOverlay .slot-box').length,
    qr: document.querySelectorAll('#camOverlay .qr-box').length,
    prov: (document.querySelector('#camProv') || {}).textContent || '',
  }));
  assert(counts.boxes >= 1, `叠加层签名框 ${counts.boxes} 个`);
  assert(counts.slots >= 1, `叠加层签名栏 ${counts.slots} 个`);
  assert(counts.qr >= 1, `叠加层防伪码框 ${counts.qr} 个`);
  assert(counts.prov.includes('有效'), '防伪状态显示有效');

  if (process.env.CAM_SCREENSHOT) {
    await page.screenshot({ path: process.env.CAM_SCREENSHOT, fullPage: true });
    console.log('  ok   截图: ' + process.env.CAM_SCREENSHOT);
  }

  await page.select('#camMode', 'closeup');
  assert(await page.$eval('#camTemplate', (e) => e.disabled), '特写模式禁用整单模板选择');
  await page.select('#camMode', 'full');

  await page.click('#camStop');
  const stopped = await page.evaluate(() => ({
    overlay: document.querySelectorAll('#camOverlay > *').length,
    status: document.querySelector('#camStatus').textContent,
    placeholderHidden: document.querySelector('#camPlaceholder').hidden,
  }));
  assert(stopped.overlay === 0, '停止后叠加层清空');
  assert(!stopped.placeholderHidden, '停止后显示占位提示');
  assert(errors.length === 0, `无 JS 控制台错误${errors.length ? ': ' + errors.slice(0, 3).join(' | ') : ''}`);

  await browser.close();
})();
