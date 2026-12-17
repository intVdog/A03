/* 摄像头页面冒烟测试（开发用）。
 * 用一张已签发回单替换 getUserMedia 的视频流，验证：打开摄像头 -> 连续滚动采样 -> 实时综合 ->
 * 叠加框 -> 旧结论失效/恢复 -> 停止。
 * 用法: node tools/camera_smoke_test.js http://127.0.0.1:7860
 */
const puppeteer = require('puppeteer-core');
const path = require('path');
const fs = require('fs');

const BASE = process.argv[2] || 'http://127.0.0.1:7860';
const CHROME = process.env.CHROME_BIN || path.resolve('env/browser/chrome-headless-shell-linux64/chrome-headless-shell');
const FIXTURE = process.env.CAM_FIXTURE || 'data/samples/closeup_signature.jpg';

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
  const requests = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('request', (req) => requests.push(req.url()));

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
      const state = { blank: false };
      const draw = () => {
        if (state.blank) {
          ctx.fillStyle = '#fff';
          ctx.fillRect(0, 0, canvas.width, canvas.height);
        } else {
          ctx.drawImage(img, 0, 0);
        }
      };
      draw();
      window.__fakeCam = { state, refresh: draw };
      setInterval(draw, 150);
      return canvas.captureStream(5);
    };
  }, dataUrl);

  await page.goto(BASE + '/camera', { waitUntil: 'networkidle0' });
  assert((await page.title()).includes('实时摄像头'), '打开摄像头页面');
  assert(await page.evaluate(() => !document.querySelector('#camMode')
      && !document.querySelector('#camTemplate') && !document.querySelector('#camShot')),
    '仅客户签收栏特写（无整页/模板/单帧旧入口）');
  assert(await page.$eval('#camEnhance', (el) => ['auto', 'always', 'off'].includes(el.value)),
    '存在图像增强模式选择');
  const pageText = await page.evaluate(() => document.body.innerText);
  assert(pageText.includes('客户签收栏特写'), '界面标明客户签收栏特写');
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
    flow: (document.querySelector('#camFlow') || {}).textContent || '',
  }));
  assert(counts.boxes >= 1, `叠加层签名框 ${counts.boxes} 个`);
  assert(counts.slots === 0, '特写模式不再叠加整页签名栏 ROI');
  assert(counts.flow.includes('特写模式跳过'), '签名栏位置显示特写模式跳过');
  assert(counts.qr >= 1, `叠加层防伪码框 ${counts.qr} 个`);
  assert(counts.prov.includes('有效'), '防伪状态显示有效');
  const metricText = await page.$eval('#camMetrics', (el) => el.textContent);
  const subText = await page.$eval('#camSub', (el) => el.textContent);
  assert(metricText.includes('逐帧状态') && !metricText.includes('平均') && !subText.includes('平均'),
    '界面不显示三帧平均，显示逐帧状态');
  const metas = [];
  for (let i = 0; i < 12; i++) {
    await new Promise((r) => setTimeout(r, 100));
    metas.push((await page.$eval('#camMetaPill', (el) => el.textContent)).trim());
  }
  assert(metas.every((m) => !m.includes('预检')), '预检状态不会覆盖最终实时结论');
  assert(metricText.includes('最新连续 3 帧'), '界面标明判定窗口为最新连续 3 帧');
  assert(requests.some((u) => u.includes('/api/camera/frame')), '摄像头使用逐帧滚动窗口接口');
  assert(!requests.some((u) => u.includes('/api/audit_consensus')), '摄像头不再抓 3 帧一批提交');

  if (process.env.CAM_SCREENSHOT) {
    await page.screenshot({ path: process.env.CAM_SCREENSHOT, fullPage: true });
    console.log('  ok   截图: ' + process.env.CAM_SCREENSHOT);
  }

  // 结论必须随画面刷新：移走回单后旧“合格”失效，放回后从新的连续 3 帧恢复合格
  await page.evaluate(() => { window.__fakeCam.state.blank = true; window.__fakeCam.refresh(); });
  await page.waitForFunction(() => document.querySelector('#camVerdict').textContent.trim() === '未就绪',
    { timeout: 30000 });
  assert(true, '移走回单后旧合格结论失效');
  await page.evaluate(() => { window.__fakeCam.state.blank = false; window.__fakeCam.refresh(); });
  await page.waitForFunction(() => document.querySelector('#camVerdict').textContent.trim() === '合格',
    { timeout: 60000 });
  assert(true, '放回回单后自动重新滚动采样并恢复合格');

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
