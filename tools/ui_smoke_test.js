/* UI 冒烟测试（开发用）：真实浏览器点一遍关键交互。
 *
 * 依赖（不在 requirements 里，仅开发时用）：
 *   npm install puppeteer-core
 *   chrome-headless-shell 见 README「前端」一节
 *
 * 用法:
 *   node tools/ui_smoke_test.js http://127.0.0.1:7860
 */
const puppeteer = require('puppeteer-core');
const path = require('path');

const BASE = process.argv[2] || 'http://127.0.0.1:7860';
const CHROME = process.env.CHROME_BIN || path.resolve('env/browser/chrome-headless-shell-linux64/chrome-headless-shell');
const OUT = process.env.UI_OUT || 'outputs';

function assert(cond, msg) {
  console.log((cond ? '  ok   ' : '  FAIL ') + msg);
  if (!cond) process.exitCode = 1;
}

(async () => {
  const browser = await puppeteer.launch({
    executablePath: CHROME,
    headless: 'shell',
    args: ['--no-sandbox', '--disable-gpu', '--hide-scrollbars'],
    defaultViewport: { width: 1680, height: 1080 },
  });
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });

  // ---------------------------------------------------------------- 1. 首屏
  await page.goto(BASE + '/?still=1&theme=light', { waitUntil: 'networkidle0' });
  await page.waitForSelector('.sample-chip');
  const chips = await page.$$eval('.sample-chip', (els) => els.length);
  assert(chips >= 8, `示例样本渲染 ${chips} 个`);
  assert(await page.$eval('#verdictTitle', (el) => el.textContent.includes('等待审核')), '初始显示空态');
  assert(await page.$eval('#infoCard', (el) => !el.hidden), '识别信息卡可见');

  assert(await page.$('a[href="/camera"]') !== null, '首页有实时摄像头入口');
  assert(await page.$('a[href="/generator"]') !== null, '首页有二维码生成器入口');
  assert(await page.$eval('#cameraView', (el) => el.hidden), '统一前端初始显示上传审核');
  await page.click('#viewSwitchLink');
  await page.waitForFunction(() => {
    const c = document.querySelector('#cameraView');
    const a = document.querySelector('#auditView');
    return c && !c.hidden && a && a.hidden;
  });
  assert((await page.title()).includes('实时摄像头'), '切换到同一前端的摄像头视图');
  assert(await page.$('#camStart') !== null, '摄像头控件与上传审核共用页面');
  await page.click('#viewSwitchLink');
  await page.waitForFunction(() => {
    const c = document.querySelector('#cameraView');
    const a = document.querySelector('#auditView');
    return c && c.hidden && a && !a.hidden;
  });
  assert(await page.$('a[href="/camera"]') !== null, '切换回上传审核');

  // ---------------------------------------------------------- 2. 点击样本
  await page.click('.sample-chip');
  await page.waitForFunction(() => {
    const el = document.querySelector('#verdictTitle');
    return el && ['合格', '不合格', '转人工'].includes(el.textContent.trim());
  }, { timeout: 30000 });
  const verdict = await page.$eval('#verdictTitle', (el) => el.textContent.trim());
  const verdict2 = await page.$eval('#verdictTitle', (el) => el.textContent.trim());
  assert(['合格', '不合格', '转人工'].includes(verdict), `样本审核结论: ${verdict}`);
  assert(await page.$('#flowList li') !== null, '四层流水线已渲染');
  const flowN = (await page.$$('#flowList li')).length;
  assert(flowN >= 4 && flowN <= 6, `流水线阶段数 ${flowN}`);
  const orderText = await page.$eval('#infoOrderNo', (el) => el.textContent.trim());
  assert(orderText && orderText !== '—', `识别信息卡显示单号: ${orderText}`);
  assert(await page.$('#metricsHover') !== null, '签名指标面板可见');
  assert(await page.$('#compareCard') !== null, '信息比对卡可见');
  const cmpRows = await page.$$eval('#compareList .cmp-row', (els) => els.length);
  assert(cmpRows >= 1, `信息比对显示字段明细 ${cmpRows} 条`);
  assert(await page.$eval('#viewImg', (img) => img.naturalWidth > 0), '回单图片已加载');
  assert((await page.$$('.box')).length >= 1, '图像叠加层画出了检测框');
  assert(await page.$('.slot-box') !== null, '图像叠加层画出了客户签收栏模板框');
  await page.screenshot({ path: `${OUT}/_ui_test_light.png` });

  // ------------------------------------------------------ 2b. 叠加层/放大
  const beforeBoxes = (await page.$$('.box')).length;
  await page.click('#toggleBoxes');
  assert((await page.$$('.box')).length === 0, '关闭检测框后叠加层清空');
  await page.click('#toggleBoxes');
  assert((await page.$$('.box')).length === beforeBoxes, '重新打开检测框恢复');
  await page.click('#zoomBtn');
  await page.waitForFunction(() => !document.querySelector('#zoomModal').hidden, { timeout: 5000 });
  assert(await page.$('#zoomModal:not([hidden])') !== null, '放大弹层打开');
  await page.keyboard.press('Escape');
  assert(await page.$eval('#zoomModal', (el) => el.hidden), 'Esc 关闭放大弹层');

  // ---------------------------------------------------------- 3. 主题切换
  assert(await page.$eval('html', (el) => el.dataset.theme) === 'light', '初始为亮色主题');
  await page.click('#themeBtn');
  await page.waitForFunction(() => document.documentElement.dataset.theme === 'dark');
  assert(await page.$eval('html', (el) => el.dataset.theme) === 'dark', '点击后切到暗色主题');
  await page.screenshot({ path: `${OUT}/_ui_test_dark.png` });
  await page.click('#themeBtn');
  await page.waitForFunction(() => document.documentElement.dataset.theme === 'light');
  assert(await page.$eval('html', (el) => el.dataset.theme) === 'light', '再点切回亮色主题');
  await page.keyboard.press('t');
  await page.waitForFunction(() => document.documentElement.dataset.theme === 'dark');
  assert(true, '快捷键 T 切换主题');
  await page.keyboard.press('t');
  await page.waitForFunction(() => document.documentElement.dataset.theme === 'light');

  // ---------------------------------------------------------- 4. 上传单张
  const input = await page.$('#fileInput');
  await input.uploadFile('data/synthetic/images/syn_00020.jpg');
  await page.waitForFunction(() => {
    const el = document.querySelector('#verdictTitle');
    return el && el.textContent.includes('不合格');
  }, { timeout: 30000 });
  assert(true, '上传单张出结果');
  assert(await page.$eval('#batchCard', (el) => el.hidden), '单张模式不显示批量队列');

  // ---------------------------------------------------------- 5. 批量
  const input2 = await page.$('#fileInput');
  await input2.uploadFile(
    'data/synthetic/images/syn_00001.jpg',
    'data/synthetic/images/syn_00010.jpg',
    'data/synthetic/images/syn_00033.jpg'
  );
  await page.waitForFunction(() => document.querySelectorAll('.batch-item').length === 3, { timeout: 30000 });
  await page.waitForFunction(() => {
    const els = [...document.querySelectorAll('.batch-item .badge')];
    return els.length === 3 && els.every((e) => !/待处理|推理中/.test(e.textContent));
  }, { timeout: 90000 });
  const badges = await page.$$eval('.batch-item .badge', (els) => els.map((e) => e.textContent.trim()));
  assert(badges.length === 3, `批量队列 3 项: ${badges.join(' / ')}`);
  await page.screenshot({ path: `${OUT}/_ui_test_batch.png` });

  // ---------------------------------------------------------- 6. 深链
  await page.goto(BASE + '/?sample=syn_00895.jpg&still=1&theme=light', { waitUntil: 'networkidle0' });
  await page.waitForFunction(() => {
    const el = document.querySelector('#verdictTitle');
    return el && el.textContent.trim().length > 0 && el.textContent !== '—';
  }, { timeout: 30000 });
  assert(true, '?sample= 深链自动出结果');

  // ---------------------------------------------------------- 7. 控制台
  assert(errors.length === 0, `无 JS 控制台错误${errors.length ? ': ' + errors.slice(0, 3).join(' | ') : ''}`);

  await browser.close();
  console.log(process.exitCode ? '\n有失败项' : '\n全部通过');
})().catch((e) => { console.error(e); process.exit(1); });
