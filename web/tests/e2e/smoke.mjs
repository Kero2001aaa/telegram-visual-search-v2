import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';
import { chromium } from 'playwright';

const baseUrl = process.env.TVS_E2E_BASE_URL || 'http://127.0.0.1:8765';
const ownsServer = !process.env.TVS_E2E_BASE_URL;
let server = null;
let browser = null;

async function waitForHealth(url, timeoutMs = 30000) {
  const deadline = Date.now() + timeoutMs;
  let lastError = null;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(new URL('/health', url));
      if (response.ok) return;
      lastError = new Error(`Health endpoint returned HTTP ${response.status}`);
    } catch (error) {
      lastError = error;
    }
    await delay(250);
  }
  throw lastError || new Error('Application did not become healthy in time');
}

try {
  if (ownsServer) {
    server = spawn('python', ['-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', '8765'], {
      cwd: new URL('../../..', import.meta.url),
      env: { ...process.env, PYTHONPATH: '.', TVS_E2E: '1' },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let serverOutput = '';
    server.stdout.on('data', (chunk) => { serverOutput = (serverOutput + chunk.toString()).slice(-4000); });
    server.stderr.on('data', (chunk) => { serverOutput = (serverOutput + chunk.toString()).slice(-4000); });
    await waitForHealth(baseUrl).catch((error) => {
      throw new Error(`${error.message}\n${serverOutput}`);
    });
  }

  browser = await chromium.launch({ headless: true });
  const page = await browser.newPage();
  const pageErrors = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));
  await page.route('**/api/**', async (route) => {
    const requestUrl = new URL(route.request().url());
    if (requestUrl.pathname === '/api/state') {
      await route.fulfill({ status: 401, contentType: 'application/json', body: JSON.stringify({ detail: 'Locked' }) });
      return;
    }
    await route.fulfill({ status: 401, contentType: 'application/json', body: JSON.stringify({ detail: 'Unauthorized in browser smoke test' }) });
  });

  await page.goto(baseUrl, { waitUntil: 'domcontentloaded' });
  await page.locator('#unlock-panel').waitFor({ state: 'visible', timeout: 15000 });
  assert.equal(await page.locator('#app-password').isVisible(), true);
  assert.equal(await page.locator('#unlock-form').isVisible(), true);
  assert.equal(await page.locator('#unlock-form button[type="submit"]').isVisible(), true);
  assert.deepEqual(pageErrors, [], 'Browser application raised uncaught page errors');
  console.log('Playwright E2E passed: production bundle loads, health endpoint responds, and locked workspace renders the unlock form.');
} finally {
  if (browser) await browser.close();
  if (server) {
    server.kill('SIGTERM');
    await Promise.race([
      new Promise((resolve) => server.once('exit', resolve)),
      delay(5000),
    ]);
    if (server.exitCode === null) server.kill('SIGKILL');
  }
}
