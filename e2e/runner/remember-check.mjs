// Checks that a site entry produced by SiteMemory.siteEntryFor() makes the background script
// auto-enable FastStream on a later visit (no icon click). Usage: node remember-check.mjs
import {chromium} from 'playwright';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {siteEntryFor} from '../../chrome/background/SiteMemory.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../..');
const extensionPath = path.join(root, 'chrome');
const port = 8797;
const pageUrl = `http://localhost:${port}/site/${process.argv[2] || 'tough'}.html`;

const server = spawn(process.execPath, [path.join(root, 'e2e/server.mjs'), '--port', String(port)], {stdio: 'ignore'});
await new Promise((r) => setTimeout(r, 600));
const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fs-remember-'));
const context = await chromium.launchPersistentContext(userDataDir, {
  headless: true, channel: 'chromium',
  args: [`--disable-extensions-except=${extensionPath}`, `--load-extension=${extensionPath}`],
});
const hasPlayer = (page, id) => page.frames().some((f) => f.url().startsWith(`chrome-extension://${id}/player/index.html`));
try {
  let [worker] = context.serviceWorkers();
  if (!worker) worker = await context.waitForEvent('serviceworker');
  const id = new URL(worker.url()).host;
  const entry = siteEntryFor(pageUrl);
  const setOpts = async (list) => {
    const setup = await context.newPage();
    await setup.goto(`chrome-extension://${id}/player/options/index.html`);
    const stored = await setup.evaluate(async (list) => {
      const s = await chrome.storage.local.get('options');
      const o = s.options ? JSON.parse(s.options) : {};
      o.autoEnableURLs = list;
      await chrome.storage.local.set({options: JSON.stringify(o)});
      await chrome.runtime.sendMessage({type: 'LOAD_OPTIONS', time: Date.now()});
      return {remember: o.rememberEnabledSites, checkbox: document.getElementById('rememberenabledsites')?.checked};
    }, list);
    await setup.close();
    return stored;
  };
  const visit = async () => {
    const page = await context.newPage();
    await page.goto(pageUrl);
    const deadline = Date.now() + 15000;
    while (!hasPlayer(page, id) && Date.now() < deadline) await page.waitForTimeout(250);
    const on = hasPlayer(page, id);
    await page.close();
    return on;
  };
  const before = await visit();
  const opt = await setOpts([entry]);
  const remembered = await visit();
  await setOpts([]);
  const forgotten = await visit();
  console.log(JSON.stringify({entry, optionDefault: opt, notRemembered: before, remembered, afterForget: forgotten}));
} finally {
  await context.close();
  server.kill();
  fs.rmSync(userDataDir, {recursive: true, force: true});
}
