// Opens a throwaway Chromium window with the unpacked extension loaded and AI subtitles
// configured (key + provider), for manual testing. Fresh profile each time, so no old
// transcript cache. Closing the window ends the script.
//
// Usage: node open-browser.mjs [--provider experientiallabs] [--model gpt-4o-mini-transcribe]
//        [--translate English] [--url https://...]
// The key is read from ~/.config/subtitle-extension/<provider>_key (never from the repo).
import {chromium} from 'playwright';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const extensionPath = path.resolve(here, '../../chrome');
const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, all) => {
  if (a.startsWith('--')) acc.push([a.slice(2), all[i + 1] && !all[i + 1].startsWith('--') ? all[i + 1] : true]);
  return acc;
}, []));
const provider = args.provider || 'experientiallabs';
const apiKey = fs.readFileSync(path.join(os.homedir(), `.config/subtitle-extension/${provider}_key`), 'utf8').trim();

const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fs-manual-'));
const context = await chromium.launchPersistentContext(userDataDir, {
  headless: false,
  channel: 'chromium',
  viewport: null,
  args: [
    `--disable-extensions-except=${extensionPath}`,
    `--load-extension=${extensionPath}`,
    '--window-size=1400,900',
  ],
});

let [worker] = context.serviceWorkers();
if (!worker) worker = await context.waitForEvent('serviceworker');
const extensionId = new URL(worker.url()).host;

// Same storage writes the options page makes.
const setup = await context.newPage();
await setup.goto(`chrome-extension://${extensionId}/player/options/index.html`);
await setup.evaluate(async ({apiKey, provider, model, translateTo}) => {
  const stored = await chrome.storage.local.get('options');
  const options = stored.options ? JSON.parse(stored.options) : {};
  options.aiSubtitles = {
    ...(options.aiSubtitles || {}),
    autoGenerate: true,
    provider,
    model,
    preciseTiming: true,
    translateTo,
    lookaheadSeconds: 120,
    concurrency: 3,
  };
  await chrome.storage.local.set({options: JSON.stringify(options), aiSubtitlesApiKey: apiKey});
  await chrome.runtime.sendMessage({type: 'LOAD_OPTIONS', time: Date.now()});
}, {apiKey, provider, model: args.model || '', translateTo: args.translate || ''});
await setup.close();

const page = context.pages()[0] || await context.newPage();
await page.goto(args.url || 'about:blank');
await page.bringToFront();
console.log(`ready: extension ${extensionId}, provider ${provider}, profile ${userDataDir}`);

context.on('close', () => {
  fs.rmSync(userDataDir, {recursive: true, force: true});
  process.exit(0);
});
