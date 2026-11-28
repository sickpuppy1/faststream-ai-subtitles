// Visual check for the subtitle speech graph: loads the mp4 fixture, adds a synthetic
// subtitle track (talk / silence / talk pattern + a Japanese track), hovers the seek bar,
// and saves screenshots. Usage: node graph-check.mjs [outDir]
import {chromium} from 'playwright';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../..');
const extensionPath = path.join(root, 'chrome');
const outDir = process.argv[2] || '/tmp/subgraph-check';
const port = 8799;

const server = spawn(process.execPath, [path.join(root, 'e2e/server.mjs'), '--port', String(port)], {stdio: 'ignore'});
await new Promise((r) => setTimeout(r, 600));
const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fs-graph-'));
const context = await chromium.launchPersistentContext(userDataDir, {
  headless: true,
  channel: 'chromium',
  args: [`--disable-extensions-except=${extensionPath}`, `--load-extension=${extensionPath}`],
  viewport: {width: 1280, height: 720},
});
const errors = [];
try {
  let [worker] = context.serviceWorkers();
  if (!worker) worker = await context.waitForEvent('serviceworker');
  const id = new URL(worker.url()).host;
  const page = await context.newPage();
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await page.goto(`chrome-extension://${id}/player/index.html#http://localhost:${port}/fixtures/out/mp4/video.mp4`);
  await page.waitForFunction(() => window.fastStream && window.fastStream.duration > 0, null, {timeout: 30000});

  const info = await page.evaluate(async () => {
    const {SubtitleTrack} = await import('./SubtitleTrack.mjs');
    const fs = window.fastStream;
    const d = fs.duration;
    const en = new SubtitleTrack('Synthetic EN', 'en');
    const ja = new SubtitleTrack('Synthetic JA', 'ja');
    const enCues = [];
    const jaCues = [];
    for (let t = 0; t < d; t += 3) {
      const phase = (t / d);
      if (phase > 0.35 && phase < 0.5) continue; // silent stretch
      const words = phase < 0.2 ? 12 : phase > 0.75 ? 3 : 6; // dense / sparse / medium
      enCues.push(SubtitleTrack.makeCue(t, t + 2.5, Array(words).fill('word').join(' ')));
      if (phase > 0.55 && phase < 0.7) jaCues.push(SubtitleTrack.makeCue(t, t + 2.5, 'これは日本語の字幕です'));
    }
    en.appendCues(enCues);
    ja.appendCues(jaCues);
    fs.interfaceController.subtitlesManager.addTrack(en);
    fs.interfaceController.subtitlesManager.addTrack(ja);
    return {duration: d, tracks: fs.interfaceController.subtitlesManager.tracks.length};
  });
  await page.waitForTimeout(800);

  const bar = page.locator('.mainplayer .fluid_controls_progress_container');
  const box = await bar.boundingBox();
  // show controls, then hover the bar
  await page.mouse.move(640, 360);
  await page.waitForTimeout(300);
  await page.screenshot({path: path.join(outDir, 'no-hover.png'), clip: {x: 0, y: 560, width: 1280, height: 160}});
  await page.mouse.move(box.x + box.width * 0.3, box.y + box.height / 2);
  await page.waitForTimeout(500);
  await page.screenshot({path: path.join(outDir, 'hover.png'), clip: {x: 0, y: 560, width: 1280, height: 160}});

  const state = await page.evaluate(() => {
    const svg = document.querySelector('.subtitle_graph');
    const cs = getComputedStyle(svg);
    return {display: cs.display, opacity: cs.opacity, d: svg.querySelector('path').getAttribute('d')?.slice(0, 80), rect: svg.getBoundingClientRect().toJSON()};
  });
  console.log(JSON.stringify({info, box, state, errors}, null, 1));
} finally {
  await context.close();
  server.kill();
  fs.rmSync(userDataDir, {recursive: true, force: true});
}
