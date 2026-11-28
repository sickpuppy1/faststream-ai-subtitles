#!/usr/bin/env node
// Speed of the speech denoiser per 15.5 s window, in headless Chromium (the real module worker,
// started the way DenoiseClient.mjs starts it) and in Node, for one or two copies of the repo.
// With two roots each window goes to root 0 and then to root 1, one job at a time, so both are
// measured under the same machine load and the per-window ratio root0/root1 is the speed-up.
//
// Usage: node e2e/faint/denoise-speed.mjs [--roots /data/agents/speed/base,/work] [--labels before,after]
//            [--windows 12] [--audio <wav>] [--mode chromium|node] [--delay-ms 1500] [--dump <dir>] [--out <json>]
//        node e2e/faint/denoise-speed.mjs --compare <dumpDirA> <dumpDirB>
// --audio     16 kHz mono: a 16-bit PCM WAV, or raw little-endian Float32 named *.f32 (what /data/corpus/clips holds).
// --delay-ms  Chromium: time between starting a root's worker and its first job (the engine warms the worker up
//             ahead of the first chunk). 0 = the first job is posted straight after `new Worker()`.
// --dump      Writes <dir>/<label>/win-<i>.f32 (each root's output) and <dir>/input/win-<i>.f32, raw LE Float32.
// --compare   How far two dumped label directories are apart, per window (inputs come from <dir>/../input).
// Exits non-zero when a worker answers {error}, fails to load, or stays silent for 20 s.

import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath, pathToFileURL} from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SR = 16000;
// The engine reads NEXT_CHUNK.maxSec + 0.5 s ahead and cuts near NEXT_CHUNK.targetSec (TranscriptionEngine.mjs).
const WINDOW_SEC = 15.5;
const HOP_SEC = 8;
const JOB_TIMEOUT_MS = 20000;
// A 'long: music snr 0' scene of /data/corpus/manifest.json: 62.4 s of speech with music as loud as the speech.
const DEFAULT_AUDIO = '/data/corpus/clips/01424.f32';
const WORKER_PATH = 'chrome/player/transcription/denoise/DenoiseWorker.mjs';
const MODEL_MIX = 0.5; // SpeechDenoiser.MODEL_MIX, the share of denoised signal in what the speech model gets
const OPTIONS = ['roots', 'labels', 'windows', 'audio', 'mode', 'delay-ms', 'dump', 'out'];
const MIME = {
  '.mjs': 'text/javascript',
  '.js': 'text/javascript',
  '.wasm': 'application/wasm',
  '.weights': 'application/octet-stream',
  '.json': 'application/json',
};
// The extension's own policy for its pages (chrome/manifest.json), so the worker is held to the same rules here.
const EXTENSION_CSP = 'script-src \'self\' \'wasm-unsafe-eval\'; object-src \'self\';';

function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i++) {
    const key = argv[i].startsWith('--') ? argv[i].slice(2) : null;
    if (key === 'compare') {
      args.compare = [argv[i + 1], argv[i + 2]];
      if (!args.compare[0] || !args.compare[1]) throw new Error('--compare needs two dump directories');
      i += 2;
    } else if (OPTIONS.includes(key) && argv[i + 1] !== undefined) {
      args[key] = argv[++i];
    } else {
      throw new Error(`unknown or incomplete argument "${argv[i]}" (options: ${OPTIONS.map((o) => '--' + o).join(' ')} --compare)`);
    }
  }
  return args;
}

function bytesOf(floats) {
  return Buffer.from(floats.buffer, floats.byteOffset, floats.byteLength);
}

function readF32(file) {
  const bytes = fs.readFileSync(file);
  const count = Math.floor(bytes.length / 4);
  return new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + count * 4));
}

function readWav(bytes, file) {
  let fmt = null;
  let data = null;
  for (let at = 12; at + 8 <= bytes.length && !data;) {
    const id = bytes.toString('latin1', at, at + 4);
    const size = bytes.readUInt32LE(at + 4);
    if (id === 'fmt ') {
      fmt = {format: bytes.readUInt16LE(at + 8), channels: bytes.readUInt16LE(at + 10), rate: bytes.readUInt32LE(at + 12), bits: bytes.readUInt16LE(at + 22)};
    }
    if (id === 'data') data = bytes.subarray(at + 8, Math.min(bytes.length, at + 8 + size));
    at += 8 + size + (size % 2);
  }
  if (!fmt || !data) throw new Error(`${file}: no fmt and data chunk found`);
  if (fmt.format !== 1 || fmt.bits !== 16 || fmt.channels !== 1 || fmt.rate !== SR) {
    throw new Error(`${file}: need 16-bit PCM, mono, ${SR} Hz; this is format ${fmt.format}, ${fmt.bits} bit, ${fmt.channels} channel(s), ${fmt.rate} Hz`);
  }
  const out = new Float32Array(data.length >> 1);
  for (let i = 0; i < out.length; i++) out[i] = data.readInt16LE(i * 2) / 32768;
  return out;
}

function readAudio(file) {
  const bytes = fs.readFileSync(file);
  if (bytes.length >= 12 && bytes.toString('latin1', 0, 4) === 'RIFF' && bytes.toString('latin1', 8, 12) === 'WAVE') return readWav(bytes, file);
  if (path.extname(file) === '.f32') return readF32(file);
  throw new Error(`${file}: neither a RIFF/WAVE file nor raw Float32 (*.f32)`);
}

/** 15.5 s windows whose starts are 8 s apart, wrapping around the end of the clip. */
function cutWindows(clip, count) {
  const length = Math.round(WINDOW_SEC * SR);
  const windows = [];
  for (let i = 0; i < count; i++) {
    const start = (i * HOP_SEC * SR) % clip.length;
    const samples = new Float32Array(length);
    for (let j = 0; j < length; j++) samples[j] = clip[(start + j) % clip.length];
    windows.push(samples);
  }
  return windows;
}

/**
 * Runs inside the page. Self-contained, because Playwright sends its source text there.
 * Each root's worker is started `delayMs` before that root's first job, while the other root's worker
 * is idle or not started yet, so neither start-up overlaps the other root's measurements.
 */
async function pageMain({rootCount, windowCount, delayMs, timeoutMs, workerPath, upload}) {
  const inputs = [];
  for (let i = 0; i < windowCount; i++) {
    const response = await fetch(`/win/${i}.f32`);
    inputs.push(new Float32Array(await response.arrayBuffer()));
  }

  const start = (r) => {
    const client = {worker: null, onAnswer: null, broken: null, nextId: 1};
    // As DenoiseClient.mjs does, with the URL under this root's prefix.
    client.worker = new Worker(`/r${r}/${workerPath}`, {type: 'module'});
    client.worker.onmessage = (event) => {
      const at = performance.now();
      if (client.onAnswer) client.onAnswer(event.data, at);
    };
    client.worker.onerror = (event) => {
      client.broken = `worker error: ${(event && event.message) || 'the worker script could not be loaded or threw'}`;
      if (client.onAnswer) client.onAnswer({failure: client.broken}, 0);
    };
    return client;
  };

  const job = (client, samples) => new Promise((resolve) => {
    if (client.broken) {
      resolve({error: client.broken});
      return;
    }
    const id = client.nextId++;
    let timer = null;
    const done = (answer) => {
      clearTimeout(timer);
      client.onAnswer = null;
      resolve(answer);
    };
    timer = setTimeout(() => done({error: `no answer within ${timeoutMs} ms`}), timeoutMs);
    client.onAnswer = (data, at) => {
      if (data.failure) {
        done({error: data.failure});
      } else if (data.id !== id) {
        // Not ours; keep waiting.
      } else if (data.error) {
        done({error: `the worker answered {error: ${JSON.stringify(data.error)}}`});
      } else if (!(data.clean instanceof Float32Array) || data.clean.length !== samples.length) {
        done({error: `the answer has no "clean" Float32Array of ${samples.length} samples`});
      } else if (typeof data.ms !== 'number' || !isFinite(data.ms)) {
        done({error: 'the answer has no numeric "ms"'});
      } else {
        done({ms: data.ms, roundTripMs: at - started, clean: data.clean});
      }
    };
    const started = performance.now();
    // A copy is sent as a transferable, like DenoiseClient.clean().
    const copy = samples.slice();
    client.worker.postMessage({id, samples: copy}, [copy.buffer]);
  });

  const clients = [];
  const rows = [];
  let failure = null;
  for (let i = 0; i < windowCount && !failure; i++) {
    const row = [];
    for (let r = 0; r < rootCount && !failure; r++) {
      if (i === 0) {
        clients[r] = start(r);
        if (delayMs > 0) await new Promise((resolve) => setTimeout(resolve, delayMs));
      }
      const answer = await job(clients[r], inputs[i]);
      if (answer.error) {
        failure = {root: r, window: i, error: answer.error};
      } else {
        row.push({ms: answer.ms, roundTripMs: answer.roundTripMs});
        if (upload) await fetch(`/out/${r}/${i}`, {method: 'POST', body: answer.clean});
      }
    }
    rows.push(row);
  }
  for (const client of clients) client.worker.terminate();
  return {rows, failure};
}

async function runChromium(roots, windows, delayMs, keepOutputs) {
  // Playwright is installed for the end-to-end runner only.
  const {chromium} = createRequire(path.join(HERE, '../runner/package.json'))('playwright');
  const outputs = roots.map(() => []);
  const notFound = [];
  const server = http.createServer((req, res) => {
    const pathname = new URL(req.url, 'http://localhost').pathname;
    const send = (status, type, body) => {
      const bytes = Buffer.from(body);
      res.writeHead(status, {'Content-Type': type, 'Content-Length': bytes.length, 'Cache-Control': 'no-store', 'Content-Security-Policy': EXTENSION_CSP});
      res.end(bytes);
    };
    const windowMatch = /^\/win\/(\d+)\.f32$/.exec(pathname);
    const outMatch = /^\/out\/(\d+)\/(\d+)$/.exec(pathname);
    const rootMatch = /^\/r(\d+)\/(.+)$/.exec(pathname);
    if (pathname === '/') {
      send(200, 'text/html', '<!doctype html><title>denoise-speed</title><link rel="icon" href="data:,">');
    } else if (windowMatch && windows[Number(windowMatch[1])]) {
      send(200, 'application/octet-stream', bytesOf(windows[Number(windowMatch[1])]));
    } else if (outMatch && req.method === 'POST' && outputs[Number(outMatch[1])]) {
      const chunks = [];
      req.on('data', (chunk) => chunks.push(chunk));
      req.on('end', () => {
        outputs[Number(outMatch[1])][Number(outMatch[2])] = Buffer.concat(chunks);
        send(200, 'text/plain', 'ok');
      });
    } else {
      const root = rootMatch ? roots[Number(rootMatch[1])] : null;
      const file = root ? path.join(root, decodeURIComponent(rootMatch[2])) : null;
      if (file && file.startsWith(root + path.sep) && fs.existsSync(file) && fs.statSync(file).isFile()) {
        send(200, MIME[path.extname(file)] || 'application/octet-stream', fs.readFileSync(file));
      } else {
        notFound.push(`${req.method} ${pathname}`);
        send(404, 'text/plain', 'not found');
      }
    }
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const browser = await chromium.launch({headless: true, channel: 'chromium'});
  try {
    const page = await browser.newPage();
    const log = [];
    page.on('console', (message) => log.push(`console.${message.type()}: ${message.text()}`));
    page.on('pageerror', (error) => log.push(`page error: ${error.message}`));
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    const config = {rootCount: roots.length, windowCount: windows.length, delayMs, timeoutMs: JOB_TIMEOUT_MS, workerPath: WORKER_PATH, upload: keepOutputs};
    const {rows, failure} = await page.evaluate(pageMain, config);
    if (failure) failure.details = [...log, ...notFound.map((line) => `HTTP 404: ${line}`)];
    return {rows, failure, outputs, engine: `Chromium ${browser.version()}`};
  } finally {
    await browser.close();
    server.close();
  }
}

async function runNode(roots, windows, keepOutputs) {
  const sides = [];
  for (const root of roots) {
    // By absolute file URL, so two different roots never share module instances.
    const {model} = await import(pathToFileURL(path.join(root, 'e2e/faint/pipelines.mjs')).href);
    const {denoise} = await import(pathToFileURL(path.join(root, 'chrome/player/transcription/denoise/SpeechDenoiser.mjs')).href);
    sides.push({denoise, model: await model()});
  }
  const outputs = roots.map(() => []);
  const rows = [];
  let failure = null;
  for (let i = 0; i < windows.length && !failure; i++) {
    const row = [];
    for (let r = 0; r < roots.length && !failure; r++) {
      const samples = windows[i].slice();
      try {
        const started = performance.now();
        const clean = await sides[r].denoise(sides[r].model, samples);
        const ms = performance.now() - started;
        if (!(clean instanceof Float32Array) || clean.length !== samples.length) throw new Error(`denoise() did not return a Float32Array of ${samples.length} samples`);
        row.push({ms});
        if (keepOutputs) outputs[r][i] = Buffer.from(bytesOf(clean));
      } catch (e) {
        failure = {root: r, window: i, error: `denoise() threw: ${e.message}`, details: [String(e.stack)]};
      }
    }
    rows.push(row);
  }
  return {rows, failure, outputs, engine: `Node ${process.version}`};
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/** First window, second window, and the rest ("steady": windows 3..N). */
function summarize(values) {
  const steady = values.slice(2);
  return {
    first: values[0] ?? null,
    second: values[1] ?? null,
    steadyMedian: steady.length ? median(steady) : null,
    steadyMin: steady.length ? Math.min(...steady) : null,
    steadyMax: steady.length ? Math.max(...steady) : null,
  };
}

function table(rows) {
  const widths = rows[0].map((_, c) => Math.max(...rows.map((row) => row[c].length)));
  return rows.map((row) => row.map((cell, c) => c === 0 ? cell.padEnd(widths[c]) : cell.padStart(widths[c])).join('   ').trimEnd()).join('\n');
}

function num(value, digits = 1) {
  return value === null || value === undefined ? '-' : value.toFixed(digits);
}

function printReport(result) {
  const {roots, ratio} = result;
  const measures = result.mode === 'chromium' ? [['ms', 'worker ms'], ['roundTripMs', 'round trip ms']] : [['ms', 'denoise() ms']];
  const pair = ratio ? `${roots[0].label}/${roots[1].label}` : null;
  const last = result.windows;

  console.log(`denoise-speed: ${result.mode} (${result.engine}), ${last} windows of ${WINDOW_SEC} s with starts ${HOP_SEC} s apart` +
      (result.mode === 'chromium' ? `, first job ${result.delayMs} ms after the worker starts` : ''));
  console.log(`audio: ${result.audio.file} (${result.audio.seconds.toFixed(1)} s, ${SR} Hz mono)`);
  for (const root of roots) console.log(`${root.label} = ${root.root}`);
  console.log(`load average ${result.machine.loadBefore.toFixed(1)} before, ${result.machine.loadAfter.toFixed(1)} after, on ${result.machine.cpus} cores\n`);

  const header = ['window'];
  for (const [, name] of measures) {
    for (const root of roots) header.push(`${root.label} ${name}`);
    if (pair) header.push(pair);
  }
  const rows = [header];
  for (let i = 0; i < Math.max(...roots.map((root) => root.ms.length)); i++) {
    const row = [String(i + 1)];
    for (const [key] of measures) {
      for (const root of roots) row.push(num(root[key][i]));
      if (pair) row.push(num(ratio[key].perWindow[i], 3));
    }
    rows.push(row);
  }
  console.log(table(rows) + '\n');

  const steady = `3..${Math.max(3, last)}`;
  const summary = [['', 'first', 'second', `median ${steady}`, `min ${steady}`, `max ${steady}`]];
  for (const root of roots) {
    for (const [key, name] of measures) {
      const s = root.summary[key];
      summary.push([`${root.label} ${name}`, num(s.first), num(s.second), num(s.steadyMedian), num(s.steadyMin), num(s.steadyMax)]);
    }
  }
  console.log(table(summary));
  if (pair && ratio.ms.perWindow.length) {
    const parts = measures.map(([key, name]) => `${name} x${num(ratio[key].steadyMedian, 3)} (first x${num(ratio[key].perWindow[0], 3)}, second x${num(ratio[key].perWindow[1], 3)})`);
    console.log(`\nspeed-up ${pair}, median of the per-window ratios over windows ${steady}: ${parts.join('; ')}`);
  }
}

/** One sample as the speech model gets it: mixForModel() into a Float32Array, then encodeWav(). */
function pcm16(clean, raw) {
  const mixed = Math.fround(MODEL_MIX * clean + (1 - MODEL_MIX) * raw);
  return Math.round(Math.min(1, Math.max(-1, mixed)) * 32767);
}

function compareDumps(dirA, dirB) {
  const list = (dir) => {
    const files = new Map();
    for (const name of fs.readdirSync(dir)) {
      const match = /^win-(\d+)\.f32$/.exec(name);
      if (match) files.set(Number(match[1]), path.join(dir, name));
    }
    return files;
  };
  const filesA = list(dirA);
  const filesB = list(dirB);
  const common = [...filesA.keys()].filter((i) => filesB.has(i)).sort((a, b) => a - b);
  if (!common.length) throw new Error(`no win-<i>.f32 file is present in both ${dirA} and ${dirB}`);
  const db = (value) => value === -Infinity ? '-inf dB' : value === Infinity ? '+inf dB' : `${value.toFixed(1)} dB`;
  console.log(`A = ${dirA}\nB = ${dirB}`);

  const worst = {maxAbs: 0, relDb: -Infinity};
  const total = {differing: 0, samples: 0, compared16: 0, identical: 0, problems: 0};
  for (const i of common) {
    const a = readF32(filesA.get(i));
    const b = readF32(filesB.get(i));
    const inputFile = [dirA, dirB].map((dir) => path.join(dir, '..', 'input', `win-${i}.f32`)).find((file) => fs.existsSync(file));
    const input = inputFile ? readF32(inputFile) : null;
    const n = Math.min(a.length, b.length);
    const useInput = Boolean(input) && input.length >= n;
    let maxAbs = 0;
    let sumDiff = 0;
    let sumA = 0;
    let differing = 0;
    let notFinite = 0;
    for (let k = 0; k < n; k++) {
      const diff = a[k] - b[k];
      if (!Number.isFinite(diff)) {
        // NaN or infinity in either file: never "the same", whatever the other one holds.
        notFinite++;
        differing++;
        continue;
      }
      if (Math.abs(diff) > maxAbs) maxAbs = Math.abs(diff);
      sumDiff += diff * diff;
      sumA += a[k] * a[k];
      if (useInput && pcm16(a[k], input[k]) !== pcm16(b[k], input[k])) differing++;
    }
    if (notFinite) maxAbs = Infinity;
    const relDb = sumDiff === 0 && !notFinite ? -Infinity : notFinite ? Infinity : 10 * Math.log10(sumDiff / sumA);
    const identical = a.length === b.length && bytesOf(a).equals(bytesOf(b));
    const notes = [];
    if (identical) notes.push('byte-identical');
    if (a.length !== b.length) notes.push(`LENGTHS DIFFER (${a.length} vs ${b.length} samples; the first ${n} are compared)`);
    if (notFinite) notes.push(`${notFinite} samples are NaN or infinite in A or B`);
    if (!useInput) notes.push('no usable ../input window, 16-bit samples not compared');
    console.log(`win-${i}: max abs diff ${maxAbs.toExponential(3)}, difference ${db(relDb)} relative to A, ` +
        `16-bit samples that differ ${useInput ? differing : '?'} / ${n}${notes.length ? ' [' + notes.join('; ') + ']' : ''}`);
    worst.maxAbs = Math.max(worst.maxAbs, maxAbs);
    worst.relDb = Math.max(worst.relDb, relDb);
    total.samples += n;
    if (useInput) {
      total.differing += differing;
      total.compared16 += n;
    }
    if (identical) total.identical++;
    if (a.length !== b.length || notFinite || !useInput) total.problems++;
  }
  const onlyOne = filesA.size + filesB.size - 2 * common.length;
  console.log(`summary over ${common.length} windows: worst max abs diff ${worst.maxAbs.toExponential(3)}, worst difference ${db(worst.relDb)} relative to A, ` +
      `16-bit samples that differ ${total.differing} / ${total.compared16} (${total.samples} samples compared as floats); ` +
      `${total.identical} of ${common.length} windows byte-identical` +
      (total.problems ? `; ${total.problems} windows with a problem noted above` : '') +
      (onlyOne ? `; ${onlyOne} windows are in only one of the two directories and were skipped` : ''));
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.compare) {
    compareDumps(path.resolve(args.compare[0]), path.resolve(args.compare[1]));
    return;
  }
  const mode = args.mode || 'chromium';
  if (mode !== 'chromium' && mode !== 'node') throw new Error('--mode is chromium or node');
  const roots = (args.roots || path.resolve(HERE, '../..')).split(',').map((root) => path.resolve(root));
  const labels = args.labels ? args.labels.split(',') : roots.map((_, r) => `root${r}`);
  if (roots.length > 2) throw new Error('--roots takes one or two directories');
  if (labels.length !== roots.length || new Set(labels).size !== labels.length || labels.some((label) => !/^[\w.-]+$/.test(label) || label === 'input')) {
    throw new Error('--labels needs one distinct name per root (letters, digits, . _ -; not "input")');
  }
  for (const root of roots) {
    const needed = mode === 'chromium' ? WORKER_PATH : 'e2e/faint/pipelines.mjs';
    if (!fs.existsSync(path.join(root, needed))) throw new Error(`${root} has no ${needed}`);
  }
  const windowCount = Number(args.windows ?? 12);
  const delayMs = Number(args['delay-ms'] ?? 1500);
  if (!Number.isInteger(windowCount) || windowCount < 1) throw new Error('--windows must be a whole number, 1 or more');
  if (!(delayMs >= 0)) throw new Error('--delay-ms must be 0 or more');

  const audioFile = path.resolve(args.audio || DEFAULT_AUDIO);
  const clip = readAudio(audioFile);
  if (!clip.length) throw new Error(`${audioFile} holds no audio`);
  const windows = cutWindows(clip, windowCount);
  if (mode === 'node' && roots.length === 2 && fs.realpathSync(roots[0]) === fs.realpathSync(roots[1])) {
    console.log(`note: both roots are the same directory, so Node loads its modules once and "${labels[1]}" runs code that "${labels[0]}" already warmed up (its first windows are not cold).`);
  }

  const loadBefore = os.loadavg()[0];
  const measured = mode === 'chromium' ? await runChromium(roots, windows, delayMs, Boolean(args.dump)) : await runNode(roots, windows, Boolean(args.dump));
  const keys = mode === 'chromium' ? ['ms', 'roundTripMs'] : ['ms'];
  const result = {
    tool: 'denoise-speed',
    date: new Date().toISOString(),
    mode,
    engine: measured.engine,
    audio: {file: audioFile, seconds: clip.length / SR},
    windowSec: WINDOW_SEC,
    hopSec: HOP_SEC,
    windows: windowCount,
    delayMs: mode === 'chromium' ? delayMs : null,
    machine: {cpus: os.cpus().length, loadBefore, loadAfter: os.loadavg()[0]},
    roots: roots.map((root, r) => {
      const side = {label: labels[r], root, summary: {}};
      for (const key of keys) {
        side[key] = measured.rows.filter((row) => row[r]).map((row) => row[r][key]);
        side.summary[key] = summarize(side[key]);
      }
      return side;
    }),
    ratio: null,
    failure: measured.failure ? {...measured.failure, label: labels[measured.failure.root], window: measured.failure.window + 1} : null,
  };
  if (roots.length === 2) {
    // root0 / root1 per window: above 1 means the second root is faster. The median leaves out windows 1 and 2.
    result.ratio = {};
    for (const key of keys) {
      const [a, b] = result.roots.map((side) => side[key]);
      const perWindow = b.map((value, i) => a[i] / value);
      result.ratio[key] = {perWindow, steadyMedian: perWindow.length > 2 ? median(perWindow.slice(2)) : null};
    }
  }

  if (result.roots[0].ms.length) printReport(result);
  if (args.dump) {
    const save = (label, i, bytes) => {
      fs.mkdirSync(path.join(args.dump, label), {recursive: true});
      fs.writeFileSync(path.join(args.dump, label, `win-${i}.f32`), bytes);
    };
    windows.forEach((samples, i) => save('input', i, bytesOf(samples)));
    measured.outputs.forEach((list, r) => list.forEach((bytes, i) => save(labels[r], i, bytes)));
    console.log(`\noutputs written to ${path.resolve(args.dump)}/{input,${labels.join(',')}}/win-<i>.f32`);
  }
  if (args.out) {
    fs.mkdirSync(path.dirname(path.resolve(args.out)), {recursive: true});
    fs.writeFileSync(args.out, JSON.stringify(result, null, 1) + '\n');
    console.log(`${args.dump ? '' : '\n'}report written to ${path.resolve(args.out)}`);
  }
  if (result.failure) {
    console.error(`\nFAILED: "${result.failure.label}" (${roots[measured.failure.root]}), window ${result.failure.window}: ${result.failure.error}`);
    for (const line of result.failure.details || []) console.error(`  ${line}`);
    process.exitCode = 1;
  }
}

main().catch((e) => {
  console.error(`denoise-speed: ${e.stack || e.message}`);
  process.exit(1);
});
