#!/usr/bin/env node
// Faint-speech benchmark: does the speech-to-text model hear quiet speech, and does
// the extension's skip gate (hasAudibleSound) let that speech through? Also checks
// that background-only audio comes back empty. Calls the real provider API (about $0.01).
//
// Usage: node e2e/faint/bench.mjs [--provider experientiallabs] [--model gpt-4o-mini-transcribe]
// Needs: e2e/fixtures/out/work/uNN.aiff (node e2e/fixtures/make-fixtures.mjs), ffmpeg,
// key in ~/.config/subtitle-extension/<provider>_key.

import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {computeFrameEnergies, hasAudibleSound} from '../../chrome/player/transcription/AudioChunker.mjs';
import {isHallucination} from '../../chrome/player/transcription/CueBuilder.mjs';
import {TranscriptionProvider} from '../../chrome/player/transcription/TranscriptionProvider.mjs';
import {encodeWav} from '../../chrome/player/transcription/WavEncoder.mjs';

const execFileP = promisify(execFile);
const HERE = path.dirname(fileURLToPath(import.meta.url));
const WORK = path.join(HERE, '../fixtures/out/work');
const FFMPEG = process.env.FFMPEG || '/usr/local/bin/ffmpeg';
const SR = 16000;

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, all) => {
  if (a.startsWith('--')) acc.push([a.slice(2), all[i + 1]]);
  return acc;
}, []));
const providerName = args.provider || 'experientiallabs';
const apiKey = fs.readFileSync(path.join(os.homedir(), `.config/subtitle-extension/${providerName}_key`), 'utf8').trim();
const provider = TranscriptionProvider.fromSettings({provider: providerName, model: args.model || ''}, apiKey);

// 5 English + 5 Japanese lines from the e2e programme.
const UTTS = [
  ['04', 'en'], ['10', 'en'], ['15', 'en'], ['20', 'en'], ['24', 'en'],
  ['01', 'ja'], ['05', 'ja'], ['07', 'ja'], ['12', 'ja'], ['18', 'ja'],
];
// speechDb = level of the voiced part of the speech; bedDb = RMS of the background.
const CONDITIONS = [
  {name: 'quiet -45 / noise -62', speechDb: -45, bed: 'noise', bedDb: -62},
  {name: 'faint -55 / noise -68', speechDb: -55, bed: 'noise', bedDb: -68},
  {name: 'very faint -63 / noise -75', speechDb: -63, bed: 'noise', bedDb: -75},
  {name: 'under music -46 / music -38', speechDb: -46, bed: 'music', bedDb: -38},
  {name: 'faint -55 after loud music -20', speechDb: -55, bed: 'noise', bedDb: -68, loudDb: -20},
];
const BED_ONLY = [
  {name: 'noise only -62', bed: 'noise', bedDb: -62},
  {name: 'noise only -75', bed: 'noise', bedDb: -75},
  {name: 'music only -38', bed: 'music', bedDb: -38},
];

async function readMono16k(file, inputArgs = []) {
  const {stdout} = await execFileP(FFMPEG, ['-v', 'error', ...inputArgs, '-i', file, '-ac', '1', '-ar', String(SR), '-f', 'f32le', '-'], {encoding: 'buffer', maxBuffer: 1 << 28});
  return new Float32Array(stdout.buffer, stdout.byteOffset, stdout.byteLength / 4).slice();
}

function rms(a) {
  let s = 0;
  for (const v of a) s += v * v;
  return Math.sqrt(s / Math.max(1, a.length));
}

// RMS of 20 ms frames within 30 dB of the loudest one (the voiced part).
function activeDb(a) {
  const e = computeFrameEnergies(a, SR, 20);
  const top = Math.max(...e);
  const p = Array.from(e).filter((x) => x > top - 30).map((x) => 10 ** (x / 10));
  return 10 * Math.log10(p.reduce((s, x) => s + x, 0) / p.length);
}

function pinkNoise(n, seed) {
  // Paul Kellet's filter over seeded white noise.
  let a = seed >>> 0;
  const rand = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (((t ^ (t >>> 14)) >>> 0) / 4294967296) * 2 - 1;
  };
  const out = new Float32Array(n);
  let b0 = 0; let b1 = 0; let b2 = 0;
  for (let i = 0; i < n; i++) {
    const w = rand();
    b0 = 0.99765 * b0 + w * 0.0990460;
    b1 = 0.96300 * b1 + w * 0.2965164;
    b2 = 0.57000 * b2 + w * 1.0526913;
    out[i] = b0 + b1 + b2 + w * 0.1848;
  }
  return out;
}

function bedOf(kind, n, levelDb, music, seed) {
  const src = kind === 'music' ? Float32Array.from({length: n}, (_, i) => music[(i + seed * 997) % music.length]) : pinkNoise(n, seed);
  const g = 10 ** (levelDb / 20) / rms(src);
  return src.map((v) => v * g);
}

function mix(speech, cond, music, seed) {
  const pad = Math.round(0.7 * SR);
  const n = speech.length + 2 * pad;
  const out = bedOf(cond.bed, n, cond.bedDb, music, seed);
  const g = 10 ** ((cond.speechDb - activeDb(speech)) / 20);
  for (let i = 0; i < speech.length; i++) out[pad + i] += speech[i] * g;
  if (!cond.loudDb) return out;
  // 2 s of loud music before the speech and 1 s after, in the same chunk.
  const pre = bedOf('music', 2 * SR, cond.loudDb, music, seed);
  const post = bedOf('music', SR, cond.loudDb, music, seed + 1);
  const joined = new Float32Array(pre.length + out.length + post.length);
  joined.set(pre, 0);
  joined.set(out, pre.length);
  joined.set(post, pre.length + out.length);
  return joined;
}

function normalize(t) {
  return String(t).normalize('NFKC').toLowerCase().replace(/[\s\p{P}\p{S}]+/gu, '')
      .replace(/[ァ-ヶ]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0x60));
}

function levenshtein(a, b) {
  const prev = Array.from({length: b.length + 1}, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    let diag = prev[0];
    prev[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const tmp = prev[j];
      prev[j] = Math.min(prev[j] + 1, prev[j - 1] + 1, diag + (a[i - 1] === b[j - 1] ? 0 : 1));
      diag = tmp;
    }
  }
  return prev[b.length];
}

function errorRate(ref, hyp, lang) {
  if (lang === 'ja') {
    const r = Array.from(normalize(ref));
    return Math.min(1, levenshtein(r, Array.from(normalize(hyp))) / r.length);
  }
  const words = (s) => s.toLowerCase().replace(/[^\p{L}\p{N}\s']/gu, ' ').split(/\s+/).filter(Boolean);
  const r = words(ref);
  return Math.min(1, levenshtein(r, words(hyp)) / r.length);
}

async function transcribe(samples) {
  try {
    const r = await provider.transcribe(encodeWav(samples, SR), {});
    return r.text;
  } catch (e) {
    return `<<error ${e.message}>>`;
  }
}

async function pool(tasks, size) {
  const results = new Array(tasks.length);
  let next = 0;
  await Promise.all(Array.from({length: size}, async () => {
    while (next < tasks.length) {
      const i = next++;
      results[i] = await tasks[i]();
    }
  }));
  return results;
}

async function main() {
  const music = await readMono16k(path.join(WORK, 'music.f32'), ['-f', 'f32le', '-ar', '48000', '-ac', '2']);
  const speeches = await Promise.all(UTTS.map(([id]) => readMono16k(path.join(WORK, `u${id}.aiff`))));
  const refs = UTTS.map(([id]) => fs.readFileSync(path.join(WORK, `text/u${id}.txt`), 'utf8').replace(/\s*\n\s*/g, ' ').trim());

  const tasks = [];
  const rows = [];
  CONDITIONS.forEach((cond, ci) => {
    UTTS.forEach(([id, lang], ui) => {
      const raw = mix(speeches[ui], cond, music, ci * 100 + ui);
      const row = {cond: cond.name, id, lang, gate: hasAudibleSound(raw, SR)};
      rows.push(row);
      tasks.push(async () => (row.text = await transcribe(raw)));
    });
  });
  const bedRows = [];
  BED_ONLY.forEach((cond, ci) => {
    for (let k = 0; k < 3; k++) {
      const raw = bedOf(cond.bed, 6 * SR, cond.bedDb, music, 7000 + ci * 10 + k);
      const row = {cond: cond.name, gate: hasAudibleSound(raw, SR)};
      bedRows.push(row);
      tasks.push(async () => (row.text = await transcribe(raw)));
    }
  });

  console.log(`provider ${providerName}, model ${args.model || '(preset)'}: ${tasks.length} requests`);
  await pool(tasks, 4);

  console.log('\nSpeech clips. err = WER (en) / CER (ja), 1.0 = nothing right. empty = model returned no usable text.');
  console.log('"lost to gate" = the model heard it but the extension would never send it.');
  console.log('condition'.padEnd(34) + 'err   empty  gate pass  lost to gate');
  for (const cond of CONDITIONS) {
    const rs = rows.filter((r) => r.cond === cond.name);
    const err = rs.reduce((s, r) => s + errorRate(refs[UTTS.findIndex(([id]) => id === r.id)], r.text || '', r.lang), 0) / rs.length;
    const heard = (r) => r.text && !isHallucination(r.text);
    console.log(cond.name.padEnd(34) + err.toFixed(2).padEnd(6) +
      `${rs.filter((r) => !heard(r)).length}/${rs.length}`.padEnd(7) +
      `${rs.filter((r) => r.gate).length}/${rs.length}`.padEnd(11) +
      `${rs.filter((r) => heard(r) && !r.gate).length}/${rs.length}`);
  }
  console.log('\nBackground only (should stay empty; text here = invented subtitles)');
  for (const r of bedRows) console.log(`${r.cond.padEnd(18)} gate ${r.gate ? 'pass' : 'skip'}  text: ${JSON.stringify(r.text)}`);
  if (args.verbose) {
    console.log('\nAll speech outputs');
    for (const r of rows) console.log(`${r.cond} u${r.id}: ${r.text}`);
  }
  fs.writeFileSync(path.join(HERE, `result-${providerName}-${args.model || 'preset'}.json`), JSON.stringify({rows, bedRows}, null, 1));
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
