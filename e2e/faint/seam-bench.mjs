#!/usr/bin/env node
// Seam benchmark: runs one long programme with ground truth (e.g. the mixed-language fixture) through a
// pipeline several times, each time starting at a different offset (as after a seek). The offset moves
// every chunk cut, so the same lines meet cuts at many different places; one run only tests one set of cuts.
// Scores every line like e2e/runner/run.mjs does: the cues that overlap it against its text.
// Same cached API calls as degrade-bench.mjs (same cache keys).
//
// Usage: node e2e/faint/seam-bench.mjs --pcm <16 kHz mono f32> --truth <groundtruth.json> [--pipeline faint]
//   [--offsets 0,1.5,3,...] [--bed <f32> --bed-snr 0 | --pink-snr 5] [--tag name] [--results dir] [--cache dir]
//   [--provider experientiallabs] [--concurrency 4] [--verbose]
//   --bed / --bed-snr   mix a background (looped) under the programme; snr = speech level minus background level, dB.
//   --pink-snr          the same with seeded pink noise.
// Compare two result files line by line (paired, bootstrap interval):
//   node e2e/faint/seam-bench.mjs --compare <before.json> <after.json>
// The PCM is what the browser decodes: see e2e/README.md ("Seam benchmark") for how to get it.

import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {mergeSeam} from '../../chrome/player/transcription/CueBuilder.mjs';
import {TranscriptionProvider} from '../../chrome/player/transcription/TranscriptionProvider.mjs';
import {encodeWav} from '../../chrome/player/transcription/WavEncoder.mjs';
import {SR, activeDb, lin, pinkNoise, pool, readF32, rms, toDb} from './dsp.mjs';
import {PIPELINES} from './pipelines.mjs';

const argv = process.argv.slice(2);
const flag = (name, def) => {
  const i = argv.indexOf(`--${name}`);
  return i === -1 ? def : argv[i + 1];
};
const has = (name) => argv.includes(`--${name}`);
const mean = (xs) => (xs.length ? xs.reduce((s, x) => s + x, 0) / xs.length : NaN);
const pct = (x) => (x * 100).toFixed(1);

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

function lcsLength(a, b) {
  const prev = new Array(b.length + 1).fill(0);
  for (let i = 1; i <= a.length; i++) {
    let diag = 0;
    for (let j = 1; j <= b.length; j++) {
      const tmp = prev[j];
      prev[j] = a[i - 1] === b[j - 1] ? diag + 1 : Math.max(prev[j], prev[j - 1]);
      diag = tmp;
    }
  }
  return prev[b.length];
}

const units = (s, lang) => (lang === 'ja' ? Array.from(normalize(s)) :
  s.toLowerCase().replace(/[^\p{L}\p{N}\s']/gu, ' ').split(/\s+/).filter(Boolean));

// Paired comparison of two result files: per line and offset, change in recall and in error rate.
function compare(fileA, fileB) {
  const [a, b] = [fileA, fileB].map((f) => JSON.parse(fs.readFileSync(f, 'utf8')));
  let seed = 12345;
  const rand = () => {
    seed = (seed + 0x6d2b79f5) >>> 0;
    let t = Math.imul(seed ^ (seed >>> 15), seed | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const interval = (d) => {
    const means = [];
    for (let k = 0; k < 2000; k++) {
      let sum = 0;
      for (let i = 0; i < d.length; i++) sum += d[Math.floor(rand() * d.length)];
      means.push(sum / d.length);
    }
    means.sort((x, y) => x - y);
    return [means[50], means[1949]];
  };
  const key = (r) => `${r.offset}|${r.start}`;
  const byKey = new Map(b.rows.map((r) => [key(r), r]));
  console.log(`paired: ${path.basename(fileB)} minus ${path.basename(fileA)} (one unit = one line at one offset)`);
  console.log('lang  n     recalled        recall mean      change [95% interval]        error mean       change [95% interval]');
  for (const lang of ['ja', 'en', 'all']) {
    const pairs = a.rows.filter((r) => (lang === 'all' || r.lang === lang) && byKey.has(key(r))).map((r) => [r, byKey.get(key(r))]);
    if (!pairs.length) continue;
    const line = (get) => {
      const d = pairs.map(([x, y]) => get(y) - get(x));
      const [lo, hi] = interval(d);
      return `${pct(mean(pairs.map(([x]) => get(x)))).padStart(5)} -> ${pct(mean(pairs.map(([, y]) => get(y)))).padStart(5)}  ` +
        `${(mean(d) >= 0 ? '+' : '') + pct(mean(d))} [${pct(lo)}, ${pct(hi)}]${lo > 0 || hi < 0 ? ' *' : '  '}`.padEnd(24);
    };
    const recalled = (rs) => rs.filter((r) => r.recall >= 0.5).length;
    console.log(`${lang.padEnd(6)}${String(pairs.length).padEnd(6)}${`${recalled(pairs.map((p) => p[0]))} -> ${recalled(pairs.map((p) => p[1]))}`.padEnd(16)}` +
      `${line((r) => r.recall)}   ${line((r) => Math.min(1, r.err))}`);
  }
  for (const r of [a, b]) {
    console.log(`${r.overall.tag}: requests per chunk ${r.overall.requestsPerChunk}, sent again at a seam ${r.overall.seamResends} (kept ${r.overall.seamResendsKept}), ` +
      `sent again elsewhere ${r.overall.otherResends} (kept ${r.overall.otherResendsKept}), chunks ${r.overall.chunks}`);
  }
}

if (has('compare')) {
  const files = argv.filter((x) => x.endsWith('.json'));
  compare(files[0], files[1]);
  process.exit(0);
}

const pipelineName = flag('pipeline', 'faint');
const pipeline = PIPELINES[pipelineName];
const pcmFile = flag('pcm', '');
const truthFile = flag('truth', '');
if (!pipeline || !pcmFile || !truthFile) {
  console.error('Usage: node e2e/faint/seam-bench.mjs --pcm <f32> --truth <groundtruth.json> [--pipeline name] [--offsets 0,2,4]');
  process.exit(2);
}
const providerName = flag('provider', 'experientiallabs');
const apiKey = fs.readFileSync(path.join(os.homedir(), `.config/subtitle-extension/${providerName}_key`), 'utf8').trim();
const cacheDir = flag('cache', '/data/corpus/api-cache');
const providers = new Map();
const stats = {calls: 0, cached: 0};

// One cached API call; same key as degrade-bench.mjs, so the two share a cache.
async function transcribe(pcm, {model = '', prompt = '', language = ''} = {}) {
  const wav = encodeWav(pcm, SR);
  const key = crypto.createHash('sha256').update(`${providerName}|${model}|${language}|${prompt}|`).update(wav).digest('hex');
  const file = path.join(cacheDir, key.slice(0, 2), key + '.json');
  if (fs.existsSync(file)) {
    stats.cached++;
    return {...JSON.parse(fs.readFileSync(file, 'utf8')), cached: true};
  }
  if (!providers.has(model)) providers.set(model, TranscriptionProvider.fromSettings({provider: providerName, model}, apiKey));
  let result;
  for (let attempt = 0; !result; attempt++) {
    try {
      const r = await providers.get(model).transcribe(wav, {language, prompt});
      result = {text: r.text, language: r.language, segments: r.segments, latencyMs: r.latencyMs};
    } catch (e) {
      if (attempt >= 3) return {text: '', language: '', segments: null, latencyMs: 0, error: e.message};
      await new Promise((resolve) => setTimeout(resolve, 2000 * (attempt + 1)));
    }
  }
  stats.calls++;
  fs.mkdirSync(path.dirname(file), {recursive: true});
  fs.writeFileSync(file, JSON.stringify(result));
  return result;
}

function loadProgramme() {
  let pcm = readF32(pcmFile);
  const bedFile = flag('bed', '');
  const pinkSnr = flag('pink-snr', '');
  if (bedFile || pinkSnr !== '') {
    const snr = Number(bedFile ? flag('bed-snr', '0') : pinkSnr);
    const src = bedFile ? readF32(bedFile) : pinkNoise(pcm.length, 4242);
    // Speech level = level of its loud part (activeDb), background level = RMS, as in make-corpus.mjs.
    const g = lin(activeDb(pcm) - snr - toDb(rms(src)));
    const out = new Float32Array(pcm.length);
    for (let i = 0; i < out.length; i++) out[i] = pcm[i] + g * src[i % src.length];
    pcm = out;
  }
  return pcm;
}

async function runOffset(pcm, truth, offset) {
  const chunks = pipeline.plan(pcm, {firstChunk: true, startAt: offset});
  const cues = [];
  const out = {offset, chunks: chunks.length, requests: 0, denoised: 0, resent: [], log: []};
  let prompt = '';
  for (const chunk of chunks) {
    const r = await pipeline.run(chunk, {
      prompt,
      model: 'gpt-4o-mini-transcribe',
      timing: true,
      language: '',
      transcribe: async (samples, opts) => {
        out.requests++;
        return transcribe(samples, opts);
      },
    });
    prompt = r.promptText || '';
    if (chunk.denoised) out.denoised++;
    for (const x of r.resent || []) out.resent.push({...x, start: chunk.start + x.start, end: chunk.start + x.end});
    const own = (r.cues || []).map((c) => ({start: chunk.start + c.start, end: chunk.start + c.end, text: c.text}));
    // Same as TranscriptionEngine.commit: drop lines that repeat one already on the track at the seam.
    const nearby = cues.filter((c) => c.end > chunk.start - 1 && c.start < chunk.end + 1);
    cues.push(...mergeSeam(nearby, own));
    out.log.push(`  ${chunk.start.toFixed(1)}-${chunk.end.toFixed(1)}${chunk.denoised ? ' dn' : chunk.reliable ? ' clean' : ' raw'}` +
      `${chunk.cutPauseSec === null ? '' : ` cut pause ${chunk.cutPauseSec.toFixed(2)}`} | main: ${JSON.stringify(r.promptText || '')} | timing: ${JSON.stringify(r.timingText || '')}` +
      (r.resent || []).map((x) => `\n      sent again ${(chunk.start + x.start).toFixed(1)}-${(chunk.start + x.end).toFixed(1)}${x.seam ? ' (seam)' : ''}: ${JSON.stringify(x.text)}${x.kept ? '' : ' (not added)'}`).join(''));
  }
  out.rows = truth.utterances.filter((u) => u.start >= offset + 0.2).map((u) => {
    const overlapping = cues.filter((c) => c.end > u.start + 0.05 && c.start < u.end - 0.05).sort((a, b) => a.start - b.start);
    const text = overlapping.map((c) => c.text.replace(/\n/g, u.lang === 'ja' ? '' : ' ')).join(u.lang === 'ja' ? '' : ' ');
    const ref = units(u.text, u.lang);
    const hyp = units(text, u.lang);
    return {offset, start: u.start, lang: u.lang, ref: u.text, text, recall: ref.length ? lcsLength(ref, hyp) / ref.length : 0,
      err: ref.length ? levenshtein(ref, hyp) / ref.length : 0};
  });
  return out;
}

async function main() {
  const truth = JSON.parse(fs.readFileSync(truthFile, 'utf8'));
  const pcm = loadProgramme();
  const offsets = flag('offsets', '0').split(',').map(Number);
  const tag = flag('tag', pipelineName);
  console.log(`pipeline ${pipelineName} (${pipeline.about}); ${(pcm.length / SR).toFixed(0)} s, ${truth.utterances.length} lines, offsets ${offsets.join(' ')}`);
  const runs = await pool(offsets.map((o) => () => runOffset(pcm, truth, o)), Number(flag('concurrency', 4)));
  const rows = runs.flatMap((r) => r.rows);
  const cell = (rs) => `${rs.filter((r) => r.recall >= 0.5).length}/${rs.length}`.padEnd(7) + `${pct(mean(rs.map((r) => r.recall))).padStart(5)}% ${pct(mean(rs.map((r) => Math.min(1, r.err)))).padStart(5)}%`;
  console.log('offset  chunks denoised requests  ja recalled, recall, CER    en recalled, recall, WER   sent again (kept)');
  for (const r of runs) {
    console.log(`${String(r.offset).padEnd(8)}${String(r.chunks).padEnd(7)}${String(r.denoised).padEnd(9)}${String(r.requests).padEnd(10)}` +
      `${cell(r.rows.filter((x) => x.lang === 'ja')).padEnd(27)}${cell(r.rows.filter((x) => x.lang === 'en')).padEnd(27)}` +
      `${r.resent.length} (${r.resent.filter((x) => x.kept).length})`);
    if (has('verbose')) console.log(r.log.join('\n'));
  }
  const resent = runs.flatMap((r) => r.resent);
  const chunks = runs.reduce((s, r) => s + r.chunks, 0);
  const overall = {
    tag, pipeline: pipelineName, offsets, chunks, denoisedChunks: runs.reduce((s, r) => s + r.denoised, 0),
    requestsPerChunk: Number((runs.reduce((s, r) => s + r.requests, 0) / chunks).toFixed(3)),
    seamResends: resent.filter((x) => x.seam).length, seamResendsKept: resent.filter((x) => x.seam && x.kept).length,
    otherResends: resent.filter((x) => !x.seam).length, otherResendsKept: resent.filter((x) => !x.seam && x.kept).length,
    newApiCalls: stats.calls, cachedCalls: stats.cached,
  };
  for (const lang of ['ja', 'en']) {
    const rs = rows.filter((r) => r.lang === lang);
    overall[lang] = {n: rs.length, recalled: rs.filter((r) => r.recall >= 0.5).length, recall: Number(mean(rs.map((r) => r.recall)).toFixed(4)),
      err: Number(mean(rs.map((r) => Math.min(1, r.err))).toFixed(4))};
  }
  console.log('ALL     ' + ' '.repeat(26) + cell(rows.filter((x) => x.lang === 'ja')).padEnd(27) + cell(rows.filter((x) => x.lang === 'en')));
  console.log('lines under 80% recall:');
  for (const r of rows.filter((x) => x.recall < 0.8)) console.log(`  offset ${r.offset} ${r.start.toFixed(1)} s ${r.lang} ${pct(r.recall)}% | ${r.text.slice(0, 100)}`);
  console.log('overall', JSON.stringify(overall));
  const outFile = path.join(flag('results', '.'), `seam-${tag}.json`);
  fs.mkdirSync(path.dirname(outFile), {recursive: true});
  fs.writeFileSync(outFile, JSON.stringify({overall, rows, runs: runs.map(({rows: _, ...r}) => r)}, null, 1));
  console.log('saved', outFile);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
