#!/usr/bin/env node
// Degradation benchmark: runs every clip of a corpus built by make-corpus.mjs through
// one subtitle pipeline (chunking, skip gate, local audio processing, model, text filters)
// and scores the text against the reference. Calls the real provider API; answers are
// cached on disk by audio + request, so re-running a pipeline costs nothing.
//
// Usage: node e2e/faint/degrade-bench.mjs --corpus <dir> [--pipeline current] [--tag name]
//   [--provider experientiallabs] [--model gpt-4o-mini-transcribe] [--conds regex] [--sets regex]
//   [--limit N] [--concurrency 12] [--cache dir] [--cache-ro dir,dir] [--timing off] [--language-hint]
//   [--alt-clips dir] [--list] [--pipelines module.mjs] [--shard k/n] [--results dir]
//   --cache-ro   more answer caches that are only read (e.g. another corpus's api-cache); new answers go to --cache.
//   --pipeline   see --list. "current" is the engine as it was, "faint" adds the denoiser.
//   --timing off no whisper-1 request per chunk (the "Precise timing" option switched off).
//   --shard k/n  only every n-th clip, starting at the k-th (0-based): run n processes side by side (the local
//                processing is single-threaded) and join their result files with merge-results.mjs.
//   --alt-clips  score processed copies of the clips (same file names under <dir>/clips);
//                clips without a copy are left out. For trying audio clean-up done elsewhere.
// Needs ~/.config/subtitle-extension/<provider>_key. Full corpus, one pipeline: about 260 minutes
// of audio to gpt-4o-mini-transcribe and to whisper-1 (roughly $2 through the Experiential Labs
// gateway); a second pipeline only pays for the requests whose audio differs.

import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {ProviderPresets, TranscriptionProvider} from '../../chrome/player/transcription/TranscriptionProvider.mjs';
import {encodeWav} from '../../chrome/player/transcription/WavEncoder.mjs';
import {SR, pool, readF32} from './dsp.mjs';
import {PIPELINES} from './pipelines.mjs';

const argv = process.argv.slice(2);
const flag = (name, def) => {
  const i = argv.indexOf(`--${name}`);
  return i === -1 ? def : argv[i + 1];
};
const has = (name) => argv.includes(`--${name}`);
// --pipelines <module>: extra pipelines to try (a module exporting PIPELINES), without editing pipelines.mjs.
if (flag('pipelines', '')) Object.assign(PIPELINES, (await import(path.resolve(flag('pipelines', '')))).PIPELINES);

if (has('list')) {
  for (const [name, p] of Object.entries(PIPELINES)) console.log(name.padEnd(28) + p.about);
  process.exit(0);
}

const corpusDir = flag('corpus', '');
const pipelineName = flag('pipeline', 'current');
const pipeline = PIPELINES[pipelineName];
if (!corpusDir || !pipeline) {
  console.error('Usage: node e2e/faint/degrade-bench.mjs --corpus <dir> [--pipeline name] (see --list)');
  process.exit(2);
}
const providerName = flag('provider', 'experientiallabs');
const mainModel = flag('model', '');
const apiKey = fs.readFileSync(path.join(os.homedir(), `.config/subtitle-extension/${providerName}_key`), 'utf8').trim();
const cacheDir = flag('cache', path.join(corpusDir, 'api-cache'));
const readOnlyCaches = flag('cache-ro', '').split(',').filter(Boolean);
const altDir = flag('alt-clips', '');
const mainModelId = mainModel || ProviderPresets[providerName]?.model || '';
// Same rule as the engine: a second, timestamped model runs next to a text-only one on these providers.
const timingOn = flag('timing', 'on') !== 'off' && ['openai', 'experientiallabs'].includes(providerName);
fs.mkdirSync(cacheDir, {recursive: true});
const providers = new Map();
const stats = {calls: 0, cached: 0, audioSec: 0, latencies: []};

// One cached API call. `model` '' = the provider preset's model.
async function transcribe(pcm, {model = mainModel, prompt = '', language = ''} = {}) {
  const wav = encodeWav(pcm, SR);
  const key = crypto.createHash('sha256').update(`${providerName}|${model}|${language}|${prompt}|`).update(wav).digest('hex');
  const file = path.join(cacheDir, key.slice(0, 2), key + '.json');
  for (const dir of [cacheDir, ...readOnlyCaches]) {
    const hit = path.join(dir, key.slice(0, 2), key + '.json');
    if (fs.existsSync(hit)) {
      stats.cached++;
      return {...JSON.parse(fs.readFileSync(hit, 'utf8')), cached: true};
    }
  }
  if (!providers.has(model)) providers.set(model, TranscriptionProvider.fromSettings({provider: providerName, model}, apiKey));
  let result;
  for (let attempt = 0; !result; attempt++) {
    try {
      const r = await providers.get(model).transcribe(wav, {language, prompt});
      result = {text: r.text, language: r.language, segments: r.segments, latencyMs: r.latencyMs};
    } catch (e) {
      // Not cached: a failed request should be retried on the next run.
      if (attempt >= 3) return {text: '', language: '', segments: null, latencyMs: 0, error: e.message};
      await new Promise((resolve) => setTimeout(resolve, 2000 * (attempt + 1)));
    }
  }
  stats.calls++;
  stats.audioSec += pcm.length / SR;
  stats.latencies.push(result.latencyMs);
  fs.mkdirSync(path.dirname(file), {recursive: true});
  fs.writeFileSync(file, JSON.stringify(result));
  return result;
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

// Character error rate for Japanese (no word boundaries), word error rate for English. Capped at 1.
function errorRate(ref, hyp, lang) {
  if (lang === 'ja') {
    const r = Array.from(normalize(ref));
    return Math.min(1, levenshtein(r, Array.from(normalize(hyp))) / r.length);
  }
  const words = (s) => s.toLowerCase().replace(/[^\p{L}\p{N}\s']/gu, ' ').split(/\s+/).filter(Boolean);
  const r = words(ref);
  return Math.min(1, levenshtein(r, words(hyp)) / r.length);
}

const median = (xs) => (xs.length ? [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)] : NaN);
const mean = (xs) => (xs.length ? xs.reduce((s, x) => s + x, 0) / xs.length : NaN);

// Whisper-style confidence fields of one answer, averaged over its segments (empty for text-only models).
function confidence(segments) {
  if (!segments?.length) return {};
  const avg = (key) => {
    const xs = segments.map((seg) => seg[key]).filter((x) => typeof x === 'number');
    return xs.length ? Number((xs.reduce((a, b) => a + b, 0) / xs.length).toFixed(3)) : undefined;
  };
  return {avgLogprob: avg('avg_logprob'), noSpeechProb: avg('no_speech_prob'), compressionRatio: avg('compression_ratio')};
}

async function runClip(clip) {
  const pcm = readF32(path.join(altDir || corpusDir, clip.file));
  const chunks = pipeline.plan(pcm);
  const texts = [];
  const out = {localMs: 0, chunks: chunks.length, sent: 0, requests: 0, notes: [], answers: []};
  let prompt = clip.prompt || '';
  for (const chunk of chunks) {
    const r = await pipeline.run(chunk, {
      prompt,
      model: mainModelId,
      timing: timingOn,
      language: has('language-hint') ? clip.lang || '' : '',
      transcribe: async (samples, opts) => {
        out.requests++;
        const answer = await transcribe(samples, opts);
        out.answers.push({model: opts?.model || mainModel || '(preset)', text: answer.text, language: answer.language, ...confidence(answer.segments)});
        return answer;
      },
    });
    out.localMs += r.localMs || 0;
    if (r.sent) out.sent++;
    if (r.note) out.notes.push(r.note);
    if (r.error) out.error = r.error;
    if (r.text) texts.push(r.text);
    // Same as the engine: the next chunk may be prompted with what this one said (whisper models only).
    prompt = r.promptText || '';
  }
  out.text = texts.join(clip.lang === 'ja' ? '' : ' ');
  return out;
}

async function main() {
  const manifest = JSON.parse(fs.readFileSync(path.join(corpusDir, 'manifest.json'), 'utf8'));
  const condRe = new RegExp(flag('conds', '.'));
  const setRe = new RegExp(flag('sets', '.'));
  const limit = Number(flag('limit', 0));
  const [shard, shards] = flag('shard', '0/1').split('/').map(Number);
  const perCond = new Map();
  const clips = manifest.clips.filter((c) => {
    if (!condRe.test(c.cond) || !setRe.test(c.set || 'bed')) return false;
    if (altDir && !fs.existsSync(path.join(altDir, c.file))) return false;
    const k = `${c.cond}|${c.lang || ''}`;
    perCond.set(k, (perCond.get(k) || 0) + 1);
    return !limit || perCond.get(k) <= limit;
  }).filter((c, index) => index % shards === shard);
  console.log(`pipeline ${pipelineName} (${pipeline.about}); provider ${providerName}, model ${mainModel || '(preset)'}; ${clips.length} clips, ${(clips.reduce((s, c) => s + c.dur, 0) / 60).toFixed(0)} min`);
  if (pipeline.init) await pipeline.init();

  const started = Date.now();
  let done = 0;
  const rows = await pool(clips.map((clip) => async () => {
    const r = await runClip(clip);
    if (++done % 100 === 0) console.error(`  ${done}/${clips.length} (${((Date.now() - started) / 1000).toFixed(0)} s)`);
    const row = {cond: clip.cond, group: clip.group, id: clip.id, set: clip.set, lang: clip.lang, file: clip.file, dur: clip.dur, ...r};
    if (clip.group === 'speech') row.err = errorRate(clip.text, r.text, clip.lang);
    return row;
  }), Number(flag('concurrency', 12)));

  const errors = rows.filter((r) => r.error);
  // Recovered = most of the line came through (error rate at most 50%).
  const summary = [];
  const conds = [...new Set(rows.map((r) => r.cond))];
  console.log('\nSpeech. recall = lines recovered (error rate <= 50%); err = mean WER (en) / CER (ja); local = ms of local processing per chunk.');
  console.log('condition'.padEnd(34) + 'lang  recall   err    empty  local ms  requests/chunk');
  for (const cond of conds) {
    for (const lang of ['en', 'ja']) {
      const rs = rows.filter((r) => r.cond === cond && r.group === 'speech' && r.lang === lang);
      if (!rs.length) continue;
      const chunks = rs.reduce((s, r) => s + r.chunks, 0);
      const row = {
        cond, lang, n: rs.length,
        recovered: rs.filter((r) => r.err <= 0.5).length,
        err: Number(mean(rs.map((r) => r.err)).toFixed(4)),
        empty: rs.filter((r) => !r.text).length,
        localMsPerChunk: Number((rs.reduce((s, r) => s + r.localMs, 0) / chunks).toFixed(1)),
        requestsPerChunk: Number((rs.reduce((s, r) => s + r.requests, 0) / chunks).toFixed(2)),
      };
      summary.push(row);
      console.log(cond.padEnd(34) + lang.padEnd(6) + `${row.recovered}/${row.n}`.padEnd(9) + (row.err * 100).toFixed(1).padStart(5) + '%  ' +
        `${row.empty}`.padEnd(7) + String(row.localMsPerChunk).padEnd(10) + row.requestsPerChunk);
    }
  }
  const beds = rows.filter((r) => r.group === 'bed');
  const invented = beds.filter((r) => r.text);
  if (beds.length) {
    console.log(`\nBackground only: ${invented.length}/${beds.length} clips got a subtitle (should be 0); ` +
      `${beds.reduce((s, r) => s + r.sent, 0)}/${beds.reduce((s, r) => s + r.chunks, 0)} chunks were sent to the model.`);
    for (const r of invented) console.log(`  ${r.cond}: ${JSON.stringify(r.text.slice(0, 90))}`);
  }
  const speech = rows.filter((r) => r.group === 'speech');
  const totals = {};
  for (const lang of ['en', 'ja']) {
    const rs = speech.filter((r) => r.lang === lang);
    if (rs.length) totals[lang] = {n: rs.length, recovered: rs.filter((r) => r.err <= 0.5).length, err: Number(mean(rs.map((r) => r.err)).toFixed(4))};
  }
  const chunksTotal = rows.reduce((s, r) => s + r.chunks, 0);
  const overall = {
    pipeline: pipelineName, model: mainModel || '(preset)', clips: rows.length, totals,
    inventedOnBackground: invented.length, backgroundClips: beds.length,
    localMsPerChunk: Number((rows.reduce((s, r) => s + r.localMs, 0) / chunksTotal).toFixed(1)),
    requestsPerChunk: Number((rows.reduce((s, r) => s + r.requests, 0) / chunksTotal).toFixed(3)),
    apiMedianLatencyMs: median(stats.latencies), newApiCalls: stats.calls, cachedCalls: stats.cached,
    newAudioMinutes: Number((stats.audioSec / 60).toFixed(1)), failedRequests: errors.length,
  };
  console.log('\noverall', JSON.stringify(overall, null, 1));
  if (errors.length) console.log('first request error:', errors[0].error);
  const tag = flag('tag', pipelineName + (mainModel ? '-' + mainModel : ''));
  const outFile = path.join(flag('results', path.join(corpusDir, 'results')), `result-${tag}.json`);
  fs.mkdirSync(path.dirname(outFile), {recursive: true});
  fs.writeFileSync(outFile, JSON.stringify({overall, summary, rows}, null, 1));
  console.log('saved', outFile);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
