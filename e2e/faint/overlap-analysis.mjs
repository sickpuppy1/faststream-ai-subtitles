#!/usr/bin/env node
// Competing voices: what the error of each condition is made of, and what a cue filter would change.
// Works offline on the result of `degrade-bench.mjs --pipeline faint-dump` (frame energies, cues and
// whisper words of every chunk are in the notes), so a filter variant costs seconds, not a corpus run.
//
// Usage: node e2e/faint/overlap-analysis.mjs --corpus <dir> --result <result-*-dump.json> [--conds regex]
//          [--cues] [--gate '<json: VoiceGateDefaults overrides, leftOutDb, leftOutAll, use, off>'] [--out result.json]
//   (no --gate)  error split per condition and language:
//                lost = main-speaker words missing or wrong (deletions + substitutions), added = words put in
//                (insertions); with a known second talker (manifest bgText): how many of the shown words are
//                that talker's, and the error left if exactly those were removed ("oracle").
//   --cues       one line per cue: level relative to the loudest cue of its chunk, and whose words it holds.
//   --gate       apply BackgroundVoices.dropBackgroundVoices with these options to the dumped cues and score
//                the text that is left; --out writes a result file that compare.mjs reads.

import fs from 'node:fs';
import path from 'node:path';
import {cueLevels, dropBackgroundVoices, findBackgroundVoices} from '../../chrome/player/transcription/BackgroundVoices.mjs';

const argv = process.argv.slice(2);
const flag = (name, def) => {
  const i = argv.indexOf(`--${name}`);
  return i === -1 ? def : argv[i + 1];
};
const has = (name) => argv.includes(`--${name}`);
const corpusDir = flag('corpus', '');
const resultFile = flag('result', '');
if (!corpusDir || !resultFile) {
  console.error('Usage: node e2e/faint/overlap-analysis.mjs --corpus <dir> --result <result-*-dump.json> [--conds regex] [--cues] [--gate json] [--out file]');
  process.exit(2);
}
const condRe = new RegExp(flag('conds', '.'));
const manifest = JSON.parse(fs.readFileSync(path.join(corpusDir, 'manifest.json'), 'utf8'));
const clipByFile = new Map(manifest.clips.map((c) => [c.file, c]));
const result = JSON.parse(fs.readFileSync(resultFile, 'utf8'));

// Same text normalisation and error rate as degrade-bench.mjs.
function normalize(t) {
  return String(t).normalize('NFKC').toLowerCase().replace(/[\s\p{P}\p{S}]+/gu, '')
      .replace(/[ァ-ヶ]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0x60));
}
function tokens(text, lang) {
  if (lang === 'ja') return Array.from(normalize(text));
  return text.toLowerCase().replace(/[^\p{L}\p{N}\s']/gu, ' ').split(/\s+/).filter(Boolean);
}

/**
 * Edit-distance alignment with the path kept.
 * @return {{sub: number, del: number, ins: number, hit: boolean[]}} hit[j]: hypothesis token j matched a reference token.
 */
function align(ref, hyp) {
  const n = ref.length;
  const m = hyp.length;
  const w = m + 1;
  const d = new Uint16Array((n + 1) * w);
  for (let j = 0; j <= m; j++) d[j] = j;
  for (let i = 1; i <= n; i++) {
    d[i * w] = i;
    for (let j = 1; j <= m; j++) {
      d[i * w + j] = Math.min(d[(i - 1) * w + j] + 1, d[i * w + j - 1] + 1, d[(i - 1) * w + j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1));
    }
  }
  const out = {sub: 0, del: 0, ins: 0, hit: new Array(m).fill(false)};
  let i = n;
  let j = m;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && d[i * w + j] === d[(i - 1) * w + j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1)) {
      if (ref[i - 1] === hyp[j - 1]) out.hit[j - 1] = true;
      else out.sub++;
      i--;
      j--;
    } else if (j > 0 && d[i * w + j] === d[i * w + j - 1] + 1) {
      out.ins++;
      j--;
    } else {
      out.del++;
      i--;
    }
  }
  return out;
}

function errorRate(ref, hyp) {
  const a = align(ref, hyp);
  return Math.min(1, (a.sub + a.del + a.ins) / ref.length);
}

// Hypothesis tokens that are the second talker's: not matched to the main speaker, and inside a run of
// tokens (3 characters for Japanese, 2 words for English) that the second talker's text also holds.
function fromOtherTalker(hyp, hit, bg, lang) {
  const n = lang === 'ja' ? 3 : 2;
  const grams = new Set();
  for (let i = 0; i + n <= bg.length; i++) grams.add(bg.slice(i, i + n).join(' '));
  const marked = new Array(hyp.length).fill(false);
  for (let i = 0; i + n <= hyp.length; i++) {
    if (grams.has(hyp.slice(i, i + n).join(' '))) for (let k = i; k < i + n; k++) marked[k] = true;
  }
  return marked.map((x, i) => x && !hit[i]);
}

const chunksOf = (row) => (row.notes || []).map((note) => {
  try {
    const c = JSON.parse(note);
    c.rawDb = Float32Array.from(c.raw.split(',').map(Number));
    c.dnDb = c.dn ? Float32Array.from(c.dn.split(',').map(Number)) : null;
    return c;
  } catch (e) {
    return null;
  }
}).filter(Boolean);
const joinText = (parts, lang) => parts.filter(Boolean).join(lang === 'ja' ? '' : ' ');
const mean = (xs) => (xs.length ? xs.reduce((s, x) => s + x, 0) / xs.length : NaN);
const pct = (x) => (x * 100).toFixed(1).padStart(6);

const gateOpts = has('gate') ? JSON.parse(flag('gate', '{}')) : null;
const rows = result.rows.filter((r) => condRe.test(r.cond));
const outRows = [];
const groups = new Map();
let droppedCues = 0;
let droppedChunks = 0;
for (const row of rows) {
  const clip = clipByFile.get(row.file);
  const chunks = chunksOf(row);
  let text = row.text;
  if (gateOpts) {
    const parts = [];
    let any = false;
    for (const c of chunks) {
      let cues = c.cues.map((q) => ({start: q.s, end: q.e, text: q.t}));
      const before = cues.length;
      if (gateOpts.leftOutDb) {
        // What the level check before re-sending left-out speech would do: its cues never come to be.
        const db = c.dnDb || c.rawDb;
        // "uncovered" spans only (speech the timing model put no words on), unless leftOutAll is set.
        const spans = c.leftOut.filter((sp) => gateOpts.leftOutAll || !c.words.some((w) => (w[1] + w[2]) / 2 >= sp.start && (w[1] + w[2]) / 2 <= sp.end));
        const inSpan = (q) => spans.some((sp) => (q.start + q.end) / 2 >= sp.start && (q.start + q.end) / 2 <= sp.end);
        const levels = cueLevels(cues, db);
        const top = Math.max(-100, ...cues.map((q, i) => (inSpan(q) ? -100 : levels[i].level)));
        cues = cues.filter((q, i) => !(inSpan(q) && levels[i].level <= top - gateOpts.leftOutDb));
        // (An estimate: the engine compares with the level of all speech that has words, see loudStretches.)
      }
      const kept = gateOpts.off ? cues : dropBackgroundVoices(cues, (gateOpts.use === 'raw' ? null : c.dnDb) || c.rawDb, gateOpts);
      cues = {length: before};
      if (kept.length !== cues.length) any = true;
      droppedCues += cues.length - kept.length;
      parts.push(kept.map((q) => q.text).join(' ').trim());
    }
    if (any) droppedChunks++;
    text = joinText(parts, row.lang);
  }
  if (row.group !== 'speech') {
    outRows.push({...row, notes: undefined, text});
    continue;
  }
  const ref = tokens(clip.text, row.lang);
  const hyp = tokens(text, row.lang);
  const a = align(ref, hyp);
  const err = Math.min(1, (a.sub + a.del + a.ins) / ref.length);
  outRows.push({...row, notes: undefined, text, err});
  const key = `${row.cond}|${row.lang}`;
  if (!groups.has(key)) groups.set(key, {cond: row.cond, lang: row.lang, n: 0, errs: [], ref: 0, sub: 0, del: 0, ins: 0, other: 0, hasBg: false, oracle: [], recovered: 0});
  const g = groups.get(key);
  g.n++;
  g.errs.push(err);
  if (err <= 0.5) g.recovered++;
  g.ref += ref.length;
  g.sub += a.sub;
  g.del += a.del;
  g.ins += a.ins;
  if (clip.bgText) {
    g.hasBg = true;
    const bg = tokens(clip.bgText, row.lang);
    const theirs = fromOtherTalker(hyp, a.hit, [...bg, ...bg], row.lang);
    g.other += theirs.filter(Boolean).length;
    g.oracle.push(errorRate(ref, hyp.filter((t, i) => !theirs[i])));
  }
  if (has('cues')) {
    for (const c of chunks) {
      console.log(`# ${row.file} chunk ${c.start.toFixed(1)} ${c.denoised ? 'denoised' : 'raw'} reliable=${c.reliable} leftOut=${JSON.stringify(c.leftOut)} mainEnd=${clip.mainEndSec || ''}`);
      const db = c.dnDb || c.rawDb;
      const lv = c.cues.map((q) => {
        const s = Array.from(db.subarray(Math.floor(q.s / 0.02), Math.ceil(q.e / 0.02))).sort((x, y) => x - y);
        return s.length ? s[Math.floor(0.9 * s.length)] : -100;
      });
      const top = Math.max(...lv);
      const dropped = findBackgroundVoices(c.cues.map((q) => ({start: q.s, end: q.e, text: q.t})), db, gateOpts || {});
      c.cues.forEach((q, i) => {
        const t = tokens(q.t, row.lang);
        const own = t.length ? align(ref, t).hit.filter(Boolean).length / t.length : 0;
        const bg = clip.bgText && t.length ? align(tokens(clip.bgText, row.lang), t).hit.filter(Boolean).length / t.length : 0;
        console.log([row.cond, row.lang, row.file, c.denoised ? 'dn' : 'raw', (lv[i] - top).toFixed(0).padStart(4), `${q.s}-${q.e}`,
          own >= bg ? 'MAIN' : 'OTHER', dropped[i] ? 'drop' : 'keep', own.toFixed(2), bg.toFixed(2), JSON.stringify(q.t)].join('\t'));
      });
    }
  }
}

if (!has('cues')) {
  console.log(gateOpts ? `gate ${JSON.stringify(gateOpts)}: ${droppedCues} cues dropped in ${droppedChunks} clips` : 'no gate (the text as the pipeline gave it)');
  console.log('per condition: err = mean per-clip error; of all reference words/characters: lost = deleted + substituted, added = inserted;');
  console.log('other talker = shown words that are the second talker\'s (when the manifest knows them); oracle = error with exactly those removed');
  console.log('condition'.padEnd(34) + 'lang   n   recov    err    lost  (del    sub)   added  | other talker  oracle err');
  for (const g of groups.values()) {
    console.log(g.cond.padEnd(34) + g.lang.padEnd(5) + String(g.n).padStart(3) + `${g.recovered}/${g.n}`.padStart(8) + pct(mean(g.errs)) + '%' +
      pct((g.del + g.sub) / g.ref) + '%' + pct(g.del / g.ref) + '%' + pct(g.sub / g.ref) + '%' + pct(g.ins / g.ref) + '%' +
      (g.hasBg ? '  | ' + pct(g.other / g.ref) + '%     ' + pct(mean(g.oracle)) + '%' : ''));
  }
}

const outFile = flag('out', '');
if (outFile) {
  const summary = [...groups.values()].map((g) => ({cond: g.cond, lang: g.lang, n: g.n, recovered: g.recovered, err: Number(mean(g.errs).toFixed(4)), empty: 0, localMsPerChunk: 0, requestsPerChunk: 0}));
  const beds = outRows.filter((r) => r.group === 'bed');
  const overall = {...result.overall, pipeline: `${result.overall.pipeline}+gate`, inventedOnBackground: beds.filter((r) => r.text).length, backgroundClips: beds.length};
  fs.writeFileSync(outFile, JSON.stringify({overall, summary, rows: outRows}, null, 1));
  console.log('saved', outFile);
}
