#!/usr/bin/env node
// Where do chunk cuts land? No API calls. The "long" scenes of the degradation corpus exist once clean and
// once under each background with the same layout, so the clean copy tells where the speaker really pauses.
// For every cut a rule makes in the noisy copy this looks up the clean copy at that time:
//   through sound = the clean copy is above its speech threshold there (this includes breaths and the faint tails of words),
//   inside a word = the clean copy is within WORD_RANGE_DB of its loud frames there (a word is split),
//   pause length  = how long the real pause around the cut is.
//
// Usage: node e2e/faint/cut-quality.mjs --corpus <dir> [--rules denoised,raw,both] [--conds regex] [--whole-clip]
//   --rules       denoised = the engine's rule (pauses of the denoised copy); raw = pauses of the audio as it is;
//                 both = cut-rules.mjs findSeamCut (denoised pauses, raw audio as a second opinion).
//   --whole-clip  denoise each clip once instead of each read window (much faster, slightly different levels);
//                 for exploring rules. Set DENOISE_CACHE=<dir> to keep denoised audio between runs.

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {computeFrameEnergies, findCutPoint, isCleanAudio, speechThreshold} from '../../chrome/player/transcription/AudioChunker.mjs';
import {denoise} from '../../chrome/player/transcription/denoise/SpeechDenoiser.mjs';
import {findSeamCut} from './cut-rules.mjs';
import {SR, readF32} from './dsp.mjs';
import {model} from './pipelines.mjs';

const argv = process.argv.slice(2);
const flag = (name, def) => {
  const i = argv.indexOf(`--${name}`);
  return i === -1 ? def : argv[i + 1];
};
const NEXT_CHUNK = {minSec: 3, targetSec: 8, maxSec: 15};
const FRAME = 0.02;
// A cut counts as inside a word when the clean copy is within this of its loud frames (95th percentile) at the cut.
const WORD_RANGE_DB = 20;

export const RULES = {
  denoised: (raw, cleaned, range) => findCutPoint(cleaned || raw, SR, range),
  raw: (raw, cleaned, range) => findCutPoint(raw, SR, range),
  both: (raw, cleaned, range) => findSeamCut(raw, cleaned, SR, range),
};

function denoiseCached(slice) {
  const dir = process.env.DENOISE_CACHE;
  if (!dir) return denoise(model(), slice);
  const key = crypto.createHash('sha1').update(Buffer.from(slice.buffer, slice.byteOffset, slice.byteLength)).digest('hex');
  const file = path.join(dir, key.slice(0, 2), key + '.f32');
  if (fs.existsSync(file)) {
    const b = fs.readFileSync(file);
    if (b.byteLength === slice.byteLength) return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
  }
  const out = denoise(model(), slice);
  fs.mkdirSync(path.dirname(file), {recursive: true});
  const tmp = `${file}.${process.pid}.tmp`;
  fs.writeFileSync(tmp, Buffer.from(out.buffer, out.byteOffset, out.byteLength));
  fs.renameSync(tmp, file);
  return out;
}

/** Cut times (seconds) a rule makes over one clip, planned like TranscriptionEngine.planNext. */
export function cutsOf(pcm, rule, wholeClip) {
  const duration = pcm.length / SR;
  const whole = wholeClip ? denoiseCached(pcm) : null;
  const cuts = [];
  let t = 0;
  while (t < duration - 0.05) {
    const readEnd = Math.min(duration, t + NEXT_CHUNK.maxSec + 0.5);
    const from = Math.round(t * SR);
    const to = Math.round(readEnd * SR);
    const slice = pcm.subarray(from, to);
    const available = slice.length / SR;
    const isFinal = readEnd >= duration - 0.05;
    if (isFinal && available <= NEXT_CHUNK.maxSec) break;
    const cleaned = isCleanAudio(slice, SR) ? null : whole ? whole.subarray(from, to) : denoiseCached(slice);
    const cut = Math.max(0.05, Math.min(rule(slice, cleaned, {...NEXT_CHUNK, isFinal}), available));
    t += cut;
    cuts.push(t);
  }
  return cuts;
}

/** Level of the clean copy at time t, in dB under its loud frames (the louder of the two frames at the cut). */
function depthAt(energies, loud, t) {
  const f = Math.min(energies.length - 1, Math.max(0, Math.floor(t / FRAME - 1e-9)));
  return loud - Math.max(energies[f], energies[Math.max(0, f - 1)]);
}

/** Length of the real pause around time t (0 = sound), read from the clean copy's frame energies. */
function pauseAt(energies, thr, t) {
  const f = Math.min(energies.length - 1, Math.max(0, Math.floor(t / FRAME - 1e-9)));
  if (energies[f] > thr) return 0;
  let a = f;
  let b = f;
  while (a > 0 && energies[a - 1] <= thr) a--;
  while (b + 1 < energies.length && energies[b + 1] <= thr) b++;
  return (b - a + 1) * FRAME;
}

export function main() {
  const corpus = flag('corpus', '/data/corpus');
  const manifest = JSON.parse(fs.readFileSync(path.join(corpus, 'manifest.json'), 'utf8'));
  const condRe = new RegExp(flag('conds', '^long'));
  const rules = flag('rules', 'denoised,raw,both').split(',');
  const wholeClip = argv.includes('--whole-clip');
  const reference = new Map(manifest.clips.filter((c) => c.cond === 'long: clean').map((c) => [c.id, c]));
  const clips = manifest.clips.filter((c) => c.cond.startsWith('long') && condRe.test(c.cond) && reference.has(c.id));
  const stats = new Map();
  for (const clip of clips) {
    const ref = computeFrameEnergies(readF32(path.join(corpus, reference.get(clip.id).file)), SR, 20);
    const thr = speechThreshold(ref);
    const loud = Float32Array.from(ref).sort()[Math.floor(0.95 * (ref.length - 1))];
    const pcm = readF32(path.join(corpus, clip.file));
    for (const name of rules) {
      const k = `${clip.cond}|${name}`;
      if (!stats.has(k)) stats.set(k, []);
      for (const t of cutsOf(pcm, RULES[name], wholeClip)) stats.get(k).push({pause: pauseAt(ref, thr, t), depth: depthAt(ref, loud, t)});
    }
  }
  const median = (xs) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];
  const share = (xs, test) => `${((100 * xs.filter(test).length) / xs.length).toFixed(1)}%`;
  console.log('condition'.padEnd(48) + 'rule'.padEnd(11) + 'cuts  inside a word  through sound  pause < 0.25 s  pause >= 0.5 s  median pause');
  const row = (label, name, xs) => console.log(label.padEnd(48) + name.padEnd(11) + String(xs.length).padEnd(6) + share(xs, (x) => x.depth < WORD_RANGE_DB).padEnd(15) +
    share(xs, (x) => x.pause === 0).padEnd(15) + share(xs, (x) => x.pause > 0 && x.pause < 0.25).padEnd(16) + share(xs, (x) => x.pause >= 0.5).padEnd(16) + median(xs.map((x) => x.pause)).toFixed(2));
  const totals = new Map();
  for (const [k, xs] of stats) {
    const [cond, name] = k.split('|');
    if (!totals.has(name)) totals.set(name, []);
    totals.get(name).push(...xs);
    row(cond, name, xs);
  }
  for (const [name, xs] of totals) row('ALL', name, xs);
}

if (import.meta.url === `file://${process.argv[1]}`) main();
