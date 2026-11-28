#!/usr/bin/env node
// Runs the start of any video/audio through the same chunking, skip gate and model
// the extension uses, and prints one row per chunk, so you can see where speech is lost.
// Every chunk is sent (even ones the gate would skip) so you can tell "gate dropped it"
// from "model heard nothing". Transcript text is hidden unless --show-text is given.
//
// Usage: node e2e/faint/clip-check.mjs <file-or-url> [--seconds 60] [--provider experientiallabs]
//        [--model gpt-4o-mini-transcribe] [--language en] [--referer https://site/] [--show-text]
// Needs ffmpeg and ~/.config/subtitle-extension/<provider>_key. Cost: about $0.003 per minute of audio.

import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {computeFrameEnergies, findCutPoint, hasAudibleSound, hasSpeech} from '../../chrome/player/transcription/AudioChunker.mjs';
import {isHallucination, isPromptEcho} from '../../chrome/player/transcription/CueBuilder.mjs';
import {TranscriptionProvider} from '../../chrome/player/transcription/TranscriptionProvider.mjs';
import {encodeWav} from '../../chrome/player/transcription/WavEncoder.mjs';

const execFileP = promisify(execFile);
const FFMPEG = process.env.FFMPEG || '/usr/local/bin/ffmpeg';
const SR = 16000;
// Copied from TranscriptionEngine.mjs (not exported there).
const FIRST_CHUNK = {minSec: 2, targetSec: 3.5, maxSec: 6};
const NEXT_CHUNK = {minSec: 3, targetSec: 8, maxSec: 15};

const argv = process.argv.slice(2);
let input = '';
for (let i = 0; i < argv.length; i++) {
  if (argv[i] === '--show-text') continue;
  if (argv[i].startsWith('--')) i++; // skip the flag's value
  else input ||= argv[i];
}
const flag = (name, def) => {
  const i = argv.indexOf(`--${name}`);
  return i === -1 ? def : argv[i + 1];
};
if (!input) {
  console.error('Usage: node e2e/faint/clip-check.mjs <file-or-url> [--seconds 60] [--provider experientiallabs] [--show-text]');
  process.exit(2);
}
const seconds = Number(flag('seconds', 60));
const providerName = flag('provider', 'experientiallabs');
const language = flag('language', '');
const showText = argv.includes('--show-text');
const apiKey = fs.readFileSync(path.join(os.homedir(), `.config/subtitle-extension/${providerName}_key`), 'utf8').trim();
const provider = TranscriptionProvider.fromSettings({provider: providerName, model: flag('model', '')}, apiKey);

async function decode() {
  const pre = flag('referer', '') ? ['-headers', `Referer: ${flag('referer', '')}\r\n`] : [];
  const {stdout} = await execFileP(FFMPEG, ['-v', 'error', ...pre, '-t', String(seconds), '-i', input,
    '-vn', '-ac', '1', '-ar', String(SR), '-f', 'f32le', '-'], {encoding: 'buffer', maxBuffer: 1 << 30});
  return new Float32Array(stdout.buffer, stdout.byteOffset, stdout.byteLength / 4).slice();
}

// Same planning as TranscriptionEngine.planNext when playback starts at 0.
function planChunks(pcm) {
  const duration = pcm.length / SR;
  const chunks = [];
  let t = 0;
  while (t < duration - 0.05) {
    const policy = chunks.length === 0 ? FIRST_CHUNK : NEXT_CHUNK;
    const readEnd = Math.min(duration, t + policy.maxSec + 0.5);
    const slice = pcm.subarray(Math.round(t * SR), Math.round(readEnd * SR));
    const available = slice.length / SR;
    const isFinal = readEnd >= duration - 0.05;
    let cut = available;
    if (!(isFinal && available <= policy.maxSec)) cut = findCutPoint(slice, SR, {...policy, isFinal});
    cut = Math.max(0.05, Math.min(cut, available));
    chunks.push({start: t, end: t + cut, pcm: slice.subarray(0, Math.round(cut * SR))});
    t += cut;
  }
  return chunks;
}

function percentileDb(pcm, p) {
  const e = Float32Array.from(computeFrameEnergies(pcm, SR, 20)).sort();
  return e[Math.min(e.length - 1, Math.floor(p * (e.length - 1)))];
}

async function main() {
  const pcm = await decode();
  console.log(`decoded ${(pcm.length / SR).toFixed(1)} s; provider ${providerName}, model ${flag('model', '(preset)')}`);
  const chunks = planChunks(pcm);
  console.log('\nGates: v1 = hasSpeech (noise floor + 12 dB, before 2026-11-24), -60 = last session, -70 = now. Y = sent, n = skipped.');
  console.log('dB columns: loudest / median / quietest-10% 20 ms frame, dBFS.');
  console.log('time (s)'.padEnd(14) + 'loud  med   q10   v1 -60 -70  chars  note');
  let prompt = '';
  for (const c of chunks) {
    let text = '';
    let note = '';
    try {
      text = (await provider.transcribe(encodeWav(c.pcm, SR), {language, prompt})).text;
    } catch (e) {
      note = `error: ${e.message}`;
    }
    if (text && isPromptEcho(text, prompt)) note = 'dropped: repeats previous chunk';
    else if (text && isHallucination(text)) note = 'dropped: hallucination filter';
    const kept = text && !note;
    const gate70 = hasAudibleSound(c.pcm, SR);
    if (kept && !gate70) note = 'LOST: model heard speech but gate skips it';
    console.log(`${c.start.toFixed(1)}-${c.end.toFixed(1)}`.padEnd(14) +
      [percentileDb(c.pcm, 1), percentileDb(c.pcm, 0.5), percentileDb(c.pcm, 0.1)].map((d) => d.toFixed(0).padStart(4)).join('  ') + '  ' +
      [hasSpeech(c.pcm, SR), hasAudibleSound(c.pcm, SR, {minDb: -60}), gate70].map((g) => (g ? ' Y' : ' n')).join('  ') + '  ' +
      String(text.length).padStart(5) + '  ' + note);
    if (showText && text) console.log(`              ${JSON.stringify(text)}`);
    // Same as the engine: the next chunk is prompted with this chunk's text, unless it was an echo.
    prompt = note.startsWith('dropped: repeats') ? '' : text;
  }
}

main().catch((e) => {
  console.error(e.message || e);
  process.exit(1);
});
