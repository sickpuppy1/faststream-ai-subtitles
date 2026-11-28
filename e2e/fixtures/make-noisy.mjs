// Noisy fixture: the mp4 programme with a background as loud as the speech under all of it,
// to check the denoiser end to end (pauses between lines disappear from the raw energy).
// Same timeline as out/groundtruth.json. Run make-fixtures.mjs first; needs ffmpeg only.
//
// Usage: node e2e/fixtures/make-noisy.mjs [--music file] [--snr 0] [--programme mixed]  ->  out/noisy/video.mp4
//   --music      any audio file ffmpeg can read, looped under the programme. Without it: pink noise.
//   --snr        speech level minus background level in dB (default 0 = equally loud).
//   --programme  mixed = the mixed-language programme (out/mixed, from make-mixed.mjs) instead of the mp4 one;
//                writes out/mixed-noisy/video.mp4. Chunk cuts then fall inside lines under a background.
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const execFileP = promisify(execFile);
const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT = path.join(HERE, 'out');
const FFMPEG = process.env.FFMPEG || '/usr/local/bin/ffmpeg';
const SR = 48000;
const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, all) => {
  if (a.startsWith('--')) acc.push([a.slice(2), all[i + 1] ?? true]);
  return acc;
}, []));
const MIXED = args.programme === 'mixed';
const DIR = path.join(OUT, MIXED ? 'mixed-noisy' : 'noisy');
const SNR_DB = Number(args.snr ?? 0);

async function decode(file) {
  const {stdout} = await execFileP(FFMPEG, ['-v', 'error', '-i', file, '-vn', '-ac', '1', '-ar', String(SR), '-f', 'f32le', '-'],
      {encoding: 'buffer', maxBuffer: 1 << 30});
  return new Float32Array(stdout.buffer, stdout.byteOffset, stdout.byteLength / 4).slice();
}

function rms(x, from = 0, to = x.length) {
  let sum = 0;
  for (let i = from; i < to; i++) sum += x[i] * x[i];
  return Math.sqrt(sum / Math.max(1, to - from));
}

// Seeded pink noise (white noise through Paul Kellet's filter), so the fixture is repeatable.
function pinkNoise(n) {
  const out = new Float32Array(n);
  let seed = 20261128;
  const rand = () => {
    seed = (Math.imul(seed, 1103515245) + 12345) >>> 0;
    return seed / 4294967296 * 2 - 1;
  };
  let b0 = 0; let b1 = 0; let b2 = 0;
  for (let i = 0; i < n; i++) {
    const white = rand();
    b0 = 0.99765 * b0 + white * 0.0990460;
    b1 = 0.96300 * b1 + white * 0.2965164;
    b2 = 0.57000 * b2 + white * 1.0526913;
    out[i] = b0 + b1 + b2 + white * 0.1848;
  }
  return out;
}

async function main() {
  const master = path.join(OUT, MIXED ? 'mixed' : 'mp4', 'video.mp4');
  const truth = JSON.parse(await fs.readFile(path.join(OUT, MIXED ? 'mixed' : '', 'groundtruth.json'), 'utf8'));
  const speech = await decode(master);
  // Speech level = RMS over the spoken lines only (pauses and music sections left out).
  let sum = 0;
  let count = 0;
  for (const u of truth.utterances) {
    const from = Math.round(u.start * SR);
    const to = Math.min(speech.length, Math.round(u.end * SR));
    sum += rms(speech, from, to) ** 2 * (to - from);
    count += to - from;
  }
  const speechRms = Math.sqrt(sum / count);

  const source = args.music && args.music !== true ? await decode(args.music) : pinkNoise(speech.length);
  const gain = speechRms / rms(source) / 10 ** (SNR_DB / 20);
  const mix = new Float32Array(speech.length);
  let peak = 0;
  for (let i = 0; i < mix.length; i++) {
    mix[i] = speech[i] + gain * source[i % source.length];
    peak = Math.max(peak, Math.abs(mix[i]));
  }
  // Keep clear of clipping; the level of the whole programme doesn't matter to the test.
  if (peak > 0.95) for (let i = 0; i < mix.length; i++) mix[i] *= 0.95 / peak;

  await fs.mkdir(DIR, {recursive: true});
  const raw = path.join(DIR, 'audio.f32');
  await fs.writeFile(raw, Buffer.from(mix.buffer));
  await execFileP(FFMPEG, ['-y', '-v', 'error', '-i', master, '-f', 'f32le', '-ar', String(SR), '-ac', '1', '-i', raw,
    '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '128k', '-ac', '2', '-movflags', '+faststart', path.join(DIR, 'video.mp4')]);
  await fs.rm(raw);
  console.log(`out/${path.basename(DIR)}/video.mp4: ${(mix.length / SR).toFixed(1)} s, ${args.music && args.music !== true ? path.basename(args.music) : 'pink noise'} ` +
    `${SNR_DB} dB below the speech (speech ${(20 * Math.log10(speechRms)).toFixed(1)} dBFS RMS)`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
