// DSP helpers for the faint-speech benchmarks. Node only, no npm packages.
// Everything works on mono Float32Array at 16 kHz unless a rate is passed.

import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {computeFrameEnergies} from '../../chrome/player/transcription/AudioChunker.mjs';

const execFileP = promisify(execFile);
export const SR = 16000;
export const FFMPEG = process.env.FFMPEG || (fs.existsSync('/usr/local/bin/ffmpeg') ? '/usr/local/bin/ffmpeg' : 'ffmpeg');

export const lin = (dB) => 10 ** (dB / 20);
export const toDb = (x) => 20 * Math.log10(Math.max(x, 1e-12));

export function rms(a) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * a[i];
  return Math.sqrt(s / Math.max(1, a.length));
}

export function peak(a) {
  let p = 0;
  for (let i = 0; i < a.length; i++) p = Math.max(p, Math.abs(a[i]));
  return p;
}

// Level of the voiced part: RMS of the 20 ms frames within 30 dB of the loudest one.
// Pauses don't pull it down, so "speech at -40 dBFS" means the words themselves.
export function activeDb(a, sr = SR) {
  const e = computeFrameEnergies(a, sr, 20);
  let top = -Infinity;
  for (const x of e) top = Math.max(top, x);
  let sum = 0;
  let n = 0;
  for (const x of e) {
    if (x > top - 30) {
      sum += 10 ** (x / 10);
      n++;
    }
  }
  return 10 * Math.log10(sum / Math.max(1, n));
}

export function gain(a, g) {
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = a[i] * g;
  return out;
}

export function toActiveDb(a, levelDb) {
  return gain(a, lin(levelDb - activeDb(a)));
}

export function toRmsDb(a, levelDb) {
  return gain(a, lin(levelDb) / Math.max(rms(a), 1e-12));
}

// mulberry32: small seeded generator so every corpus build is identical.
export function makeRng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussian(rand) {
  // Box-Muller.
  const u = Math.max(rand(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
}

export function whiteNoise(n, seed) {
  const rand = makeRng(seed);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = gaussian(rand);
  return out;
}

export function pinkNoise(n, seed) {
  // Paul Kellet's filter over seeded white noise.
  const rand = makeRng(seed);
  const out = new Float32Array(n);
  let b0 = 0; let b1 = 0; let b2 = 0;
  for (let i = 0; i < n; i++) {
    const w = rand() * 2 - 1;
    b0 = 0.99765 * b0 + w * 0.0990460;
    b1 = 0.96300 * b1 + w * 0.2965164;
    b2 = 0.57000 * b2 + w * 1.0526913;
    out[i] = b0 + b1 + b2 + w * 0.1848;
  }
  return out;
}

// In-place radix-2 FFT on separate real/imaginary arrays (length must be a power of two).
export function fft(re, im, inverse = false) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (inverse ? 2 : -2) * Math.PI / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k;
        const b = a + len / 2;
        const xr = re[b] * cr - im[b] * ci;
        const xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
        const t = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = t;
      }
    }
  }
  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

export function convolve(x, h) {
  const n = x.length + h.length - 1;
  let size = 1;
  while (size < n) size <<= 1;
  const ar = new Float64Array(size);
  const ai = new Float64Array(size);
  const br = new Float64Array(size);
  const bi = new Float64Array(size);
  ar.set(x);
  br.set(h);
  fft(ar, ai);
  fft(br, bi);
  for (let i = 0; i < size; i++) {
    const r = ar[i] * br[i] - ai[i] * bi[i];
    ai[i] = ar[i] * bi[i] + ai[i] * br[i];
    ar[i] = r;
  }
  fft(ar, ai, true);
  return Float32Array.from(ar.subarray(0, n));
}

// Room impulse response: a direct path plus an exponentially decaying noise tail.
// rt60 = seconds for the tail to fall 60 dB; drrDb = direct-to-reverberant energy ratio.
export function syntheticRir({rt60, drrDb, seed, sr = SR}) {
  const rand = makeRng(seed);
  const n = Math.round(rt60 * 1.2 * sr);
  const h = new Float32Array(n);
  const start = Math.round(0.003 * sr);
  let tail = 0;
  for (let i = start; i < n; i++) {
    h[i] = gaussian(rand) * Math.exp((-6.908 * (i - start)) / (rt60 * sr));
    tail += h[i] * h[i];
  }
  const g = Math.sqrt(10 ** (-drrDb / 10) / tail);
  for (let i = start; i < n; i++) h[i] *= g;
  h[0] = 1;
  return h;
}

// Overdrive: raise the level until the peak would sit driveDb above full scale, then cut
// everything outside [-1, 1] flat. Output peaks at -3 dBFS.
export function hardClip(a, driveDb) {
  const g = lin(driveDb) / Math.max(peak(a), 1e-9);
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = Math.max(-1, Math.min(1, a[i] * g)) * 0.7;
  return out;
}

export function resampleLinear(a, ratio) {
  // ratio > 1 = faster and higher pitched.
  const n = Math.floor(a.length / ratio);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = i * ratio;
    const j = Math.floor(x);
    const f = x - j;
    out[i] = a[j] * (1 - f) + (a[j + 1] ?? a[j]) * f;
  }
  return out;
}

// Whisper stand-in: keeps each frame's spectral envelope (LPC, order 18) but replaces
// the vocal-cord excitation with noise, so there is no pitch left, as in a real whisper.
// Not a recording of a person whispering; real ones come in through --extra.
export function whisperize(a, seed, sr = SR) {
  const order = 18;
  const N = Math.round(0.02 * sr);
  const hop = N / 4;
  const warm = 160;
  const rand = makeRng(seed);
  const pre = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) pre[i] = a[i] - 0.95 * (a[i - 1] || 0);
  const win = Float64Array.from({length: N}, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N));
  let winEnergy = 0;
  for (const w of win) winEnergy += w * w;
  const out = new Float32Array(a.length + N);
  const frame = new Float64Array(N);
  const r = new Float64Array(order + 1);
  const lpc = new Float64Array(order + 1);
  const tmp = new Float64Array(order + 1);
  const synth = new Float64Array(N + warm);
  for (let pos = 0; pos + N <= pre.length; pos += hop) {
    for (let i = 0; i < N; i++) frame[i] = pre[pos + i] * win[i];
    for (let k = 0; k <= order; k++) {
      let s = 0;
      for (let i = k; i < N; i++) s += frame[i] * frame[i - k];
      r[k] = s;
    }
    if (r[0] < 1e-12) continue;
    r[0] *= 1.0001; // tiny noise floor keeps the recursion stable
    // Levinson-Durbin: solves for the all-pole filter that best predicts the frame.
    lpc.fill(0);
    lpc[0] = 1;
    let err = r[0];
    for (let i = 1; i <= order; i++) {
      let acc = r[i];
      for (let j = 1; j < i; j++) acc += lpc[j] * r[i - j];
      const k = -acc / err;
      tmp.set(lpc);
      for (let j = 1; j < i; j++) lpc[j] = tmp[j] + k * tmp[i - j];
      lpc[i] = k;
      err *= 1 - k * k;
    }
    const g = Math.sqrt(Math.max(err, 0) / winEnergy);
    for (let i = 0; i < N + warm; i++) {
      let v = gaussian(rand) * g;
      for (let j = 1; j <= order; j++) v -= lpc[j] * (synth[i - j] || 0);
      synth[i] = v;
    }
    for (let i = 0; i < N; i++) out[pos + i] += synth[warm + i] * win[i];
  }
  // Partial de-emphasis: whispers keep more high-frequency energy than voiced speech.
  const res = new Float32Array(a.length);
  let prev = 0;
  for (let i = 0; i < a.length; i++) {
    prev = out[i] + 0.7 * prev;
    res[i] = prev;
  }
  return res;
}

export async function decodeTo16k(file, inputArgs = []) {
  const {stdout} = await execFileP(FFMPEG, ['-v', 'error', ...inputArgs, '-i', file, '-vn', '-ac', '1', '-ar', String(SR), '-f', 'f32le', '-'],
      {encoding: 'buffer', maxBuffer: 1 << 30});
  return new Float32Array(stdout.buffer, stdout.byteOffset, Math.floor(stdout.byteLength / 4)).slice();
}

export function readF32(file) {
  const b = fs.readFileSync(file);
  return new Float32Array(b.buffer, b.byteOffset, Math.floor(b.byteLength / 4)).slice();
}

export function writeF32(file, a) {
  fs.writeFileSync(file, Buffer.from(a.buffer, a.byteOffset, a.byteLength));
}

const CODECS = {
  'aac16': {ext: 'm4a', args: ['-ar', '16000', '-c:a', 'aac', '-b:a', '16k']},
  'opus6': {ext: 'ogg', args: ['-c:a', 'libopus', '-b:a', '6k', '-application', 'voip']},
  'mp3-8': {ext: 'mp3', args: ['-ar', '8000', '-c:a', 'libmp3lame', '-b:a', '8k']},
};

// Encodes with a lossy codec at a starved bitrate and decodes back to 16 kHz mono.
export async function codecRoundTrip(samples, codec) {
  const c = CODECS[codec];
  if (!c) throw new Error(`unknown codec ${codec}`);
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'faint-codec-'));
  try {
    const raw = path.join(dir, 'in.f32');
    const enc = path.join(dir, `out.${c.ext}`);
    writeF32(raw, samples);
    await execFileP(FFMPEG, ['-v', 'error', '-f', 'f32le', '-ar', String(SR), '-ac', '1', '-i', raw, ...c.args, enc]);
    const out = await decodeTo16k(enc);
    // Keep the original length so timing-based padding stays where it was.
    const fixed = new Float32Array(samples.length);
    fixed.set(out.subarray(0, samples.length));
    return fixed;
  } finally {
    fs.rmSync(dir, {recursive: true, force: true});
  }
}

export async function pool(tasks, size) {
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
