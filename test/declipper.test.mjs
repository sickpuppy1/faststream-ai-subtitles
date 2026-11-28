import {test} from 'node:test';
import assert from 'node:assert/strict';
import {
  CLIP_TOLERANCE,
  MAX_OVERSHOOT,
  clippedMask,
  createFft,
  declip,
  fitToFullScale,
  kthLargest,
} from '../chrome/player/transcription/restore/Declipper.mjs';

const SR = 16000;
// Restore every frame in full, however much of it is clipped (no per-frame trust weighting).
const FULL = {trustBelow: 1, trustNoneAt: 1};

/**
 * Seeded PRNG (mulberry32) so test signals are repeatable.
 * @param {number} seed Integer seed.
 * @return {function(): number} Returns floats in [0, 1).
 */
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * A voiced-speech-like test signal: harmonics of a gliding pitch with a formant-like
 * envelope, syllable-rate loudness changes and a little noise. Peak 1.
 * @param {number} seconds Length.
 * @param {number} seed PRNG seed.
 * @return {Float32Array}
 */
function voiced(seconds, seed = 1) {
  const rand = mulberry32(seed);
  const n = Math.round(seconds * SR);
  const out = new Float32Array(n);
  let phase = 0;
  for (let i = 0; i < n; i++) {
    const t = i / SR;
    const f0 = 120 + 25 * Math.sin(2 * Math.PI * 1.3 * t);
    phase += 2 * Math.PI * f0 / SR;
    const loud = 0.55 + 0.45 * Math.sin(2 * Math.PI * 3 * t);
    let v = 0;
    for (let h = 1; h <= 20; h++) {
      const f = h * f0;
      // Two "formants" at 600 and 1800 Hz.
      const env = 1 / (1 + ((f - 600) / 250) ** 2) + 0.5 / (1 + ((f - 1800) / 300) ** 2) + 0.05;
      v += env * Math.sin(h * phase + h * h * 0.37);
    }
    out[i] = loud * v + 0.002 * (rand() - 0.5);
  }
  let peak = 0;
  for (let i = 0; i < n; i++) peak = Math.max(peak, Math.abs(out[i]));
  for (let i = 0; i < n; i++) out[i] /= peak;
  return out;
}

function hardClip(x, level) {
  return x.map((v) => Math.max(-level, Math.min(level, v)));
}

/**
 * Scale-invariant signal-to-distortion ratio in dB.
 * @param {Float32Array} ref Clean signal.
 * @param {Float32Array} est Estimate.
 * @return {number}
 */
function siSdr(ref, est) {
  let dot = 0;
  let refE = 0;
  for (let i = 0; i < ref.length; i++) {
    dot += ref[i] * est[i];
    refE += ref[i] * ref[i];
  }
  const a = dot / refE;
  let sig = 0;
  let err = 0;
  for (let i = 0; i < ref.length; i++) {
    sig += (a * ref[i]) ** 2;
    err += (a * ref[i] - est[i]) ** 2;
  }
  return 10 * Math.log10(sig / err);
}

test('clippedMask marks samples at the rails only', () => {
  const pcm = Float32Array.from([0, 0.5, 0.7, 0.6999, -0.7, -0.69, 0.71, -0.75]);
  assert.deepEqual(Array.from(clippedMask(pcm, 0.7)), [0, 0, 1, 1, -1, 0, 1, -1]);
  assert.deepEqual(Array.from(clippedMask(pcm, 0)), [0, 0, 0, 0, 0, 0, 0, 0]);
  assert.ok(0.7 * (1 - CLIP_TOLERANCE) < 0.6999);
});

test('kthLargest matches a full sort', () => {
  const rand = mulberry32(7);
  for (const n of [1, 2, 5, 64, 513]) {
    const values = Float64Array.from({length: n}, () => (rand() < 0.2 ? 0.5 : rand()));
    const sorted = Array.from(values).sort((a, b) => b - a);
    for (const k of [1, 2, Math.ceil(n / 3), n]) {
      if (k > n) continue;
      assert.equal(kthLargest(Float64Array.from(values), n, k), sorted[k - 1], `n ${n} k ${k}`);
    }
  }
});

test('createFft: forward then inverse gives the input back, and a sinusoid lands in its bin', () => {
  const n = 256;
  const fft = createFft(n);
  const rand = mulberry32(3);
  const re = Float64Array.from({length: n}, () => rand() - 0.5);
  const im = Float64Array.from({length: n}, () => rand() - 0.5);
  const re0 = Float64Array.from(re);
  const im0 = Float64Array.from(im);
  fft(re, im, false);
  fft(re, im, true);
  for (let i = 0; i < n; i++) {
    assert.ok(Math.abs(re[i] / n - re0[i]) < 1e-12);
    assert.ok(Math.abs(im[i] / n - im0[i]) < 1e-12);
  }
  const sRe = Float64Array.from({length: n}, (_, i) => Math.cos(2 * Math.PI * 5 * i / n));
  const sIm = new Float64Array(n);
  fft(sRe, sIm, false);
  assert.ok(Math.abs(sRe[5] - n / 2) < 1e-9);
  assert.ok(Math.abs(sRe[n - 5] - n / 2) < 1e-9);
  assert.ok(Math.abs(sRe[6]) < 1e-9 && Math.abs(sIm[5]) < 1e-9);
});

test('audio that is not clipped comes back unchanged, in a new array', () => {
  const x = voiced(1).map((v) => v * 0.5);
  const y = declip(x, 0.7);
  assert.notEqual(y, x);
  assert.deepEqual(y, x);
  // No usable rail level: also a plain copy.
  for (const level of [0, -1, NaN, Infinity]) assert.deepEqual(declip(x, level), x);
});

test('clipped samples move outwards, all other samples stay bit for bit', () => {
  const clean = voiced(1.5, 2);
  const level = 0.3;
  const clipped = hardClip(clean, level);
  const before = Float32Array.from(clipped);
  const stats = {};
  const y = declip(clipped, level, {...FULL, stats});
  assert.deepEqual(clipped, before, 'input untouched');
  assert.equal(y.length, clipped.length);
  let atRail = 0;
  let moved = 0;
  for (let i = 0; i < y.length; i++) {
    assert.ok(Number.isFinite(y[i]));
    if (clipped[i] >= level * (1 - CLIP_TOLERANCE)) {
      atRail++;
      assert.ok(y[i] >= clipped[i], `sample ${i} went back inside the rail`);
      if (y[i] > clipped[i]) moved++;
    } else if (clipped[i] <= -level * (1 - CLIP_TOLERANCE)) {
      atRail++;
      assert.ok(y[i] <= clipped[i], `sample ${i} went back inside the rail`);
      if (y[i] < clipped[i]) moved++;
    } else {
      assert.equal(y[i], clipped[i], `reliable sample ${i} changed`);
    }
  }
  assert.equal(stats.clipped, atRail);
  assert.ok(stats.frames > 0 && stats.iterations >= stats.frames);
  assert.ok(moved > 0.9 * atRail, `${moved} of ${atRail} clipped samples restored`);
});

test('restores a mildly clipped voiced signal: SI-SDR against the clean signal rises by well over 5 dB', () => {
  const clean = voiced(2, 4);
  // Rail 3 dB and 6 dB under the peak (2% and 7% of the samples clipped). Measured: 23.1 -> 39.1 and 14.6 -> 24.3 dB.
  for (const [dropDb, minGain, minOut] of [[3, 12, 35], [6, 8, 21]]) {
    const level = 10 ** (-dropDb / 20);
    const clipped = hardClip(clean, level);
    const y = declip(clipped, level, FULL);
    const before = siSdr(clean, clipped);
    const after = siSdr(clean, y);
    assert.ok(after - before >= minGain, `rail -${dropDb} dB: SI-SDR ${before.toFixed(1)} -> ${after.toFixed(1)} dB`);
    assert.ok(after >= minOut, `rail -${dropDb} dB: SI-SDR after ${after.toFixed(1)} dB`);
  }
});

test('heavier clipping gains less but still gains, and never explodes', () => {
  const clean = voiced(2, 5);
  // Rail 10 dB and 20 dB under the peak (17% and 50% of the samples clipped). Measured: 9.1 -> 13.8 and 2.9 -> 3.8 dB.
  for (const [dropDb, minGain] of [[10, 3.5], [20, 0.5]]) {
    const level = 10 ** (-dropDb / 20);
    const clipped = hardClip(clean, level);
    const y = declip(clipped, level, FULL);
    const before = siSdr(clean, clipped);
    const after = siSdr(clean, y);
    assert.ok(after - before >= minGain, `rail -${dropDb} dB: SI-SDR ${before.toFixed(1)} -> ${after.toFixed(1)} dB`);
    let peak = 0;
    for (let i = 0; i < y.length; i++) peak = Math.max(peak, Math.abs(y[i]));
    // MAX_OVERSHOOT: restored peaks are capped at 10 times the rail.
    assert.ok(peak <= level * MAX_OVERSHOOT * 1.0001 && peak > level, `peak ${peak}`);
  }
});

test('degenerate input gives finite output of the same length', () => {
  const cases = [
    new Float32Array(0),
    Float32Array.from([0.7]),
    Float32Array.from([0.7, -0.7, 0.7, 0.1, 0.7]),
    new Float32Array(3000).fill(0.7), // DC at the rail: every sample clipped
    new Float32Array(3000), // silence
    Float32Array.from({length: 3000}, (_, i) => (i % 2 ? 0.7 : -0.7)), // every sample clipped, alternating
    Float32Array.from({length: 2000}, (_, i) => (i === 1000 ? NaN : 0.7 * Math.sign(Math.sin(i / 7)))),
  ];
  for (const x of cases) {
    const y = declip(x, 0.7);
    assert.equal(y.length, x.length);
    for (let i = 0; i < y.length; i++) {
      if (Number.isNaN(x[i])) continue;
      assert.ok(Number.isFinite(y[i]), `sample ${i} of ${x.length}`);
      assert.ok(Math.abs(y[i]) <= 7.001);
    }
  }
});

test('trustNoneAt leaves frames that are mostly clipped as recorded', () => {
  const clean = voiced(1, 6);
  const level = 0.05; // rail 26 dB under the peak: voiced frames are almost all clipped
  const clipped = hardClip(clean, level);
  const all = declip(clipped, level, FULL);
  const guarded = declip(clipped, level, {trustBelow: 0.3, trustNoneAt: 0.6});
  let changedAll = 0;
  let changedGuarded = 0;
  for (let i = 0; i < clipped.length; i++) {
    if (all[i] !== clipped[i]) changedAll++;
    if (guarded[i] !== clipped[i]) changedGuarded++;
    assert.ok(Math.abs(guarded[i]) >= Math.abs(clipped[i]) - 1e-7);
  }
  assert.ok(changedGuarded < 0.5 * changedAll, `${changedGuarded} vs ${changedAll} samples changed`);
  // Every sample clipped: nothing to go by, nothing changed.
  const dc = new Float32Array(4000).fill(0.5);
  assert.deepEqual(declip(dc, 0.5, {trustBelow: 0.3, trustNoneAt: 0.6}), dc);
});

test('fitToFullScale scales only audio that would clip again', () => {
  const quiet = Float32Array.from([0.1, -0.5, 0.9]);
  assert.equal(fitToFullScale(quiet), quiet);
  const loud = Float32Array.from([0.5, -2, 1]);
  const fitted = fitToFullScale(loud);
  assert.notEqual(fitted, loud);
  assert.ok(Math.abs(fitted[1] + 0.98) < 1e-6);
  assert.ok(Math.abs(fitted[0] - 0.245) < 1e-6);
  assert.deepEqual(Array.from(loud), [0.5, -2, 1]);
});
