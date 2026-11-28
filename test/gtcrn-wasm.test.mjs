import {test} from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';
import {GtcrnModel} from '../chrome/player/transcription/denoise/GtcrnModel.mjs';
import {createDenoiseModel, GtcrnWasm, withFallback} from '../chrome/player/transcription/denoise/GtcrnWasm.mjs';
import {denoise, fft512, istft, stft, warmUp} from '../chrome/player/transcription/denoise/SpeechDenoiser.mjs';

const SR = 16000;
const BINS = 257;

function load(relative) {
  const bytes = readFileSync(new URL(relative, import.meta.url));
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
}

const weights = load('../chrome/player/transcription/denoise/gtcrn-dns3.weights');
const wasmBytes = load('../chrome/player/transcription/denoise/gtcrn-simd.wasm');
const reference = GtcrnModel.fromBuffer(weights);
const fast = GtcrnWasm.create(weights, wasmBytes);

/**
 * Seeded PRNG (mulberry32) so test signals are repeatable.
 * @param {number} seed Integer seed.
 * @return {function(): number} Returns floats in [0, 1).
 */
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Noise with a tone that comes and goes: something for the network to keep and something to remove.
 * @param {number} seconds Length.
 * @param {number} seed PRNG seed.
 * @return {Float32Array}
 */
function signal(seconds, seed) {
  const rand = mulberry32(seed);
  return Float32Array.from({length: Math.round(seconds * SR)},
      (_, i) => (rand() * 2 - 1) * 0.1 + (Math.sin(i / 4000) > 0 ? 0.2 * Math.sin(i * 0.11) : 0));
}

function worstDifference(a, b) {
  assert.equal(a.length, b.length);
  let worst = 0;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]));
  return worst;
}

test('GtcrnWasm matches the original PyTorch model on reference frames', () => {
  const ref = load('./fixtures/gtcrn-reference.bin');
  const frames = new DataView(ref).getUint32(0, true);
  const all = new Float32Array(ref.slice(4));
  const n = frames * BINS;
  const [re, im, wantRe, wantIm] = [0, 1, 2, 3].map((i) => all.subarray(i * n, (i + 1) * n));
  const out = fast.run(re, im, frames);
  const worst = Math.max(worstDifference(out.re, wantRe), worstDifference(out.im, wantIm));
  // Same tolerance as the JavaScript network's test (values reach about 66). Measured: 5e-5.
  assert.ok(worst < 2e-3, `worst error ${worst}`);
});

test('GtcrnWasm gives the same spectrum as the JavaScript network, for any number of frames', () => {
  const spec = stft(signal(1.4, 21));
  // 88 frames; the WebAssembly path works in groups of four frames, so try every remainder.
  for (const frames of [3, 5, 30, 86, 87, 88]) {
    const re = spec.re.subarray(0, frames * BINS);
    const im = spec.im.subarray(0, frames * BINS);
    const want = reference.run(re, im, frames);
    const got = fast.run(re, im, frames);
    const worst = Math.max(worstDifference(got.re, want.re), worstDifference(got.im, want.im));
    // Float32 arithmetic and a computed sigmoid against float64 and a sigmoid table. Measured: 3e-5 on values up to 30.
    assert.ok(worst < 5e-4, `${frames} frames: worst difference ${worst}`);
  }
});

test('GtcrnWasm with no frames returns an empty spectrum, like the JavaScript network', () => {
  const empty = new Float32Array(0);
  assert.equal(fast.run(empty, empty, 0).re.length, 0);
  assert.equal(reference.run(empty, empty, 0).re.length, 0);
});

test('GtcrnWasm is causal and keeps nothing from one run to the next', () => {
  const long = stft(signal(3, 22));
  const short = stft(signal(0.5, 23));
  const fresh = GtcrnWasm.create(weights, wasmBytes).run(short.re, short.im, short.frames);
  fast.run(long.re, long.im, long.frames);
  // After a longer run the memory behind the short one is full of old values: they must not leak in.
  const reused = fast.run(short.re, short.im, short.frames);
  assert.deepEqual(reused.re, fresh.re);
  assert.deepEqual(reused.im, fresh.im);
  // Later frames do not change earlier output (30 is not a multiple of four: the group is filled with zeros).
  const full = fast.run(long.re, long.im, long.frames);
  const part = fast.run(long.re.subarray(0, 30 * BINS), long.im.subarray(0, 30 * BINS), 30);
  assert.deepEqual(part.re, full.re.slice(0, 30 * BINS));
  assert.deepEqual(part.im, full.im.slice(0, 30 * BINS));
});

test('denoise gives the same audio with either network', () => {
  for (const seconds of [0.04, 1.003, 2.5]) {
    const x = signal(seconds, 24);
    const want = denoise(reference, x);
    const got = denoise(fast, x);
    assert.ok(got.every((v) => Number.isFinite(v)));
    // Measured: 2e-6 on a signal of amplitude 0.3 (-110 dB).
    assert.ok(worstDifference(got, want) < 2e-5, `${seconds} s: worst difference ${worstDifference(got, want)}`);
  }
});

test('createDenoiseModel falls back to the JavaScript network without a usable .wasm', () => {
  assert.ok(createDenoiseModel(weights, wasmBytes) instanceof GtcrnWasm);
  assert.ok(createDenoiseModel(weights, null) instanceof GtcrnModel);
  const warn = console.warn;
  const warnings = [];
  console.warn = (message) => warnings.push(message);
  try {
    assert.ok(createDenoiseModel(weights, new Uint8Array([1, 2, 3, 4])) instanceof GtcrnModel);
  } finally {
    console.warn = warn;
  }
  assert.equal(warnings.length, 1);
  assert.match(warnings[0], /WebAssembly denoiser unavailable/);
});

test('withFallback switches to the JavaScript network once when the WebAssembly one throws', () => {
  const warn = console.warn;
  const warnings = [];
  console.warn = (message) => warnings.push(message);
  try {
    const x = signal(0.1, 25);
    const broken = {run: () => {
      throw new RangeError('memory cannot grow');
    }};
    const state = {model: broken, weights};
    const out = withFallback(state, (model) => denoise(model, x));
    assert.ok(state.model instanceof GtcrnModel);
    assert.ok(worstDifference(out, denoise(reference, x)) === 0);
    assert.equal(warnings.length, 1);
    assert.match(warnings[0], /memory cannot grow/);
    // A healthy network is used as it is, and nothing is logged.
    const healthy = {model: fast, weights};
    assert.equal(withFallback(healthy, (model) => model), fast);
    assert.equal(warnings.length, 1);
    // If the JavaScript network throws too there is nothing left to fall back to.
    assert.throws(() => withFallback(state, () => {
      throw new Error('still broken');
    }), /still broken/);
  } finally {
    console.warn = warn;
  }
});

test('warmUp stops when runs stop getting faster: at least 6 runs, at most 16, at most half a second', () => {
  const identity = {run: (re, im) => ({re, im})};
  // A clock that makes run i take durations[i] ms. warmUp reads it once at the start and twice per run.
  const clock = (durations) => {
    let at = 0;
    let readings = 0;
    return () => {
      if (readings > 0 && readings % 2 === 0) at += durations[Math.min((readings >> 1) - 1, durations.length - 1)];
      readings++;
      return at;
    };
  };
  assert.equal(warmUp(identity, clock([20, 20, 20, 20, 20, 20, 20])), 6); // never fewer than six
  assert.equal(warmUp(identity, clock([100, 50, 20, 20, 20, 20, 20])), 6); // settled early, still six
  assert.equal(warmUp(identity, clock([25, 22.5, 20, 17.5, 15, 12.5, 10, 7.5, 7.5, 7.5])), 9); // still speeding up after six
  assert.equal(warmUp(identity, clock(Array.from({length: 30}, (_, i) => 16 * 0.8 ** i))), 16); // capped at 16 runs
  assert.equal(warmUp(identity, clock([300, 250, 200])), 2); // a slow machine: stops once 500 ms are spent
  const runs = warmUp(fast);
  assert.ok(runs >= 1 && runs <= 16);
});

// ---- Stft.mjs against the plain transform it replaced ----

const WINDOW = Float64Array.from({length: 512}, (_, n) => Math.sqrt(0.5 - 0.5 * Math.cos((2 * Math.PI * n) / 512)));

function plainStft(samples) {
  const n = samples.length;
  const frames = 1 + Math.floor(n / 256);
  const re = new Float32Array(frames * BINS);
  const im = new Float32Array(frames * BINS);
  const fr = new Float64Array(512);
  const fi = new Float64Array(512);
  for (let t = 0; t < frames; t++) {
    for (let k = 0; k < 512; k++) {
      let i = t * 256 - 256 + k;
      if (i < 0) i = -i;
      else if (i >= n) i = 2 * (n - 1) - i;
      fr[k] = samples[i] * WINDOW[k];
      fi[k] = 0;
    }
    fft512(fr, fi);
    re.set(fr.subarray(0, BINS), t * BINS);
    im.set(fi.subarray(0, BINS), t * BINS);
  }
  return {re, im, frames};
}

function plainIstft(re, im, frames, length) {
  const total = 512 + 256 * (frames - 1);
  const acc = new Float64Array(total);
  const norm = new Float64Array(total);
  const fr = new Float64Array(512);
  const fi = new Float64Array(512);
  for (let t = 0; t < frames; t++) {
    for (let f = 0; f < BINS; f++) {
      fr[f] = re[t * BINS + f];
      fi[f] = im[t * BINS + f];
    }
    for (let f = BINS; f < 512; f++) {
      fr[f] = fr[512 - f];
      fi[f] = -fi[512 - f];
    }
    fft512(fr, fi, true);
    for (let k = 0; k < 512; k++) {
      acc[t * 256 + k] += fr[k] * WINDOW[k];
      norm[t * 256 + k] += WINDOW[k] * WINDOW[k];
    }
  }
  const out = new Float32Array(length);
  for (let i = 0; i < length && 256 + i < total; i++) out[i] = acc[256 + i] / Math.max(norm[256 + i], 1e-3);
  return out;
}

test('stft and istft match the plain 512-point transform, also at odd lengths and on a changed spectrum', () => {
  const rand = mulberry32(31);
  for (const length of [512, 513, 767, 1000, 4096, 21921]) {
    const x = signal(length / SR, 30 + length);
    assert.equal(x.length, length);
    const want = plainStft(x);
    const got = stft(x);
    assert.equal(got.frames, want.frames);
    assert.ok(worstDifference(got.re, want.re) < 1e-5, `stft re, ${length} samples`);
    assert.ok(worstDifference(got.im, want.im) < 1e-5, `stft im, ${length} samples`);
    // What the network does to a spectrum: every bin scaled by its own gain.
    const re = got.re.map((v) => v * rand());
    const im = got.im.map((v) => v * rand());
    const back = istft(re, im, got.frames, length);
    assert.ok(worstDifference(back, plainIstft(re, im, got.frames, length)) < 1e-6, `istft, ${length} samples`);
  }
});

test('gtcrn-simd.wasm is what e2e/faint/build-gtcrn-wasm.mjs builds', (t) => {
  try {
    createRequire(import.meta.url).resolve('wabt');
  } catch (e) {
    t.skip('wabt is not installed (npm install --no-save wabt@1.0.39)');
    return;
  }
  const script = fileURLToPath(new URL('../e2e/faint/build-gtcrn-wasm.mjs', import.meta.url));
  const result = spawnSync(process.execPath, [script, '--check'], {encoding: 'utf8'});
  assert.equal(result.status, 0, result.stdout + result.stderr);
});
