import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {findCutPoint} from '../chrome/player/transcription/AudioChunker.mjs';
import {DenoiseClient} from '../chrome/player/transcription/denoise/DenoiseClient.mjs';
import {GtcrnModel} from '../chrome/player/transcription/denoise/GtcrnModel.mjs';
import {denoise, fft512, istft, levelGain, mixForModel, MODEL_MIX, stft} from '../chrome/player/transcription/denoise/SpeechDenoiser.mjs';

const SR = 16000;

function load(relative) {
  const bytes = readFileSync(new URL(relative, import.meta.url));
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
}

const model = GtcrnModel.fromBuffer(load('../chrome/player/transcription/denoise/gtcrn-dns3.weights'));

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

function noise(seconds, amplitude, seed = 1) {
  const rand = mulberry32(seed);
  return Float32Array.from({length: Math.round(seconds * SR)}, () => (rand() * 2 - 1) * amplitude);
}

function tone(seconds, hz, amplitude) {
  return Float32Array.from({length: Math.round(seconds * SR)}, (_, i) => amplitude * Math.sin((2 * Math.PI * hz * i) / SR));
}

function rmsDb(x) {
  let sum = 0;
  for (const v of x) sum += v * v;
  return 10 * Math.log10(sum / x.length + 1e-20);
}

test('fft512: a sine lands in its bin and the inverse restores the signal', () => {
  const re = Float64Array.from({length: 512}, (_, n) => Math.cos((2 * Math.PI * 20 * n) / 512));
  const im = new Float64Array(512);
  const original = Float64Array.from(re);
  fft512(re, im);
  assert.ok(Math.abs(re[20] - 256) < 1e-9);
  assert.ok(Math.abs(re[492] - 256) < 1e-9);
  assert.ok(Math.abs(re[21]) < 1e-9 && Math.abs(im[20]) < 1e-9);
  fft512(re, im, true);
  for (let n = 0; n < 512; n++) assert.ok(Math.abs(re[n] - original[n]) < 1e-12);
});

test('stft then istft gives the signal back', () => {
  const x = noise(1.37, 0.3, 5);
  const spec = stft(x);
  assert.equal(spec.frames, 1 + Math.floor(x.length / 256));
  assert.equal(spec.re.length, spec.frames * 257);
  const y = istft(spec.re, spec.im, spec.frames, x.length);
  assert.equal(y.length, x.length);
  let worst = 0;
  for (let i = 0; i < x.length; i++) worst = Math.max(worst, Math.abs(x[i] - y[i]));
  assert.ok(worst < 1e-5, `worst error ${worst}`);
});

test('GtcrnModel matches the original PyTorch model on reference frames', () => {
  const ref = load('./fixtures/gtcrn-reference.bin');
  const frames = new DataView(ref).getUint32(0, true);
  const all = new Float32Array(ref.slice(4));
  const n = frames * 257;
  const [re, im, wantRe, wantIm] = [0, 1, 2, 3].map((i) => all.subarray(i * n, (i + 1) * n));
  const out = model.run(re, im, frames);
  let worst = 0;
  let largest = 0;
  for (let i = 0; i < n; i++) {
    worst = Math.max(worst, Math.abs(out.re[i] - wantRe[i]), Math.abs(out.im[i] - wantIm[i]));
    largest = Math.max(largest, Math.abs(wantRe[i]), Math.abs(wantIm[i]));
  }
  // Values reach about 66; float32 weights and the sigmoid table leave errors around 2e-4.
  assert.ok(largest > 10);
  assert.ok(worst < 2e-3, `worst error ${worst}`);
});

test('GtcrnModel is causal: later frames do not change earlier output', () => {
  const x = noise(1.0, 0.2, 9);
  const spec = stft(x);
  const full = model.run(spec.re, spec.im, spec.frames);
  const half = 30;
  const part = model.run(spec.re.subarray(0, half * 257), spec.im.subarray(0, half * 257), half);
  for (let i = 0; i < half * 257; i++) assert.ok(Math.abs(full.re[i] - part.re[i]) < 1e-6);
});

test('GtcrnModel.fromBuffer reports a missing tensor', () => {
  const header = new TextEncoder().encode(JSON.stringify({erb: [0, [1, 1]]}).padEnd(20));
  const buffer = new ArrayBuffer(4 + header.length + 4);
  new DataView(buffer).setUint32(0, header.length, true);
  new Uint8Array(buffer, 4).set(header);
  assert.throws(() => GtcrnModel.fromBuffer(buffer), /missing/);
});

test('levelGain raises quiet audio to the level the network expects and leaves silence alone', () => {
  const quiet = tone(1, 300, 10 ** (-50 / 20) * Math.SQRT2); // -50 dBFS RMS
  assert.ok(Math.abs(20 * Math.log10(levelGain(quiet)) - 27) < 0.5);
  assert.equal(levelGain(new Float32Array(SR)), 1);
  // Pauses don't count: the level is that of the loud part.
  const withPause = new Float32Array(2 * SR);
  withPause.set(quiet);
  assert.ok(Math.abs(20 * Math.log10(levelGain(withPause)) - 27) < 0.5);
});

test('denoise: same length, steady noise turned down, loudness of the input does not matter', () => {
  const x = noise(2, 0.1, 3);
  const y = denoise(model, x);
  assert.equal(y.length, x.length);
  assert.ok(y.every((v) => Number.isFinite(v)));
  // Skip the first half second, where the network is still measuring the noise.
  const drop = rmsDb(x.subarray(SR / 2)) - rmsDb(y.subarray(SR / 2));
  assert.ok(drop > 10, `noise only dropped ${drop.toFixed(1)} dB`);

  const faint = x.map((v) => v * 0.001); // 60 dB quieter
  const yFaint = denoise(model, faint);
  let worst = 0;
  for (let i = 0; i < y.length; i++) worst = Math.max(worst, Math.abs(yFaint[i] * 1000 - y[i]));
  assert.ok(worst < 1e-3, `worst difference ${worst}`);
});

test('denoise: silence and very short input come back unchanged', () => {
  const silence = denoise(model, new Float32Array(SR));
  assert.ok(silence.every((v) => v === 0));
  const short = Float32Array.from([0.1, -0.2, 0.3]);
  const out = denoise(model, short);
  assert.deepEqual(Array.from(out), Array.from(short));
  assert.notEqual(out, short);
});

test('mixForModel blends denoised and original audio', () => {
  const raw = Float32Array.from([1, 1, 1, 1]);
  const clean = Float32Array.from([0, 0.5, 1]);
  assert.equal(MODEL_MIX, 0.5);
  assert.deepEqual(Array.from(mixForModel(raw, clean)), [0.5, 0.75, 1, 1]); // extra raw samples are kept
  assert.deepEqual(Array.from(mixForModel(raw, clean, 0)), [1, 1, 1, 1]);
  assert.deepEqual(Array.from(mixForModel(raw, clean, 1)), [0, 0.5, 1, 1]);
  assert.deepEqual(Array.from(raw), [1, 1, 1, 1]);
});

test('findCutPoint: a pause hidden under noise is only found in a cleaner copy', () => {
  // Speech-like bursts with one pause at 4.5-5.3 s, and steady noise as loud as the bursts on top.
  // This is why the engine looks for cut points in the denoised copy instead of the raw audio.
  const bursts = new Float32Array(15.5 * SR);
  const rand = mulberry32(11);
  for (const [from, to] of [[1.5, 4.5], [5.3, 15.0]]) {
    for (let i = Math.round(from * SR); i < to * SR; i++) bursts[i] = (rand() * 2 - 1) * 0.2;
  }
  const hiss = noise(15.5, 0.2, 12);
  const noisy = bursts.map((v, i) => v + hiss[i]);
  const policy = {minSec: 3, targetSec: 8, maxSec: 15, isFinal: false};
  const inPause = (t) => t > 4.5 && t < 5.3;
  assert.ok(inPause(findCutPoint(bursts, SR, policy)));
  assert.ok(!inPause(findCutPoint(noisy, SR, policy)));
});

// ---- DenoiseClient with a stand-in worker ----

class FakeWorker {
  constructor(behaviour) {
    this.behaviour = behaviour;
    this.terminated = false;
  }
  postMessage({id, samples}) {
    if (this.behaviour === 'silent') return;
    queueMicrotask(() => {
      if (this.behaviour === 'error') this.onmessage({data: {id, error: 'boom'}});
      else this.onmessage({data: {id, clean: samples.map((v) => v / 2), ms: 1}});
    });
  }
  terminate() {
    this.terminated = true;
  }
}

test('DenoiseClient returns the worker result and does not hand over the caller\'s buffer', async () => {
  const client = new DenoiseClient(() => new FakeWorker('ok'));
  const samples = Float32Array.from([2, 4, 6]);
  const clean = await client.clean(samples.subarray(1));
  assert.deepEqual(Array.from(clean), [2, 3]);
  assert.deepEqual(Array.from(samples), [2, 4, 6]);
  assert.equal(client.failed, false);
});

test('DenoiseClient gives null after a worker error and stays off', async () => {
  let made = 0;
  const workers = [];
  const client = new DenoiseClient(() => {
    made++;
    workers.push(new FakeWorker('error'));
    return workers.at(-1);
  });
  assert.equal(await client.clean(new Float32Array(4)), null);
  assert.equal(client.failed, true);
  assert.equal(workers[0].terminated, true);
  assert.equal(await client.clean(new Float32Array(4)), null);
  assert.equal(made, 1);
});

test('DenoiseClient gives null when the worker does not answer in time or cannot start', async () => {
  const slow = new DenoiseClient(() => new FakeWorker('silent'), 20);
  assert.equal(await slow.clean(new Float32Array(4)), null);
  assert.equal(slow.failed, true);

  const broken = new DenoiseClient(() => {
    throw new Error('no workers here');
  });
  assert.equal(await broken.clean(new Float32Array(4)), null);
  assert.equal(broken.failed, true);
});
