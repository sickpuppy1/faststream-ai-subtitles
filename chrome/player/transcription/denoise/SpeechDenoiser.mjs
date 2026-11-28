/**
 * Turns the background (music, noise, room echo) down in 16 kHz mono speech audio.
 * Pure functions around GtcrnModel: short-time Fourier transform, the network, and back.
 * Used in two ways (see transcription/README.md, "Faint and noisy speech"):
 *   - the fully denoised signal is what pauses and speech edges are searched in;
 *   - a half-and-half blend of it with the original is what the speech model hears.
 */

import {computeFrameEnergies} from '../AudioChunker.mjs';
import {istft, stft} from './Stft.mjs';

export {istft, stft};

export const DENOISE_SAMPLE_RATE = 16000;
// Analysis the network was trained with: 512-point FFT (32 ms), hop 256 (16 ms), square-root Hann
// window. The transform itself is in Stft.mjs.
const N_FFT = 512;
// The network expects speech at an ordinary level; quiet input is raised to this
// (level of the loud part of the audio, dBFS) before it and lowered again after.
const TARGET_ACTIVE_DB = -23;
// "Loud part" = 20 ms frames within this many dB of the loudest one.
const ACTIVE_RANGE_DB = 30;
// Below this the audio is digital silence; amplifying it would only amplify rounding noise.
const MIN_LEVEL_DB = -90;
// Share of the denoised signal in what the speech model hears. Measured on
// e2e/faint/degrade-bench.mjs: 0.5 beat 0.3 and 0.75, and 1.0 (denoised only) made
// recognition much worse (the model was trained on raw audio, not on denoiser output).
export const MODEL_MIX = 0.5;

const COS = Float64Array.from({length: N_FFT / 2}, (_, k) => Math.cos((2 * Math.PI * k) / N_FFT));
const SIN = Float64Array.from({length: N_FFT / 2}, (_, k) => Math.sin((2 * Math.PI * k) / N_FFT));
const REVERSED = (() => {
  const bits = Math.log2(N_FFT);
  const out = new Uint16Array(N_FFT);
  for (let i = 0; i < N_FFT; i++) {
    let r = 0;
    for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
    out[i] = r;
  }
  return out;
})();

/**
 * In-place 512-point FFT (radix 2). Not scaled; the inverse divides by 512.
 * The plain reference transform: Stft.mjs does the same job faster and is checked against this
 * one in test/speech-denoiser.test.mjs.
 * @param {Float64Array} re Real parts (length 512).
 * @param {Float64Array} im Imaginary parts (length 512).
 * @param {boolean} [inverse] Inverse transform.
 */
export function fft512(re, im, inverse = false) {
  for (let i = 0; i < N_FFT; i++) {
    const j = REVERSED[i];
    if (j > i) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }
  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= N_FFT; len <<= 1) {
    const half = len >> 1;
    const step = N_FFT / len;
    for (let i = 0; i < N_FFT; i += len) {
      for (let k = 0; k < half; k++) {
        const wr = COS[k * step];
        const wi = sign * SIN[k * step];
        const a = i + k;
        const b = a + half;
        const xr = re[b] * wr - im[b] * wi;
        const xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
    }
  }
  if (inverse) {
    for (let i = 0; i < N_FFT; i++) {
      re[i] /= N_FFT;
      im[i] /= N_FFT;
    }
  }
}

/**
 * Gain that brings the loud part of the audio to the level the network expects.
 * @param {Float32Array} samples 16 kHz mono.
 * @return {number} Linear gain (1 for digital silence).
 */
export function levelGain(samples) {
  const energies = computeFrameEnergies(samples, DENOISE_SAMPLE_RATE, 20);
  let top = -Infinity;
  for (const e of energies) top = Math.max(top, e);
  if (!(top > MIN_LEVEL_DB)) return 1;
  let sum = 0;
  let count = 0;
  for (const e of energies) {
    if (e > top - ACTIVE_RANGE_DB) {
      sum += 10 ** (e / 10);
      count++;
    }
  }
  const activeDb = 10 * Math.log10(sum / count);
  return 10 ** ((TARGET_ACTIVE_DB - activeDb) / 20);
}

/**
 * Removes as much background as the network can. The result has the same length and
 * level as the input and lines up with it sample for sample.
 * @param {{run: function(Float32Array, Float32Array, number): {re: Float32Array, im: Float32Array}}} model GtcrnModel.
 * @param {Float32Array} samples 16 kHz mono.
 * @return {Float32Array} Denoised audio (a copy of the input when it is too short to analyse).
 */
export function denoise(model, samples) {
  if (samples.length < N_FFT) return Float32Array.from(samples);
  const gain = levelGain(samples);
  const scaled = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) scaled[i] = samples[i] * gain;
  const spec = stft(scaled);
  const clean = model.run(spec.re, spec.im, spec.frames);
  const out = istft(clean.re, clean.im, spec.frames, samples.length);
  for (let i = 0; i < out.length; i++) out[i] /= gain;
  return out;
}

// Warm-up (see warmUp): one second of noise, run until a run is no longer clearly (15%) faster
// than the best one before it, at least 6 and at most 16 times, and never for longer than
// WARM_BUDGET_MS in total. Measured in Node: the first run takes 20-30 ms, runs settle at 5-6 ms
// after three to six of them; in Chromium the first real window after this warm-up was as fast
// as the later ones, and worker start-up including the warm-up took about 75 ms. It happens in
// the worker while the chunk at the playhead is on its way to the speech model. The budget is
// for slow machines: a chunk that arrives meanwhile waits for the warm-up, and that wait must
// stay far below DENOISE_TIMEOUT_MS (5 s).
const WARM_SECONDS = 1;
const WARM_MIN_RUNS = 6;
const WARM_MAX_RUNS = 16;
const WARM_SETTLED = 1.15;
const WARM_BUDGET_MS = 500;

/**
 * Runs the denoiser on a second of noise a few times. Browsers compile JavaScript and
 * WebAssembly quickly at first and optimise the code that turns out to be busy a little later,
 * so without this the first one or two real windows take two to three times as long.
 * @param {{run: function}} model GtcrnWasm or GtcrnModel.
 * @param {function(): number} [now] Clock in ms, for tests.
 * @return {number} How many runs it took.
 */
export function warmUp(model, now = () => performance.now()) {
  const samples = new Float32Array(WARM_SECONDS * DENOISE_SAMPLE_RATE);
  let seed = 1;
  for (let i = 0; i < samples.length; i++) {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    samples[i] = (seed / 0x40000000 - 1) * 0.05;
  }
  let best = Infinity;
  let runs = 0;
  const begun = now();
  while (runs < WARM_MAX_RUNS) {
    const started = now();
    denoise(model, samples);
    const ended = now();
    const took = ended - started;
    runs++;
    if (runs >= WARM_MIN_RUNS && took * WARM_SETTLED >= best) break;
    if (ended - begun >= WARM_BUDGET_MS) break;
    best = Math.min(best, took);
  }
  return runs;
}

/**
 * Audio for the speech model: part denoised, part original.
 * @param {Float32Array} raw Original audio.
 * @param {Float32Array} clean Denoised audio (same length).
 * @param {number} [share] Share of the denoised signal, 0 to 1.
 * @return {Float32Array}
 */
export function mixForModel(raw, clean, share = MODEL_MIX) {
  const n = Math.min(raw.length, clean.length);
  const out = Float32Array.from(raw);
  for (let i = 0; i < n; i++) out[i] = share * clean[i] + (1 - share) * raw[i];
  return out;
}
