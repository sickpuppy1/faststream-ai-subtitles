/**
 * Adaptive repair of damaged audio before it goes to the speech model. Each chunk is measured
 * (AudioCondition.mjs) and gets only the repair that was measured to help its kind of damage:
 *   - flat-topped (hard-clipped) audio: the clipped runs are rebuilt where enough of the waveform is
 *     left to tell what it was (Declipper.mjs decides that frame by frame);
 *   - audio a very-low-bitrate codec cut down to a narrow band with holes in it: a steady,
 *     quiet noise is laid under it ("comfort noise"), so the model hears a continuous
 *     background instead of digital silence switching on and off.
 * Everything else comes back as null: leave the chunk alone. See README, "Damaged audio".
 *
 * Only the copy the main model hears is changed. Pause detection, the skip gate and the
 * timing model keep the original audio.
 */

import {measureCondition} from './AudioCondition.mjs';

// Share of samples inside clipped runs from which a chunk goes to the declipper. Unclipped corpus
// windows had at most 0.02% (a synthetic sweep 0.07%); clipping 6 dB over the peak gives 0.1-3.9%
// (about half of those windows pass; their error is already that of clean audio), 12 dB 1.1-16%.
export const CLIP_MIN_RATIO = 0.01;
// Rebuilt peaks stand above the rail the recording was cut at (up to Declipper's MAX_OVERSHOOT times),
// and a WAV file cannot hold samples beyond +-1: the repaired copy is turned down to peak here at most.
export const PEAK_LIMIT = 0.98;
// Share of spectral holes (AudioCondition.measureSpectrum) from which a chunk counts as damaged by a
// very-low-bitrate codec. Measured per 15.5 s window: MP3 at 8 kbit/s 5.6-46%; clean, low-passed, AAC,
// Opus, GSM and telephone audio 0-4.2%; MP3 at 16 kbit/s 0.4-10% (see README, "Damaged audio").
export const HOLE_MIN_RATIO = 0.05;
// Comfort noise level relative to the loud part of the quietest 5 s of the chunk that holds sound (dB);
// about 30 dB under the level of a line of speech. Measured on MP3 at 8 kbit/s: -25 halved the error,
// -30, -35 and -40 gained less each.
export const COMFORT_NOISE_DB = -25;
// Comfort noise is only added over a quiet floor: with a background this close to the speech
// the gaps the codec left are already filled.
export const COMFORT_MIN_SNR_DB = 35;
// Chunks whose loud part is under this level (dBFS) are left alone (near-silence).
export const MIN_ACTIVE_DB = -70;

/**
 * Which repairs a chunk gets.
 * @param {{clipRatio: number, holeRatio: number, bandwidthHz: number, snrDb: number, activeDb: number}} condition
 *   From measureCondition.
 * @param {{clipMinRatio?: number, clipMaxRatio?: number, holeMinRatio?: number, narrowbandMaxHz?: number,
 *   comfortMinSnrDb?: number}} [opts]
 *   Overrides (benchmark). narrowbandMaxHz: also treat chunks whose sound ends at or below this frequency as damaged.
 * @return {{declip: boolean, comfortNoise: boolean}}
 */
export function chooseRoute(condition, opts = {}) {
  const clipMinRatio = opts.clipMinRatio ?? CLIP_MIN_RATIO;
  const clipMaxRatio = opts.clipMaxRatio ?? 1;
  const holeMinRatio = opts.holeMinRatio ?? HOLE_MIN_RATIO;
  const narrowbandMaxHz = opts.narrowbandMaxHz ?? 0;
  const comfortMinSnrDb = opts.comfortMinSnrDb ?? COMFORT_MIN_SNR_DB;
  const audible = condition.activeDb > MIN_ACTIVE_DB;
  return {
    declip: audible && condition.clipRatio >= clipMinRatio && condition.clipRatio <= clipMaxRatio,
    comfortNoise: audible && condition.snrDb >= comfortMinSnrDb &&
      (condition.holeRatio >= holeMinRatio || (condition.bandwidthHz > 0 && condition.bandwidthHz <= narrowbandMaxHz)),
  };
}

/**
 * Pink noise (equal power per octave) with a root-mean-square level of 1. The same length and
 * seed always give the same samples, so a chunk is always repaired the same way.
 * @param {number} length Samples.
 * @param {number} [seed]
 * @return {Float32Array}
 */
export function pinkNoise(length, seed = 1) {
  const out = new Float32Array(length);
  let state = seed >>> 0;
  // Paul Kellett's filter: white noise through six one-pole low-passes, within 0.05 dB of pink above 10 Hz.
  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  let b3 = 0;
  let b4 = 0;
  let b5 = 0;
  let b6 = 0;
  let sumSq = 0;
  for (let i = 0; i < length; i++) {
    // mulberry32
    state = (state + 0x6D2B79F5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    const white = (((t ^ (t >>> 14)) >>> 0) / 4294967296) * 2 - 1;
    b0 = 0.99886 * b0 + white * 0.0555179;
    b1 = 0.99332 * b1 + white * 0.0750759;
    b2 = 0.96900 * b2 + white * 0.1538520;
    b3 = 0.86650 * b3 + white * 0.3104856;
    b4 = 0.55000 * b4 + white * 0.5329522;
    b5 = -0.7616 * b5 - white * 0.0168980;
    const v = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362;
    b6 = white * 0.115926;
    out[i] = v;
    sumSq += v * v;
  }
  const scale = sumSq > 0 ? 1 / Math.sqrt(sumSq / length) : 0;
  for (let i = 0; i < length; i++) out[i] *= scale;
  return out;
}

/**
 * A copy of the audio with pink noise under it.
 * @param {Float32Array} samples Mono samples; not modified.
 * @param {number} noiseDb Level of the noise in dBFS (root mean square).
 * @param {number} [seed]
 * @return {Float32Array}
 */
export function addComfortNoise(samples, noiseDb, seed = 1) {
  const noise = pinkNoise(samples.length, seed);
  const gain = 10 ** (noiseDb / 20);
  const out = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) out[i] = samples[i] + gain * noise[i];
  return out;
}

/**
 * Step 1 (cheap, about 10 ms of CPU for 15 s): measure the chunk and decide.
 * @param {Float32Array} samples 16 kHz mono.
 * @param {number} sampleRate
 * @param {object} [opts] See chooseRoute.
 * @return {{condition: object, route: {declip: boolean, comfortNoise: boolean}}}
 */
export function planRestoration(samples, sampleRate, opts = {}) {
  const condition = measureCondition(samples, sampleRate);
  return {condition, route: chooseRoute(condition, opts)};
}

/**
 * Step 2: build what the model hears. The declipper is slow, so the caller runs it wherever it
 * likes (the engine: in a worker; the benchmark: in place) and hands the result in.
 * @param {Float32Array} samples The original chunk; not modified.
 * @param {{condition: object, route: object}} plan From planRestoration.
 * @param {?Float32Array} declipped Output of Declipper.declip for this chunk when plan.route.declip
 *   is set; null if it could not be made (the chunk then stays clipped).
 * @param {{declipMix?: number, comfortNoiseDb?: number}} [opts] Overrides (benchmark). declipMix: share of the
 *   declipped signal, the rest being the clipped original (1 in the engine).
 * @return {?Float32Array} Repaired copy, or null when the chunk should go out as it is. Its peaks can
 *   stand above 1: pass what is finally sent through limitPeak.
 */
export function finishRestoration(samples, plan, declipped = null, opts = {}) {
  let out = null;
  if (plan.route.declip && declipped && declipped.length === samples.length) {
    const share = opts.declipMix ?? 1;
    out = new Float32Array(samples.length);
    for (let i = 0; i < samples.length; i++) out[i] = share * declipped[i] + (1 - share) * samples[i];
  }
  if (plan.route.comfortNoise) {
    out = addComfortNoise(out || samples, plan.condition.quietActiveDb + (opts.comfortNoiseDb ?? COMFORT_NOISE_DB));
  }
  return out;
}

/**
 * Turns audio down, if needed, so that its largest sample is PEAK_LIMIT: a 16-bit WAV would cut
 * rebuilt peaks off again. The speech models score the same from -23 down to -60 dBFS, so the
 * lower level costs nothing.
 * @param {Float32Array} samples Not modified.
 * @return {Float32Array} The same array when it already fits, else a scaled copy.
 */
export function limitPeak(samples) {
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (a > peak) peak = a;
  }
  if (!(peak > PEAK_LIMIT)) return samples;
  const gain = PEAK_LIMIT / peak;
  const out = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) out[i] = samples[i] * gain;
  return out;
}
