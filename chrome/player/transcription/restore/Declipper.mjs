// De-clipping: rebuilds the samples that an overdriven recording cut flat at the rails.
//
// Method: A-SPADE (Kitić, Bertin, Gribonval, "Sparsity and cosparsity for audio declipping:
// a flexible non-convex approach", LVA/ICA 2015), frame by frame. Speech in a 32 ms frame is
// made of few sinusoids, so its spectrum is sparse; clipping adds many more. For each frame
// the algorithm looks for the signal with the sparsest spectrum that is still consistent with
// what was recorded: equal to the recording where it was not clipped, and at or beyond the
// rail (same sign) where it was. Nothing else is assumed, and samples that were not clipped
// are returned bit for bit.
//
// No ML, no assets. Plain typed-array code; safe to run in a worker.

/** A sample counts as clipped when it is within this share of the rail level (0.035 dB): noise added after the
 * clipping, or dither, leaves the flat tops not perfectly flat. */
export const CLIP_TOLERANCE = 4e-3;
/** Frame length in samples (32 ms at 16 kHz): short enough for speech to be stationary. */
export const FRAME = 512;
/** Frame advance in samples. Half a frame: every clipped sample is estimated by 2 frames. */
export const HOP = 256;
/** The spectrum has REDUNDANCY times as many bins as the frame has samples (zero padding). */
export const REDUNDANCY = 2;
/** Spectrum bins (of the non-redundant half) allowed in addition per iteration. */
export const SPARSITY_STEP = 4;
/** Iterations per frame at most; the allowed bins then reach SPARSITY_STEP * MAX_ITERATIONS (160 of 513). */
export const MAX_ITERATIONS = 40;
/** Stop when the part of the frame outside the allowed bins is below this share of its energy (amplitude). */
export const EPSILON = 0.02;
/** Restored peaks are limited to this many times the rail (20 dB): beyond it the estimate is noise. */
export const MAX_OVERSHOOT = 10;
/**
 * Per-frame trust. Frames with at most TRUST_BELOW of their samples clipped are restored in full; frames with
 * TRUST_NONE_AT or more are left as recorded (too little of the signal is left to tell what it was); in
 * between the estimate and the recording are blended. Measured on the e2e/faint clipping clips (drives +10 to
 * +35 dB, 294 lines, gpt-4o-mini-transcribe): restoring every frame in full (1 / 1) gave the best SI-SDR
 * (+3.5 dB at +20, +2.1 dB at +35) but made the transcripts worse at +35 dB (error 11.6 -> 20.2% en,
 * 7.5 -> 18.8% ja); with 0.3 / 0.6 no drive got worse (pooled 4.7 -> 4.1%, interval [-1.4, +0.1]).
 */
export const TRUST_BELOW = 0.3;
export const TRUST_NONE_AT = 0.6;

const fftCache = new Map();

/**
 * In-place radix-2 complex FFT with precomputed tables.
 * @param {number} n Size, a power of two.
 * @return {function(Float64Array, Float64Array, boolean): void} transform(re, im, inverse); the inverse is not scaled.
 */
export function createFft(n) {
  if (fftCache.has(n)) return fftCache.get(n);
  const levels = Math.round(Math.log2(n));
  if (1 << levels !== n) throw new Error('FFT size must be a power of two');
  const rev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let r = 0;
    for (let b = 0; b < levels; b++) r |= ((i >> b) & 1) << (levels - 1 - b);
    rev[i] = r;
  }
  const cos = new Float64Array(n >> 1);
  const sin = new Float64Array(n >> 1);
  for (let i = 0; i < n >> 1; i++) {
    cos[i] = Math.cos(2 * Math.PI * i / n);
    sin[i] = Math.sin(2 * Math.PI * i / n);
  }
  const transform = (re, im, inverse) => {
    for (let i = 0; i < n; i++) {
      const j = rev[i];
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
    for (let size = 2; size <= n; size <<= 1) {
      const half = size >> 1;
      const stride = n / size;
      for (let start = 0; start < n; start += size) {
        for (let j = 0, t = 0; j < half; j++, t += stride) {
          const wr = cos[t];
          const wi = sign * sin[t];
          const a = start + j;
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
  };
  fftCache.set(n, transform);
  return transform;
}

/**
 * Which samples sit at a rail.
 * @param {Float32Array} pcm Samples.
 * @param {number} clipLevel Rail amplitude (positive).
 * @param {number} [tolerance] See CLIP_TOLERANCE.
 * @return {Int8Array} +1 at the positive rail, -1 at the negative rail, 0 elsewhere.
 */
export function clippedMask(pcm, clipLevel, tolerance = CLIP_TOLERANCE) {
  const mask = new Int8Array(pcm.length);
  if (!(clipLevel > 0)) return mask;
  const limit = clipLevel * (1 - tolerance);
  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i];
    if (v >= limit) mask[i] = 1;
    else if (v <= -limit) mask[i] = -1;
  }
  return mask;
}

/**
 * k-th largest value of the first n entries of a (a is reordered).
 * @param {Float64Array} a Values.
 * @param {number} n How many entries to look at.
 * @param {number} k 1 = the largest.
 * @return {number}
 */
export function kthLargest(a, n, k) {
  let lo = 0;
  let hi = n - 1;
  const target = Math.min(Math.max(k, 1), n) - 1;
  while (lo < hi) {
    const pivot = a[(lo + hi) >> 1];
    let i = lo;
    let j = hi;
    while (i <= j) {
      while (a[i] > pivot) i++;
      while (a[j] < pivot) j--;
      if (i <= j) {
        const t = a[i];
        a[i] = a[j];
        a[j] = t;
        i++;
        j--;
      }
    }
    if (target <= j) hi = j;
    else if (target >= i) lo = i;
    else break;
  }
  return a[target];
}

/**
 * Work buffers for one frame size.
 * @param {number} frame Frame length.
 * @param {number} redundancy Spectrum size / frame length.
 * @return {object}
 */
function createState(frame, redundancy) {
  const size = frame * redundancy;
  const hsize = size >> 1;
  const half = hsize + 1;
  const window = new Float64Array(frame);
  // Periodic Hann: shifted copies add up to a constant for any hop that divides frame / 2.
  for (let i = 0; i < frame; i++) window[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / frame);
  const twCos = new Float64Array(half);
  const twSin = new Float64Array(half);
  for (let k = 0; k < half; k++) {
    twCos[k] = Math.cos(2 * Math.PI * k / size);
    twSin[k] = Math.sin(2 * Math.PI * k / size);
  }
  return {
    frame, size, hsize, half, window, twCos, twSin, fft: createFft(hsize),
    re: new Float64Array(hsize), im: new Float64Array(hsize),
    observed: new Float64Array(frame), signs: new Int8Array(frame), x: new Float64Array(frame),
    cRe: new Float64Array(half), cIm: new Float64Array(half),
    uRe: new Float64Array(half), uIm: new Float64Array(half),
    zRe: new Float64Array(half), zIm: new Float64Array(half),
    mag: new Float64Array(half), scratch: new Float64Array(half),
  };
}

/**
 * Spectrum of the zero-padded frame estimate st.x: bins 0 .. size / 2 into st.cRe / st.cIm,
 * scaled by 1 / sqrt(size) so that energy is preserved. A real FFT of `size` points done with
 * one complex FFT of half the size (even samples as real part, odd samples as imaginary part).
 * @param {object} st Work buffers.
 */
function analyse(st) {
  const {re, im, x, frame, size, hsize, cRe, cIm, twCos, twSin} = st;
  const pairs = frame >> 1;
  for (let n = 0; n < pairs; n++) {
    re[n] = x[2 * n];
    im[n] = x[2 * n + 1];
  }
  re.fill(0, pairs);
  im.fill(0, pairs);
  st.fft(re, im, false);
  const scale = 0.5 / Math.sqrt(size);
  for (let k = 0; k <= hsize; k++) {
    const k1 = k === hsize ? 0 : k;
    const k2 = k === 0 ? 0 : hsize - k;
    const zr = re[k1];
    const zi = im[k1];
    const yr = re[k2];
    const yi = -im[k2];
    // Even-sample spectrum E = (Z + Y) / 2, odd-sample spectrum O = (Z - Y) / 2j; X = E + e^{-j theta} O.
    const oRe = zi - yi;
    const oIm = yr - zr;
    const c = twCos[k];
    const s = twSin[k];
    cRe[k] = (zr + yr + c * oRe + s * oIm) * scale;
    cIm[k] = (zi + yi + c * oIm - s * oRe) * scale;
  }
}

/**
 * Inverse of analyse (its adjoint): first `frame` samples of the signal whose spectrum bins
 * 0 .. size / 2 are dRe / dIm, into st.re (even samples) and st.im (odd samples), not yet scaled:
 * multiply by 2 / sqrt(size).
 * @param {object} st Work buffers.
 * @param {Float64Array} dRe Real parts.
 * @param {Float64Array} dIm Imaginary parts.
 */
function synthesise(st, dRe, dIm) {
  const {re, im, hsize, twCos, twSin} = st;
  for (let k = 0; k < hsize; k++) {
    const k2 = hsize - k;
    const ar = dRe[k];
    const ai = dIm[k];
    const br = dRe[k2];
    const bi = -dIm[k2];
    const dr = 0.5 * (ar - br);
    const di = 0.5 * (ai - bi);
    const c = twCos[k];
    const s = twSin[k];
    // Z = E + jO with E = (a + b) / 2 and O = (a - b) / 2 * e^{+j theta}.
    re[k] = 0.5 * (ar + br) - (dr * s + di * c);
    im[k] = 0.5 * (ai + bi) + (dr * c - di * s);
  }
  st.fft(re, im, true);
}

/**
 * A-SPADE on one windowed frame. Reads st.observed / st.signs, leaves the result in st.x.
 * @param {object} st Work buffers.
 * @param {{step: number, maxIterations: number, epsilon: number, limit: number}} opts limit: largest allowed
 *   |sample| / window value.
 * @return {number} Iterations used.
 */
function spadeFrame(st, {step, maxIterations, epsilon, limit}) {
  const {frame, size, half, window, observed, signs, x, re, im, cRe, cIm, uRe, uIm, zRe, zIm, mag, scratch} = st;
  let energy = 0;
  for (let i = 0; i < frame; i++) {
    x[i] = observed[i];
    energy += observed[i] * observed[i];
  }
  if (!(energy > 0)) return 0;
  const stopAt = epsilon * epsilon * energy;
  const scale = 2 / Math.sqrt(size);
  const pairs = frame >> 1;
  uRe.fill(0);
  uIm.fill(0);
  analyse(st);
  let k = step;
  let iterations = 0;
  while (iterations < maxIterations) {
    iterations++;
    // z = the k largest bins of (A x + u).
    for (let j = 0; j < half; j++) {
      const vr = cRe[j] + uRe[j];
      const vi = cIm[j] + uIm[j];
      zRe[j] = vr;
      zIm[j] = vi;
      const m = vr * vr + vi * vi;
      mag[j] = m;
      scratch[j] = m;
    }
    const threshold = k >= half ? 0 : kthLargest(scratch, half, k);
    let residual = 0;
    for (let j = 0; j < half; j++) {
      if (mag[j] < threshold) {
        zRe[j] = 0;
        zIm[j] = 0;
      }
      const dr = cRe[j] - zRe[j];
      const di = cIm[j] - zIm[j];
      // Bins 1 .. size/2 - 1 stand for themselves and their mirror image.
      residual += (j === 0 || j === half - 1 ? 1 : 2) * (dr * dr + di * di);
      // What the next step turns back into a signal: z - u.
      mag[j] = zRe[j] - uRe[j];
      scratch[j] = zIm[j] - uIm[j];
    }
    if (residual <= stopAt) break;
    // x = the consistent signal closest to A^H (z - u).
    synthesise(st, mag, scratch);
    for (let n = 0; n < pairs; n++) {
      for (let odd = 0; odd < 2; odd++) {
        const i = 2 * n + odd;
        const s = signs[i];
        if (s === 0) {
          x[i] = observed[i];
          continue;
        }
        const v = (odd ? im[n] : re[n]) * scale;
        if (s > 0) {
          const cap = window[i] * limit;
          x[i] = v < observed[i] ? observed[i] : (v > cap ? cap : v);
        } else {
          const cap = -window[i] * limit;
          x[i] = v > observed[i] ? observed[i] : (v < cap ? cap : v);
        }
      }
    }
    analyse(st);
    for (let j = 0; j < half; j++) {
      uRe[j] += cRe[j] - zRe[j];
      uIm[j] += cIm[j] - zIm[j];
    }
    k += step;
  }
  return iterations;
}

const stateCache = new Map();

/**
 * Rebuilds clipped samples. Samples that are not at a rail are returned unchanged (bit for bit);
 * samples at the positive rail come back at or above their recorded value, samples at the negative
 * rail at or below it. The result is NOT rescaled: its peaks can exceed the rail (and 1.0), so
 * pass it through fitToFullScale before encoding it.
 * @param {Float32Array} pcm Mono samples (16 kHz expected; the constants assume it).
 * @param {number} clipLevel Rail amplitude, positive (0.7 = the recording was cut flat at +-0.7).
 * @param {{frame?: number, hop?: number, redundancy?: number, step?: number, maxIterations?: number,
 *   epsilon?: number, tolerance?: number, maxOvershoot?: number, trustBelow?: number, trustNoneAt?: number,
 *   stats?: object}} [opts]
 *   stats: filled with {clipped, frames, iterations} when given.
 * @return {Float32Array} New array, same length.
 */
export function declip(pcm, clipLevel, opts = {}) {
  const {frame = FRAME, hop = HOP, redundancy = REDUNDANCY, step = SPARSITY_STEP, maxIterations = MAX_ITERATIONS,
    epsilon = EPSILON, tolerance = CLIP_TOLERANCE, maxOvershoot = MAX_OVERSHOOT, trustBelow = TRUST_BELOW,
    trustNoneAt = TRUST_NONE_AT, stats = null} = opts;
  const n = pcm.length;
  const out = Float32Array.from(pcm);
  if (stats) Object.assign(stats, {clipped: 0, frames: 0, iterations: 0});
  if (!(clipLevel > 0) || !Number.isFinite(clipLevel) || n === 0) return out;
  const mask = clippedMask(pcm, clipLevel, tolerance);
  // clippedBefore[i] = clipped samples in [0, i), to skip frames without any.
  const clippedBefore = new Uint32Array(n + 1);
  for (let i = 0; i < n; i++) clippedBefore[i + 1] = clippedBefore[i] + (mask[i] !== 0 ? 1 : 0);
  if (clippedBefore[n] === 0) return out;

  const key = `${frame}/${redundancy}`;
  if (!stateCache.has(key)) stateCache.set(key, createState(frame, redundancy));
  const st = stateCache.get(key);
  const {window, observed, signs, x} = st;
  const sum = new Float64Array(n);
  const weight = new Float64Array(n);
  const limit = clipLevel * maxOvershoot;
  const frameOpts = {step, maxIterations, epsilon, limit};
  let frames = 0;
  let iterations = 0;
  // Frames start before the signal and run past its end (zeros outside), so every sample is
  // covered by frame / hop frames.
  for (let t = hop - frame; t < n; t += hop) {
    const from = Math.max(0, t);
    const to = Math.min(n, t + frame);
    if (clippedBefore[to] === clippedBefore[from]) continue;
    for (let i = 0; i < frame; i++) {
      const p = t + i;
      if (p < 0 || p >= n) {
        observed[i] = 0;
        signs[i] = 0;
      } else {
        const v = pcm[p];
        observed[i] = Number.isFinite(v) ? v * window[i] : 0;
        signs[i] = mask[p];
      }
    }
    // How far the estimate is trusted: fully while few of the frame's samples are clipped, not at all
    // when most are (too little is left of the signal to tell what it was).
    const share = (clippedBefore[to] - clippedBefore[from]) / (to - from);
    const trust = share <= trustBelow ? 1 : (share >= trustNoneAt ? 0 : (trustNoneAt - share) / (trustNoneAt - trustBelow));
    if (trust > 0) {
      iterations += spadeFrame(st, frameOpts);
      frames++;
    }
    for (let p = from; p < to; p++) {
      if (mask[p] === 0) continue;
      const seen = observed[p - t];
      sum[p] += trust > 0 ? seen + trust * (x[p - t] - seen) : seen;
      weight[p] += window[p - t];
    }
  }
  for (let p = 0; p < n; p++) {
    if (mask[p] === 0 || !(weight[p] > 1e-9)) continue;
    const v = sum[p] / weight[p];
    if (!Number.isFinite(v)) continue;
    // Never back inside the rails, whatever rounding did.
    out[p] = mask[p] > 0 ? Math.max(v, pcm[p]) : Math.min(v, pcm[p]);
  }
  if (stats) Object.assign(stats, {clipped: clippedBefore[n], frames, iterations});
  return out;
}

/**
 * Scales audio down when its peak is over `peak`, so a 16-bit encoder does not clip it again.
 * Audio already inside the range is returned as is (same array).
 * @param {Float32Array} pcm Samples.
 * @param {number} [peak] Largest allowed |sample|.
 * @return {Float32Array}
 */
export function fitToFullScale(pcm, peak = 0.98) {
  let max = 0;
  for (let i = 0; i < pcm.length; i++) {
    const a = Math.abs(pcm[i]);
    if (a > max) max = a;
  }
  if (!(max > peak) || !Number.isFinite(max)) return pcm;
  const g = peak / max;
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) out[i] = pcm[i] * g;
  return out;
}
