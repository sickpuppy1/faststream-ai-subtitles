/**
 * Short-time Fourier transform and its inverse for the speech denoiser: 512-point frames,
 * hop 256, square-root Hann window, frames centred on multiples of the hop with mirrored
 * edges (the same framing as torch.stft with center=True).
 *
 * Same values, to float32 rounding, as framing the signal and calling the plain 512-point FFT
 * (fft512 in SpeechDenoiser.mjs; test/gtcrn-wasm.test.mjs compares the two), four to five times
 * faster. How:
 *   - a frame is real, so its 512-point transform is computed through one 256-point complex
 *     FFT (even samples as real parts, odd samples as imaginary parts) and one pass of
 *     rotations, and the inverse the same way backwards;
 *   - the 256-point FFT is radix 4 (four passes instead of eight), every sine, cosine,
 *     window value and reordering index comes from a table;
 *   - the inverse overlap-adds straight into the output with the normalisation folded into
 *     the window, instead of accumulating into two arrays as long as the signal.
 *
 * No dependencies. Uses module-level scratch buffers: fine on one thread, not re-entrant.
 */

const N_FFT = 512;
const HOP = 256;
const BINS = N_FFT / 2 + 1;
// Points of the complex FFT; also the number of doubles in half a frame.
const HALF = N_FFT / 2;
const QUARTER = N_FFT / 4;

const WINDOW = Float64Array.from({length: N_FFT}, (_, n) => Math.sqrt(0.5 - 0.5 * Math.cos((2 * Math.PI * n) / N_FFT)));
// The half-size transform yields twice the wanted spectrum, so analysis uses half the window.
const ANALYSIS = WINDOW.map((w) => w / 2);
// Synthesis windows for the first half of a frame, for its second half when another frame
// follows, and for the second half of the very last frame. Each includes what the original
// code did afterwards: the 1/512 of the inverse FFT and the division by the overlap-added
// squared window, max(norm, 1e-3). That sum is 1 (to rounding) wherever two frames overlap;
// the last half frame has no partner, there it is the squared window itself, down to the guard.
// Odd samples come out of the transform negated (see loadSpectrum), hence the sign.
const SYNTH_HEAD = new Float64Array(HOP);
const SYNTH_TAIL = new Float64Array(HOP);
const SYNTH_LAST = new Float64Array(HOP);
for (let k = 0; k < HOP; k++) {
  const sign = k % 2 ? -1 : 1;
  const head = WINDOW[k];
  const tail = WINDOW[k + HOP];
  const norm = Math.max(tail * tail + head * head, 1e-3);
  SYNTH_HEAD[k] = (sign * head) / norm / N_FFT;
  SYNTH_TAIL[k] = (sign * tail) / norm / N_FFT;
  SYNTH_LAST[k] = (sign * tail) / Math.max(tail * tail, 1e-3) / N_FFT;
}

// Rotations between the 256-point complex spectrum and the 512-point real one.
const TURN_COS = Float64Array.from({length: QUARTER}, (_, k) => Math.cos((2 * Math.PI * k) / N_FFT));
const TURN_SIN = Float64Array.from({length: QUARTER}, (_, k) => Math.sin((2 * Math.PI * k) / N_FFT));

// Where complex point k goes before the FFT: twice (re and im are interleaved) its index
// with the four base-4 digits reversed.
const REVERSED = Uint16Array.from({length: HALF}, (_, k) => {
  let r = 0;
  for (let digit = 0; digit < 4; digit++) r = (r << 2) | ((k >> (2 * digit)) & 3);
  return 2 * r;
});

// Twiddle factors of FFT passes 2 to 4 (sub-transforms of 4, 16 and 64 points being merged
// in fours), in the order the passes read them: for each position q the three factors
// exp(-2*pi*i*d*q / (4 * size)), d = 1, 2, 3, as cos, -sin pairs.
const TWIDDLES = (() => {
  const out = [];
  for (let size = 4; size < HALF; size *= 4) {
    for (let q = 0; q < size; q++) {
      for (let d = 1; d <= 3; d++) {
        const angle = (2 * Math.PI * d * q) / (4 * size);
        out.push(Math.cos(angle), -Math.sin(angle));
      }
    }
  }
  return Float64Array.from(out);
})();

// The 256 complex points being transformed: re at 2k, im at 2k + 1.
const Z = new Float64Array(N_FFT);
// Second half of the previous frame during overlap-add.
const OVERLAP = new Float64Array(HOP);

/**
 * In-place forward 256-point complex FFT of Z (radix 4, decimation in time, not scaled).
 * Expects the input already in digit-reversed order (see REVERSED); output is in natural order.
 */
function fft256() {
  const z = Z;
  // Pass 1: groups of four neighbours, no twiddle factors.
  for (let o = 0; o < N_FFT; o += 8) {
    const ar = z[o];
    const ai = z[o + 1];
    const br = z[o + 2];
    const bi = z[o + 3];
    const cr = z[o + 4];
    const ci = z[o + 5];
    const dr = z[o + 6];
    const di = z[o + 7];
    const s0r = ar + cr;
    const s0i = ai + ci;
    const d0r = ar - cr;
    const d0i = ai - ci;
    const s1r = br + dr;
    const s1i = bi + di;
    const d1r = br - dr;
    const d1i = bi - di;
    z[o] = s0r + s1r;
    z[o + 1] = s0i + s1i;
    z[o + 2] = d0r + d1i;
    z[o + 3] = d0i - d1r;
    z[o + 4] = s0r - s1r;
    z[o + 5] = s0i - s1i;
    z[o + 6] = d0r - d1i;
    z[o + 7] = d0i + d1r;
  }
  // Passes 2 to 4: m is the length in doubles of the sub-transforms being merged in fours.
  const w = TWIDDLES;
  let first = 0;
  for (let m = 8; m < N_FFT; m *= 4) {
    for (let block = 0; block < N_FFT; block += 4 * m) {
      let t = first;
      for (let o0 = block; o0 < block + m; o0 += 2, t += 6) {
        const o1 = o0 + m;
        const o2 = o1 + m;
        const o3 = o2 + m;
        const ar = z[o0];
        const ai = z[o0 + 1];
        let xr = z[o1];
        let xi = z[o1 + 1];
        let wr = w[t];
        let wi = w[t + 1];
        const br = xr * wr - xi * wi;
        const bi = xr * wi + xi * wr;
        xr = z[o2];
        xi = z[o2 + 1];
        wr = w[t + 2];
        wi = w[t + 3];
        const cr = xr * wr - xi * wi;
        const ci = xr * wi + xi * wr;
        xr = z[o3];
        xi = z[o3 + 1];
        wr = w[t + 4];
        wi = w[t + 5];
        const dr = xr * wr - xi * wi;
        const di = xr * wi + xi * wr;
        const s0r = ar + cr;
        const s0i = ai + ci;
        const d0r = ar - cr;
        const d0i = ai - ci;
        const s1r = br + dr;
        const s1i = bi + di;
        const d1r = br - dr;
        const d1i = bi - di;
        z[o0] = s0r + s1r;
        z[o0 + 1] = s0i + s1i;
        z[o1] = d0r + d1i;
        z[o1 + 1] = d0i - d1r;
        z[o2] = s0r - s1r;
        z[o2 + 1] = s0i - s1i;
        z[o3] = d0r - d1i;
        z[o3 + 1] = d0i + d1r;
      }
    }
    first += 3 * m;
  }
}

/**
 * Windows 512 samples that lie wholly inside the signal into Z, ready for fft256.
 * @param {Float32Array} samples The signal.
 * @param {number} start Index of the frame's first sample.
 */
function loadFrame(samples, start) {
  const z = Z;
  for (let k = 0; k < N_FFT; k += 2) {
    const o = REVERSED[k >> 1];
    z[o] = samples[start + k] * ANALYSIS[k];
    z[o + 1] = samples[start + k + 1] * ANALYSIS[k + 1];
  }
}

/**
 * The same for a frame that sticks out of the signal: the missing samples are mirrored
 * around the first / the last sample.
 * @param {Float32Array} samples The signal.
 * @param {number} start Index of the frame's first sample (negative for the first frame).
 */
function loadEdgeFrame(samples, start) {
  const n = samples.length;
  const z = Z;
  for (let k = 0; k < N_FFT; k++) {
    let i = start + k;
    if (i < 0) i = -i;
    else if (i >= n) i = 2 * (n - 1) - i;
    z[REVERSED[k >> 1] + (k & 1)] = samples[i] * ANALYSIS[k];
  }
}

/**
 * Turns the 256-point complex spectrum in Z into bins 0..256 of the real frame's spectrum.
 * With E and O the spectra of the even and the odd samples, Z[k] = E[k] + i O[k], and
 * conj(Z[256 - k]) = E[k] - i O[k]; the wanted bin is E[k] + exp(-2 pi i k / 512) O[k].
 * @param {Float32Array} re Real parts, written at dst .. dst + 256.
 * @param {Float32Array} im Imaginary parts, likewise (bins 0 and 256 are left at zero).
 * @param {number} dst Index of bin 0.
 */
function storeSpectrum(re, im, dst) {
  const z = Z;
  re[dst] = 2 * (z[0] + z[1]);
  re[dst + HALF] = 2 * (z[0] - z[1]);
  re[dst + QUARTER] = 2 * z[HALF];
  im[dst + QUARTER] = -2 * z[HALF + 1];
  for (let k = 1; k < QUARTER; k++) {
    const ar = z[2 * k];
    const ai = z[2 * k + 1];
    const br = z[N_FFT - 2 * k];
    const bi = z[N_FFT - 2 * k + 1];
    const cos = TURN_COS[k];
    const sin = TURN_SIN[k];
    const sr = ar + br;
    const dr = ar - br;
    const si = ai + bi;
    const di = ai - bi;
    const ur = cos * si - sin * dr;
    const ui = -sin * si - cos * dr;
    re[dst + k] = sr + ur;
    im[dst + k] = di + ui;
    re[dst + HALF - k] = sr - ur;
    im[dst + HALF - k] = ui - di;
  }
}

/**
 * The reverse of storeSpectrum: fills Z, ready for fft256, with the conjugate of the complex
 * spectrum whose inverse transform has the frame's even samples as real parts and its odd
 * samples as imaginary parts. A forward FFT of the conjugate is the conjugate of the inverse
 * FFT, so after fft256 Z holds 512 times the frame, odd samples negated.
 * The imaginary parts of bins 0 and 256 do not reach a real signal and are not read.
 * @param {Float32Array} re Real parts of bins 0..256, at src .. src + 256.
 * @param {Float32Array} im Imaginary parts, likewise.
 * @param {number} src Index of bin 0.
 */
function loadSpectrum(re, im, src) {
  const z = Z;
  const low = re[src];
  const high = re[src + HALF];
  z[0] = low + high;
  z[1] = high - low;
  const middle = REVERSED[QUARTER];
  z[middle] = 2 * re[src + QUARTER];
  z[middle + 1] = 2 * im[src + QUARTER];
  for (let k = 1; k < QUARTER; k++) {
    const ar = re[src + k];
    const ai = im[src + k];
    const br = re[src + HALF - k];
    const bi = im[src + HALF - k];
    const cos = TURN_COS[k];
    const sin = TURN_SIN[k];
    const sr = ar + br;
    const dr = ar - br;
    const si = ai + bi;
    const di = ai - bi;
    const ur = dr * sin + si * cos;
    const ui = dr * cos - si * sin;
    let o = REVERSED[k];
    z[o] = sr - ur;
    z[o + 1] = -di - ui;
    o = REVERSED[HALF - k];
    z[o] = sr + ur;
    z[o + 1] = di - ui;
  }
}

/**
 * Short-time Fourier transform, frames centred on multiples of the hop, edges mirrored
 * (the same framing as torch.stft with center=True).
 * @param {Float32Array} samples At least 512 samples.
 * @return {{re: Float32Array, im: Float32Array, frames: number}} frames x 257 values each,
 *     bin f of frame t at t * 257 + f.
 */
export function stft(samples) {
  const n = samples.length;
  const frames = 1 + Math.floor(n / HOP);
  const re = new Float32Array(frames * BINS);
  const im = new Float32Array(frames * BINS);
  for (let t = 0; t < frames; t++) {
    // Only the first frame and the last one stick out of the signal.
    const start = (t - 1) * HOP;
    if (start >= 0 && start + N_FFT <= n) loadFrame(samples, start);
    else loadEdgeFrame(samples, start);
    fft256();
    storeSpectrum(re, im, t * BINS);
  }
  return {re, im, frames};
}

/**
 * Inverse of stft: overlap-adds the windowed frames.
 * @param {Float32Array} re frames x 257 real parts.
 * @param {Float32Array} im frames x 257 imaginary parts.
 * @param {number} frames Number of frames.
 * @param {number} length Number of samples to return.
 * @return {Float32Array}
 */
export function istft(re, im, frames, length) {
  const out = new Float32Array(length);
  const z = Z;
  const overlap = OVERLAP;
  // Frame t spans output samples (t - 1) * 256 .. (t + 1) * 256 - 1: the first half of
  // frame 0 falls before the output, and frames starting at or after its end are not needed.
  const last = Math.min(frames - 1, Math.floor((length - 1) / HOP) + 1);
  for (let t = 0; t <= last; t++) {
    loadSpectrum(re, im, t * BINS);
    fft256();
    if (t > 0) {
      const at = (t - 1) * HOP;
      const count = Math.min(HOP, length - at);
      for (let k = 0; k < count; k++) out[at + k] = overlap[k] + z[k] * SYNTH_HEAD[k];
    }
    if (t < last) {
      for (let k = 0; k < HOP; k++) overlap[k] = z[HOP + k] * SYNTH_TAIL[k];
    } else if (t === frames - 1) {
      // No frame follows the last one: its second half stands alone.
      const at = t * HOP;
      const count = Math.min(HOP, length - at);
      for (let k = 0; k < count; k++) out[at + k] = z[HOP + k] * SYNTH_LAST[k];
    }
  }
  return out;
}
