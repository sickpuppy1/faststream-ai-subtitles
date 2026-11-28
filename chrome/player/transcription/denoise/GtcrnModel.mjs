/**
 * GTCRN speech denoiser (Rong et al., ICASSP 2024; https://github.com/Xiaobin-Rong/gtcrn, MIT)
 * as plain JavaScript: no WebAssembly, no runtime library. It takes the spectrum of
 * noisy audio (16 kHz, 512-point FFT, hop 256) and returns the spectrum with the
 * background turned down. The network is causal: frame t only depends on frames <= t.
 *
 * Tensors are Float32Array in (channel, time, frequency) order: index = (c * T + t) * F + f.
 * Weights come from e2e/faint/export-gtcrn-weights.py, which folds batch-norm into the
 * convolutions and rewrites the stride-1 transposed convolutions as ordinary ones.
 */

const BINS = 257; // FFT bins per frame
const LOW = 65; // bins kept as they are
const HIGH = BINS - LOW; // 192 bins merged into ERB bands
const ERB_HIGH = 64;
const ERB_BINS = LOW + ERB_HIGH; // 129
const MID = 33; // frequency size inside the network after two stride-2 convolutions
const KERNEL = 5;

// Sigmoid from a table with linear interpolation: the recurrent layers call it about six million
// times per 15 s of audio, and Math.exp was a third of the whole run. Error below 1e-6.
const SIGMOID_RANGE = 12;
const SIGMOID_STEPS = 8192;
const SIGMOID_SCALE = SIGMOID_STEPS / (2 * SIGMOID_RANGE);
const SIGMOID_TABLE = Float64Array.from({length: SIGMOID_STEPS + 2}, (_, i) => 1 / (1 + Math.exp(SIGMOID_RANGE - i / SIGMOID_SCALE)));

function sigmoid(x) {
  if (x <= -SIGMOID_RANGE) return 0;
  if (x >= SIGMOID_RANGE) return 1;
  const p = (x + SIGMOID_RANGE) * SIGMOID_SCALE;
  const i = p | 0;
  const a = SIGMOID_TABLE[i];
  return a + (SIGMOID_TABLE[i + 1] - a) * (p - i);
}

function prelu(x, a) {
  for (let i = 0; i < x.length; i++) {
    if (x[i] < 0) x[i] *= a;
  }
}

/**
 * Gated recurrent unit (PyTorch layout: rows of the weight matrices are the reset,
 * update and new gates, in that order).
 */
class Gru {
  constructor(t, prefix) {
    this.wih = t(prefix + '.wih');
    this.whh = t(prefix + '.whh');
    this.bih = t(prefix + '.bih');
    this.bhh = t(prefix + '.bhh');
    this.hidden = this.whh.shape[1];
    if (this.wih.shape[1] !== 8) throw new Error('GTCRN recurrent layers are expected to take 8 inputs');
    this.gi = new Float64Array(3 * this.hidden);
    this.gh = new Float64Array(3 * this.hidden);
  }

  /**
   * One time step; updates h in place.
   * @param {Float32Array} x Buffer holding the input vector.
   * @param {number} xo Offset of the input vector in x.
   * @param {number} xs Stride between input elements.
   * @param {Float32Array} h Hidden state (length = hidden).
   */
  step(x, xo, xs, h) {
    const H = this.hidden;
    const wih = this.wih.data;
    const whh = this.whh.data;
    const bih = this.bih.data;
    const bhh = this.bhh.data;
    const gi = this.gi;
    const gh = this.gh;
    // Every recurrent layer in this network takes 8 inputs, so that product is written out.
    const x0 = x[xo];
    const x1 = x[xo + xs];
    const x2 = x[xo + 2 * xs];
    const x3 = x[xo + 3 * xs];
    const x4 = x[xo + 4 * xs];
    const x5 = x[xo + 5 * xs];
    const x6 = x[xo + 6 * xs];
    const x7 = x[xo + 7 * xs];
    for (let r = 0, wi = 0, wh = 0; r < 3 * H; r++, wi += 8) {
      gi[r] = bih[r] + wih[wi] * x0 + wih[wi + 1] * x1 + wih[wi + 2] * x2 + wih[wi + 3] * x3 +
        wih[wi + 4] * x4 + wih[wi + 5] * x5 + wih[wi + 6] * x6 + wih[wi + 7] * x7;
      let b = bhh[r];
      for (let k = 0; k < H; k++) b += whh[wh++] * h[k];
      gh[r] = b;
    }
    for (let k = 0; k < H; k++) {
      const reset = sigmoid(gi[k] + gh[k]);
      const update = sigmoid(gi[H + k] + gh[H + k]);
      // tanh(v) = 2 * sigmoid(2v) - 1
      const cand = 2 * sigmoid(2 * (gi[2 * H + k] + reset * gh[2 * H + k])) - 1;
      h[k] = (1 - update) * cand + update * h[k];
    }
  }
}

/** Subband feature extraction: each bin is joined by its two frequency neighbours (3x the channels). */
function sfe(x, C, T, F) {
  const out = new Float32Array(3 * C * T * F);
  for (let c = 0; c < C; c++) {
    for (let k = 0; k < 3; k++) {
      const oc = c * 3 + k;
      const shift = k - 1;
      for (let t = 0; t < T; t++) {
        const src = (c * T + t) * F;
        const dst = (oc * T + t) * F;
        const from = Math.max(0, -shift);
        const to = Math.min(F, F - shift);
        for (let f = from; f < to; f++) out[dst + f] = x[src + f + shift];
      }
    }
  }
  return out;
}

/** Convolution along frequency only: kernel 5, stride 2, padding 2. Weights [Cout, Cin / groups, 5]. */
function convFreq(x, Cin, T, Fin, w, b, groups) {
  const Cout = w.shape[0];
  const perIn = Cin / groups;
  const perOut = Cout / groups;
  const Fout = Math.floor((Fin + 4 - KERNEL) / 2) + 1;
  const out = new Float32Array(Cout * T * Fout);
  const wd = w.data;
  // Bins whose five taps (input 2f - 2 .. 2f + 2) all exist; the rest are handled tap by tap.
  const inner0 = 1;
  const inner1 = Math.min(Fout - 1, Math.floor((Fin - 3) / 2));
  for (let o = 0; o < Cout; o++) {
    const g = Math.floor(o / perOut);
    const bias = b.data[o];
    for (let t = 0; t < T; t++) {
      const dst = (o * T + t) * Fout;
      for (let f = 0; f < Fout; f++) out[dst + f] = bias;
      for (let ci = 0; ci < perIn; ci++) {
        const src = ((g * perIn + ci) * T + t) * Fin;
        const wo = (o * perIn + ci) * KERNEL;
        const w0 = wd[wo];
        const w1 = wd[wo + 1];
        const w2 = wd[wo + 2];
        const w3 = wd[wo + 3];
        const w4 = wd[wo + 4];
        for (let f = inner0, i = src + 2 * inner0; f <= inner1; f++, i += 2) {
          out[dst + f] += w0 * x[i - 2] + w1 * x[i - 1] + w2 * x[i] + w3 * x[i + 1] + w4 * x[i + 2];
        }
        for (let f = 0; f < Fout; f++) {
          if (f >= inner0 && f <= inner1) continue;
          for (let k = 0; k < KERNEL; k++) {
            const i = 2 * f + k - 2;
            if (i >= 0 && i < Fin) out[dst + f] += wd[wo + k] * x[src + i];
          }
        }
      }
    }
  }
  return {data: out, C: Cout, F: Fout};
}

/** Transposed convolution along frequency: kernel 5, stride 2, padding 2. Weights [Cin, Cout / groups, 5]. */
function deconvFreq(x, Cin, T, Fin, w, b, groups) {
  const perOut = w.shape[1];
  const Cout = perOut * groups;
  const perIn = Cin / groups;
  const Fout = 2 * Fin - 1;
  const out = new Float32Array(Cout * T * Fout);
  const wd = w.data;
  for (let o = 0; o < Cout; o++) out.fill(b.data[o], o * T * Fout, (o + 1) * T * Fout);
  for (let ci = 0; ci < Cin; ci++) {
    const g = Math.floor(ci / perIn);
    for (let j = 0; j < perOut; j++) {
      const o = g * perOut + j;
      const wo = (ci * perOut + j) * KERNEL;
      const w0 = wd[wo];
      const w1 = wd[wo + 1];
      const w2 = wd[wo + 2];
      const w3 = wd[wo + 3];
      const w4 = wd[wo + 4];
      for (let t = 0; t < T; t++) {
        const src = (ci * T + t) * Fin;
        const dst = (o * T + t) * Fout;
        // Output 2m gets inputs m - 1, m, m + 1 (taps 4, 2, 0); output 2m + 1 gets m, m + 1 (taps 3, 1).
        out[dst] += w2 * x[src] + w0 * x[src + 1];
        for (let m = 1; m < Fin - 1; m++) {
          const xm = x[src + m];
          const xn = x[src + m + 1];
          out[dst + 2 * m] += w4 * x[src + m - 1] + w2 * xm + w0 * xn;
          out[dst + 2 * m + 1] += w3 * xm + w1 * xn;
        }
        out[dst + 1] += w3 * x[src] + w1 * x[src + 1];
        out[dst + 2 * (Fin - 1)] += w4 * x[src + Fin - 2] + w2 * x[src + Fin - 1];
      }
    }
  }
  return {data: out, C: Cout, F: Fout};
}

/** 1x1 convolution: a weighted sum of the channels at every time-frequency point. */
function pointConv(x, Cin, T, F, w, b) {
  const Cout = w.shape[0];
  const n = T * F;
  const out = new Float32Array(Cout * n);
  const wd = w.data;
  for (let o = 0; o < Cout; o++) {
    const dst = o * n;
    out.fill(b.data[o], dst, dst + n);
    let c = 0;
    // Four input channels per pass keeps the output in cache instead of rewriting it for each one.
    for (; c + 3 < Cin; c += 4) {
      const w0 = wd[o * Cin + c];
      const w1 = wd[o * Cin + c + 1];
      const w2 = wd[o * Cin + c + 2];
      const w3 = wd[o * Cin + c + 3];
      const s0 = c * n;
      const s1 = s0 + n;
      const s2 = s1 + n;
      const s3 = s2 + n;
      for (let i = 0; i < n; i++) out[dst + i] += w0 * x[s0 + i] + w1 * x[s1 + i] + w2 * x[s2 + i] + w3 * x[s3 + i];
    }
    for (; c < Cin; c++) {
      const wv = wd[o * Cin + c];
      const src = c * n;
      for (let i = 0; i < n; i++) out[dst + i] += wv * x[src + i];
    }
  }
  return out;
}

/**
 * Per-channel 3x3 convolution. In time it only looks back (frames t - 2d, t - d, t),
 * in frequency it looks one bin to each side.
 */
function depthConv(x, C, T, F, w, b, d) {
  const out = new Float32Array(C * T * F);
  const wd = w.data;
  for (let c = 0; c < C; c++) {
    for (let t = 0; t < T; t++) {
      const dst = (c * T + t) * F;
      out.fill(b.data[c], dst, dst + F);
      for (let i = 0; i < 3; i++) {
        const ts = t - (2 - i) * d;
        if (ts < 0) continue;
        const src = (c * T + ts) * F;
        const w0 = wd[(c * 3 + i) * 3];
        const w1 = wd[(c * 3 + i) * 3 + 1];
        const w2 = wd[(c * 3 + i) * 3 + 2];
        out[dst] += w1 * x[src] + w2 * x[src + 1];
        for (let f = 1; f < F - 1; f++) out[dst + f] += w0 * x[src + f - 1] + w1 * x[src + f] + w2 * x[src + f + 1];
        out[dst + F - 1] += w0 * x[src + F - 2] + w1 * x[src + F - 1];
      }
    }
  }
  return out;
}

/** Group temporal convolution block: half the channels are processed, the other half pass through. */
class GtBlock {
  constructor(t, prefix, dilation) {
    this.p1w = t(prefix + '.p1.w');
    this.p1b = t(prefix + '.p1.b');
    this.p1a = t(prefix + '.p1.a').data[0];
    this.dw = t(prefix + '.d.w');
    this.db = t(prefix + '.d.b');
    this.da = t(prefix + '.d.a').data[0];
    this.p2w = t(prefix + '.p2.w');
    this.p2b = t(prefix + '.p2.b');
    this.gru = new Gru(t, prefix + '.tra.gru');
    this.fcw = t(prefix + '.tra.fc.w');
    this.fcb = t(prefix + '.tra.fc.b');
    this.dilation = dilation;
  }

  run(x, T) {
    const F = MID;
    const n = T * F;
    const half = 8;
    let h = sfe(x.subarray(0, half * n), half, T, F);
    h = pointConv(h, 24, T, F, this.p1w, this.p1b);
    prelu(h, this.p1a);
    h = depthConv(h, 16, T, F, this.dw, this.db, this.dilation);
    prelu(h, this.da);
    h = pointConv(h, 16, T, F, this.p2w, this.p2b);

    // Temporal recurrent attention: a per-channel gain that follows each channel's energy over time.
    const state = new Float32Array(this.gru.hidden);
    const z = new Float32Array(half);
    const fcw = this.fcw.data;
    const H = this.gru.hidden;
    const out = new Float32Array(2 * half * n);
    for (let t = 0; t < T; t++) {
      for (let c = 0; c < half; c++) {
        const src = (c * T + t) * F;
        let e = 0;
        for (let f = 0; f < F; f++) e += h[src + f] * h[src + f];
        z[c] = e / F;
      }
      this.gru.step(z, 0, 1, state);
      for (let c = 0; c < half; c++) {
        let a = this.fcb.data[c];
        for (let k = 0; k < H; k++) a += fcw[c * H + k] * state[k];
        const gain = sigmoid(a);
        const src = (c * T + t) * F;
        // Channel shuffle: processed and untouched channels are interleaved.
        const dst = (2 * c * T + t) * F;
        const dst2 = ((2 * c + 1) * T + t) * F;
        const pass = ((half + c) * T + t) * F;
        for (let f = 0; f < F; f++) {
          out[dst + f] = h[src + f] * gain;
          out[dst2 + f] = x[pass + f];
        }
      }
    }
    return out;
  }
}

/** Dual-path grouped RNN: one pass along frequency inside each frame, one along time for each bin. */
class DualPath {
  constructor(t, prefix) {
    this.intra = [1, 2].map((g) => ({f: new Gru(t, `${prefix}.intra${g}.f`), r: new Gru(t, `${prefix}.intra${g}.r`)}));
    this.inter = [1, 2].map((g) => new Gru(t, `${prefix}.inter${g}`));
    this.scratch = new Float32Array(MID * 16);
    this.fc = {};
    for (const part of ['intra', 'inter']) {
      this.fc[part] = {w: t(`${prefix}.${part}.fc.w`).data, b: t(`${prefix}.${part}.fc.b`).data,
        lw: t(`${prefix}.${part}.ln.w`).data, lb: t(`${prefix}.${part}.ln.b`).data};
    }
  }

  /** Fully connected layer, layer norm over the frame, then added back onto x (in place). */
  finish(part, y, x, T, t) {
    const {w, b, lw, lb} = this.fc[part];
    const F = MID;
    const C = 16;
    const v = this.scratch;
    let mean = 0;
    for (let f = 0; f < F; f++) {
      for (let o = 0; o < C; o++) {
        let a = b[o];
        for (let k = 0; k < C; k++) a += w[o * C + k] * y[f * C + k];
        v[f * C + o] = a;
        mean += a;
      }
    }
    mean /= F * C;
    let variance = 0;
    for (let i = 0; i < v.length; i++) variance += (v[i] - mean) * (v[i] - mean);
    const scale = 1 / Math.sqrt(variance / v.length + 1e-8);
    for (let f = 0; f < F; f++) {
      for (let o = 0; o < C; o++) {
        const i = f * C + o;
        x[(o * T + t) * F + f] += (v[i] - mean) * scale * lw[i] + lb[i];
      }
    }
  }

  run(x, T) {
    const F = MID;
    const C = 16;
    const stride = T * F; // distance between channels of the same time-frequency point
    const y = new Float32Array(F * C);

    // Along frequency, both directions, restarted for every frame.
    for (let t = 0; t < T; t++) {
      for (let g = 0; g < 2; g++) {
        const {f: fwd, r: bwd} = this.intra[g];
        const hf = new Float32Array(4);
        const hb = new Float32Array(4);
        const base = (g * 8 * T + t) * F;
        for (let f = 0; f < F; f++) {
          fwd.step(x, base + f, stride, hf);
          y.set(hf, f * C + g * 8);
        }
        for (let f = F - 1; f >= 0; f--) {
          bwd.step(x, base + f, stride, hb);
          y.set(hb, f * C + g * 8 + 4);
        }
      }
      this.finish('intra', y, x, T, t);
    }

    // Along time, forward only (causal), one hidden state per frequency bin.
    const states = [new Float32Array(F * 8), new Float32Array(F * 8)];
    const frameIn = new Float32Array(C * F);
    for (let t = 0; t < T; t++) {
      // Copy the frame first: `finish` writes into x while later bins still need this frame's values.
      for (let c = 0; c < C; c++) frameIn.set(x.subarray((c * T + t) * F, (c * T + t) * F + F), c * F);
      for (let g = 0; g < 2; g++) {
        const gru = this.inter[g];
        for (let f = 0; f < F; f++) {
          const h = states[g].subarray(f * 8, f * 8 + 8);
          gru.step(frameIn, g * 8 * F + f, F, h);
          y.set(h, f * C + g * 8);
        }
      }
      this.finish('inter', y, x, T, t);
    }
    return x;
  }
}

/**
 * Reads gtcrn-dns3.weights: a JSON header (name -> [offset, shape]) followed by float32 values.
 * @param {ArrayBuffer} buffer Contents of the file.
 * @return {Map<string, {data: Float32Array, shape: Array<number>}>}
 */
export function parseWeights(buffer) {
  const view = new DataView(buffer);
  const headerLength = view.getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headerLength)));
  const data = new Float32Array(buffer.slice(4 + headerLength));
  const tensors = new Map();
  for (const [name, [offset, shape]] of Object.entries(header)) {
    const size = shape.reduce((a, b) => a * b, 1);
    tensors.set(name, {data: data.subarray(offset, offset + size), shape});
  }
  return tensors;
}

export class GtcrnModel {
  /**
   * @param {ArrayBuffer} buffer Contents of gtcrn-dns3.weights.
   * @return {GtcrnModel}
   */
  static fromBuffer(buffer) {
    return new GtcrnModel(parseWeights(buffer));
  }

  constructor(tensors) {
    const t = (name) => {
      const tensor = tensors.get(name);
      if (!tensor) throw new Error(`GTCRN weights are missing "${name}"`);
      return tensor;
    };
    // The ERB filters are triangles: only a few neighbouring bins feed each band.
    this.erb = sparseRows(t('erb'));
    this.ierb = sparseRows(t('ierb'));
    this.en0 = {w: t('en0.w'), b: t('en0.b'), a: t('en0.a').data[0]};
    this.en1 = {w: t('en1.w'), b: t('en1.b'), a: t('en1.a').data[0]};
    this.enBlocks = [new GtBlock(t, 'en2', 1), new GtBlock(t, 'en3', 2), new GtBlock(t, 'en4', 5)];
    this.dual = [new DualPath(t, 'dp1'), new DualPath(t, 'dp2')];
    this.deBlocks = [new GtBlock(t, 'de0', 5), new GtBlock(t, 'de1', 2), new GtBlock(t, 'de2', 1)];
    this.de3 = {w: t('de3.w'), b: t('de3.b'), a: t('de3.a').data[0]};
    this.de4 = {w: t('de4.w'), b: t('de4.b')};
  }

  /**
   * Denoises a spectrogram.
   * @param {Float32Array} re Real parts, frame after frame (frames x 257).
   * @param {Float32Array} im Imaginary parts, same layout.
   * @param {number} T Number of frames.
   * @return {{re: Float32Array, im: Float32Array}} Denoised spectrum, same layout.
   */
  run(re, im, T) {
    // Features: magnitude, real, imaginary; high bins merged into ERB bands.
    let x = new Float32Array(3 * T * ERB_BINS);
    const mag = new Float32Array(BINS);
    for (let t = 0; t < T; t++) {
      const src = t * BINS;
      for (let f = 0; f < BINS; f++) mag[f] = Math.sqrt(re[src + f] * re[src + f] + im[src + f] * im[src + f] + 1e-12);
      this.toErb(mag, 0, x, t * ERB_BINS);
      this.toErb(re, src, x, (T + t) * ERB_BINS);
      this.toErb(im, src, x, (2 * T + t) * ERB_BINS);
    }
    x = sfe(x, 3, T, ERB_BINS);

    const skips = [];
    let r = convFreq(x, 9, T, ERB_BINS, this.en0.w, this.en0.b, 1);
    prelu(r.data, this.en0.a);
    skips.push(r.data);
    r = convFreq(r.data, 16, T, r.F, this.en1.w, this.en1.b, 2);
    prelu(r.data, this.en1.a);
    skips.push(r.data);
    x = r.data;
    for (const block of this.enBlocks) {
      x = block.run(x, T);
      skips.push(x);
    }

    x = Float32Array.from(x);
    for (const dual of this.dual) x = dual.run(x, T);

    const add = (a, b) => {
      const out = new Float32Array(a.length);
      for (let i = 0; i < a.length; i++) out[i] = a[i] + b[i];
      return out;
    };
    for (let i = 0; i < 3; i++) x = this.deBlocks[i].run(add(x, skips[4 - i]), T);
    r = deconvFreq(add(x, skips[1]), 16, T, MID, this.de3.w, this.de3.b, 2);
    prelu(r.data, this.de3.a);
    r = deconvFreq(add(r.data, skips[0]), 16, T, r.F, this.de4.w, this.de4.b, 1);
    const mask = r.data; // (2, T, 129) before tanh

    // Complex ratio mask, expanded from ERB bands back to FFT bins.
    const outRe = new Float32Array(T * BINS);
    const outIm = new Float32Array(T * BINS);
    const mr = new Float32Array(BINS);
    const mi = new Float32Array(BINS);
    const band = new Float32Array(ERB_BINS);
    for (let t = 0; t < T; t++) {
      for (let f = 0; f < ERB_BINS; f++) band[f] = Math.tanh(mask[t * ERB_BINS + f]);
      this.fromErb(band, mr);
      for (let f = 0; f < ERB_BINS; f++) band[f] = Math.tanh(mask[(T + t) * ERB_BINS + f]);
      this.fromErb(band, mi);
      const src = t * BINS;
      for (let f = 0; f < BINS; f++) {
        outRe[src + f] = re[src + f] * mr[f] - im[src + f] * mi[f];
        outIm[src + f] = im[src + f] * mr[f] + re[src + f] * mi[f];
      }
    }
    return {re: outRe, im: outIm};
  }

  toErb(src, so, dst, to) {
    for (let f = 0; f < LOW; f++) dst[to + f] = src[so + f];
    for (let bandIndex = 0; bandIndex < ERB_HIGH; bandIndex++) {
      const row = this.erb[bandIndex];
      let a = 0;
      for (let k = 0; k < row.values.length; k++) a += row.values[k] * src[so + LOW + row.start + k];
      dst[to + LOW + bandIndex] = a;
    }
  }

  fromErb(src, dst) {
    for (let f = 0; f < LOW; f++) dst[f] = src[f];
    for (let f = 0; f < HIGH; f++) {
      const row = this.ierb[f];
      let a = 0;
      for (let k = 0; k < row.values.length; k++) a += row.values[k] * src[LOW + row.start + k];
      dst[LOW + f] = a;
    }
  }
}

/**
 * Keeps only the non-zero stretch of each matrix row.
 * @param {{data: Float32Array, shape: Array<number>}} tensor A matrix.
 * @return {Array<{start: number, values: Float32Array}>} One entry per row.
 */
export function sparseRows(tensor) {
  const [rows, cols] = tensor.shape;
  const out = [];
  for (let r = 0; r < rows; r++) {
    let start = 0;
    let end = cols;
    while (start < cols && tensor.data[r * cols + start] === 0) start++;
    while (end > start && tensor.data[r * cols + end - 1] === 0) end--;
    out.push({start, values: tensor.data.slice(r * cols + start, r * cols + end)});
  }
  return out;
}
