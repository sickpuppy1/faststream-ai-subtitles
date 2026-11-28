/**
 * The GTCRN forward pass on WebAssembly SIMD: same network, same weights and (to float32
 * rounding) the same output as GtcrnModel.mjs, several times faster. The loops are in
 * gtcrn-simd.wasm (6 KB, built from e2e/faint/build-gtcrn-wasm.mjs, which also describes the
 * memory layout); this file lays the weights and tensors out in the module's memory and calls
 * the kernels layer by layer. GtcrnModel.mjs stays as the reference and as the fallback for
 * browsers without WebAssembly SIMD.
 *
 * What makes it fast, apart from four floats per instruction:
 *   - every convolution, whatever its kernel, stride, grouping or dilation, is one kernel
 *     ("layer") that sums weighted, shifted input rows into three registers; the neighbour
 *     features (sfe), the zero padding and the stride-2 steps are expressed in which rows and
 *     shifts it reads, so nothing is copied or branched on;
 *   - the recurrent layers along frequency run four frames at a time and those along time
 *     four frequency bins at a time (they don't depend on each other);
 *   - the sigmoid is computed (Cephes exp polynomial), not looked up, so it vectorises.
 */

import {GtcrnModel, parseWeights, sparseRows} from './GtcrnModel.mjs';

const BINS = 257; // FFT bins per frame
const LOW = 65; // bins kept as they are
const HIGH = BINS - LOW; // 192 bins merged into ERB bands
const ERB_HIGH = 64;
const ERB_BINS = LOW + ERB_HIGH; // 129
const ROW = 36; // floats per row: a zero, up to 33 values, zeros
const RB = ROW * 4; // bytes per row
// Zero frames kept in front of the dilated convolution's input: it looks back 2 x dilation
// frames, and the largest dilation is 5.
const HISTORY = 10;
const STATIC_BASE = 65536; // the first 64 KB are the kernels' scratch space
const PAGE = 65536;

// Positions (bytes from the first value of row 0 of channel 0) of the value `d` steps away
// from index f (33-bin axis), 2f (65-bin axis, rows = even / odd) or 4f (129-bin axis, four rows).
const tap33 = (c, d) => c * RB + d * 4;
const tap65 = (c, d) => {
  const phase = ((d % 2) + 2) % 2;
  return (c * 2 + phase) * RB + ((d - phase) / 2) * 4;
};
const tap129 = (c, d) => {
  const phase = ((d % 4) + 4) % 4;
  return (c * 4 + phase) * RB + ((d - phase) / 4) * 4;
};

export class GtcrnWasm {
  /**
   * Compiles the module synchronously: meant for a worker or Node. (On a page's main thread
   * browsers limit the size of modules compiled this way; older Chrome versions allowed 4 KB.)
   * @param {ArrayBuffer} weights Contents of gtcrn-dns3.weights.
   * @param {BufferSource} wasmBytes Contents of gtcrn-simd.wasm.
   * @return {GtcrnWasm} Throws where WebAssembly SIMD is missing.
   */
  static create(weights, wasmBytes) {
    const instance = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), {});
    return new GtcrnWasm(parseWeights(weights), instance.exports);
  }

  constructor(tensors, kernels) {
    this.ex = kernels;
    this.memory = kernels.memory;
    this.top = STATIC_BASE;
    this.pending = [];
    const t = (name) => {
      const tensor = tensors.get(name);
      if (!tensor) throw new Error(`GTCRN weights are missing "${name}"`);
      return tensor;
    };
    const f32 = (values) => this.put(Float32Array.from(values));
    const i32 = (values) => this.put(Int32Array.from(values));
    // A recurrent layer as the kernel reads it: wih, whh, bih, bhh one after the other.
    const gru = (prefix) => f32(['wih', 'whh', 'bih', 'bhh'].flatMap((part) => Array.from(t(`${prefix}.${part}`).data)));

    this.erb = sparseRows(t('erb'));
    this.ierb = sparseRows(t('ierb'));
    // Where ERB bin e sits in a frame's four rows (floats from the frame's start).
    this.binIndex = Int32Array.from({length: ERB_BINS}, (_, e) => (e & 3) * ROW + 1 + (e >> 2));
    this.mag = new Float32Array(BINS);
    this.maskRe = new Float32Array(BINS);
    this.maskIm = new Float32Array(BINS);

    this.zeros16 = i32(new Array(16).fill(0));
    this.rows16 = i32(Array.from({length: 16}, (_, o) => o * RB));
    this.groups33 = i32(Array.from({length: 16}, (_, o) => (o >> 3) * 8 * RB));
    this.groups65 = i32(Array.from({length: 16}, (_, o) => (o >> 3) * 16 * RB));

    // en0: neighbour features (3 shifts) + kernel 5, stride 2 over 3 channels x 129 bins. The
    // two steps are merged into one 7-tap kernel. At the first and last output bin some taps
    // would read the padding between the two steps, which the merged kernel can't see, so those
    // two bins get their own weights (and the "point" kernel).
    {
      const w = t('en0.w').data;
      const merged = (edgeBin) => {
        const out = new Float32Array(16 * 21);
        for (let o = 0; o < 16; o++) {
          for (let c = 0; c < 3; c++) {
            for (let k = 0; k < 3; k++) {
              for (let j = 0; j < 5; j++) {
                const position = 2 * edgeBin + j - 2;
                if (edgeBin >= 0 && (position < 0 || position >= ERB_BINS)) continue;
                out[(o * 3 + c) * 7 + j + k] += w[(o * 9 + c * 3 + k) * 5 + j];
              }
            }
          }
        }
        return f32(out);
      };
      const even = [];
      const odd = [];
      for (let c = 0; c < 3; c++) {
        for (let m = 0; m < 7; m++) {
          even.push(tap129(c, m - 3));
          odd.push(tap129(c, m - 1));
        }
      }
      this.en0 = {w: merged(-1), wFirst: merged(0), wLast: merged(64), b: f32(t('en0.b').data), a: t('en0.a').data[0],
        even: i32(even), odd: i32(odd), last: i32(even.map((offset) => offset + 32 * 4))};
    }
    // en1: kernel 5, stride 2, two groups, 65 -> 33 bins.
    {
      const offsets = [];
      for (let c = 0; c < 8; c++) for (let j = 0; j < 5; j++) offsets.push(tap65(c, j - 2));
      this.en1 = {w: f32(t('en1.w').data), b: f32(t('en1.b').data), a: t('en1.a').data[0], offsets: i32(offsets)};
    }
    // GT blocks: neighbour features + 1x1 (24 taps), dilated 3x3 per channel (9 taps), 1x1 (16 taps).
    {
      const first = [];
      for (let c = 0; c < 8; c++) for (let k = 0; k < 3; k++) first.push(tap33(c, k - 1));
      this.p1Offsets = i32(first);
      this.p2Offsets = i32(Array.from({length: 16}, (_, c) => tap33(c, 0)));
    }
    const block = (prefix, dilation) => {
      const offsets = [];
      for (let i = 0; i < 3; i++) for (let k = 0; k < 3; k++) offsets.push(-(2 - i) * dilation * 16 * RB + (k - 1) * 4);
      return {p1w: f32(t(prefix + '.p1.w').data), p1b: f32(t(prefix + '.p1.b').data), p1a: t(prefix + '.p1.a').data[0],
        dw: f32(t(prefix + '.d.w').data), db: f32(t(prefix + '.d.b').data), da: t(prefix + '.d.a').data[0], dOffsets: i32(offsets),
        p2w: f32(t(prefix + '.p2.w').data), p2b: f32(t(prefix + '.p2.b').data),
        tra: i32([gru(prefix + '.tra.gru'), f32(t(prefix + '.tra.fc.w').data), f32(t(prefix + '.tra.fc.b').data)])};
    };
    this.enBlocks = [block('en2', 1), block('en3', 2), block('en4', 5)];
    this.deBlocks = [block('de0', 5), block('de1', 2), block('de2', 1)];

    // Dual-path blocks. The time pass wants its layer-norm weights as rows (zero padded).
    const maskRow = f32(Array.from({length: ROW}, (_, i) => (i >= 1 && i <= 33 ? 1 : 0)));
    const asRows = (values) => {
      const out = new Float32Array(16 * ROW);
      for (let o = 0; o < 16; o++) for (let f = 0; f < 33; f++) out[o * ROW + 1 + f] = values[f * 16 + o];
      return f32(out);
    };
    this.dual = ['dp1', 'dp2'].map((prefix) => ({
      intra: i32([gru(`${prefix}.intra1.f`), gru(`${prefix}.intra1.r`), gru(`${prefix}.intra2.f`), gru(`${prefix}.intra2.r`),
        f32(t(`${prefix}.intra.fc.w`).data), f32(t(`${prefix}.intra.fc.b`).data),
        f32(t(`${prefix}.intra.ln.w`).data), f32(t(`${prefix}.intra.ln.b`).data)]),
      inter: i32([gru(`${prefix}.inter1`), gru(`${prefix}.inter2`),
        f32(t(`${prefix}.inter.fc.w`).data), f32(t(`${prefix}.inter.fc.b`).data),
        asRows(t(`${prefix}.inter.ln.w`).data), asRows(t(`${prefix}.inter.ln.b`).data), maskRow]),
    }));

    // de3: transposed kernel 5, stride 2, two groups, 33 -> 65 bins. Even outputs 2m take inputs
    // m - 1, m, m + 1 (taps 4, 2, 0), odd outputs 2m + 1 take m, m + 1 (taps 3, 1).
    {
      const w = t('de3.w').data;
      const wEven = new Float32Array(16 * 24);
      const wOdd = new Float32Array(16 * 16);
      for (let o = 0; o < 16; o++) {
        for (let i = 0; i < 8; i++) {
          const at = (((o >> 3) * 8 + i) * 8 + (o & 7)) * 5;
          wEven.set([w[at + 4], w[at + 2], w[at]], o * 24 + i * 3);
          wOdd.set([w[at + 3], w[at + 1]], o * 16 + i * 2);
        }
      }
      const even = [];
      const odd = [];
      for (let i = 0; i < 8; i++) {
        even.push(tap33(i, -1), tap33(i, 0), tap33(i, 1));
        odd.push(tap33(i, 0), tap33(i, 1));
      }
      this.de3 = {wEven: f32(wEven), wOdd: f32(wOdd), b: f32(t('de3.b').data), a: t('de3.a').data[0], even: i32(even), odd: i32(odd)};
    }
    // de4: the same, 16 -> 2 channels, 65 -> 129 bins: input and output are both split by
    // phase, so each of the four output rows has its own taps [steps from input 2j, kernel tap].
    {
      const w = t('de4.w').data;
      const phases = [[[-1, 4], [0, 2], [1, 0]], [[0, 3], [1, 1]], [[0, 4], [1, 2], [2, 0]], [[1, 3], [2, 1]]];
      this.de4 = phases.map((taps, phase) => {
        const weights = new Float32Array(2 * 16 * taps.length);
        const offsets = [];
        for (let c = 0; c < 16; c++) for (const [d] of taps) offsets.push(tap65(c, d));
        for (let o = 0; o < 2; o++) {
          for (let c = 0; c < 16; c++) taps.forEach(([, tap], i) => (weights[(o * 16 + c) * taps.length + i] = w[(c * 2 + o) * 5 + tap]));
        }
        return {w: f32(weights), offsets: i32(offsets), n: offsets.length, F: phase === 0 ? 33 : 32};
      });
      this.de4b = f32(t('de4.b').data);
    }

    this.grow(this.top);
    const bytes = new Uint8Array(this.memory.buffer);
    for (const [at, values] of this.pending) bytes.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength), at);
    this.pending = null;
    this.dynamicBase = this.top;
    this.capacity = 0; // frames the tensors are laid out for
    this.layout = null;
  }

  /** Reserves static memory for values (written once everything is known); returns its address. */
  put(values) {
    const at = this.top;
    this.top += (values.byteLength + 15) & ~15;
    this.pending.push([at, values]);
    return at;
  }

  grow(bytes) {
    const have = this.memory.buffer.byteLength;
    if (bytes > have) this.memory.grow(Math.ceil((bytes - have) / PAGE));
    this.f32 = new Float32Array(this.memory.buffer);
  }

  /** Lays the tensors out for `frames` frames (only when that is more than before). */
  reserve(frames) {
    if (frames <= this.capacity) return;
    let at = this.dynamicBase;
    const take = (rows, history = 0) => {
      const address = at + history * rows * RB;
      at += (frames + history) * rows * RB;
      return address;
    };
    // rows per frame: channels x phases. About 31 KB per frame, 30 MB for a 15.5 s window.
    const layout = {features: take(12), e0: take(32), e1: take(16), g0: take(16), g1: take(16), g2: take(16),
      t1: take(16, HISTORY), t2: take(16), t3: take(8), a: take(16), b: take(16), d3: take(32), mask: take(8)};
    const usedBefore = Math.min(this.memory.buffer.byteLength, at);
    this.grow(at + PAGE);
    // The kernels rely on the padding (and the history frames) being zero, and the rows have moved.
    this.f32.fill(0, this.dynamicBase >> 2, usedBefore >> 2);
    this.layout = layout;
    this.capacity = frames;
  }

  /**
   * Denoises a spectrogram. Same contract as GtcrnModel.run.
   * @param {Float32Array} re Real parts, frame after frame (frames x 257).
   * @param {Float32Array} im Imaginary parts, same layout.
   * @param {number} T Number of frames.
   * @return {{re: Float32Array, im: Float32Array}} Denoised spectrum, same layout.
   */
  run(re, im, T) {
    if (T <= 0) return {re: new Float32Array(0), im: new Float32Array(0)};
    // The frequency pass takes four frames at a time; the extra frames are zeros, and since the
    // network never looks ahead they cannot change the frames before them.
    const frames = (T + 3) & ~3;
    this.reserve(frames);
    const mem = this.f32;
    const lay = this.layout;
    const ex = this.ex;
    const index = this.binIndex;
    const CH = 4 * ROW; // floats between channels of a 129-bin tensor

    // Features: magnitude, real, imaginary; high bins merged into ERB bands.
    const mag = this.mag;
    for (let t = 0; t < T; t++) {
      const src = t * BINS;
      const base = (lay.features + t * 12 * RB) >> 2;
      for (let f = 0; f < BINS; f++) mag[f] = Math.sqrt(re[src + f] * re[src + f] + im[src + f] * im[src + f] + 1e-12);
      for (let f = 0; f < LOW; f++) {
        const at = base + index[f];
        mem[at] = mag[f];
        mem[at + CH] = re[src + f];
        mem[at + 2 * CH] = im[src + f];
      }
      for (let band = 0; band < ERB_HIGH; band++) {
        const values = this.erb[band].values;
        const from = LOW + this.erb[band].start;
        let a0 = 0;
        let a1 = 0;
        let a2 = 0;
        for (let k = 0; k < values.length; k++) {
          a0 += values[k] * mag[from + k];
          a1 += values[k] * re[src + from + k];
          a2 += values[k] * im[src + from + k];
        }
        const at = base + index[LOW + band];
        mem[at] = a0;
        mem[at + CH] = a1;
        mem[at + 2 * CH] = a2;
      }
    }
    mem.fill(0, (lay.features + T * 12 * RB) >> 2, (lay.features + frames * 12 * RB) >> 2);

    // Encoder. Pointers handed to "layer" address the first value of a row, hence the + 4.
    const en0 = this.en0;
    ex.layer(lay.e0 + 4, 2 * RB, 32 * RB, lay.features + 4, 12 * RB, this.zeros16, frames, 16, en0.even, 21, en0.w, en0.b, en0.a, 33);
    ex.layer(lay.e0 + RB + 4, 2 * RB, 32 * RB, lay.features + 4, 12 * RB, this.zeros16, frames, 16, en0.odd, 21, en0.w, en0.b, en0.a, 32);
    ex.point(lay.e0 + 4, 2 * RB, 32 * RB, lay.features + 4, 12 * RB, frames, 16, en0.even, 21, en0.wFirst, en0.b, en0.a);
    ex.point(lay.e0 + 4 + 32 * 4, 2 * RB, 32 * RB, lay.features + 4, 12 * RB, frames, 16, en0.last, 21, en0.wLast, en0.b, en0.a);
    const en1 = this.en1;
    ex.layer(lay.e1 + 4, RB, 16 * RB, lay.e0 + 4, 32 * RB, this.groups65, frames, 16, en1.offsets, 40, en1.w, en1.b, en1.a, 33);
    this.block(this.enBlocks[0], lay.e1, lay.g0, frames);
    this.block(this.enBlocks[1], lay.g0, lay.g1, frames);
    this.block(this.enBlocks[2], lay.g1, lay.g2, frames);

    // Dual-path recurrent blocks.
    ex.intra(lay.a + 4, lay.g2 + 4, frames, this.dual[0].intra);
    ex.inter(lay.b + 4, lay.a + 4, frames, this.dual[0].inter);
    ex.intra(lay.a + 4, lay.b + 4, frames, this.dual[1].intra);
    ex.inter(lay.b + 4, lay.a + 4, frames, this.dual[1].inter);

    // Decoder: each stage takes the previous output plus the matching encoder output.
    const bytes33 = frames * 16 * RB;
    ex.add(lay.a, lay.b, lay.g2, bytes33);
    this.block(this.deBlocks[0], lay.a, lay.b, frames);
    ex.add(lay.a, lay.b, lay.g1, bytes33);
    this.block(this.deBlocks[1], lay.a, lay.b, frames);
    ex.add(lay.a, lay.b, lay.g0, bytes33);
    this.block(this.deBlocks[2], lay.a, lay.b, frames);
    ex.add(lay.a, lay.b, lay.e1, bytes33);
    const de3 = this.de3;
    ex.layer(lay.d3 + 4, 2 * RB, 32 * RB, lay.a + 4, 16 * RB, this.groups33, frames, 16, de3.even, 24, de3.wEven, de3.b, de3.a, 33);
    ex.layer(lay.d3 + RB + 4, 2 * RB, 32 * RB, lay.a + 4, 16 * RB, this.groups33, frames, 16, de3.odd, 16, de3.wOdd, de3.b, de3.a, 32);
    ex.add(lay.d3, lay.d3, lay.e0, frames * 32 * RB);
    this.de4.forEach((phase, i) => {
      ex.layer(lay.mask + i * RB + 4, 4 * RB, 8 * RB, lay.d3 + 4, 32 * RB, this.zeros16, frames, 2, phase.offsets, phase.n, phase.w, this.de4b, 1, phase.F);
    });
    ex.tanh(lay.mask, frames * 8 * RB);

    // Complex ratio mask, expanded from ERB bands back to FFT bins.
    const outRe = new Float32Array(T * BINS);
    const outIm = new Float32Array(T * BINS);
    const mr = this.maskRe;
    const mi = this.maskIm;
    for (let t = 0; t < T; t++) {
      const base = (lay.mask + t * 8 * RB) >> 2;
      for (let f = 0; f < LOW; f++) {
        mr[f] = mem[base + index[f]];
        mi[f] = mem[base + CH + index[f]];
      }
      for (let f = 0; f < HIGH; f++) {
        const values = this.ierb[f].values;
        const from = LOW + this.ierb[f].start;
        let a = 0;
        let b = 0;
        for (let k = 0; k < values.length; k++) {
          const at = base + index[from + k];
          a += values[k] * mem[at];
          b += values[k] * mem[at + CH];
        }
        mr[LOW + f] = a;
        mi[LOW + f] = b;
      }
      const src = t * BINS;
      for (let f = 0; f < BINS; f++) {
        outRe[src + f] = re[src + f] * mr[f] - im[src + f] * mi[f];
        outIm[src + f] = im[src + f] * mr[f] + re[src + f] * mi[f];
      }
    }
    return {re: outRe, im: outIm};
  }

  /** One GT block: x (16 channels) -> out (16 channels); t1, t2, t3 are scratch tensors. */
  block(b, x, out, frames) {
    const lay = this.layout;
    const ex = this.ex;
    ex.layer(lay.t1 + 4, RB, 16 * RB, x + 4, 16 * RB, this.zeros16, frames, 16, this.p1Offsets, 24, b.p1w, b.p1b, b.p1a, 33);
    ex.layer(lay.t2 + 4, RB, 16 * RB, lay.t1 + 4, 16 * RB, this.rows16, frames, 16, b.dOffsets, 9, b.dw, b.db, b.da, 33);
    ex.layer(lay.t3 + 4, RB, 8 * RB, lay.t2 + 4, 16 * RB, this.zeros16, frames, 8, this.p2Offsets, 16, b.p2w, b.p2b, 1, 33);
    ex.tra(out, x, lay.t3, frames, b.tra);
  }
}

/**
 * The fastest model this browser can run: WebAssembly SIMD when the module compiles, else
 * the plain JavaScript one.
 * @param {ArrayBuffer} weights Contents of gtcrn-dns3.weights.
 * @param {?BufferSource} wasmBytes Contents of gtcrn-simd.wasm, or null if it could not be loaded.
 * @return {GtcrnWasm|GtcrnModel}
 */
export function createDenoiseModel(weights, wasmBytes) {
  if (wasmBytes && typeof WebAssembly === 'object') {
    try {
      return GtcrnWasm.create(weights, wasmBytes);
    } catch (e) {
      console.warn(`[AI subtitles] WebAssembly denoiser unavailable (${e?.message || e}); using the JavaScript one`);
    }
  }
  return GtcrnModel.fromBuffer(weights);
}

/**
 * Runs `work` with the current network; if the WebAssembly one throws (for example when its
 * memory cannot grow), switches to the JavaScript network for good and tries once more.
 * @param {{model: object, weights: ArrayBuffer}} state The network in use and the weights file.
 * @param {function(object): *} work Called with the network.
 * @return {*} What `work` returned.
 */
export function withFallback(state, work) {
  try {
    return work(state.model);
  } catch (e) {
    if (state.model instanceof GtcrnModel) throw e;
    console.warn(`[AI subtitles] WebAssembly denoiser failed (${e?.message || e}); using the JavaScript one`);
    state.model = GtcrnModel.fromBuffer(state.weights);
    return work(state.model);
  }
}
