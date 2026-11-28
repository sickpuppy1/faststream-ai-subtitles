/**
 * Measures how one chunk of audio is damaged, so that only the repair that helps that kind of
 * damage is applied (see AudioRestorer.mjs). Pure functions, no state: 16 kHz mono samples in,
 * numbers out. Nothing here changes the audio.
 */

import {computeFrameEnergies, estimateNoiseFloor} from '../AudioChunker.mjs';
import {fft512} from '../denoise/SpeechDenoiser.mjs';

// A sample is "at the rail" when it is within this share of the largest sample of the chunk.
// Clipping in the sample domain gives runs of identical values; 0.4% (0.035 dB) also covers 16-bit
// rounding and a faint noise floor added after the clipping (with 0.1%, half of the flat samples of
// the corpus clips, which have noise at -75 dBFS on top, were missed). Same value as the declipper's.
export const CLIP_TOLERANCE = 4e-3;
// Two or more rail samples in a row count as a clipped run. Unclipped audio touches its own
// maximum about once: at most 0.02% of the samples of unclipped corpus windows sat in such runs
// (a synthetic sweep: 0.07%).
export const CLIP_MIN_RUN = 2;
// Chunks quieter than this (peak, linear) are not examined: nothing to restore in near-silence.
export const CLIP_MIN_PEAK = 10 ** (-60 / 20);

// Spectrum analysis: 512-sample frames (32 ms at 16 kHz), Hann window, no overlap.
const FRAME = 512;
const HANN = Float64Array.from({length: FRAME}, (_, n) => 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / FRAME));
// Bins are averaged in bands of this many (8 bins = 250 Hz at 16 kHz).
const BAND_BINS = 8;
// The band edge is the top of the highest band that still holds this much of the strongest
// band's power. Speech recorded wideband keeps its consonant noise within about 45 dB of the
// vowels up to the Nyquist frequency; above a codec's or resampler's cut-off there is nothing.
export const BANDWIDTH_DROP_DB = 55;
// Frames this far below the loudest frame are left out of level and spectrum measurements.
export const ACTIVE_RANGE_DB = 30;
// Spectral holes are counted between these frequencies (where a voice has most of its energy),
// in frames within HOLE_ACTIVE_RANGE_DB of the loudest, and a bin is a hole when it is more than
// HOLE_DEPTH_DB under the strongest bin of its frame. 70 dB is below anything a microphone records
// next to a voice (clean corpus clips: 0-3% of bins; MP3 at 8 kbit/s: 8-47%).
export const HOLE_BAND_HZ = [312.5, 2500];
export const HOLE_ACTIVE_RANGE_DB = 20;
export const HOLE_DEPTH_DB = 70;
// Holes and the quiet-part level are judged per block of this length (the same 5 s as isCleanAudio);
// a block needs HOLE_MIN_FRAMES loud frames (0.5 s) to be judged, and one whose loudest 32 ms frame
// is under SILENT_BLOCK_DB (dBFS) holds no sound to judge.
export const BLOCK_SEC = 5;
export const HOLE_MIN_FRAMES = 16;
const SILENT_BLOCK_DB = -70;
const SILENCE_DB = -90;

/**
 * How much of the chunk sits flat against its own maximum.
 * @param {Float32Array} samples Mono samples.
 * @param {number} [sampleRate] Samples per second, for the 20 ms frames of `activeRatio`.
 * @return {{level: number, ratio: number, activeRatio: number, runs: number, longestRun: number}}
 *   level: the rail (largest absolute sample, linear); ratio: share of all samples inside clipped runs;
 *   activeRatio: the same share within the loud part only (20 ms frames within ACTIVE_RANGE_DB of the
 *   loudest), so pauses don't dilute it: how much of the speech itself is gone; runs: how many runs.
 */
export function measureClipping(samples, sampleRate = 16000) {
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (a > peak) peak = a;
  }
  if (!(peak >= CLIP_MIN_PEAK)) return {level: 0, ratio: 0, activeRatio: 0, runs: 0, longestRun: 0};
  const rail = peak * (1 - CLIP_TOLERANCE);
  const frameLen = Math.max(1, Math.round(sampleRate * 0.02));
  const frames = Math.ceil(samples.length / frameLen);
  const clippedIn = new Float64Array(frames);
  const energyOf = new Float64Array(frames);
  let clipped = 0;
  let runs = 0;
  let longest = 0;
  let run = 0;
  let side = 0;
  for (let i = 0; i <= samples.length; i++) {
    const v = i < samples.length ? samples[i] : 0;
    if (i < samples.length) energyOf[Math.floor(i / frameLen)] += v * v;
    const s = v >= rail ? 1 : (v <= -rail ? -1 : 0);
    if (s !== 0 && s === side) {
      run++;
      continue;
    }
    if (run >= CLIP_MIN_RUN) {
      clipped += run;
      runs++;
      if (run > longest) longest = run;
      for (let j = i - run; j < i; j++) clippedIn[Math.floor(j / frameLen)]++;
    }
    run = s === 0 ? 0 : 1;
    side = s;
  }
  // Mean power per frame (the last frame may be short).
  let top = 0;
  for (let f = 0; f < frames; f++) {
    energyOf[f] /= Math.min(frameLen, samples.length - f * frameLen);
    if (energyOf[f] > top) top = energyOf[f];
  }
  const floor = top * 10 ** (-ACTIVE_RANGE_DB / 10);
  let activeClipped = 0;
  let activeSamples = 0;
  for (let f = 0; f < frames; f++) {
    if (energyOf[f] <= floor) continue;
    activeClipped += clippedIn[f];
    activeSamples += Math.min(frameLen, samples.length - f * frameLen);
  }
  return {level: peak, ratio: clipped / samples.length, activeRatio: activeSamples ? activeClipped / activeSamples : 0, runs, longestRun: longest};
}

/**
 * Level of the loud part of some frames (those within ACTIVE_RANGE_DB of the loudest one).
 * @param {Float32Array} energies Frame levels in dBFS.
 * @return {number} dBFS; SILENCE_DB when there is no sound.
 */
function activeLevel(energies) {
  let top = -Infinity;
  for (const e of energies) top = Math.max(top, e);
  if (!(top > SILENCE_DB)) return SILENCE_DB;
  let sum = 0;
  let count = 0;
  for (const e of energies) {
    if (e > top - ACTIVE_RANGE_DB) {
      sum += 10 ** (e / 10);
      count++;
    }
  }
  return 10 * Math.log10(sum / count);
}

/**
 * Levels of the chunk, from 20 ms frames.
 * @param {Float32Array} samples Mono samples.
 * @param {number} sampleRate Samples per second.
 * @return {{activeDb: number, quietActiveDb: number, floorDb: number, snrDb: number}}
 *   activeDb: level of the loud part of the chunk (frames within ACTIVE_RANGE_DB of the loudest);
 *   quietActiveDb: the same per BLOCK_SEC block, for the quietest block that holds sound (a faint line
 *   after loud music is far below activeDb; this is its level);
 *   floorDb: the quiet floor (10th percentile frame); snrDb: activeDb - floorDb, a rough
 *   speech-to-background ratio that is only meaningful when the chunk holds some pause.
 */
export function measureLevel(samples, sampleRate) {
  const energies = computeFrameEnergies(samples, sampleRate, 20);
  const activeDb = activeLevel(energies);
  if (!(activeDb > SILENCE_DB)) return {activeDb: SILENCE_DB, quietActiveDb: SILENCE_DB, floorDb: SILENCE_DB, snrDb: 0};
  const perBlock = Math.max(1, Math.round(BLOCK_SEC / 0.02));
  let quietActiveDb = activeDb;
  for (let at = 0; at < energies.length;) {
    let end = Math.min(energies.length, at + perBlock);
    if (energies.length - end < perBlock / 2) end = energies.length;
    const level = activeLevel(energies.subarray(at, end));
    if (level > SILENT_BLOCK_DB) quietActiveDb = Math.min(quietActiveDb, level);
    at = end;
  }
  const floorDb = Math.max(SILENCE_DB, estimateNoiseFloor(energies));
  return {activeDb, quietActiveDb, floorDb, snrDb: activeDb - floorDb};
}

/**
 * Two things read off the spectrum:
 * - bandwidthHz: the highest frequency that still carries sound (the top edge of the highest 250 Hz
 *   band whose average power over the loud frames is within BANDWIDTH_DROP_DB of the strongest band);
 * - holeRatio: the share of frequency bins between HOLE_BAND_HZ[0] and HOLE_BAND_HZ[1] (or the band
 *   edge, if lower) that are more than HOLE_DEPTH_DB under the strongest bin of their own frame.
 *   A voice always has breath noise between its harmonics; a very-low-bitrate MP3 encoder sets whole
 *   bands to zero, which leaves such holes. Counted per BLOCK_SEC block over the block's loud frames,
 *   and the block with the fewest holes is reported: codec damage is everywhere, while a few seconds
 *   of a pure tone or of sparse music next to clean speech also show holes and must not count.
 * @param {Float32Array} samples Mono samples.
 * @param {number} sampleRate Samples per second.
 * @return {{bandwidthHz: number, holeRatio: number}} bandwidthHz is the Nyquist frequency for
 *   full-band audio; both are 0 when there is nothing to measure.
 */
export function measureSpectrum(samples, sampleRate) {
  const frames = Math.floor(samples.length / FRAME);
  if (frames < 1) return {bandwidthHz: 0, holeRatio: 0};
  const energy = new Float64Array(frames);
  let top = 0;
  for (let f = 0; f < frames; f++) {
    let sum = 0;
    for (let i = f * FRAME; i < (f + 1) * FRAME; i++) sum += samples[i] * samples[i];
    energy[f] = sum;
    if (sum > top) top = sum;
  }
  if (!(top > 0)) return {bandwidthHz: 0, holeRatio: 0};
  const floor = top * 10 ** (-ACTIVE_RANGE_DB / 10);
  const silent = FRAME * 10 ** (SILENT_BLOCK_DB / 10);
  const holeDepth = 10 ** (-HOLE_DEPTH_DB / 10);
  const binHz = sampleRate / FRAME;
  const holeFrom = Math.round(HOLE_BAND_HZ[0] / binHz);
  const holeTo = Math.min(FRAME / 2, Math.round(HOLE_BAND_HZ[1] / binHz));
  const bands = FRAME / 2 / BAND_BINS;
  const power = new Float64Array(bands);
  const bin = new Float64Array(FRAME / 2);
  const re = new Float64Array(FRAME);
  const im = new Float64Array(FRAME);
  // Per block: how often each bin was a hole, and over how many frames.
  const perBlock = Math.max(1, Math.round((BLOCK_SEC * sampleRate) / FRAME));
  const blocks = [];
  for (let at = 0; at < frames;) {
    let end = Math.min(frames, at + perBlock);
    // A tail shorter than half a block is judged together with the block before it.
    if (frames - end < perBlock / 2) end = frames;
    let blockTop = 0;
    for (let f = at; f < end; f++) blockTop = Math.max(blockTop, energy[f]);
    const holeFloor = blockTop * 10 ** (-HOLE_ACTIVE_RANGE_DB / 10);
    const holes = new Float64Array(FRAME / 2);
    let holeFrames = 0;
    for (let f = at; f < end; f++) {
      const forHoles = blockTop > silent && energy[f] >= holeFloor;
      if (energy[f] < floor && !forHoles) continue;
      for (let i = 0; i < FRAME; i++) {
        re[i] = samples[f * FRAME + i] * HANN[i];
        im[i] = 0;
      }
      fft512(re, im);
      for (let k = 0; k < FRAME / 2; k++) bin[k] = re[k] * re[k] + im[k] * im[k];
      if (energy[f] >= floor) {
        for (let b = 0; b < bands; b++) {
          let sum = 0;
          for (let k = b * BAND_BINS; k < (b + 1) * BAND_BINS; k++) sum += bin[k];
          power[b] += sum;
        }
      }
      if (!forHoles) continue;
      let peak = 0;
      for (let k = holeFrom; k < holeTo; k++) peak = Math.max(peak, bin[k]);
      for (let k = holeFrom; k < holeTo; k++) {
        if (bin[k] < peak * holeDepth) holes[k]++;
      }
      holeFrames++;
    }
    if (holeFrames >= HOLE_MIN_FRAMES) blocks.push({holes, holeFrames});
    at = end;
  }
  let strongest = 0;
  for (let b = 0; b < bands; b++) strongest = Math.max(strongest, power[b]);
  if (!(strongest > 0)) return {bandwidthHz: 0, holeRatio: 0};
  const limit = strongest * 10 ** (-BANDWIDTH_DROP_DB / 10);
  let last = 0;
  for (let b = 0; b < bands; b++) {
    if (power[b] >= limit) last = b;
  }
  // Bins above the band edge are empty because of the cut-off, not because of holes: leave them out.
  const to = Math.min(holeTo, last * BAND_BINS);
  let holeRatio = blocks.length && to > holeFrom ? 1 : 0;
  for (const block of blocks) {
    let count = 0;
    for (let k = holeFrom; k < to; k++) count += block.holes[k];
    holeRatio = Math.min(holeRatio, count / (block.holeFrames * (to - holeFrom)));
  }
  return {bandwidthHz: ((last + 1) * BAND_BINS * sampleRate) / FRAME, holeRatio};
}

/**
 * @param {Float32Array} samples Mono samples.
 * @param {number} sampleRate Samples per second.
 * @return {number} Hz; see measureSpectrum.
 */
export function estimateBandwidth(samples, sampleRate) {
  return measureSpectrum(samples, sampleRate).bandwidthHz;
}

/**
 * Everything the router looks at, in one pass over the chunk.
 * @param {Float32Array} samples Mono samples.
 * @param {number} sampleRate Samples per second (the spectrum part assumes 16000).
 * @return {{clipLevel: number, clipRatio: number, clipActiveRatio: number, clipRuns: number, bandwidthHz: number, holeRatio: number,
 *   activeDb: number, quietActiveDb: number, floorDb: number, snrDb: number}}
 */
export function measureCondition(samples, sampleRate) {
  const clipping = measureClipping(samples, sampleRate);
  const level = measureLevel(samples, sampleRate);
  return {
    clipLevel: clipping.level,
    clipRatio: clipping.ratio,
    clipActiveRatio: clipping.activeRatio,
    clipRuns: clipping.runs,
    ...measureSpectrum(samples, sampleRate),
    ...level,
  };
}
