// Cut helpers for the benchmarks (not shipped with the extension).
// - describeCut: how long the pause around a cut is (0 = the cut went through sound).
// - findSeamCut: a cut rule that was tried and rejected: pauses of the denoised copy, with the raw audio as
//   a second opinion. It did not place cuts better (see README of the transcription module, "Chunk seams").
//   Kept so the measurement in cut-quality.mjs can be repeated.

import {ChunkerDefaults, computeFrameEnergies, estimateNoiseFloor, findCutPoint, speechThreshold} from '../../chrome/player/transcription/AudioChunker.mjs';

/**
 * How a cut sits in the audio: the length of the quiet run (frames at or under the speech
 * threshold) that holds it. 0 means the cut went through sound, which is where words get split.
 * @param {Float32Array} samples The audio the cut was chosen in (mono), at least up to the cut.
 * @param {number} sampleRate Samples per second.
 * @param {number} cutSec Cut position in seconds.
 * @param {Object} [opts] Overrides for ChunkerDefaults.
 * @return {{pauseSec: number, levelDb: number, thresholdDb: number}} levelDb: energy of the frame at the cut.
 */
export function describeCut(samples, sampleRate, cutSec, opts = {}) {
  const o = {...ChunkerDefaults, ...opts};
  const energies = computeFrameEnergies(samples, sampleRate, o.frameMs);
  const thr = speechThreshold(energies, o);
  const fSec = Math.max(1, Math.round((sampleRate * o.frameMs) / 1000)) / sampleRate;
  if (!energies.length) return {pauseSec: 0, levelDb: -100, thresholdDb: thr};
  const at = Math.min(energies.length - 1, Math.max(0, Math.floor(cutSec / fSec - 1e-9)));
  // A cut on a frame boundary belongs to the quiet side if there is one.
  const frame = energies[at] > thr && at > 0 && Math.abs(at * fSec - cutSec) < 1e-6 && energies[at - 1] <= thr ? at - 1 : at;
  if (energies[frame] > thr) return {pauseSec: 0, levelDb: energies[frame], thresholdDb: thr};
  let a = frame;
  let b = frame;
  while (a > 0 && energies[a - 1] <= thr) a--;
  while (b + 1 < energies.length && energies[b + 1] <= thr) b++;
  return {pauseSec: (b - a + 1) * fSec, levelDb: energies[frame], thresholdDb: thr};
}

// Cut rule with a second opinion (findSeamCut): a pause of the denoised copy scores higher when the raw
// audio is also at its quiet level there. RAW_QUIET_MARGIN_DB above the raw noise floor (10th percentile)
// still counts as quiet; a pause that is quiet in the raw audio all along gains RAW_QUIET_BONUS_SEC, as if
// it were that much longer.
export const RAW_QUIET_MARGIN_DB = 3;
export const RAW_QUIET_BONUS_SEC = 0.3;
const SHORT_PAUSE_MS = 100;

/**
 * Chooses a cut like AudioChunker.findCutPoint does on the denoised copy, but lets the raw audio
 * weigh in: the denoiser can turn down a weak syllable and make it look like a pause, while the raw
 * audio is louder there than in a real pause. Without a denoised copy this is findCutPoint on the raw audio.
 * @param {Float32Array} raw Audio as decoded (mono).
 * @param {?Float32Array} clean Denoised copy of the same audio, or null.
 * @param {number} sampleRate Samples per second.
 * @param {{minSec: number, targetSec: number, maxSec: number, isFinal?: boolean}} range Window and target.
 * @param {{rawQuietMarginDb?: number, rawQuietBonusSec?: number}} [opts] Overrides, plus ChunkerDefaults.
 * @return {number} Cut time in seconds.
 */
export function findSeamCut(raw, clean, sampleRate, range, opts = {}) {
  if (!clean) return findCutPoint(raw, sampleRate, range, opts);
  const o = {...ChunkerDefaults, ...opts};
  const marginDb = opts.rawQuietMarginDb ?? RAW_QUIET_MARGIN_DB;
  const bonusSec = opts.rawQuietBonusSec ?? RAW_QUIET_BONUS_SEC;
  const duration = clean.length / sampleRate;
  const {minSec, targetSec, maxSec, isFinal = false} = range;
  if (isFinal && duration <= maxSec) return duration;
  const eClean = computeFrameEnergies(clean, sampleRate, o.frameMs);
  const eRaw = computeFrameEnergies(raw, sampleRate, o.frameMs);
  const thr = speechThreshold(eClean, o);
  const rawQuiet = estimateNoiseFloor(eRaw) + marginDb;
  const fSec = Math.max(1, Math.round((sampleRate * o.frameMs) / 1000)) / sampleRate;
  const hi = Math.min(maxSec, duration);
  if (hi < minSec) return hi;
  const n = eClean.length;
  const iMin = Math.max(0, Math.ceil(minSec / fSec - 1e-9));
  const iMax = Math.min(n - 1, Math.floor(hi / fSec + 1e-9));
  for (const minRunMs of [o.minSilenceMs, SHORT_PAUSE_MS]) {
    let best = null;
    let bestScore = -Infinity;
    for (let i = 0; i < n;) {
      if (eClean[i] > thr) {
        i++;
        continue;
      }
      let j = i;
      while (j + 1 < n && eClean[j + 1] <= thr) j++;
      const runSec = (j - i + 1) * fSec;
      const a = Math.max(i, iMin);
      const b = Math.min(j, iMax);
      if (runSec * 1000 + 1e-9 >= minRunMs && a <= b) {
        let quiet = 0;
        for (let k = i; k <= j; k++) quiet += k < eRaw.length && eRaw[k] <= rawQuiet ? 1 : 0;
        const center = ((a + b + 1) / 2) * fSec;
        const score = Math.min(runSec, 1.5) - 0.1 * Math.abs(center - targetSec) + bonusSec * (quiet / (j - i + 1));
        if (score > bestScore) {
          bestScore = score;
          best = center;
        }
      }
      i = j + 1;
    }
    if (best !== null) return Math.min(hi, Math.max(minSec, best));
  }
  // No pause at all in the denoised copy: the quietest point, as before.
  return findCutPoint(clean, sampleRate, range, opts);
}
