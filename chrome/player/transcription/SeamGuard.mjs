/**
 * Chunk seams: the points where one chunk of audio ends and the next begins.
 * A seam can fall inside a line (a pause between two sentences of one speaker looks the same as a
 * pause between two speakers). The piece of the line left at the edge of the neighbouring chunk is
 * short and often in another language or voice than the rest of that chunk, and both models tend
 * to leave it out. Everything here is a pure function; times are seconds from the chunk start.
 *
 * - findSeamGaps: speech next to a seam that the timing model put no words on, for chunks whose
 *   audio has a background (for clean audio CueBuilder.findUncoveredSpeech already covers the whole chunk).
 * - writtenBeyondTiming: whether the transcript already has a sentence at that edge which the timing model
 *   lacks (then the stretch is that sentence, and sending it again would only repeat it).
 * - repeatsNeighbour: whether what came back for such a stretch is already in the neighbouring chunk's text.
 */

import {isCleanAudio} from './AudioChunker.mjs';
import {findUncoveredSpeech, normalizeText, textOverlap} from './CueBuilder.mjs';

// A stretch of unwritten speech belongs to a seam when it starts within SEAM_EDGE_SEC of the chunk
// start (or ends within it of the chunk end). Cuts sit in the middle of a pause, so this also means the
// pause at the cut was short (under about 1.3 s with the 0.15 s speech padding): after a long pause a
// new line starts, and that is not a seam problem.
export const SEAM_EDGE_SEC = 0.5;

/**
 * Speech at a seam that the timing model put no words on. When the transcript has nothing for it
 * either, neither model wrote it down, and the caller sends it again on its own.
 * Meant for audio with a background, where `samples` is the denoised copy. Its energy regions are only
 * the speaker when the copy came out clean (isCleanAudio: pauses at least 30 dB under the speech in every
 * 5 s block). With other voices behind the speaker it does not, and nothing is returned: sending those
 * stretches again added the other voices' words (see README, "Chunk seams").
 * @param {Array<{start: number, end: number}>} timedSegments Segments of the timing model.
 * @param {Array<{start: number, end: number}>} speechRegions Energy regions of `samples`, in order.
 * @param {Float32Array} samples The audio the regions were found in (mono): the denoised copy of the chunk.
 * @param {number} sampleRate Samples per second.
 * @param {{atStart?: boolean, atEnd?: boolean, edgeSec?: number, cleanCopyOnly?: boolean}} [opts]
 *   atStart / atEnd: whether the chunk starts / ends at a cut (not at the start or end of the audio).
 *   cleanCopyOnly: false switches the clean-copy check off (for measuring what it is worth).
 * @return {Array<{start: number, end: number}>} In order.
 */
export function findSeamGaps(timedSegments, speechRegions, samples, sampleRate, opts = {}) {
  const {atStart = false, atEnd = false, edgeSec = SEAM_EDGE_SEC, cleanCopyOnly = true} = opts;
  if (!atStart && !atEnd) return [];
  const duration = samples.length / sampleRate;
  const gaps = findUncoveredSpeech(timedSegments, speechRegions).filter((g) =>
    (atStart && g.start <= edgeSec) || (atEnd && g.end >= duration - edgeSec));
  if (!gaps.length || !cleanCopyOnly) return gaps;
  return isCleanAudio(samples, sampleRate) ? gaps : [];
}

// A stretch sent again at a seam can be the end of a line the neighbouring chunk already wrote down in
// full (the cut went through its last word). Its text is compared with the neighbouring chunk's text on
// the seam's side: as many characters as twice its own length plus SEAM_NEIGHBOUR_EXTRA_CHARS, so a line
// that only shares words with something said much earlier still counts as new. Same share as
// LEFT_OUT_DUPLICATE_SHARE in TranscriptionEngine (character trigrams).
export const SEAM_DUPLICATE_SHARE = 0.5;
export const SEAM_NEIGHBOUR_EXTRA_CHARS = 10;

/**
 * True when the text that came back for a stretch at a seam repeats the neighbouring chunk's text there.
 * @param {string} text What the model said for the stretch on its own.
 * @param {string} neighbourText Transcript of the chunk on the other side of the seam ('' when unknown).
 * @param {boolean} neighbourIsBefore True when the neighbour is the chunk before (compare with its end),
 *   false when it is the chunk after (compare with its start).
 * @return {boolean}
 */
export function repeatsNeighbour(text, neighbourText, neighbourIsBefore) {
  const own = Array.from(normalizeText(text));
  const other = Array.from(normalizeText(neighbourText));
  if (!own.length || !other.length) return false;
  const keep = 2 * own.length + SEAM_NEIGHBOUR_EXTRA_CHARS;
  const side = neighbourIsBefore ? other.slice(-keep) : other.slice(0, keep);
  return textOverlap(text, side.join('')) >= SEAM_DUPLICATE_SHARE;
}

// writtenBeyondTiming: an edge sentence shorter than this (characters after normalizeText) is too short to judge.
export const SEAM_MIN_SENTENCE_CHARS = 4;

/**
 * True when the transcript's first (or last) sentence is not in the timing model's text. The timing
 * model then skipped speech at that edge which the main model did write down, so a stretch without
 * timed words there is most likely that sentence: nothing is missing and no request is needed.
 * @param {string} text Transcript of the chunk (main model).
 * @param {Array<{text?: string, words?: Array<{word: string}>}>} timedSegments Segments of the timing model.
 * @param {boolean} atStart Look at the first sentence (stretch at the chunk start) or the last one.
 * @return {boolean}
 */
export function writtenBeyondTiming(text, timedSegments, atStart) {
  const sentences = String(text ?? '').split(/(?<=[。！？.!?])\s*/u).map((x) => x.trim()).filter(Boolean);
  if (!sentences.length) return false;
  const edge = atStart ? sentences[0] : sentences[sentences.length - 1];
  if (Array.from(normalizeText(edge)).length < SEAM_MIN_SENTENCE_CHARS) return false;
  // Segment text, or the segment's words when a provider leaves the text out.
  const timed = (timedSegments ?? []).map((seg) => seg?.text || (seg?.words ?? []).map((w) => w?.word ?? '').join('')).join(' ');
  return textOverlap(edge, timed) < SEAM_DUPLICATE_SHARE;
}
