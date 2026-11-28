import assert from 'node:assert/strict';
import {test} from 'node:test';
import {detectSpeech, findCutPoint, isCleanAudio} from '../chrome/player/transcription/AudioChunker.mjs';
import {SEAM_EDGE_SEC, findSeamGaps, repeatsNeighbour, writtenBeyondTiming} from '../chrome/player/transcription/SeamGuard.mjs';
import {describeCut, findSeamCut} from '../e2e/faint/cut-rules.mjs';

const SR = 16000;

/** Builds audio from [seconds, amplitude] parts: a 220 Hz tone at that amplitude (0 = a very quiet floor). */
function build(parts) {
  const total = parts.reduce((s, [sec]) => s + Math.round(sec * SR), 0);
  const out = new Float32Array(total);
  let at = 0;
  let seed = 7;
  for (const [sec, amp] of parts) {
    const n = Math.round(sec * SR);
    for (let i = 0; i < n; i++) {
      seed = (Math.imul(seed, 1103515245) + 12345) >>> 0;
      const noise = (seed / 4294967296 - 0.5) * 2e-4;
      out[at + i] = amp * Math.sin((2 * Math.PI * 220 * (at + i)) / SR) + noise;
    }
    at += n;
  }
  return out;
}

test('describeCut measures the pause a cut sits in, and 0 for a cut through sound', () => {
  const pcm = build([[2, 0.3], [0.4, 0], [2, 0.3], [1, 0], [1, 0.3]]);
  const inPause = describeCut(pcm, SR, 2.2);
  assert.ok(Math.abs(inPause.pauseSec - 0.4) <= 0.04, `pause of 0.4 s, got ${inPause.pauseSec}`);
  const longPause = describeCut(pcm, SR, 4.9);
  assert.ok(Math.abs(longPause.pauseSec - 1) <= 0.04, `pause of 1 s, got ${longPause.pauseSec}`);
  const inSound = describeCut(pcm, SR, 1);
  assert.equal(inSound.pauseSec, 0);
  assert.ok(inSound.levelDb > inSound.thresholdDb);
  // A cut exactly where a pause ends still counts as inside it.
  assert.ok(describeCut(pcm, SR, 2.4).pauseSec > 0.3);
  assert.equal(describeCut(new Float32Array(0), SR, 0).pauseSec, 0);
});

// A chunk that opens with 2 s of speech nobody wrote down, then a pause, then 5 s that the timing model has.
const leading = (amp) => build([[0.2, 0], [2, amp], [0.4, 0], [5, 0.3], [0.3, 0]]);
const leadingSegments = [{start: 2.6, end: 7.6}];

test('findSeamGaps returns unwritten speech at the start of a chunk that begins at a cut', () => {
  const pcm = leading(0.3);
  const regions = detectSpeech(pcm, SR);
  const gaps = findSeamGaps(leadingSegments, regions, pcm, SR, {atStart: true});
  assert.equal(gaps.length, 1);
  assert.ok(gaps[0].start <= SEAM_EDGE_SEC, `starts at the chunk start, got ${gaps[0].start}`);
  assert.ok(gaps[0].end > 2 && gaps[0].end < 2.6, `ends before the written speech, got ${gaps[0].end}`);
});

test('findSeamGaps ignores a chunk edge that is not a cut', () => {
  const pcm = leading(0.3);
  const regions = detectSpeech(pcm, SR);
  assert.deepEqual(findSeamGaps(leadingSegments, regions, pcm, SR, {atStart: false, atEnd: true}), []);
  assert.deepEqual(findSeamGaps(leadingSegments, regions, pcm, SR), []);
});

test('findSeamGaps returns nothing when the audio still has a background (other voices)', () => {
  // The same chunk over a steady bed 20 dB under the speech: the pauses no longer stand 30 dB below it.
  const pcm = leading(0.3);
  const bed = build([[pcm.length / SR, 0.03]]);
  const mixed = pcm.map((v, i) => v + bed[i] * Math.sign(Math.sin(i * 0.37)));
  assert.equal(isCleanAudio(pcm, SR), true);
  assert.equal(isCleanAudio(mixed, SR), false);
  const regions = detectSpeech(mixed, SR);
  assert.deepEqual(findSeamGaps(leadingSegments, regions, mixed, SR, {atStart: true}), []);
  // With the check switched off the stretch would be sent.
  assert.equal(findSeamGaps(leadingSegments, regions, mixed, SR, {atStart: true, cleanCopyOnly: false}).length, 1);
});

test('findSeamGaps returns unwritten speech at the end of a chunk that ends at a cut, not in its middle', () => {
  // Written 0.6-4.6, pause, unwritten 5-6.8 running to the end of the chunk. (The opening silence keeps
  // more than a tenth of the frames quiet, which detectSpeech needs to find its noise floor.)
  const tail = build([[0.6, 0], [4, 0.3], [0.4, 0], [1.8, 0.3]]);
  const regions = detectSpeech(tail, SR);
  const gaps = findSeamGaps([{start: 0.6, end: 4.6}], regions, tail, SR, {atEnd: true});
  assert.equal(gaps.length, 1);
  assert.ok(gaps[0].start > 4.6 && gaps[0].end >= tail.length / SR - SEAM_EDGE_SEC);
  assert.deepEqual(findSeamGaps([{start: 0.6, end: 4.6}], regions, tail, SR, {atStart: true}), []);

  // Unwritten speech in the middle (3-5 s), written speech on both sides: not a seam.
  const middle = build([[0.2, 0], [2, 0.3], [0.8, 0], [2, 0.3], [0.8, 0], [2, 0.3], [0.2, 0]]);
  const segs = [{start: 0.2, end: 2.2}, {start: 5.8, end: 7.8}];
  assert.deepEqual(findSeamGaps(segs, detectSpeech(middle, SR), middle, SR, {atStart: true, atEnd: true}), []);
});

test('findSeamGaps needs at least a second of unwritten speech', () => {
  // 0.6 s of unwritten speech at the start: too short to send on its own.
  const short = build([[0.2, 0], [0.6, 0.3], [0.4, 0], [5, 0.3], [0.3, 0]]);
  assert.deepEqual(findSeamGaps([{start: 1.2, end: 6.2}], detectSpeech(short, SR), short, SR, {atStart: true}), []);
});

test('findSeamCut without a denoised copy is findCutPoint on the raw audio', () => {
  const pcm = build([[0.3, 0], [4, 0.3], [0.5, 0], [5, 0.3], [0.4, 0], [4, 0.3], [0.5, 0]]);
  const range = {minSec: 3, targetSec: 8, maxSec: 15};
  assert.equal(findSeamCut(pcm, null, SR, range), findCutPoint(pcm, SR, range));
});

test('findSeamCut prefers the pause that is also quiet in the raw audio', () => {
  // Denoised copy: two equal pauses, at 5.0-5.4 s and 10.0-10.4 s, the same distance from the 7.7 s target.
  // (Silence at both ends keeps a tenth of the frames quiet, which the noise-floor estimate needs.)
  const clean = build([[1, 0], [4, 0.3], [0.4, 0], [4.6, 0.3], [0.4, 0], [3.6, 0.3], [1, 0]]);
  // Raw audio: quiet in the second pause only (in the first the denoiser removed a weak sound).
  const raw = build([[1, 0], [4, 0.3], [0.4, 0.05], [4.6, 0.3], [0.4, 0], [3.6, 0.3], [1, 0]]);
  const range = {minSec: 3, targetSec: 7.7, maxSec: 13};
  const cut = findSeamCut(raw, clean, SR, range);
  assert.ok(cut > 10 && cut < 10.4, `cut in the second pause, got ${cut}`);
  // With the same quiet in both pauses the raw audio changes nothing.
  const same = findSeamCut(clean, clean, SR, range);
  assert.ok((same > 5 && same < 5.4) || (same > 10 && same < 10.4));
});

test('repeatsNeighbour compares with the side of the neighbouring chunk that touches the seam', () => {
  const before = 'Pronunciation is relatively easy in Italian since most words are pronounced exactly how they are written.';
  // The end of the line the chunk before already has in full.
  assert.equal(repeatsNeighbour('How they are written.', before, true), true);
  // New words.
  assert.equal(repeatsNeighbour('In this dynamic transport system.', before, true), false);
  // The same words far from the seam (start of the neighbour, seam at its end) do not count.
  assert.equal(repeatsNeighbour('Pronunciation is relatively easy.', before, true), false);
  // ... but they do when the neighbour is the chunk after and the seam is at its start.
  assert.equal(repeatsNeighbour('Pronunciation is relatively easy.', before, false), true);
  assert.equal(repeatsNeighbour('ありがとうございます。', 'とても助かります。本当にいつもすみません。', false), false);
  assert.equal(repeatsNeighbour('とてもたすかります。', 'ありがとうございます。とても助かります。', true), false);
  assert.equal(repeatsNeighbour('anything', '', true), false);
  assert.equal(repeatsNeighbour('', 'anything', true), false);
});

test('writtenBeyondTiming tells a sentence the timing model skipped from one that is really missing', () => {
  const timed = [{text: ' No problem at all, see you on Monday.'}, {text: ' Have a great rest of your weekend.'}];
  // The transcript opens with a Japanese sentence the timing model does not have: already written, nothing to send.
  assert.equal(writtenBeyondTiming('とても助かります。本当にいつもすみません。 No problem at all. See you on Monday. Have a great rest of your weekend.', timed, true), true);
  // The transcript opens with what the timing model has too: the stretch before it is missing from both.
  assert.equal(writtenBeyondTiming('No problem at all. See you on Monday. Have a great rest of your weekend.', timed, true), false);
  // Same at the end of the chunk.
  assert.equal(writtenBeyondTiming('No problem at all. See you on Monday. Have a great rest of your weekend. ありがとうございます。', timed, false), true);
  assert.equal(writtenBeyondTiming('No problem at all. See you on Monday. Have a great rest of your weekend.', timed, false), false);
  // Too short to judge, or nothing to compare.
  assert.equal(writtenBeyondTiming('Oh. No problem at all.', timed, true), false);
  assert.equal(writtenBeyondTiming('', timed, true), false);
  assert.equal(writtenBeyondTiming('ありがとうございます。', [], true), true);
  // Segments that only carry words are read word by word.
  const wordsOnly = [{words: [{word: ' No'}, {word: ' problem'}, {word: ' at'}, {word: ' all.'}]}];
  assert.equal(writtenBeyondTiming('No problem at all. See you on Monday.', wordsOnly, true), false);
});
