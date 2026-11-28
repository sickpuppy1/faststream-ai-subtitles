import {test} from 'node:test';
import assert from 'node:assert/strict';
import {findUncoveredSpeech} from '../chrome/player/transcription/CueBuilder.mjs';

const near = (a, b) => Math.abs(a - b) < 1e-9;

test('findUncoveredSpeech: speech before the first timed segment is found, as one stretch', () => {
  // A chunk that opens with two short sentences (pause between them) nobody wrote down, then timed speech.
  const regions = [{start: 0.07, end: 1.47}, {start: 1.63, end: 3.73}, {start: 3.81, end: 9.5}];
  const segments = [{start: 3.82, end: 9.3, text: 'Yes, I think I will order the salmon this time.'}];
  const spans = findUncoveredSpeech(segments, regions);
  assert.equal(spans.length, 1);
  assert.ok(near(spans[0].start, 0) && near(spans[0].end, 3.73 + 0.1), JSON.stringify(spans));
});

test('findUncoveredSpeech: nothing when the timed segments cover the speech', () => {
  const regions = [{start: 0.5, end: 5.4}, {start: 5.9, end: 6.9}];
  const segments = [{start: 0.58, end: 5.42}, {start: 5.92, end: 6.68}];
  assert.deepEqual(findUncoveredSpeech(segments, regions), []);
  // Segment times a few tenths off still count as covering.
  assert.deepEqual(findUncoveredSpeech([{start: 0.8, end: 4.9}, {start: 6.2, end: 6.5}], regions), []);
});

test('findUncoveredSpeech: the end of a region whisper did transcribe is not uncovered', () => {
  // Whisper's times run short: words end at 6.04 s, the speech at 7.39 s. Same region, so the text has it.
  assert.deepEqual(findUncoveredSpeech([{start: 1.1, end: 6.04}], [{start: 0.55, end: 7.39}]), []);
  // Also when a pause splits the speech and the segments reach into the second part.
  assert.deepEqual(findUncoveredSpeech([{start: 1.2, end: 7.26}, {start: 7.26, end: 7.96}], [{start: 0.57, end: 6.63}, {start: 6.73, end: 9.97}]), []);
});

test('findUncoveredSpeech: whole regions without words are found in the middle and at the end', () => {
  const segments = [{start: 0, end: 3}, {start: 8, end: 10}];
  assert.deepEqual(findUncoveredSpeech(segments, [{start: 0, end: 3.9}, {start: 8, end: 10}]), []);
  // 2 s in the middle and 1.5 s at the end, with a transcribed region between them: two stretches.
  const spans = findUncoveredSpeech(segments, [{start: 0, end: 3}, {start: 4.5, end: 6.5}, {start: 8, end: 10}, {start: 11, end: 12.5}]);
  assert.equal(spans.length, 2);
  assert.ok(near(spans[0].start, 4.4) && near(spans[0].end, 6.6), JSON.stringify(spans));
  assert.ok(near(spans[1].start, 10.9) && near(spans[1].end, 12.6), JSON.stringify(spans));
});

test('findUncoveredSpeech: pieces are joined only across a short pause', () => {
  const segments = [{start: 10, end: 12}];
  // Two 0.7 s phrases 0.4 s apart: together they pass the 1 s floor.
  assert.equal(findUncoveredSpeech(segments, [{start: 1, end: 1.7}, {start: 2.1, end: 2.8}]).length, 1);
  // The same phrases 3 s apart: each is too short on its own.
  assert.deepEqual(findUncoveredSpeech(segments, [{start: 1, end: 1.7}, {start: 4.7, end: 5.4}]), []);
});

test('findUncoveredSpeech: handles missing input', () => {
  assert.deepEqual(findUncoveredSpeech(null, null), []);
  assert.deepEqual(findUncoveredSpeech([], []), []);
  assert.deepEqual(findUncoveredSpeech([null, {start: NaN, end: 2}], [{start: 0, end: 0.4}]), []);
  // A segment that only grazes a region (0.2 s or less) doesn't cover it.
  assert.equal(findUncoveredSpeech([{start: 1.9, end: 5}], [{start: 0, end: 2}, {start: 2.3, end: 5}]).length, 1);
  // No timed segment at all: every long enough region is uncovered.
  assert.equal(findUncoveredSpeech([], [{start: 0, end: 2}]).length, 1);
});
