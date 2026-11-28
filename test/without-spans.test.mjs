import {test} from 'node:test';
import assert from 'node:assert/strict';
import {buildCuesFromText, withoutSpans} from '../chrome/player/transcription/CueBuilder.mjs';

test('withoutSpans removes covered regions and trims partly covered ones', () => {
  const regions = [{start: 0, end: 2}, {start: 3, end: 5}, {start: 6, end: 9}];
  assert.deepEqual(withoutSpans(regions, []), regions);
  assert.deepEqual(withoutSpans(regions, [{start: 2.9, end: 5.1}]), [{start: 0, end: 2}, {start: 6, end: 9}]);
  assert.deepEqual(withoutSpans(regions, [{start: 1, end: 4}]), [{start: 0, end: 1}, {start: 4, end: 5}, {start: 6, end: 9}]);
  assert.deepEqual(withoutSpans(regions, [{start: 7, end: 8}]), [{start: 0, end: 2}, {start: 3, end: 5}, {start: 6, end: 7}, {start: 8, end: 9}]);
  assert.deepEqual(withoutSpans(regions, [{start: 0, end: 4}, {start: 4.5, end: 10}]), [{start: 4, end: 4.5}]);
  assert.deepEqual(withoutSpans(regions, [{start: -1, end: 10}]), []);
  assert.deepEqual(regions, [{start: 0, end: 2}, {start: 3, end: 5}, {start: 6, end: 9}]); // input untouched
});

test('text spread over the regions outside a left-out stretch stays off that stretch', () => {
  // A chunk whose first 8.5 s hold other (left-out) speech in three phrases, then this text's own speech.
  const regions = [{start: 0.1, end: 1.9}, {start: 2.0, end: 4.3}, {start: 4.4, end: 8.6}, {start: 8.9, end: 13.9}];
  const text = 'Sounds good. I will call the restaurant tomorrow morning to confirm a table for four people.';
  const own = withoutSpans(regions, [{start: 0, end: 8.7}]);
  assert.deepEqual(own, [{start: 8.9, end: 13.9}]);
  const cues = buildCuesFromText(text, own, 100, 14.4);
  assert.ok(cues.length > 0);
  for (const c of cues) assert.ok(c.start >= 108.9 - 0.01 && c.end <= 113.9 + 0.01, `${c.start}-${c.end}`);
  // Without the exclusion at least one line lands on the left-out stretch.
  assert.ok(buildCuesFromText(text, regions, 100, 14.4).some((c) => c.start < 108.7));
});
