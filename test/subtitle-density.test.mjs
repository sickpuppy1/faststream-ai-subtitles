import {describe, test} from 'node:test';
import assert from 'node:assert/strict';
import {
  DENSITY_DEFAULTS,
  cleanCueText,
  computeSpeechDensity,
  countSpokenUnits,
  densityToSvgPath,
  normalize,
  smooth,
  trackDensity,
} from '../chrome/player/utils/SubtitleDensity.mjs';

const cue = (startTime, endTime, text) => ({startTime, endTime, text});

// every "x,y" pair in an SVG path
function pathPoints(path) {
  return [...path.matchAll(/(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)/g)].map((m) => [Number(m[1]), Number(m[2])]);
}

describe('cleanCueText', () => {
  test('strips HTML and WebVTT tags, including voice and karaoke timestamps', () => {
    assert.equal(cleanCueText('<i>Hello</i> <c.yellow>world</c>'), 'Hello world');
    assert.equal(cleanCueText('<v Bob>Never <00:00:01.000>gonna give</v>'), 'Never gonna give');
    assert.equal(cleanCueText('Line one<br>Line two'), 'Line one Line two');
  });

  test('strips ASS override tags and line breaks', () => {
    assert.equal(cleanCueText('{\\an8}Top text'), 'Top text');
    assert.equal(cleanCueText('Line one\\NLine two'), 'Line one Line two');
  });

  test('decodes HTML entities', () => {
    assert.equal(cleanCueText('Tom&nbsp;&amp;&nbsp;Jerry'), 'Tom & Jerry');
    assert.equal(cleanCueText('caf&eacute; &#233;t&#xE9;'), 'caf été');
  });

  test('removes bracketed annotations and music notes with their lyrics', () => {
    assert.equal(cleanCueText('[music] Hello (laughs) there'), 'Hello there');
    assert.equal(cleanCueText('♪ la la la ♪ Okay ♫'), 'Okay');
    assert.equal(cleanCueText('（笑）こんにちは［音楽］'), 'こんにちは');
  });

  test('collapses whitespace and handles non-strings', () => {
    assert.equal(cleanCueText('  multiple \n  spaces\t '), 'multiple spaces');
    assert.equal(cleanCueText(''), '');
    assert.equal(cleanCueText(undefined), '');
    assert.equal(cleanCueText(null), '');
  });
});

describe('countSpokenUnits', () => {
  test('counts words and ignores punctuation-only tokens', () => {
    assert.equal(countSpokenUnits('Hello, world!'), 2);
    assert.equal(countSpokenUnits('Price is $5'), 3);
    assert.equal(countSpokenUnits('- ... — !!'), 0);
  });

  test('counts each CJK character, kana or Hangul syllable', () => {
    assert.equal(countSpokenUnits('今日は良い天気'), 7);
    assert.equal(countSpokenUnits('ラーメン'), 3); // the long vowel mark is not its own unit
    assert.equal(countSpokenUnits('안녕하세요 친구'), 7);
  });

  test('counts mixed scripts', () => {
    assert.equal(countSpokenUnits('I love 東京 so much'), 6);
    assert.equal(countSpokenUnits('今日はgood day'), 5);
  });

  test('cleans before counting', () => {
    assert.equal(countSpokenUnits('<i>[music]</i> ♪ la la ♪'), 0);
    assert.equal(countSpokenUnits('{\\an8}<i>Hi</i> &amp; bye (sighs)'), 2);
  });
});

describe('trackDensity', () => {
  test('spreads units proportionally across bucket boundaries', () => {
    // 20 s in 10 buckets of 2 s; 4 words over [1, 5] = 1 word/s
    const out = trackDensity([cue(1, 5, 'a b c d')], 20, 10);
    assert.ok(out instanceof Float64Array);
    assert.deepEqual(Array.from(out), [0.5, 1, 0.5, 0, 0, 0, 0, 0, 0, 0]);
  });

  test('overlapping cues add up and total units are preserved', () => {
    const cues = [cue(1, 5, 'a b c d'), cue(4, 6, 'x y')];
    const out = trackDensity(cues, 20, 10);
    assert.deepEqual(Array.from(out), [0.5, 1, 1.5, 0, 0, 0, 0, 0, 0, 0]);
    const total = Array.from(out).reduce((a, b) => a + b, 0) * 2;
    assert.equal(total, 6);
  });

  test('zero-length and reversed cues put all units in the bucket containing startTime', () => {
    // 10 s in 5 buckets of 2 s
    assert.deepEqual(Array.from(trackDensity([cue(3, 3, 'one two')], 10, 5)), [0, 1, 0, 0, 0]);
    assert.deepEqual(Array.from(trackDensity([cue(4, 1, 'one two')], 10, 5)), [0, 0, 1, 0, 0]);
    assert.deepEqual(Array.from(trackDensity([cue(10, 10, 'end')], 10, 5)), [0, 0, 0, 0, 0.5]);
  });

  test('ignores cues fully outside the video and clamps partial ones', () => {
    const outside = [cue(-5, -1, 'a'), cue(12, 15, 'b'), cue(10, 12, 'c'), cue(-1, -1, 'd'), cue(11, 11, 'e')];
    assert.deepEqual(Array.from(trackDensity(outside, 10, 5)), [0, 0, 0, 0, 0]);
    // [-2, 2] clamps to [0, 2]; [8, 14] clamps to [8, 10]
    const partial = [cue(-2, 2, 'a b c d'), cue(8, 14, 'a b c')];
    assert.deepEqual(Array.from(trackDensity(partial, 10, 5)), [2, 0, 0, 0, 1.5]);
  });

  test('skips cues without speech and handles invalid input', () => {
    assert.deepEqual(Array.from(trackDensity([cue(0, 2, '[music]'), cue(2, 4, '')], 10, 5)), [0, 0, 0, 0, 0]);
    assert.deepEqual(Array.from(trackDensity([cue(0, 2, 'hi')], NaN, 3)), [0, 0, 0]);
    assert.deepEqual(Array.from(trackDensity([], 10, 3)), [0, 0, 0]);
  });
});

describe('smooth', () => {
  test('centered moving average', () => {
    assert.deepEqual(Array.from(smooth([0, 0, 3, 0, 0], 1)), [0, 1, 1, 1, 0]);
  });

  test('edges average only in-range neighbours', () => {
    assert.deepEqual(Array.from(smooth([3, 0, 0, 0, 6], 1)), [1.5, 1, 0, 2, 3]);
    assert.deepEqual(Array.from(smooth([1, 2, 3], 5)), [2, 2, 2]);
  });

  test('radius 0 or less returns a copy', () => {
    const input = new Float64Array([1, 2, 3]);
    const out = smooth(input, 0);
    assert.notEqual(out, input);
    assert.deepEqual(Array.from(out), [1, 2, 3]);
    assert.deepEqual(Array.from(smooth([1, 2, 3], -1)), [1, 2, 3]);
  });
});

describe('normalize', () => {
  test('uses the percentile of non-zero values so sparse tracks still peak', () => {
    assert.deepEqual(Array.from(normalize([0, 0, 2, 0, 4, 0], 0.95)), [0, 0, 0.5, 0, 1, 0]);
    const sparse = new Float64Array(200);
    sparse[50] = 0.3;
    const out = normalize(sparse, 0.95);
    assert.equal(out[50], 1);
    assert.equal(out.reduce((a, b) => a + b, 0), 1);
  });

  test('values above the percentile are clamped to 1', () => {
    const values = Array.from({length: 20}, (_, i) => i + 1); // 1..20, p95 = 19
    const out = normalize(values, 0.95);
    assert.equal(out[19], 1);
    assert.equal(out[18], 1);
    assert.equal(out[17], 18 / 19);
    assert.equal(out[0], 1 / 19);
  });

  test('all zeros stay zeros', () => {
    assert.deepEqual(Array.from(normalize([0, 0, 0], 0.95)), [0, 0, 0]);
    assert.deepEqual(Array.from(normalize([], 0.95)), []);
  });
});

describe('computeSpeechDensity', () => {
  test('combines tracks with per-bucket max', () => {
    const a = {cues: [cue(0, 1, 'a b'), cue(1, 2, 'a')]};
    const b = {cues: [cue(5, 6, 'x')]};
    const opts = {bucketCount: 10, smoothRadius: 0, normalizePercentile: 1};
    const out = computeSpeechDensity([a, b], 10, opts);
    assert.deepEqual(Array.from(out), [1, 0.5, 0, 0, 0, 1, 0, 0, 0, 0]);
  });

  test('uses defaults and returns values in [0, 1]', () => {
    const cues = [];
    for (let t = 0; t < 600; t += 3) cues.push(cue(t, t + 2.5, 'some words spoken here '.repeat(1 + (t % 4))));
    const out = computeSpeechDensity([{cues}], 600);
    assert.equal(out.length, DENSITY_DEFAULTS.bucketCount);
    for (const v of out) assert.ok(v >= 0 && v <= 1, String(v));
    assert.equal(Math.max(...out), 1);
    // undefined options do not override defaults
    assert.equal(computeSpeechDensity([{cues}], 600, {bucketCount: undefined}).length, 200);
  });

  test('invalid durations give all zeros', () => {
    const tracks = [{cues: [cue(0, 2, 'hello there')]}];
    for (const d of [0, -5, NaN, Infinity, undefined, '10']) {
      const out = computeSpeechDensity(tracks, d, {bucketCount: 4});
      assert.deepEqual(Array.from(out), [0, 0, 0, 0], String(d));
    }
  });

  test('no cues gives all zeros with at least one bucket', () => {
    assert.deepEqual(Array.from(computeSpeechDensity([], 10, {bucketCount: 3})), [0, 0, 0]);
    assert.deepEqual(Array.from(computeSpeechDensity([{cues: []}, {}, null], 10, {bucketCount: 3})), [0, 0, 0]);
    assert.deepEqual(Array.from(computeSpeechDensity([{cues: [cue(0, 5, '[music]')]}], 10, {bucketCount: 3})), [0, 0, 0]);
    assert.equal(computeSpeechDensity([], 10, {bucketCount: 0}).length, 1);
  });
});

describe('densityToSvgPath', () => {
  test('empty values give an empty path', () => {
    assert.equal(densityToSvgPath([], 300, 40), '');
  });

  test('single value is a flat filled area', () => {
    assert.equal(densityToSvgPath([0.5], 100, 40), 'M0,40 L0,20 L50,20 L100,20 L100,40 Z');
  });

  test('closed path stays inside the box with no NaN', () => {
    const cues = [];
    for (let t = 0; t < 120; t += 7) cues.push(cue(t, t + 3, 'word '.repeat(1 + (t % 5))));
    const inputs = [
      computeSpeechDensity([{cues}], 120, {bucketCount: 50}),
      [0, 1, 0, 1, 0, 0, 1, 1, 0], // sharp spikes make Catmull-Rom overshoot without clamping
      [NaN, 2, -1, 0.5],
    ];
    for (const values of inputs) {
      const path = densityToSvgPath(values, 300, 40);
      assert.ok(path.startsWith('M0,'), path);
      assert.ok(path.endsWith('Z'), path);
      assert.equal(path.includes('NaN'), false, path);
      const points = pathPoints(path);
      assert.ok(points.length > values.length);
      for (const [x, y] of points) {
        assert.ok(x >= 0 && x <= 300, `x=${x}`);
        assert.ok(y >= 0 && y <= 40, `y=${y}`);
      }
    }
  });

  test('numbers are rounded to 2 decimals', () => {
    const path = densityToSvgPath([0.123456, 0.987654, 0.333333], 333, 77);
    for (const num of path.match(/-?\d+(?:\.\d+)?/g)) {
      const decimals = num.includes('.') ? num.split('.')[1].length : 0;
      assert.ok(decimals <= 2, num);
    }
  });
});
