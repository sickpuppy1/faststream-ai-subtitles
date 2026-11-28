import {test} from 'node:test';
import assert from 'node:assert/strict';
import {isCleanAudio} from '../chrome/player/transcription/AudioChunker.mjs';

const SR = 16000;

// Deterministic noise in -1..1.
function noise(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (((t ^ (t >>> 14)) >>> 0) / 4294967296) * 2 - 1;
  };
}

// "Speech": noise bursts at `level` (linear) inside the given [start, end] seconds, over a bed at `bed` (linear).
function signal(seconds, bursts, level, bed, seed = 1) {
  const rnd = noise(seed);
  const out = new Float32Array(Math.round(seconds * SR));
  for (let i = 0; i < out.length; i++) {
    const t = i / SR;
    const on = bursts.some(([a, b]) => t >= a && t < b);
    out[i] = rnd() * (on ? level : 0) + rnd() * bed;
  }
  return out;
}

const BURSTS = [[0.5, 2.0], [2.6, 4.4], [5.5, 9.0], [9.6, 12.0], [12.5, 14.5]];

test('isCleanAudio: speech over a quiet floor is clean, at any level', () => {
  assert.equal(isCleanAudio(signal(15.5, BURSTS, 0.2, 0), SR), true); // digital silence between phrases
  assert.equal(isCleanAudio(signal(15.5, BURSTS, 0.2, 0.2 / 100), SR), true); // room tone 40 dB down
  assert.equal(isCleanAudio(signal(15.5, BURSTS, 0.002, 0.002 / 100), SR), true); // same, 40 dB quieter overall
});

test('isCleanAudio: a bed close to the speech level is not clean', () => {
  assert.equal(isCleanAudio(signal(15.5, BURSTS, 0.2, 0.2 / 10), SR), false); // bed 20 dB down
  assert.equal(isCleanAudio(signal(15.5, BURSTS, 0.2, 0.2), SR), false); // bed as loud as the speech
  assert.equal(isCleanAudio(signal(15.5, [], 0, 0.05), SR), false); // background only
});

test('isCleanAudio: music in one part of the window is enough to reject it', () => {
  const pcm = signal(15.5, BURSTS, 0.2, 0);
  const rnd = noise(7);
  // A bed 10 dB under the speech during seconds 5-10 only; the rest keeps its silent pauses.
  for (let i = 5 * SR; i < 10 * SR; i++) pcm[i] += rnd() * 0.063;
  assert.equal(isCleanAudio(pcm, SR), false);
});

test('isCleanAudio: silence and near-silence count as clean', () => {
  assert.equal(isCleanAudio(new Float32Array(15 * SR), SR), true);
  assert.equal(isCleanAudio(signal(15, [], 0, 0.0001), SR), true); // -80 dBFS hiss: nothing audible to clean
  assert.equal(isCleanAudio(new Float32Array(0), SR), true);
  // Speech, then a long silent stretch: the silent blocks don't count against it.
  assert.equal(isCleanAudio(signal(15.5, [[0.5, 2.0], [2.6, 4.4]], 0.2, 0), SR), true);
});
