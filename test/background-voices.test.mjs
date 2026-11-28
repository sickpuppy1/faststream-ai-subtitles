import {test} from 'node:test';
import assert from 'node:assert/strict';
import {cueLevels, dropBackgroundVoices, endsSentence, findBackgroundVoices, loudStretches} from '../chrome/player/transcription/BackgroundVoices.mjs';

const FRAME = 0.02;

// Frame energies (dB) of a chunk: silence at -90 dB, plus stretches [from s, to s, level dB] (later ones win).
function energies(seconds, ...stretches) {
  const out = new Float32Array(Math.round(seconds / FRAME)).fill(-90);
  for (const [from, to, db] of stretches) out.fill(db, Math.round(from / FRAME), Math.round(to / FRAME));
  return out;
}
const cue = (start, end, text) => ({start, end, text});

test('endsSentence: sentence ends in English and Japanese, with closing quotes; commas and bare words do not', () => {
  for (const t of ['See you on Monday.', 'Really?', 'Stop!', 'そうですね。', '確認しましたか？', '「行きましょう。」', 'He said "no."', 'Well…', 'two lines\nof text. ']) {
    assert.equal(endsSentence(t), true, t);
  }
  for (const t of ['global warming to', 'However,', 'また、', '報道していまし', '', null, 'version 2.5 is']) {
    assert.equal(endsSentence(t), false, String(t));
  }
});

test('cueLevels: level of the loud frames inside each cue; a cue outside the chunk has no frames', () => {
  const db = energies(10, [0, 4, -20], [4, 4.5, -60], [5, 8, -32]);
  const levels = cueLevels([cue(0, 4.5, 'a'), cue(5, 8, 'b'), cue(20, 21, 'c')], db);
  assert.equal(levels[0].level, -20);
  assert.equal(levels[1].level, -32);
  assert.deepEqual(levels[2], {level: -100, frames: 0});
  // Cue times on the video timeline: chunk starting at 100 s, played at 2x (1 s of audio = 2 s of video).
  const shifted = cueLevels([cue(100, 108, 'a'), cue(110, 116, 'b')], db, {chunkStart: 100, rate: 2});
  assert.equal(shifted[0].level, -20);
  assert.equal(shifted[1].level, -32);
});

test('a quieter voice that keeps talking when the main speaker stops is dropped', () => {
  // Main voice at -20 dB until 5 s; a voice 12 dB quieter is under it and goes on to 8 s.
  const db = energies(9, [0, 8, -32], [0.2, 5, -20]);
  const cues = [cue(0.2, 2.6, 'Thanks for helping me move.'), cue(2.7, 5, 'I could not have done it alone.'), cue(5.1, 8, 'See you on Monday.')];
  assert.deepEqual(findBackgroundVoices(cues, db), [false, false, true]);
  assert.deepEqual(dropBackgroundVoices(cues, db).map((c) => c.text), ['Thanks for helping me move.', 'I could not have done it alone.']);
});

test('a quiet line with a pause before it is a line of dialogue and stays', () => {
  // Same levels, but the quiet line starts after 0.5 s of silence.
  const db = energies(9, [0.2, 5, -20], [5.5, 8, -32]);
  const cues = [cue(0.2, 5, 'I could not have done it alone.'), cue(5.5, 8, 'No problem at all.')];
  assert.deepEqual(findBackgroundVoices(cues, db), [false, false]);
  assert.equal(dropBackgroundVoices(cues, db), cues);
  // 30 dB quieter with a pause (every other line far from the microphone): also kept.
  const far = energies(9, [0.2, 5, -20], [5.5, 8, -50]);
  assert.deepEqual(findBackgroundVoices(cues, far), [false, false]);
});

test('a sentence that trails off into the next cue is one voice', () => {
  // The last words of the line are 14 dB quieter and follow without a pause, but the line before did not end.
  const db = energies(9, [0.2, 6, -20], [6, 7.6, -34]);
  const cues = [cue(0.2, 6, 'The UN also hopes to finalise a fund to help countries affected by global warming to'), cue(6.05, 7.6, 'cope with the impacts.')];
  assert.deepEqual(findBackgroundVoices(cues, db), [false, false]);
  // The same audio after a finished sentence: now it is somebody else.
  const other = [cue(0.2, 6, 'The UN also hopes to finalise a fund.'), cue(6.05, 7.6, 'Cope with the impacts.')];
  assert.deepEqual(findBackgroundVoices(other, db), [false, true]);
});

test('a quieter voice talking into the main speaker\'s next line is dropped only when it is a sentence of its own', () => {
  // Main voice 0.2-4 s and 5.3-9 s at -20 dB; a voice 13 dB quieter under all of it, alone from 4 to 5.3 s.
  const db = energies(10, [0, 9, -33], [0.2, 4, -20], [5.3, 9, -20]);
  const first = cue(0.2, 4, 'Local authorities are warning residents.');
  const last = cue(5.3, 9, 'They should stay indoors and not drink tap water.');
  assert.deepEqual(findBackgroundVoices([first, cue(4.1, 5.2, 'No problem at all.'), last], db), [false, true, false]);
  // "However," opens the main speaker's own next sentence: quieter too, but it runs on into the loud line.
  assert.deepEqual(findBackgroundVoices([first, cue(4.1, 5.2, 'However,'), cue(5.3, 9, 'most signs are only in Catalan.')], db), [false, false, false]);
});

test('the first cue of a chunk is left alone unless asked', () => {
  // It may be the quiet end of a sentence that began in the chunk before.
  const db = energies(9, [0, 9, -33], [1.3, 8, -20]);
  const cues = [cue(0, 1.2, 'cope with the impacts.'), cue(1.3, 8, 'As soon as you get out of the current, swimming back is easy.')];
  assert.deepEqual(findBackgroundVoices(cues, db), [false, false]);
  assert.deepEqual(findBackgroundVoices(cues, db, {firstCue: true}), [true, false]);
});

test('only 10 to 25 dB below the loudest line counts', () => {
  const cues = [cue(0.2, 5, 'A full sentence here.'), cue(5.1, 8, 'Another one there.')];
  assert.deepEqual(findBackgroundVoices(cues, energies(9, [0, 8, -28], [0.2, 5, -20])), [false, false], '8 dB quieter');
  assert.deepEqual(findBackgroundVoices(cues, energies(9, [0, 8, -31], [0.2, 5, -20])), [false, true], '11 dB quieter');
  assert.deepEqual(findBackgroundVoices(cues, energies(9, [0, 8, -44], [0.2, 5, -20])), [false, true], '24 dB quieter');
  assert.deepEqual(findBackgroundVoices(cues, energies(9, [0, 8, -55], [0.2, 5, -20])), [false, false], '35 dB quieter: a quiet line, or music under the first');
});

test('a short loud line is not a main voice: nothing is dropped', () => {
  // A shout of 0.6 s, then a normal line 12 dB below it without a pause.
  const db = energies(9, [0, 0.8, -10], [0.8, 7, -22]);
  const cues = [cue(0.2, 0.8, 'Hey!'), cue(0.85, 7, 'What are you doing here at this time of night?')];
  assert.deepEqual(findBackgroundVoices(cues, db), [false, false]);
  // Loud lines under 40% of the subtitled time: same.
  const few = energies(15, [0, 2, -10], [2, 14, -22]);
  assert.deepEqual(findBackgroundVoices([cue(0.2, 2, 'Listen to me now.'), cue(2.05, 8, 'One long quiet line.'), cue(8.1, 14, 'And one more of them.')], few), [false, false, false]);
});

test('the background voice going on after its own pause is dropped with its first line', () => {
  // Quiet voice continues after the main one (no pause), pauses for 0.5 s, and says one more line at the same level.
  const db = energies(12, [0.2, 5, -20], [5, 7, -32], [7.5, 10, -33]);
  const cues = [cue(0.2, 5, 'I could not have done it alone.'), cue(5.1, 7, 'No problem at all.'), cue(7.5, 10, 'See you on Monday.')];
  assert.deepEqual(findBackgroundVoices(cues, db), [false, true, true]);
  // A later quiet line at another level is not tied to it.
  const apart = energies(12, [0.2, 5, -20], [5, 7, -32], [7.5, 10, -40]);
  assert.deepEqual(findBackgroundVoices(cues, apart), [false, true, false]);
});

test('cue order and timeline offset do not matter', () => {
  const db = energies(9, [0, 8, -32], [0.2, 5, -20]);
  const cues = [cue(105.1, 108, 'See you on Monday.'), cue(100.2, 105, 'I could not have done it alone.')];
  assert.deepEqual(findBackgroundVoices(cues, db, {chunkStart: 100}), [true, false]);
  // Played at 2x: 1 s of audio is 2 s of video.
  const fast = [cue(100.4, 110, 'I could not have done it alone.'), cue(110.2, 116, 'See you on Monday.')];
  assert.deepEqual(findBackgroundVoices(fast, db, {chunkStart: 100, rate: 2}), [false, true]);
  assert.deepEqual(findBackgroundVoices([], db), []);
  assert.deepEqual(findBackgroundVoices([cues[0]], db, {chunkStart: 100}), [false]);
});

test('loudStretches: speech without words is only sent again when it is about as loud as the speech with words', () => {
  // Words on 0.2-5 s at -20 dB. Unworded speech: 5.5-8 s at -40 dB (a voice in the background), 9-11 s at -22 dB.
  const db = energies(12, [0.2, 5, -20], [5.5, 8, -40], [9, 11, -22]);
  const worded = [{start: 0.2, end: 5}];
  const quiet = {start: 5.4, end: 8.1};
  const loud = {start: 8.9, end: 11.1};
  assert.deepEqual(loudStretches([quiet, loud], db, worded), [loud]);
  // 9 dB quieter can be the other speaker of a dialogue: kept. 13 dB: not.
  assert.deepEqual(loudStretches([quiet], energies(12, [0.2, 5, -20], [5.5, 8, -29]), worded), [quiet]);
  assert.deepEqual(loudStretches([quiet], energies(12, [0.2, 5, -20], [5.5, 8, -33]), worded), []);
  // Nothing to compare with: kept.
  assert.deepEqual(loudStretches([quiet, loud], db, []), [quiet, loud]);
  assert.deepEqual(loudStretches([], db, worded), []);
});
