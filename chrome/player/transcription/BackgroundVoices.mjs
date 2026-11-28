// A second, quieter voice behind the main speaker (see README, "Other voices").
// Pure functions on frame energies (AudioChunker.computeFrameEnergies, 20 ms frames) and cues.
//
// Policy: subtitles follow the loudest voice of each chunk. A line that is at least 10 dB quieter than
// the loudest line and is not separated from louder speech by a pause is another voice talking behind
// (or on after) the main one: it gets no subtitle, and speech 12 dB or more under the rest that no model
// put words on is not sent again. A quiet line with a pause before and after it is a line of dialogue and stays.

export const VoiceGateDefaults = Object.freeze({
  // A line this many dB quieter than the loudest line of its chunk may be a background voice ...
  dropDb: 10,
  // ... but not when it is more than this many dB quieter: the model does not write a voice that far
  // down while another one talks, so such a line is a quiet line of dialogue (or its neighbour's level
  // is that of music under it).
  maxDropDb: 25,
  // A pause between two lines: frames at least pauseDb below the quiet line's level, for pauseSec in a
  // row, looked for from slackSec before the first line ends to slackSec after the second starts
  // (model word times are off by a few tenths of a second).
  pauseDb: 6,
  pauseSec: 0.2,
  slackSec: 0.3,
  // A quiet line next to a dropped one, with levels this close, is the same voice going on.
  chainDb: 4,
  // The loud lines must make up at least this share of the chunk's subtitled time and last this long,
  // or there is no main voice to speak of (a shout before a normal line is not one).
  minMainShare: 0.4,
  minMainSec: 1.5,
  // Speech without words is sent again only when it is less than this many dB under the speech with
  // words. Wider than dropDb: a second speaker of a dialogue can be that much quieter (the Japanese voice
  // of the mixed-language test video is 7.5-9.4 dB under the English one, and its skipped line must come back).
  resendDb: 12,
  // Whether the first cue of a chunk may be dropped. Off: it can be the quiet end of a sentence that
  // began in the chunk before, which looks the same as a voice that was talking before the main one.
  firstCue: false,
  frameSec: 0.02,
});

// The level of a stretch of speech is that of its louder frames (90% of them are quieter): pauses and
// soft word ends inside the stretch don't count.
const LEVEL_SHARE = 0.9;
const NO_LEVEL = -100;

function levelOf(energiesDb, from, to) {
  const a = Math.max(0, from);
  const b = Math.min(energiesDb.length, to);
  if (b <= a) return {level: NO_LEVEL, frames: 0};
  const sorted = Array.from(energiesDb.subarray(a, b)).sort((x, y) => x - y);
  return {level: sorted[Math.min(sorted.length - 1, Math.floor(LEVEL_SHARE * sorted.length))], frames: b - a};
}

/**
 * Level of the audio inside each cue.
 * @param {Array<{start: number, end: number}>} cues Times in seconds on the video timeline.
 * @param {Float32Array} energiesDb Frame energies of the chunk in dB.
 * @param {{chunkStart?: number, rate?: number, frameSec?: number}} [opts] chunkStart: video time of the chunk's
 *   first sample; rate: seconds of video per second of audio (live capture at another playback speed).
 * @return {Array<{level: number, frames: number}>} level: dB of the loud frames (90th percentile);
 *   frames: how many frames the cue covers (0 = outside the chunk, level -100).
 */
export function cueLevels(cues, energiesDb, {chunkStart = 0, rate = 1, frameSec = VoiceGateDefaults.frameSec} = {}) {
  return cues.map((cue) => levelOf(energiesDb,
      Math.floor((cue.start - chunkStart) / rate / frameSec), Math.ceil((cue.end - chunkStart) / rate / frameSec)));
}

/**
 * Whether a line ends a sentence (., !, ?, their full-width forms or an ellipsis, before any closing quote).
 * @param {string} text
 * @return {boolean}
 */
export function endsSentence(text) {
  return /[.!?。！？…‥]["'”’」』）)\]]*\s*$/u.test(String(text || ''));
}

// True when the energies stay at or below `belowDb` for `frames` frames in a row somewhere in [from, to).
function hasPause(energiesDb, from, to, belowDb, frames) {
  let run = 0;
  for (let f = Math.max(0, from); f < Math.min(energiesDb.length, to); f++) {
    run = energiesDb[f] <= belowDb ? run + 1 : 0;
    if (run >= frames) return true;
  }
  return false;
}

/**
 * Which cues are a quieter voice talking behind the main one.
 * A cue is one when it is 10 to 25 dB quieter than the loudest cue of the chunk, is a sentence of its
 * own (the cue before it ended one, and it does not run on into a louder cue), and no pause separates
 * it from louder speech next to it: a voice that keeps going when the main speaker stops, or talks
 * into the main speaker's next line. The first cue of a chunk is never dropped on its own.
 * @param {Array<{start: number, end: number, text: string}>} cues Cues of one chunk, timed by a model.
 * @param {Float32Array} energiesDb Frame energies of the chunk in dB (of the denoised copy when there is one).
 * @param {object} [opts] VoiceGateDefaults overrides, plus chunkStart and rate (see cueLevels).
 * @return {boolean[]} true = background voice, in the order of `cues`.
 */
export function findBackgroundVoices(cues, energiesDb, opts = {}) {
  const o = {...VoiceGateDefaults, ...opts};
  const chunkStart = o.chunkStart || 0;
  const rate = o.rate || 1;
  const result = cues.map(() => false);
  if (cues.length < 2 || !energiesDb?.length) return result;
  // Work in time order whatever order the cues came in.
  const order = cues.map((cue, i) => i).sort((a, b) => cues[a].start - cues[b].start);
  const sorted = order.map((i) => cues[i]);
  const levels = cueLevels(sorted, energiesDb, {chunkStart, rate, frameSec: o.frameSec});
  const top = Math.max(...levels.map((l) => (l.frames ? l.level : -Infinity)));
  const quiet = levels.map((l) => l.frames > 0 && l.level <= top - o.dropDb && l.level >= top - o.maxDropDb);
  if (!quiet.includes(true)) return result;
  const loud = levels.map((l) => l.frames > 0 && l.level > top - o.dropDb);
  let mainSec = 0;
  let allSec = 0;
  sorted.forEach((cue, i) => {
    const sec = Math.max(0, cue.end - cue.start) / rate;
    allSec += sec;
    if (loud[i]) mainSec += sec;
  });
  if (mainSec < o.minMainSec || mainSec < o.minMainShare * allSec) return result;

  const frame = (t) => Math.round((t - chunkStart) / rate / o.frameSec);
  const slack = Math.round(o.slackSec / o.frameSec);
  const pauseFrames = Math.max(1, Math.round(o.pauseSec / o.frameSec));
  // No pause between cue a and the cue after it, b, judged against the level of the quiet one.
  const joined = (a, b, quietLevel) => !hasPause(energiesDb, frame(sorted[a].end) - slack, frame(sorted[b].start) + slack, quietLevel - o.pauseDb, pauseFrames);
  // A sentence that runs on into the next cue is one voice: speech trails off, and the last words of a
  // line were up to 22 dB quieter than its start in testing. So a quiet cue is only looked at when the
  // cue before it ended a sentence, and it is only tied to a louder cue after it when it ends one itself.
  // The first cue of a chunk may be the end of a sentence begun in the chunk before: it is left alone
  // unless `firstCue` is set. A quiet cue that runs on into a louder one is the start of that sentence.
  const fresh = (i) => (i === 0 ? Boolean(o.firstCue) : endsSentence(sorted[i - 1].text));
  const runsOn = (i) => i + 1 < sorted.length && loud[i + 1] && !endsSentence(sorted[i].text);
  const drop = sorted.map(() => false);
  for (let i = 0; i < sorted.length; i++) {
    if (!quiet[i] || !fresh(i) || runsOn(i)) continue;
    if (i > 0 && loud[i - 1] && joined(i - 1, i, levels[i].level)) drop[i] = true;
    if (i + 1 < sorted.length && loud[i + 1] && endsSentence(sorted[i].text) && joined(i, i + 1, levels[i].level)) drop[i] = true;
  }
  // The same voice going on: quiet neighbours of a dropped cue at about its level.
  const near = (a, b) => Math.abs(levels[a].level - levels[b].level) <= o.chainDb;
  for (let i = 1; i < sorted.length; i++) if (quiet[i] && !drop[i] && drop[i - 1] && near(i, i - 1)) drop[i] = true;
  for (let i = sorted.length - 2; i >= 0; i--) if (quiet[i] && !drop[i] && drop[i + 1] && near(i, i + 1) && fresh(i + 1)) drop[i] = true;
  order.forEach((original, k) => {
    result[original] = drop[k];
  });
  return result;
}

/**
 * The cues without those of a background voice (see findBackgroundVoices).
 * @param {Array<{start: number, end: number, text: string}>} cues
 * @param {Float32Array} energiesDb
 * @param {object} [opts]
 * @return {Array<object>}
 */
export function dropBackgroundVoices(cues, energiesDb, opts = {}) {
  const drop = findBackgroundVoices(cues, energiesDb, opts);
  return drop.includes(true) ? cues.filter((cue, i) => !drop[i]) : cues;
}

/**
 * Stretches of speech without words that are loud enough to be the main voice. A stretch at least
 * `resendDb` quieter than the speech that did get words is a voice in the background: sent to the model
 * on its own it comes back as text, although both models had rightly left it out.
 * @param {Array<{start: number, end: number}>} stretches Seconds from the chunk start.
 * @param {Float32Array} energiesDb Frame energies of the chunk in dB.
 * @param {Array<{start: number, end: number}>} worded Spans that have words (the timing model's segments).
 * @param {object} [opts] VoiceGateDefaults overrides.
 * @return {Array<object>} the stretches to send again
 */
export function loudStretches(stretches, energiesDb, worded, opts = {}) {
  const o = {...VoiceGateDefaults, ...opts};
  if (!stretches.length || !energiesDb?.length) return stretches;
  const frames = [];
  for (const span of worded || []) {
    const to = Math.min(energiesDb.length, Math.ceil(span.end / o.frameSec));
    for (let f = Math.max(0, Math.floor(span.start / o.frameSec)); f < to; f++) frames.push(energiesDb[f]);
  }
  if (!frames.length) return stretches;
  frames.sort((x, y) => x - y);
  const main = frames[Math.min(frames.length - 1, Math.floor(LEVEL_SHARE * frames.length))];
  return stretches.filter((s) => {
    const own = levelOf(energiesDb, Math.floor(s.start / o.frameSec), Math.ceil(s.end / o.frameSec));
    return !own.frames || own.level > main - o.resendDb;
  });
}
