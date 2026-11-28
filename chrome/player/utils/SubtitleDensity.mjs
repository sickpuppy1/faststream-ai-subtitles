// Speech density from subtitle text: how many spoken units (words, or CJK
// characters) fall in each slice of the video. Used to draw a
// "Most Replayed"-style graph above the seek bar.
// Pure functions only (no DOM), so this module also runs under node --test.

export const DENSITY_DEFAULTS = {bucketCount: 200, smoothRadius: 2, normalizePercentile: 0.95};

const BR_RE = /<br\s*\/?>/gi;
// HTML/WebVTT tags: <i>, <c.x>, <v Bob>, <00:01.000>. Removed without a space because
// karaoke timestamps and ASS {\k} tags can sit inside a word.
const TAG_RE = /<[^>]*>/g;
const ASS_TAG_RE = /\{[^}]*\}/g; // ASS override blocks: {\an8}, {\i1}
const ASS_BREAK_RE = /\\[Nnh]/g; // ASS line breaks / hard space
const ENTITY_RE = /&(#x[0-9a-f]+|#[0-9]+|[a-z][a-z0-9]*);/gi;
const NAMED_ENTITIES = {nbsp: ' ', amp: '&', lt: '<', gt: '>', quot: '"', apos: '\''};
const BRACKET_RE = /\[[^\]]*\]|\([^)]*\)|［[^］]*］|（[^）]*）/g; // [music] (laughs) ［音楽］ （笑）
const NOTE_SPAN_RE = /[♩♪♫♬][^♩♪♫♬]*[♩♪♫♬]/g; // ♪ sung lyrics ♪
const NOTE_RE = /[♩♪♫♬]/g;

// one unit per character: Han ideographs, kana, Hangul syllables
const CJK_CHAR_RE = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}가-힣]/gu;
// long-vowel marks and middle dots extend/separate a unit, they are not one
const CJK_ZERO_RE = /[ー・ｰ･]/g;
const HAS_WORD_CHAR_RE = /[\p{L}\p{N}]/u;

function decodeEntity(match, body) {
  const lower = body.toLowerCase();
  if (lower[0] === '#') {
    const code = lower[1] === 'x' ? parseInt(lower.slice(2), 16) : parseInt(lower.slice(1), 10);
    if (Number.isFinite(code) && code > 0 && code <= 0x10FFFF) {
      return String.fromCodePoint(code);
    }
    return ' ';
  }
  // unknown named entities (&eacute; etc.) are dropped so the word around them stays one word
  return Object.prototype.hasOwnProperty.call(NAMED_ENTITIES, lower) ? NAMED_ENTITIES[lower] : '';
}

function bucketCountOf(value) {
  const n = Math.floor(Number(value));
  return Number.isFinite(n) ? Math.max(1, n) : DENSITY_DEFAULTS.bucketCount;
}

function isValidDuration(duration) {
  return typeof duration === 'number' && Number.isFinite(duration) && duration > 0;
}

/**
 * Removes markup and non-speech annotations from cue text.
 * Strips HTML/WebVTT tags, ASS override tags, HTML entities, [bracketed] and
 * (parenthesized) annotations, and music notes (including lyrics between notes).
 * @param {string} text - Raw cue text.
 * @return {string} Cleaned text with whitespace collapsed.
 */
export function cleanCueText(text) {
  if (typeof text !== 'string' || !text) return '';
  return text
      .replace(BR_RE, ' ')
      .replace(TAG_RE, '')
      .replace(ASS_TAG_RE, '')
      .replace(ASS_BREAK_RE, ' ')
      .replace(ENTITY_RE, decodeEntity)
      .replace(BRACKET_RE, ' ')
      .replace(NOTE_SPAN_RE, ' ')
      .replace(NOTE_RE, ' ')
      .replace(/\s+/g, ' ')
      .trim();
}

/**
 * Counts spoken units in cue text (cleans it first).
 * Each whitespace-separated word counts 1; each CJK ideograph, kana or Hangul
 * syllable counts 1. Tokens with no letter or digit count 0.
 * @param {string} text - Raw cue text.
 * @return {number} Number of spoken units.
 */
export function countSpokenUnits(text) {
  const cleaned = cleanCueText(text);
  if (!cleaned) return 0;
  let units = 0;
  const rest = cleaned.replace(CJK_CHAR_RE, () => {
    units++;
    return ' ';
  }).replace(CJK_ZERO_RE, ' ');
  for (const token of rest.split(/\s+/)) {
    if (HAS_WORD_CHAR_RE.test(token)) units++;
  }
  return units;
}

/**
 * Spoken units per second for each time bucket of one track.
 * Bucket i covers [i*duration/bucketCount, (i+1)*duration/bucketCount).
 * A cue's units are spread evenly over its time range clamped to [0, duration].
 * @param {Array} cues - Cues with startTime, endTime (seconds) and text.
 * @param {number} duration - Video duration in seconds.
 * @param {number} bucketCount - Number of buckets.
 * @return {Float64Array} Units per second, one value per bucket.
 */
export function trackDensity(cues, duration, bucketCount) {
  const n = bucketCountOf(bucketCount);
  const out = new Float64Array(n);
  if (!isValidDuration(duration) || !cues || !cues.length) return out;
  const bucketLen = duration / n;
  const edge = (i) => i * duration / n;

  for (const cue of cues) {
    if (!cue) continue;
    const start = Number(cue.startTime);
    let end = Number(cue.endTime);
    if (Number.isNaN(start)) continue;
    if (Number.isNaN(end)) end = start;
    const units = countSpokenUnits(cue.text);
    if (units === 0) continue;

    if (end <= start) {
      // zero-length cue: everything goes to the bucket containing startTime
      if (start < 0 || start > duration) continue;
      out[Math.min(n - 1, Math.floor(start / bucketLen))] += units;
      continue;
    }

    if (end <= 0 || start >= duration) continue; // fully outside the video
    const s = Math.max(0, start);
    const e = Math.min(duration, end);
    const rate = units / (e - s);
    const first = Math.min(n - 1, Math.floor(s / bucketLen));
    const last = Math.min(n - 1, Math.ceil(e / bucketLen) - 1);
    for (let i = first; i <= last; i++) {
      const overlap = Math.min(e, edge(i + 1)) - Math.max(s, edge(i));
      if (overlap > 0) out[i] += rate * overlap;
    }
  }

  for (let i = 0; i < n; i++) out[i] /= bucketLen;
  return out;
}

/**
 * Centered moving average. Window is 2*radius+1; edge buckets average only the
 * neighbours that exist.
 * @param {ArrayLike<number>} values - Input values.
 * @param {number} radius - Neighbours on each side. 0 or less returns a copy.
 * @return {Float64Array} Smoothed values.
 */
export function smooth(values, radius) {
  const src = Float64Array.from(values || []);
  const r = Math.floor(Number(radius));
  if (!(r > 0)) return src;
  const n = src.length;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const from = Math.max(0, i - r);
    const to = Math.min(n - 1, i + r);
    let sum = 0;
    for (let j = from; j <= to; j++) sum += src[j];
    out[i] = sum / (to - from + 1);
  }
  return out;
}

/**
 * Scales values to [0, 1] by dividing by a percentile of the non-zero values
 * (nearest-rank), then clamping. Using only non-zero values lets a sparse track
 * (e.g. a live track with a few cues) still reach full height.
 * @param {ArrayLike<number>} values - Non-negative input values.
 * @param {number} percentile - Percentile in [0, 1], e.g. 0.95.
 * @return {Float64Array} Normalized values in [0, 1]. All zeros if input has no positive value.
 */
export function normalize(values, percentile) {
  const src = Float64Array.from(values || []);
  const out = new Float64Array(src.length);
  const positive = [];
  for (const v of src) {
    if (v > 0 && Number.isFinite(v)) positive.push(v);
  }
  if (!positive.length) return out;
  positive.sort((a, b) => a - b);
  let p = Number(percentile);
  if (!Number.isFinite(p)) p = DENSITY_DEFAULTS.normalizePercentile;
  p = Math.min(1, Math.max(0, p));
  const rank = Math.min(positive.length - 1, Math.max(0, Math.ceil(p * positive.length) - 1));
  const ref = positive[rank];
  for (let i = 0; i < src.length; i++) {
    const v = src[i];
    if (v > 0) out[i] = Math.min(1, v / ref); // also maps +Infinity to 1, NaN stays 0
  }
  return out;
}

/**
 * Speech density for the whole video from one or more subtitle tracks.
 * Each track: trackDensity, then smooth, then normalize. Tracks are combined by
 * per-bucket max, so a bucket shows speech if any track has it.
 * @param {Array} tracks - Objects with a cues array ({startTime, endTime, text}).
 * @param {number} duration - Video duration in seconds.
 * @param {Object} [opts] - Overrides for DENSITY_DEFAULTS.
 * @return {Float64Array} One value in [0, 1] per bucket. All zeros if duration is invalid or there are no cues.
 */
export function computeSpeechDensity(tracks, duration, opts = {}) {
  const o = {...DENSITY_DEFAULTS};
  for (const key of Object.keys(opts || {})) {
    if (opts[key] !== undefined) o[key] = opts[key];
  }
  const n = bucketCountOf(o.bucketCount);
  const out = new Float64Array(n);
  if (!isValidDuration(duration) || !Array.isArray(tracks)) return out;

  for (const track of tracks) {
    if (!track || !track.cues || !track.cues.length) continue;
    const raw = trackDensity(track.cues, duration, n);
    const values = normalize(smooth(raw, o.smoothRadius), o.normalizePercentile);
    for (let i = 0; i < n; i++) {
      if (values[i] > out[i]) out[i] = values[i];
    }
  }
  return out;
}

function round2(v) {
  const r = Math.round(v * 100) / 100;
  return r === 0 ? 0 : r; // avoids "-0"
}

function pt(x, y) {
  return `${round2(x)},${round2(y)}`;
}

/**
 * Closed, filled SVG area path for the density graph.
 * Goes from the bottom-left corner through one point per value
 * (x = (i+0.5)/n*width, y = height - v*height) using a Catmull-Rom curve drawn
 * as cubic Beziers, then to the right edge and back down to the bottom-right.
 * Control points are clamped to [0, height] so the curve never leaves the box.
 * @param {ArrayLike<number>} values - Values in [0, 1] (out-of-range values are clamped).
 * @param {number} width - SVG width.
 * @param {number} height - SVG height.
 * @return {string} SVG path data, or '' when there are no values.
 */
export function densityToSvgPath(values, width, height) {
  const n = values ? values.length : 0;
  if (!n) return '';
  if (!(Number.isFinite(width) && width > 0 && Number.isFinite(height) && height > 0)) return '';

  const clampY = (y) => Math.min(height, Math.max(0, y));
  const xs = new Array(n);
  const ys = new Array(n);
  for (let i = 0; i < n; i++) {
    const v = Number(values[i]);
    const val = Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : 0;
    xs[i] = (i + 0.5) / n * width;
    ys[i] = height - val * height;
  }

  const parts = [`M${pt(0, height)}`, `L${pt(0, ys[0])}`, `L${pt(xs[0], ys[0])}`];
  for (let i = 0; i < n - 1; i++) {
    // Catmull-Rom (tension 0.5) to Bezier; endpoints reuse themselves as missing neighbours
    const p = Math.max(0, i - 1);
    const q = Math.min(n - 1, i + 2);
    const c1x = xs[i] + (xs[i + 1] - xs[p]) / 6;
    const c1y = clampY(ys[i] + (ys[i + 1] - ys[p]) / 6);
    const c2x = xs[i + 1] - (xs[q] - xs[i]) / 6;
    const c2y = clampY(ys[i + 1] - (ys[q] - ys[i]) / 6);
    parts.push(`C${pt(c1x, c1y)} ${pt(c2x, c2y)} ${pt(xs[i + 1], ys[i + 1])}`);
  }
  parts.push(`L${pt(width, ys[n - 1])}`, `L${pt(width, height)}`, 'Z');
  return parts.join(' ');
}
