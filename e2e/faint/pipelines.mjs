// Subtitle pipelines for degrade-bench.mjs. A pipeline turns a clip (16 kHz mono PCM)
// into chunks and each chunk into the text the extension would show for it.
//   plan(pcm)        -> [{start, end, pcm, clean?, localMs?}]
//   run(chunk, ctx)  -> {text, cues?, promptText, sent, localMs, error?}   (cue times are seconds from the chunk start)
//   ctx.transcribe(pcm, {model, prompt, language}) is one (cached) API request;
//   ctx.model is the main model's id, ctx.timing says whether whisper-1 timing is on.
//
// TranscriptionEngine.mjs needs a browser, so its per-chunk steps are repeated here with
// the same building blocks (AudioChunker, CueBuilder, SpeechDenoiser). Keep the two in step:
// planNext() <-> planChunks(), process() + transcribeLeftOut() <-> engineChunk().

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {computeFrameEnergies, detectSpeech, findCutPoint, hasAudibleSound, isCleanAudio} from '../../chrome/player/transcription/AudioChunker.mjs';
import {buildCuesFromAlignedText, buildCuesFromSegments, buildCuesFromText, finalizeCues, findUncoveredSpeech, findUnheardSpans, isHallucination,
  isPromptEcho, snapCuesToSpeech, textOverlap, withoutSpans} from '../../chrome/player/transcription/CueBuilder.mjs';
import {dropBackgroundVoices, loudStretches} from '../../chrome/player/transcription/BackgroundVoices.mjs';
import {GtcrnModel} from '../../chrome/player/transcription/denoise/GtcrnModel.mjs';
import {createDenoiseModel} from '../../chrome/player/transcription/denoise/GtcrnWasm.mjs';
import {denoise, mixForModel} from '../../chrome/player/transcription/denoise/SpeechDenoiser.mjs';
import {SEAM_EDGE_SEC, findSeamGaps, repeatsNeighbour, writtenBeyondTiming} from '../../chrome/player/transcription/SeamGuard.mjs';
import {finishRestoration, limitPeak, planRestoration} from '../../chrome/player/transcription/restore/AudioRestorer.mjs';
import {modelSupportsTimestamps} from '../../chrome/player/transcription/TranscriptionProvider.mjs';
import {declip} from '../../chrome/player/transcription/restore/Declipper.mjs';
import {describeCut} from './cut-rules.mjs';
import {SR} from './dsp.mjs';

// Copied from TranscriptionEngine.mjs (not exported there).
const FIRST_CHUNK = {minSec: 2, targetSec: 3.5, maxSec: 6};
const NEXT_CHUNK = {minSec: 3, targetSec: 8, maxSec: 15};
const TIMING_MODEL = 'whisper-1';
const MAX_LEFT_OUT_PER_CHUNK = 2;
const LEFT_OUT_DUPLICATE_SHARE = 0.5;

let gtcrn = null;
/**
 * The denoiser model the extension's worker would use (WebAssembly SIMD, see denoise/GtcrnWasm.mjs).
 * FAINT_DENOISER=js in the environment forces the plain JavaScript network, for comparisons.
 * @return {{run: function}}
 */
export function model() {
  if (!gtcrn) {
    const read = (name) => {
      const bytes = fs.readFileSync(new URL(`../../chrome/player/transcription/denoise/${name}`, import.meta.url));
      return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    };
    const weights = read('gtcrn-dns3.weights');
    gtcrn = process.env.FAINT_DENOISER === 'js' ? GtcrnModel.fromBuffer(weights) : createDenoiseModel(weights, read('gtcrn-simd.wasm'));
  }
  return gtcrn;
}

/**
 * The denoiser, with its output kept on disk when DENOISE_CACHE names a directory: pipelines that only
 * differ after the denoiser then pay for it once (it is most of the benchmark's CPU time).
 * @param {Float32Array} slice Audio to denoise.
 * @return {Float32Array} Denoised copy.
 */
function denoiseCached(slice) {
  const dir = process.env.DENOISE_CACHE;
  if (!dir) return denoise(model(), slice);
  const bytes = Buffer.from(slice.buffer, slice.byteOffset, slice.byteLength);
  const key = crypto.createHash('sha1').update(bytes).digest('hex');
  const file = path.join(dir, key.slice(0, 2), key + '.f32');
  if (fs.existsSync(file)) {
    const b = fs.readFileSync(file);
    if (b.byteLength === slice.byteLength) return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
  }
  const out = denoise(model(), slice);
  fs.mkdirSync(path.dirname(file), {recursive: true});
  const tmp = `${file}.${process.pid}.tmp`;
  fs.writeFileSync(tmp, Buffer.from(out.buffer, out.byteOffset, out.byteLength));
  fs.renameSync(tmp, file);
  return out;
}

/**
 * Same planning as TranscriptionEngine.planNext for chunks ahead of the playhead.
 * @param {Float32Array} pcm Whole clip.
 * @param {{clean?: boolean|string, firstChunk?: boolean, startAt?: number, cut?: Function, restore?: object}} [opts]
 *   clean: denoise each read window and look for pauses in that; 'auto' = only windows that isCleanAudio rejects
 *   (the engine's rule). firstChunk: plan the first chunk as the engine does at the playhead (short, never denoised).
 *   startAt: start planning here (seconds), as after a seek. cut(raw, cleaned, range): another cut rule to try.
 *   restore: repair damaged windows for the main model (restore/AudioRestorer.mjs); {} = the engine's rule, or
 *   overrides: {declip: function|false, declipMix, comfortNoiseDb, narrowbandMaxHz, comfortMinSnrDb, clipMinRatio,
 *   process: function(window, plan)}.
 * @return {Array<{start: number, end: number, pcm: Float32Array, clean: ?Float32Array, reliable: boolean, localMs: number}>}
 *   reliable: the audio is clean, so its energy regions are speech and nothing else.
 *   seamBefore / seamAfter: the chunk starts / ends at a cut (not at the start or end of the clip);
 *   cutPauseSec: length of the pause the cut at its end sits in (0 = cut through sound).
 */
export function planChunks(pcm, {clean = false, firstChunk = false, startAt = 0, cut: cutRule = null, restore = null} = {}) {
  const duration = pcm.length / SR;
  const chunks = [];
  let t = startAt;
  while (t < duration - 0.05) {
    const policy = firstChunk && !chunks.length ? FIRST_CHUNK : NEXT_CHUNK;
    const readEnd = Math.min(duration, t + policy.maxSec + 0.5);
    const slice = pcm.subarray(Math.round(t * SR), Math.round(readEnd * SR));
    const available = slice.length / SR;
    const isFinal = readEnd >= duration - 0.05;
    const t0 = performance.now();
    const cleanAudio = isCleanAudio(slice, SR);
    const cleaned = policy === NEXT_CHUNK && clean && !(clean === 'auto' && cleanAudio) ? denoiseCached(slice) : null;
    let cut = available;
    let cutPauseSec = null;
    if (!(isFinal && available <= policy.maxSec)) {
      cut = cutRule ? cutRule(slice, cleaned, {...policy, isFinal}) : findCutPoint(cleaned || slice, SR, {...policy, isFinal});
      cutPauseSec = describeCut(cleaned || slice, SR, cut).pauseSec;
    }
    let localMs = performance.now() - t0;
    cut = Math.max(0.05, Math.min(cut, available));
    const n = Math.round(cut * SR);
    // Same as the engine: the read window is measured and repaired, then cut.
    let restored = null;
    let restoreMs = 0;
    let route = '';
    if (restore) {
      const t1 = performance.now();
      const plan = planRestoration(slice, SR, restore);
      if (restore.declip === false) plan.route.declip = false;
      if (restore.comfortNoise === false) plan.route.comfortNoise = false;
      const declipped = plan.route.declip ? (restore.declip || declip)(slice, plan.condition.clipLevel) : null;
      restored = restore.process ? restore.process(slice, plan, declipped) : finishRestoration(slice, plan, declipped, restore);
      restoreMs = performance.now() - t1;
      localMs += restoreMs;
      route = [plan.route.declip && 'declip', plan.route.comfortNoise && 'noise'].filter(Boolean).join('+');
    }
    chunks.push({start: t, end: t + cut, pcm: slice.subarray(0, n), clean: cleaned ? cleaned.subarray(0, n) : null,
      restored: restored ? restored.subarray(0, n) : null, route, restoreMs,
      reliable: cleanAudio, denoised: Boolean(cleaned), localMs, seamBefore: chunks.length > 0, seamAfter: cutPauseSec !== null, cutPauseSec});
    t += cut;
  }
  return chunks;
}

function cueText(cues) {
  return cues.map((c) => c.text.replace(/\n/g, ' ')).join(' ').trim();
}

/**
 * One chunk through the engine's steps: skip gate, main model (+ whisper-1 for timing),
 * left-out speech, cue building. Returns the text of the cues that would be shown.
 * @param {{pcm: Float32Array, clean: ?Float32Array, localMs: ?number}} chunk
 * @param {object} ctx See the top of this file.
 * @param {{mix?: number, uncovered?: boolean, seams?: boolean|object}} [opts] mix: share of the denoised signal sent to
 *   the main model (0 = raw); uncovered: also re-send speech that the timing model put no words on (clean audio);
 *   seams: the same next to a cut in audio with a background (SeamGuard.findSeamGaps; an object overrides its options,
 *   allEdges: treat the start and end of the clip as cuts too).
 * @return {Promise<object>}
 */
export async function engineChunk(chunk, ctx, {mix = 0, uncovered = false, seams = false, dump = false, voices = false} = {}) {
  const pcm = chunk.pcm;
  const duration = pcm.length / SR;
  const t0 = performance.now();
  // Raw-energy edges for lines a model timed; pauses from the denoised copy for lines placed by pauses alone.
  // The skip check stays on the raw audio.
  const regions = detectSpeech(pcm, SR);
  const pauses = chunk.clean ? detectSpeech(chunk.clean, SR) : regions;
  const audible = hasAudibleSound(pcm, SR);
  // What the main model hears: the repaired copy when there is one, blended with the denoised copy when there is one.
  const base = chunk.restored || pcm;
  const blended = chunk.clean && mix > 0 ? mixForModel(base, chunk.clean, mix) : base;
  const forModel = chunk.restored ? limitPeak(blended) : blended;
  const localMs = (chunk.localMs || 0) + performance.now() - t0;
  if (!audible) return {text: '', promptText: '', sent: false, localMs};

  const textOnlyModel = !modelSupportsTimestamps(ctx.model);
  const prompt = textOnlyModel ? '' : ctx.prompt;
  const timingPromise = textOnlyModel && ctx.timing ? ctx.transcribe(pcm, {model: TIMING_MODEL, language: ctx.language}) : null;
  let main = await ctx.transcribe(forModel, {prompt, language: ctx.language});
  if (isPromptEcho(main.text, prompt)) main = {...main, text: '', segments: null};

  const shape = (raw, edges = regions) => finalizeCues(snapCuesToSpeech([...raw].sort((a, b) => a.start - b.start), edges));
  let cues = null;
  const extra = [];
  const leftOutSpans = [];
  // Every stretch sent again on its own, for the benchmark's own reporting.
  const resent = [];
  let timingText = '';
  // Levels for telling a background voice from the main one: of the denoised copy when there is one.
  const levels = voices ? computeFrameEnergies(chunk.clean || pcm, SR) : null;
  if (main.segments?.length) {
    cues = shape(buildCuesFromSegments(main.segments, 0));
  } else if (timingPromise && main.text) {
    const timing = await timingPromise;
    timingText = timing?.text || '';
    if (timing?.segments?.length) {
      const aligned = buildCuesFromAlignedText(main.text, timing.segments, 0, {chunkDuration: duration});
      cues = aligned ? shape(aligned) : null;
      // Speech the timing model heard but the transcript left out is sent again on its own.
      const seamOpts = typeof seams === 'object' ? seams : {};
      const atSeams = seams && chunk.clean && !chunk.reliable ? findSeamGaps(timing.segments, pauses, chunk.clean, SR,
          {atStart: chunk.seamBefore || seamOpts.allEdges, atEnd: chunk.seamAfter || seamOpts.allEdges, ...seamOpts})
          .filter((g) => seamOpts.writtenCheck === false || !writtenBeyondTiming(main.text, timing.segments, g.start <= SEAM_EDGE_SEC)) : [];
      let nobody = uncovered && chunk.reliable ? findUncoveredSpeech(timing.segments, pauses) : atSeams;
      if (voices && uncovered && chunk.reliable) nobody = loudStretches(nobody, levels, timing.segments);
      const gaps = [...findUnheardSpans(main.text, timing.segments, pauses), ...nobody];
      for (const gap of gaps.slice(0, MAX_LEFT_OUT_PER_CHUNK)) {
        const from = Math.round(gap.start * SR);
        const to = Math.round(gap.end * SR);
        if (to - from < SR / 2) continue;
        const alone = await ctx.transcribe(forModel.subarray(from, to), {language: ctx.language});
        // At a seam the stretch can also repeat the end of the chunk before (ctx.prompt holds that chunk's text).
        const atSeam = atSeams.includes(gap);
        const repeats = atSeam && seamOpts.neighbourCheck !== false && gap.start <= SEAM_EDGE_SEC && repeatsNeighbour(alone.text, ctx.prompt || '', true);
        const kept = Boolean(alone.text) && textOverlap(alone.text, main.text) < LEFT_OUT_DUPLICATE_SHARE && !repeats;
        resent.push({start: gap.start, end: gap.end, text: alone.text || '', kept, seam: atSeam});
        if (!kept) continue;
        leftOutSpans.push({start: gap.start, end: gap.end});
        extra.push(...buildCuesFromText(alone.text, detectSpeech((chunk.clean || pcm).subarray(from, to), SR), gap.start, (to - from) / SR));
      }
    }
  }
  // Only lines a model timed can be told apart by level: spread lines sit at guessed times.
  const timed = Boolean(cues);
  if (!cues) {
    // Text-only timing: the lines are spread over the speech regions outside the left-out stretches.
    const own = withoutSpans(pauses, leftOutSpans);
    cues = shape(buildCuesFromText(main.text || '', own.length ? own : pauses, 0, duration), pauses);
  }
  if (extra.length) cues = shape([...cues, ...extra]);
  // Without a denoised copy the levels are only trusted in clean audio (as in the engine).
  if (voices && timed && (chunk.clean || chunk.reliable)) cues = dropBackgroundVoices(cues, levels);
  const timingAll = timingPromise ? await timingPromise : null;
  let note = [chunk.denoised && 'denoised', chunk.route].filter(Boolean).join(' ');
  if (dump) {
    // Everything a cue filter could look at, so filters can be tried offline (overlap-analysis.mjs).
    const ints = (a) => Array.from(a, (x) => Math.round(x)).join(',');
    note = JSON.stringify({
      start: chunk.start, denoised: Boolean(chunk.denoised), reliable: chunk.reliable,
      raw: ints(computeFrameEnergies(pcm, SR)), dn: chunk.clean ? ints(computeFrameEnergies(chunk.clean, SR)) : null,
      cues: cues.map((c) => ({s: Number(c.start.toFixed(2)), e: Number(c.end.toFixed(2)), t: c.text.replace(/\n/g, ' ')})),
      main: main.text || '', leftOut: leftOutSpans,
      words: (timingAll?.segments || []).flatMap((seg) => (seg.words || []).map((w) => [w.word, Number(w.start.toFixed(2)), Number(w.end.toFixed(2))])),
      segs: (timingAll?.segments || []).map((seg) => [Number(seg.start.toFixed(2)), Number(seg.end.toFixed(2)), seg.avg_logprob, seg.no_speech_prob, seg.text]),
    });
  }
  return {text: cueText(cues), cues, promptText: main.text || '', sent: true, localMs, error: main.error, note, resent, timingText};
}

// One request, text filters only. For quick comparisons of models or of audio processed elsewhere.
async function textOnly(chunk, ctx) {
  const t0 = performance.now();
  detectSpeech(chunk.pcm, SR);
  const audible = hasAudibleSound(chunk.pcm, SR);
  const localMs = performance.now() - t0;
  if (!audible) return {text: '', promptText: '', sent: false, localMs};
  const r = await ctx.transcribe(chunk.pcm, {prompt: ctx.prompt, language: ctx.language});
  const text = r.text && !isPromptEcho(r.text, ctx.prompt) && !isHallucination(r.text) ? r.text : '';
  return {text, promptText: text, sent: true, localMs, error: r.error};
}

export const PIPELINES = {
  'current': {
    about: 'pipeline v3: pauses and speech edges from raw energy, raw audio to the models',
    plan: (pcm) => planChunks(pcm),
    run: (chunk, ctx) => engineChunk(chunk, ctx),
  },
  'faint': {
    about: 'pipeline v6: v5 without the lines of a quieter voice behind the main one, and without re-sending quiet speech nobody put words on',
    plan: (pcm) => planChunks(pcm, {clean: 'auto'}),
    run: (chunk, ctx) => engineChunk(chunk, ctx, {mix: 0.5, uncovered: true, voices: true}),
  },
  'faint-v5': {
    about: 'pipeline v5: v4 where the audio is not clean, plus re-sending speech neither model put words on',
    plan: (pcm, opts) => planChunks(pcm, {clean: 'auto', ...opts}),
    run: (chunk, ctx) => engineChunk(chunk, ctx, {mix: 0.5, uncovered: true}),
  },
  'seams': {
    about: 'pipeline v6: v5 plus re-sending unwritten speech next to a cut when the denoised copy came out clean',
    plan: (pcm, opts) => planChunks(pcm, {clean: 'auto', ...opts}),
    run: (chunk, ctx) => engineChunk(chunk, ctx, {mix: 0.5, uncovered: true, seams: true}),
  },
  'seams-noguard': {
    about: 'v6 without the clean-copy check',
    plan: (pcm, opts) => planChunks(pcm, {clean: 'auto', ...opts}),
    run: (chunk, ctx) => engineChunk(chunk, ctx, {mix: 0.5, uncovered: true, seams: {cleanCopyOnly: false}}),
  },
  'seams-no-neighbour': {
    about: 'v6 without comparing a stretch sent again at a seam with the chunk before',
    plan: (pcm, opts) => planChunks(pcm, {clean: 'auto', ...opts}),
    run: (chunk, ctx) => engineChunk(chunk, ctx, {mix: 0.5, uncovered: true, seams: {neighbourCheck: false}}),
  },
  'seams-no-written': {
    about: 'v6 without skipping a seam stretch when the transcript already has a sentence there that the timing model lacks',
    plan: (pcm, opts) => planChunks(pcm, {clean: 'auto', ...opts}),
    run: (chunk, ctx) => engineChunk(chunk, ctx, {mix: 0.5, uncovered: true, seams: {writtenCheck: false}}),
  },
  'seams-whole': {
    about: 'v6 with unwritten speech sent again anywhere in the chunk (not only next to a cut) when the denoised copy came out clean',
    plan: (pcm, opts) => planChunks(pcm, {clean: 'auto', ...opts}),
    run: (chunk, ctx) => engineChunk(chunk, ctx, {mix: 0.5, uncovered: true, seams: {allEdges: true, edgeSec: Infinity}}),
  },
  'seams-alledges': {
    about: 'v6 with the start and end of every clip treated as cuts (worst case for single lines)',
    plan: (pcm, opts) => planChunks(pcm, {clean: 'auto', ...opts}),
    run: (chunk, ctx) => engineChunk(chunk, ctx, {mix: 0.5, uncovered: true, seams: {allEdges: true}}),
  },
  'seams-alledges-noguard': {
    about: 'v6 without the clean-copy check, clip edges treated as cuts',
    plan: (pcm, opts) => planChunks(pcm, {clean: 'auto', ...opts}),
    run: (chunk, ctx) => engineChunk(chunk, ctx, {mix: 0.5, uncovered: true, seams: {allEdges: true, cleanCopyOnly: false}}),
  },
  'restore': {
    about: 'pipeline v6: v5 + repair of damaged audio for the main model (declip clipped runs, comfort noise under very-low-bitrate audio)',
    plan: (pcm) => planChunks(pcm, {clean: 'auto', restore: {}}),
    run: (chunk, ctx) => engineChunk(chunk, ctx, {mix: 0.5, uncovered: true}),
  },
  'v6': {
    about: 'pipeline v6 as shipped: seam re-send (SeamGuard) + repair of damaged audio (restore/)',
    plan: (pcm, opts) => planChunks(pcm, {clean: 'auto', restore: {}, ...opts}),
    run: (chunk, ctx) => engineChunk(chunk, ctx, {mix: 0.5, uncovered: true, seams: true}),
  },
  'faint-dump': {
    about: 'pipeline v5 (same text as faint-v5), with frame energies, cues and whisper words of every chunk in the notes, for overlap-analysis.mjs',
    plan: (pcm) => planChunks(pcm, {clean: 'auto'}),
    run: (chunk, ctx) => engineChunk(chunk, ctx, {mix: 0.5, uncovered: true, dump: true}),
  },
  'faint-v4': {
    about: 'pipeline v4: every look-ahead chunk denoised for pauses, half-denoised audio to the main model',
    plan: (pcm) => planChunks(pcm, {clean: true}),
    run: (chunk, ctx) => engineChunk(chunk, ctx, {mix: 0.5}),
  },
  'faint-no-resend': {
    about: 'v5 without re-sending uncovered speech',
    plan: (pcm) => planChunks(pcm, {clean: 'auto'}),
    run: (chunk, ctx) => engineChunk(chunk, ctx, {mix: 0.5}),
  },
  'faint-cuts-only': {
    about: 'v4 without the blend: the denoised copy only decides pauses and speech edges',
    plan: (pcm) => planChunks(pcm, {clean: true}),
    run: (chunk, ctx) => engineChunk(chunk, ctx),
  },
  'faint-mix-only': {
    about: 'v4 without the denoised pauses: raw-energy cuts, half-denoised audio to the main model',
    plan: (pcm) => planChunks(pcm).map((c) => {
      const t0 = performance.now();
      const clean = denoise(model(), c.pcm);
      return {...c, clean, localMs: performance.now() - t0};
    }),
    run: (chunk, ctx) => engineChunk(chunk, ctx, {mix: 0.5}),
  },
  'text-only': {
    about: 'one request per chunk, text filters only (no timing model, no left-out pass)',
    plan: (pcm) => planChunks(pcm),
    run: textOnly,
  },
};
