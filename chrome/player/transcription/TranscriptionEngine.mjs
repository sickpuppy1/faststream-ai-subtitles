import {EventEmitter} from '../modules/eventemitter.mjs';
import {Localize} from '../modules/Localize.mjs';
import {SubtitleTrack} from '../SubtitleTrack.mjs';
import {AlertPolyfill} from '../utils/AlertPolyfill.mjs';
import {Utils} from '../utils/Utils.mjs';
import {TARGET_SAMPLE_RATE} from './AudioDecoder.mjs';
import {computeFrameEnergies, detectSpeech, findCutPoint, hasAudibleSound, isCleanAudio} from './AudioChunker.mjs';
import {buildCuesFromAlignedText, buildCuesFromSegments, buildCuesFromText, finalizeCues, findUncoveredSpeech, findUnheardSpans, isAlreadyInLanguage, isCJK, isPromptEcho, mergeSeam, snapCuesToSpeech, textOverlap, withoutSpans, wrapText} from './CueBuilder.mjs';
import {dropBackgroundVoices, loudStretches} from './BackgroundVoices.mjs';
import {DenoiseClient} from './denoise/DenoiseClient.mjs';
import {mixForModel} from './denoise/SpeechDenoiser.mjs';
import {limitPeak} from './restore/AudioRestorer.mjs';
import {RestoreClient} from './restore/RestoreClient.mjs';
import {FragmentAudioSource} from './FragmentAudioSource.mjs';
import {LiveAudioTap} from './LiveAudioTap.mjs';
import {SEAM_EDGE_SEC, findSeamGaps, repeatsNeighbour, writtenBeyondTiming} from './SeamGuard.mjs';
import {TranscriptCache} from './TranscriptCache.mjs';
import {LANGUAGE_NAME_TO_CODE, ProviderError, TranscriptionProvider} from './TranscriptionProvider.mjs';
import {encodeWav} from './WavEncoder.mjs';

// The chunk at the playhead is kept short so the first subtitle arrives fast;
// chunks further ahead are longer, which gives the model more context.
const FIRST_CHUNK = {minSec: 2, targetSec: 3.5, maxSec: 6};
const NEXT_CHUNK = {minSec: 3, targetSec: 8, maxSec: 15};
// Start this far before the playhead after a seek so the first word isn't cut.
const SEEK_BACKOFF_SEC = 1.0;
const MAX_ATTEMPTS = 3;
const RETRY_DELAY_MS = 3000;
// When the fragment path can't produce audio this many times in a row, fall back to live capture.
const UNAVAILABLE_LIMIT = 3;
// Short grace period for subtitles that come with the page/source before AI ones start.
const AUTO_START_DELAY_MS = 300;
// In live mode cues arrive after their time; keep each one on screen at least this long.
const LIVE_MIN_DISPLAY_SEC = 2.5;
// Longest playback start is held back waiting for the first line (see waitUntilReady).
const START_GATE_MAX_MS = 2500;
// Text-only models get timing from a second, timestamped model (see buildCuesFromAlignedText).
const TIMING_MODEL = 'whisper-1';
// Part of the cache key. Bump when a change would give different results for the same audio
// (gate, chunking, filters, translation), so results saved by older code are ignored instead of replayed.
// 3: translated chunks saved by v2 can hold re-translated context lines instead of the chunk's own lines.
// 4: look-ahead chunks are cut on a denoised copy and the model hears a half-denoised blend (see README, "Faint and noisy speech").
// 5: clean audio skips the denoiser; speech that neither model put words on is sent again on its own.
// 6: the same next to a chunk cut in audio with a background (see SeamGuard.mjs and README, "Chunk seams");
//    clipped chunks and chunks full of codec holes are repaired for the main model (see README, "Damaged audio").
//    With the "hide quieter background voices" option on, lines of a quieter voice behind the main one are
//    left out (README, "Other voices"); the cache key then also gets 'bgv'.
const PIPELINE_VERSION = 6;
// Providers that serve TIMING_MODEL next to a text-only model (checked live 2026-11-15 for experientiallabs)
const PRECISE_TIMING_PROVIDERS = new Set(['openai', 'experientiallabs']);
// For the chunk at the playhead, don't hold the line back more than this waiting for timing.
const URGENT_TIMING_WAIT_MS = 150;
// Left-out speech (see transcribeLeftOut): at most this many extra requests per chunk, and a result
// whose trigrams are at least this share already in the transcript is a duplicate, not added.
const MAX_LEFT_OUT_PER_CHUNK = 2;
const LEFT_OUT_DUPLICATE_SHARE = 0.5;

const CODE_TO_LANGUAGE_NAME = Object.fromEntries(
    Object.entries(LANGUAGE_NAME_TO_CODE).map(([name, code]) => [code, name[0].toUpperCase() + name.slice(1)]),
);

function hashString(str) {
  // FNV-1a, enough to key a local cache.
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16);
}

/**
 * Generates subtitles with a speech-to-text API, ahead of the playhead when the
 * audio is already downloaded, or live from the audio graph otherwise.
 */
export class TranscriptionEngine extends EventEmitter {
  constructor(client) {
    super();
    this.client = client;
    this.settings = {};
    this.cache = new TranscriptCache();
    this.denoiser = new DenoiseClient();
    this.restorer = new RestoreClient();
    this.enabled = false;
    this.resumeOnNextSource = false;
    this.client.on('tick', () => this.schedulePump());
    this.resetState();
  }

  resetState() {
    this.spans = [];
    this.inFlight = 0;
    this.track = null;
    this.source = null;
    this.liveTap = null;
    this.mode = null;
    this.unavailableCount = 0;
    this.failures = new Map();
    this.sourceLines = [];
    this.pumpTimer = null;
    this.pumping = false;
    this.pumpAgain = false;
    this.status = 'idle';
    this.errorShown = false;
  }

  get subtitlesManager() {
    return this.client.interfaceController.subtitlesManager;
  }

  setSettings(settings) {
    const changed = JSON.stringify(settings || {}) !== JSON.stringify(this.settings);
    this.settings = {...(settings || {})};
    if (changed && this.enabled) {
      // Provider/model/language changes invalidate what's in flight.
      this.stop();
      this.start();
    }
  }

  isEnabled() {
    return this.enabled;
  }

  toggle() {
    if (this.enabled) {
      this.stop();
    } else {
      this.start();
    }
  }

  emitState(status, message) {
    this.status = status;
    this.emit('state', {enabled: this.enabled, status, message});
  }

  get lookahead() {
    const value = this.settings.lookaheadSeconds || 120;
    return Math.min(value, this.client.state?.bufferAhead || value);
  }

  get concurrency() {
    return Math.max(1, Math.min(6, this.settings.concurrency || 3));
  }

  get settingsKey() {
    const s = this.settings;
    return [s.provider || 'openai', s.model || '', s.language || '', s.translateTo || '', 'p' + PIPELINE_VERSION, ...(this.denoiseOn ? [] : ['raw']),
      ...(this.hideBackgroundVoicesOn ? ['bgv'] : [])].join('|');
  }

  /** The "hide quieter background voices" option (BackgroundVoices.mjs); off unless switched on. */
  get hideBackgroundVoicesOn() {
    return this.settings.hideBackgroundVoices === true;
  }

  /** The "clean up noisy audio" option; on unless switched off. */
  get denoiseOn() {
    return this.settings.denoise !== false;
  }

  get mediaKey() {
    const url = this.client.source?.url || '';
    let base = url;
    try {
      const u = new URL(url);
      base = u.origin + u.pathname;
    } catch (e) {
      // Not a URL (e.g. a local file); use it as is.
    }
    return hashString(base + '|' + Math.round(this.client.duration || 0));
  }

  async start() {
    if (this.enabled || this.starting || !this.client.player) return;
    this.starting = true;
    try {
      await this.startInner();
    } finally {
      this.starting = false;
    }
  }

  async startInner() {
    const apiKey = (await Utils.getConfig('aiSubtitlesApiKey')) || '';
    if (!apiKey && (this.settings.provider || 'openai') !== 'custom') {
      this.emitState('error', Localize.getMessage('player_aisubs_nokey'));
      return;
    }
    this.provider = TranscriptionProvider.fromSettings(this.settings, apiKey);
    this.timingProvider = null;
    if (!this.provider.supportsTimestamps && this.settings.preciseTiming !== false && PRECISE_TIMING_PROVIDERS.has(this.settings.provider || 'openai')) {
      this.timingProvider = TranscriptionProvider.fromSettings({...this.settings, model: TIMING_MODEL}, apiKey);
    }
    this.enabled = true;
    this.errorShown = false;
    this.ensureTrack();
    this.emitState('working');

    await this.loadCache();
    if (FragmentAudioSource.isSupported(this.client)) {
      this.mode = 'fragments';
      this.source = new FragmentAudioSource(this.client);
      if (this.denoiseOn) this.denoiser.warmUp();
    } else {
      await this.startLive();
    }
    this.schedulePump();
  }

  stop() {
    this.enabled = false;
    for (const span of this.spans) {
      if (span.state === 'pending') {
        span.cancelled = true;
        span.controller?.abort();
      }
    }
    // Keep finished spans so re-enabling doesn't redo (or re-bill) them.
    this.spans = this.spans.filter((s) => s.state === 'done');
    if (this.liveTap) {
      this.liveTap.stop();
      this.liveTap = null;
    }
    clearTimeout(this.pumpTimer);
    this.emitState('idle');
  }

  /** Called before the player switches to a new source. */
  reset() {
    this.resumeOnNextSource = this.enabled;
    this.stop();
    clearTimeout(this.autoStartTimer);
    this.source?.destroy();
    this.resetState();
  }

  /** Called once a new source is playing-ready. */
  onSourceReady() {
    clearTimeout(this.autoStartTimer);
    this.autoStartPending = false;
    if (this.resumeOnNextSource) {
      this.resumeOnNextSource = false;
      this.start();
      return;
    }
    if (this.settings.autoGenerate) {
      // Give page-provided and auto-loaded subtitles a moment to show up first.
      this.autoStartPending = true;
      this.autoStartTimer = setTimeout(() => {
        this.autoStartPending = false;
        if (!this.enabled && this.subtitlesManager.tracks.length === 0) {
          this.start();
        }
      }, AUTO_START_DELAY_MS);
    }
  }

  /**
   * Resolves when the audio around `time` has been transcribed, or after
   * START_GATE_MAX_MS. Awaited by play() so playback starts with its first
   * line already on screen instead of about a second late.
   * @param {number} time
   * @return {Promise<void>}
   */
  waitUntilReady(time) {
    if (this.settings.waitForFirstLine === false) return Promise.resolve();
    const deadline = Date.now() + START_GATE_MAX_MS;
    const ready = () => {
      if (this.autoStartPending || this.starting) return false;
      if (!this.enabled || this.mode !== 'fragments') return true;
      // The span holding the playhead, and the one right after it (the first line may start a bit later).
      const here = this.findSpanAt(time);
      if (!here || here.state === 'pending') return false;
      const next = this.findSpanAt(here.end + 0.01);
      return !next ? here.end >= Math.min(time + 2, this.client.duration - 0.1) : next.state !== 'pending' || next.start > time + 2;
    };
    return new Promise((resolve) => {
      const check = () => {
        if (ready() || Date.now() >= deadline) resolve();
        else setTimeout(check, 50);
      };
      check();
    });
  }

  onFragmentUpdate() {
    if (this.mode === 'fragments') this.schedulePump(50);
  }

  onSeek() {
    if (!this.enabled) return;
    const now = this.client.currentTime;
    const horizon = now + this.lookahead;
    // Work far from the new position is wasted; free the slots for the playhead.
    this.spans = this.spans.filter((span) => {
      if (span.state === 'pending' && (span.end < now - 2 || span.start > horizon)) {
        span.cancelled = true;
        span.controller?.abort();
        return false;
      }
      return true;
    });
    this.liveTap?.flush(false);
    this.schedulePump(0);
  }

  ensureTrack() {
    if (this.track && this.subtitlesManager.tracks.includes(this.track)) {
      this.subtitlesManager.activateTrack(this.track);
      return;
    }
    let label = Localize.getMessage('player_aisubs_tracklabel');
    if (this.settings.translateTo) label += ` (${this.settings.translateTo})`;
    const track = new SubtitleTrack(label, this.settings.translateTo || this.settings.language || null);
    track.kind = 'ai';
    track.isLive = true;
    this.track = this.subtitlesManager.addTrack(track);
    this.subtitlesManager.activateTrack(this.track);
  }

  async loadCache() {
    const chunks = await this.cache.getChunks(this.mediaKey, this.settingsKey);
    if (!chunks?.length) return;
    const cues = [];
    for (const chunk of chunks) {
      if (this.findSpanAt(chunk.start + 0.01)) continue;
      this.insertSpan({start: chunk.start, end: chunk.end, state: 'done', text: chunk.text || ''});
      for (const c of chunk.cues || []) cues.push(SubtitleTrack.makeCue(c.start, c.end, c.text));
    }
    if (cues.length) {
      this.track.appendCues(cues);
      this.subtitlesManager.refreshTrack(this.track);
    }
  }

  async startLive() {
    this.mode = 'live';
    this.liveTap = new LiveAudioTap(this.client, (chunk) => this.onLiveChunk(chunk));
    try {
      await this.liveTap.start();
      AlertPolyfill.toast('info', Localize.getMessage('player_aisubs_livecapture'));
    } catch (e) {
      console.error('[AI subtitles] live capture failed', e);
      this.fail(e.message);
    }
  }

  onLiveChunk(chunk) {
    if (!this.enabled) return;
    const span = {start: chunk.start, end: chunk.end, audioStart: chunk.start, rate: chunk.rate, state: 'pending', pcm: chunk.pcm};
    this.insertSpan(span);
    this.dispatch(span);
  }

  // ---- span bookkeeping (covered = done or in flight) ----

  insertSpan(span) {
    const i = this.spans.findIndex((s) => s.start > span.start);
    if (i === -1) this.spans.push(span);
    else this.spans.splice(i, 0, span);
  }

  removeSpan(span) {
    const i = this.spans.indexOf(span);
    if (i !== -1) this.spans.splice(i, 1);
  }

  findSpanAt(t) {
    return this.spans.find((s) => s.start <= t && t < s.end) || null;
  }

  firstUncovered(t) {
    let span = this.findSpanAt(t);
    while (span) {
      t = span.end;
      span = this.findSpanAt(t);
    }
    return t;
  }

  nextSpanStart(t) {
    let next = Infinity;
    for (const s of this.spans) {
      if (s.start > t && s.start < next) next = s.start;
    }
    return next;
  }

  // ---- scheduling ----

  schedulePump(delay = 100) {
    if (!this.enabled || this.mode !== 'fragments') return;
    clearTimeout(this.pumpTimer);
    this.pumpTimer = setTimeout(() => this.pump(), delay);
  }

  async pump() {
    if (!this.enabled || this.mode !== 'fragments') return;
    if (this.pumping) {
      this.pumpAgain = true;
      return;
    }
    this.pumping = true;
    try {
      do {
        this.pumpAgain = false;
        while (this.enabled && this.inFlight < this.concurrency) {
          const span = await this.planNext();
          if (!span) break;
          this.dispatch(span);
        }
      } while (this.pumpAgain && this.enabled);
    } catch (e) {
      console.error('[AI subtitles] planning failed', e);
    } finally {
      this.pumping = false;
    }
    this.updateStatus();
  }

  async planNext() {
    const duration = this.client.duration;
    if (!duration || !isFinite(duration)) return null;
    const now = this.client.currentTime;
    const horizon = Math.min(duration, now + this.lookahead);

    const t = this.firstUncovered(Math.max(0, now - SEEK_BACKOFF_SEC));
    if (t >= horizon - 0.05) return null;

    const policy = t <= now + 1 ? FIRST_CHUNK : NEXT_CHUNK;
    const nextStart = this.nextSpanStart(t);
    const readEnd = Math.min(duration, t + policy.maxSec + 0.5, nextStart);
    const result = await this.source.read(t, readEnd);
    if (!this.enabled) return null;

    if (result.status === 'unavailable') {
      if (++this.unavailableCount >= UNAVAILABLE_LIMIT) {
        console.warn('[AI subtitles] fragment audio unavailable, switching to live capture');
        this.source = null;
        await this.startLive();
      }
      return null;
    }
    if (result.status !== 'ok') return null; // still downloading; FRAGMENT_UPDATE will wake us
    this.unavailableCount = 0;

    // Chunks ahead of the playhead get a denoised copy: under music or noise, pauses only show up in it.
    // Clean audio shows its pauses as it is and skips the denoiser. The chunk at the playhead goes out
    // as it is, so its line isn't held back (null = no copy, use raw).
    const cleanAudio = isCleanAudio(result.pcm, TARGET_SAMPLE_RATE);
    // Damaged audio (flat-topped by clipping, or full of holes left by a very-low-bitrate codec) is repaired
    // for the main model, under the same rule and switch (null = nothing to repair, the usual case).
    const ahead = policy === NEXT_CHUNK && this.denoiseOn;
    const [clean, restored] = await Promise.all([
      ahead && !cleanAudio ? this.denoiser.clean(result.pcm) : null,
      ahead ? this.restorer.restore(result.pcm, TARGET_SAMPLE_RATE) : null,
    ]);
    if (!this.enabled) return null;

    const available = result.end - result.start;
    const isFinal = readEnd >= duration - 0.05 || readEnd === nextStart;
    let cut = available;
    if (!(isFinal && available <= policy.maxSec)) {
      cut = findCutPoint(clean || result.pcm, TARGET_SAMPLE_RATE, {...policy, isFinal});
    }
    cut = Math.max(0.05, Math.min(cut, available));

    // Coverage starts at t even if decoded audio starts a hair later, so no gap is re-planned forever.
    const span = {
      start: t,
      end: result.start + cut,
      audioStart: result.start,
      state: 'pending',
      pcm: result.pcm.subarray(0, Math.round(cut * TARGET_SAMPLE_RATE)),
      clean: clean ? clean.subarray(0, Math.round(cut * TARGET_SAMPLE_RATE)) : null,
      restored: restored ? restored.subarray(0, Math.round(cut * TARGET_SAMPLE_RATE)) : null,
      // Whether energy regions of this chunk are speech and nothing else (see findUncoveredSpeech).
      // Not true of a denoised copy: other voices behind the speaker stay in it.
      speechRegionsReliable: cleanAudio,
      // Whether the chunk starts / ends at a cut between chunks, where a line can be split (see SeamGuard).
      seamBefore: this.spans.some((s) => Math.abs(s.end - t) < 0.01),
      seamAfter: result.start + cut < duration - 0.05,
    };
    const key = span.start.toFixed(1);
    if ((this.failures.get(key) || 0) >= MAX_ATTEMPTS) {
      span.state = 'failed';
      span.pcm = null;
      span.clean = null;
      span.restored = null;
    }
    this.insertSpan(span);
    return span.state === 'pending' ? span : this.planNext();
  }

  dispatch(span) {
    this.inFlight++;
    this.updateStatus();
    this.process(span).finally(() => {
      this.inFlight--;
      this.updateStatus();
      this.schedulePump(0);
    });
  }

  updateStatus() {
    if (!this.enabled) return;
    const status = this.inFlight > 0 ? 'working' : 'idle';
    if (status !== this.status) this.emitState(status);
  }

  promptFor(start) {
    // Previous chunk's text keeps names and spelling consistent across chunks. Whisper models only: with
    // gpt-4o-mini-transcribe it made a mixed-language chunk lose one language far more often
    // (15 vs 4 of 380 lines in testing) and was echoed back as speech on music.
    if (!this.provider.supportsTimestamps) return '';
    const prev = this.spans.find((s) => s.state === 'done' && Math.abs(s.end - start) < 0.1 && s.text);
    return prev ? prev.text : '';
  }

  async process(span) {
    const pcm = span.pcm;
    span.pcm = null;
    // Denoised copy (look-ahead chunks only).
    const clean = span.clean || null;
    span.clean = null;
    // Repaired copy for the main model (look-ahead chunks with clipping or codec holes only).
    const restored = span.restored || null;
    span.restored = null;
    const pcmDuration = pcm.length / TARGET_SAMPLE_RATE;
    // Regions are only used for timing. The skip check is looser so whispers under music still get sent.
    const regions = detectSpeech(pcm, TARGET_SAMPLE_RATE);
    // Pauses as the denoised copy shows them, for lines that get their place from pauses alone (text-only
    // timing, left-out speech): under music the raw energy has none. Lines timed by a model still snap to
    // the raw-energy edges, which were a little more exact on clean audio (start error 0.13 vs 0.14 s).
    const pauses = clean ? detectSpeech(clean, TARGET_SAMPLE_RATE) : regions;
    if (!hasAudibleSound(pcm, TARGET_SAMPLE_RATE)) {
      // Not cached: re-checking is free (local decode), and a cached skip would outlive a gate fix.
      span.state = 'done';
      span.text = '';
      console.debug(`[AI subtitles] ${span.start.toFixed(1)}-${span.end.toFixed(1)} s skipped: near-silence, loudest frame ${loudestDb(pcm).toFixed(0)} dBFS`);
      return;
    }

    const controller = new AbortController();
    span.controller = controller;
    try {
      const wav = encodeWav(pcm, TARGET_SAMPLE_RATE);
      // The main model hears half denoised, half original (fully denoised audio made it worse); whisper-1 gained
      // nothing from the blend in testing, so the timing request keeps the original.
      // A repaired copy (restore/) takes the place of the original in what the main model hears.
      // Rebuilt peaks stand above the old rail, so the copy is turned down to fit a WAV file (limitPeak).
      const base = restored || pcm;
      const blended = clean ? mixForModel(base, clean) : base;
      const heard = restored ? limitPeak(blended) : blended;
      const language = this.settings.language || '';
      const timingPromise = this.timingProvider ?
        this.timingProvider.transcribe(wav, {language, signal: controller.signal}).catch((e) => {
          if (e.name !== 'AbortError') console.warn('[AI subtitles] timing request failed', e);
          return null;
        }) :
        Promise.resolve(null);
      const prompt = this.promptFor(span.start);
      let result = await this.provider.transcribe(heard === pcm ? wav : encodeWav(heard, TARGET_SAMPLE_RATE), {
        language,
        prompt,
        signal: controller.signal,
      });
      if (span.cancelled || !this.enabled) return;
      console.debug(`[AI subtitles] ${span.start.toFixed(1)}-${span.end.toFixed(1)} s, loudest frame ${loudestDb(pcm).toFixed(0)} dBFS, model said: ${JSON.stringify(result.text)}`);
      if (isPromptEcho(result.text, prompt)) {
        console.warn('[AI subtitles] dropped a transcript that repeats the previous chunk', result.text);
        result = {...result, text: '', segments: null};
      }

      const rate = span.rate || 1;
      const toAbsolute = (rs) => rs.map((r) => ({start: span.audioStart + r.start * rate, end: span.audioStart + r.end * rate}));
      const speechRegions = toAbsolute(regions);
      // Model timing says which words go together; energy says exactly when speech starts and stops.
      const shape = (raw, edges = speechRegions) => finalizeCues(snapCuesToSpeech([...raw].sort((a, b) => a.start - b.start), edges));
      const alignTo = (timing) => {
        if (!timing?.segments?.length) return null;
        const aligned = buildCuesFromAlignedText(result.text, scaleSegments(timing.segments, rate), span.audioStart, {chunkDuration: pcmDuration * rate});
        return aligned ? shape(aligned) : null;
      };
      // A quieter voice talking behind the main one gets no lines (BackgroundVoices.mjs). Levels come from the
      // denoised copy when there is one: under music the original shows no pauses between lines. Without
      // a copy the check only runs on clean audio (not on a noisy chunk at the playhead, with the denoiser
      // off, or in live capture). Only for lines a model timed; lines spread over the speech regions sit
      // at guessed times.
      // Off unless the user turned on "hide quieter background voices": it can also hide a real soft line.
      const mainVoice = (list) => {
        if (!this.hideBackgroundVoicesOn || (!clean && !span.speechRegionsReliable)) return list;
        const levels = computeFrameEnergies(clean || pcm, TARGET_SAMPLE_RATE);
        const kept = dropBackgroundVoices(list, levels, {chunkStart: span.audioStart, rate});
        if (kept.length < list.length) console.debug(`[AI subtitles] ${span.start.toFixed(1)}-${span.end.toFixed(1)} s: left out ${list.length - kept.length} line(s) of a quieter voice behind the main one`);
        return kept;
      };
      // Stretches (seconds from the chunk start) whose speech was added as left-out; filled by transcribeLeftOut.
      const leftOutSpans = [];
      // `holdsBack`: the call is awaited before the chunk's lines are shown. The seam check adds a request, so a
      // chunk at the playhead does without it then.
      const leftOut = (timing, holdsBack = false) => (timing?.segments?.length ?
        this.transcribeLeftOut(heard, pauses, result.text, timing.segments, span, controller.signal, clean, leftOutSpans,
            !(holdsBack && span.start <= this.client.currentTime + 2)) :
        Promise.resolve([]));
      // Text-only timing spreads the lines over the speech regions. Left-out stretches are other words:
      // a line placed there pushed the left-out lines aside and left its own speech without a subtitle.
      const spread = () => {
        const own = withoutSpans(pauses, leftOutSpans);
        return shape(buildCuesFromText(result.text || '', scaleRegions(own.length ? own : pauses, rate), span.audioStart, pcmDuration * rate), toAbsolute(pauses));
      };

      let cues = null;
      let lateTiming = null;
      let timingLanguage = '';
      let extra = [];
      let timed = false;
      if (result.segments && result.segments.length) {
        cues = shape(buildCuesFromSegments(scaleSegments(result.segments, rate), span.audioStart));
        timed = true;
      } else if (this.timingProvider && result.text) {
        // Far-ahead chunks wait for precise timing. The one at the playhead is shown
        // right away with estimated timing and re-timed when whisper answers.
        const urgent = span.start <= this.client.currentTime + 2;
        const timing = urgent ?
          await Promise.race([timingPromise, new Promise((resolve) => setTimeout(() => resolve('late'), URGENT_TIMING_WAIT_MS))]) :
          await timingPromise;
        if (span.cancelled || !this.enabled) return;
        if (timing === 'late') lateTiming = timingPromise;
        else {
          cues = alignTo(timing);
          timed = Boolean(cues);
          timingLanguage = timing?.language || '';
          extra = await leftOut(timing, true);
          if (span.cancelled || !this.enabled) return;
        }
      }
      if (!cues) cues = spread();
      if (extra.length) cues = shape([...cues, ...extra]);
      if (timed) cues = mainVoice(cues);
      span.text = result.text || '';

      const translating = Boolean(this.settings.translateTo);
      if (translating && cues.length) {
        // Some models (gpt-4o-mini-transcribe) return no language; fall back to whisper's, then the setting.
        cues = await this.translateCues(cues, result.language || timingLanguage || language, controller.signal);
        if (span.cancelled || !this.enabled) return;
      }

      span.state = 'done';
      this.commit(span, cues);
      lateTiming?.then(async (timing) => {
        const lateExtra = await leftOut(timing);
        if (span.cancelled || !this.enabled) return;
        if (!translating) {
          const retimed = alignTo(timing);
          if (retimed || lateExtra.length) {
            const all = shape([...(retimed || spread()), ...lateExtra]);
            this.replaceSpanCues(span, retimed ? mainVoice(all) : all);
          }
        } else if (lateExtra.length) {
          // Translated lines no longer map 1:1 onto the transcript, so only the left-out speech is added.
          const translated = await this.translateCues(shape(lateExtra), '', controller.signal);
          if (!span.cancelled && this.enabled) this.replaceSpanCues(span, shape([...cues, ...translated]));
        }
      }).catch((e) => {
        if (e.name !== 'AbortError') console.warn('[AI subtitles] late timing failed', e);
      });
    } catch (e) {
      if (span.cancelled || e.name === 'AbortError') {
        this.removeSpan(span);
        return;
      }
      console.error('[AI subtitles] chunk failed', span.start, e);
      if (e instanceof ProviderError && [400, 401, 403, 404].includes(e.status)) {
        this.fail(e.message);
        return;
      }
      const key = span.start.toFixed(1);
      this.failures.set(key, (this.failures.get(key) || 0) + 1);
      if (!this.errorShown) {
        this.errorShown = true;
        this.emitState('error', Localize.getMessage('player_aisubs_error') + ': ' + e.message);
      }
      // Free the region so it gets planned (and decoded) again.
      setTimeout(() => {
        this.removeSpan(span);
        this.schedulePump(0);
      }, RETRY_DELAY_MS);
    }
  }

  /**
   * Transcribes, each on its own, stretches that the timing model heard but the transcript left out.
   * A chunk that mixes languages can come back with only one of them (gpt-4o-mini-transcribe wrote just
   * the English of an English-Japanese-English chunk); sent alone, the Japanese stretch comes back whole.
   * In clean audio (span.speechRegionsReliable), speech that the timing model put no words on either is
   * sent the same way (both models skipped the Japanese opening a mostly English chunk). Not under a
   * background: with other voices behind the speaker this added their words (corpus error 5.2% -> 14.5%).
   * Under a background the same is done only next to a chunk cut and only when the denoised copy came out
   * clean (findSeamGaps, switched off with `seams` = false): a cut inside a line leaves a piece that both
   * models skip. What comes back there is also compared with the neighbouring chunk's text (repeatsNeighbour).
   * `clean` is the denoised copy of `pcm` when there is one; speech edges are read from it.
   * Each stretch that gave new lines is also pushed onto `added` ({start, end}, seconds from the chunk start).
   * @return {Promise<Array<{start: number, end: number, text: string}>>} cues, absolute times
   */
  async transcribeLeftOut(pcm, regions, text, segments, span, signal, clean = null, added = [], seams = true) {
    const rate = span.rate || 1;
    const cues = [];
    const unheard = findUnheardSpans(text, segments, regions);
    const atSeams = !span.speechRegionsReliable && clean && seams ?
      findSeamGaps(segments, regions, clean, TARGET_SAMPLE_RATE, {atStart: span.seamBefore, atEnd: span.seamAfter})
          .filter((g) => !writtenBeyondTiming(text, segments, g.start <= SEAM_EDGE_SEC))
          .map((g) => ({...g, uncovered: true, seam: true})) : [];
    let uncovered = atSeams;
    if (span.speechRegionsReliable) {
      let found = findUncoveredSpeech(segments, regions);
      // Option "hide quieter background voices": not when the stretch is much quieter than the speech that has
      // words; that is a voice in the background, which both models left out (BackgroundVoices.loudStretches).
      if (this.hideBackgroundVoicesOn) found = loudStretches(found, computeFrameEnergies(clean || pcm, TARGET_SAMPLE_RATE), segments);
      uncovered = found.map((g) => ({...g, uncovered: true}));
    }
    for (const gap of [...unheard, ...uncovered].slice(0, MAX_LEFT_OUT_PER_CHUNK)) {
      const from = Math.round(gap.start * TARGET_SAMPLE_RATE);
      const slice = pcm.subarray(from, Math.round(gap.end * TARGET_SAMPLE_RATE));
      if (slice.length < TARGET_SAMPLE_RATE / 2) continue;
      const start = span.audioStart + gap.start * rate;
      const duration = (slice.length / TARGET_SAMPLE_RATE) * rate;
      let result;
      try {
        result = await this.provider.transcribe(encodeWav(slice, TARGET_SAMPLE_RATE), {language: this.settings.language || '', signal});
      } catch (e) {
        if (e.name === 'AbortError') throw e;
        console.warn('[AI subtitles] transcribing a left-out stretch failed', e);
        continue;
      }
      // Whisper may have only translated or respelled speech the transcript does have: don't add it twice.
      // At a seam it can also be the end of a line that the chunk on the other side already has in full.
      const neighbour = (isBefore) => (gap.seam && isBefore === gap.start <= SEAM_EDGE_SEC ?
        this.spans.find((s) => s.state === 'done' && Math.abs((isBefore ? s.end - span.start : s.start - span.end)) < 0.01)?.text || '' : '');
      const duplicate = Boolean(result.text) && (textOverlap(result.text, text) >= LEFT_OUT_DUPLICATE_SHARE ||
        repeatsNeighbour(result.text, neighbour(true), true) || repeatsNeighbour(result.text, neighbour(false), false));
      console.debug(`[AI subtitles] ${start.toFixed(1)}-${(start + duration).toFixed(1)} s ${gap.seam ? 'at a chunk cut ' : ''}${gap.uncovered ? 'has speech that neither model put words on' : 'heard by the timing model but not in the transcript'}; ` +
        `alone the model said: ${JSON.stringify(result.text)}${duplicate ? ' (already in the transcript, not added)' : ''}`);
      if (!result.text || duplicate) continue;
      added.push({start: gap.start, end: gap.end});
      const edges = clean ? clean.subarray(from, from + slice.length) : slice;
      cues.push(...buildCuesFromText(result.text, scaleRegions(detectSpeech(edges, TARGET_SAMPLE_RATE), rate), start, duration));
    }
    return cues;
  }

  async translateCues(cues, language, signal) {
    // Lines already in the target language (e.g. English lines in a Japanese video) are kept: translating
    // would only paraphrase them. Decided per line, because one chunk can hold both languages.
    const target = LANGUAGE_NAME_TO_CODE[String(this.settings.translateTo).toLowerCase()] || '';
    const todo = cues.map((c, i) => i).filter((i) => !isAlreadyInLanguage(cues[i].text, language, target));
    if (!todo.length) return cues;
    const lines = todo.map((i) => (isCJK(cues[i].text) ? cues[i].text.replace(/\n/g, '') : cues[i].text.replace(/\n/g, ' ')));
    // Only name the source language when every line sent is in its script (a Japanese line in a chunk labelled "en" isn't English).
    const sameScript = lines.every((l) => isAlreadyInLanguage(l, language, language));
    try {
      const translated = await this.provider.translate(lines, {
        targetLanguage: this.settings.translateTo,
        sourceLanguage: sameScript ? CODE_TO_LANGUAGE_NAME[language] || '' : '',
        context: this.sourceLines.slice(-4),
        signal,
      });
      this.sourceLines.push(...lines);
      if (this.sourceLines.length > 20) this.sourceLines.splice(0, this.sourceLines.length - 20);
      const out = cues.slice();
      todo.forEach((ci, k) => {
        out[ci] = {...cues[ci], text: wrapText(translated[k] || lines[k])};
      });
      return out;
    } catch (e) {
      if (e.name === 'AbortError') throw e;
      // Untranslated subtitles beat no subtitles.
      console.warn('[AI subtitles] translation failed, showing original', e);
      return cues;
    }
  }

  commit(span, cues) {
    const track = this.track;
    if (!track) return;
    const nearby = track.cues
        .filter((c) => c.endTime > span.start - 1 && c.startTime < span.end + 1)
        .map((c) => ({start: c.startTime, end: c.endTime, text: c.text}));
    cues = mergeSeam(nearby, cues);

    if (this.mode === 'live') {
      const now = this.client.currentTime;
      cues = cues.map((c) => (c.end < now + LIVE_MIN_DISPLAY_SEC ?
        {...c, start: Math.max(c.start, now), end: Math.max(c.end, now + Math.min(LIVE_MIN_DISPLAY_SEC, c.end - c.start + 1))} :
        c));
    }

    span.cueObjects = cues.map((c) => SubtitleTrack.makeCue(c.start, c.end, c.text));
    if (span.cueObjects.length) {
      track.appendCues(span.cueObjects);
      this.subtitlesManager.refreshTrack(track);
    }
    this.saveSpan(span, cues);
  }

  /** Swaps a span's cues for better-timed ones (e.g. when whisper timing arrives late). */
  replaceSpanCues(span, cues) {
    const track = this.track;
    if (!track) return;
    const old = new Set(span.cueObjects || []);
    track.cues = track.cues.filter((c) => !old.has(c));
    this.commit(span, cues);
    // commit() only refreshes when it adds cues; removed-only still has to reach the renderer and graph.
    if (old.size && !span.cueObjects.length) this.subtitlesManager.refreshTrack(track);
  }

  saveSpan(span, cues) {
    if (this.mode !== 'fragments') return;
    this.cache.putChunk(this.mediaKey, this.settingsKey, {
      start: span.start,
      end: span.end,
      cues,
      text: span.text || '',
      savedAt: Date.now(),
    });
  }

  fail(message) {
    this.stop();
    this.emitState('error', Localize.getMessage('player_aisubs_error') + ': ' + message);
  }
}

// Live capture at playbackRate r compresses media time; stretch results back onto the media timeline.
function scaleSegments(segments, rate) {
  if (rate === 1) return segments;
  return segments.map((s) => ({
    ...s,
    start: s.start * rate,
    end: s.end * rate,
    words: (s.words || []).map((w) => ({...w, start: w.start * rate, end: w.end * rate})),
  }));
}

function loudestDb(pcm) {
  return Math.max(-100, ...computeFrameEnergies(pcm, TARGET_SAMPLE_RATE, 20));
}

function scaleRegions(regions, rate) {
  if (rate === 1) return regions;
  return regions.map((r) => ({start: r.start * rate, end: r.end * rate}));
}
