# AI subtitles — how it works

Generates subtitles with a speech-to-text API. When the player has already
downloaded audio (HLS, DASH, YouTube, Vimeo, MP4), it transcribes **ahead of
the playhead**, so each line exists before it is spoken. Otherwise (direct
`<video src>` playback, e.g. WebM or local files) it captures the playing audio
live (subtitles lag by about one sentence).

## 1. Flow

1. `FastStreamClient` creates one `TranscriptionEngine` and forwards events to it:
   source loaded (`onSourceReady`), seek (`onSeek`), fragment downloaded
   (`onFragmentUpdate`), the 1 s `tick`, and `play()` (`waitUntilReady`).
2. `TranscriptionEngine.start()` (menu button "Generate subtitles (AI)", or
   auto-start) reads the API key, creates a live `SubtitleTrack`, loads cached
   results, and picks a source:
   - `FragmentAudioSource` for HLS/DASH/YT/VM/MP4: reads fragment bytes from the
     download cache (`DownloadManager`), pins them so they aren't freed mid-read.
     - MPEG-TS segments → `TsAudioDemuxer` pulls out the raw AAC/MP3 stream
       (finds the TS sync byte, so segments disguised as `.jpeg`/`.png` with a
       junk header still work).
     - fMP4/WebM → init segment + media segments are concatenated as is.
     - Progressive MP4 → the AAC frames for the time range are found in the
       file's sample table (parsed by mp4box) and wrapped in 7-byte ADTS
       headers, so they decode without the rest of the file.
     - `AudioDecoder` decodes with WebAudio `decodeAudioData` on a 16 kHz
       `OfflineAudioContext` (the browser resamples), then averages to mono.
   - `LiveAudioTap` for direct sources (and as a fallback): an AudioWorklet
     (`live-tap.worklet.mjs`) taps the player's audio graph before EQ/volume;
     the main thread low-pass filters and resamples to 16 kHz and timestamps
     audio with `video.currentTime`.
3. The engine's `pump()` plans chunks from the playhead forward
   (`planNext`): it reads ~15 s of audio, asks `AudioChunker.findCutPoint` for a
   cut inside a pause, and dispatches up to `concurrency` chunks in parallel.
   First `AudioChunker.isCleanAudio` looks at the audio that was read: clean
   means nothing loud sits behind the speech, so the pauses already show.
   For chunks ahead of the playhead that are not clean, the audio goes through
   the denoiser (`denoise/DenoiseClient` → a Web Worker running
   `DenoiseWorker`, i.e. a script on its own thread, so the player never
   stalls): it returns a copy with music, noise and room echo turned down, and
   the pause is looked for in that copy. The worker runs the network in a small
   WebAssembly module (`gtcrn-simd.wasm`), and in plain JavaScript where that
   cannot be loaded (same result, about five times slower). Clean audio skips the denoiser; so do
   the chunk at the playhead (its first line must not be delayed) and live
   capture. If the worker fails or takes over 5 s, the denoiser switches
   itself off and chunks go out as before.
   The same look-ahead chunks are also measured for damage
   (`restore/AudioCondition`: share of samples flat against the maximum,
   spectral holes, band edge, level, speech-to-floor ratio) and
   `restore/AudioRestorer` picks the repair for the main model's copy:
   clipped chunks are declipped in a second worker (`restore/RestoreWorker`,
   started only when the first clipped chunk shows up), chunks full of codec
   holes get quiet pink noise under them. Nearly all chunks need neither and
   are not copied.
4. Per chunk (`process`): skip if it is near-silence (`hasAudibleSound`: under
   0.3 s of 20 ms frames louder than -70 dBFS, checked on the original audio) →
   `WavEncoder` (16-bit WAV) → `TranscriptionProvider.transcribe`. When the
   chunk has a denoised copy, the main model is sent a half-and-half blend of
   the copy and the original (`mixForModel`); when it has a repaired copy
   (`restore/`), that takes the original's place in what the main model hears. With a
   text-only model (default `gpt-transcribe`) a second request to `whisper-1`
   (always the original audio)
   runs in parallel just for word timestamps ("precise timing"):
   - `buildCuesFromAlignedText` aligns the two transcripts character by
     character (edit distance) and gives each line of the accurate text the
     times of the whisper words it matched.
   - `snapCuesToSpeech` then moves each cue start to the real speech onset and
     each end to the end of that speech run (energy detector).
   - The chunk at the playhead doesn't wait for whisper: it is shown with
     estimated timing and re-timed in place when whisper answers.
   - Left-out speech (`findUnheardSpans` + `transcribeLeftOut`): a chunk that
     mixes languages can come back with only one of them. Stretches whisper
     heard but the transcript doesn't contain are sent again on their own,
     and what comes back is added (unless it is already in the transcript).
     When the two transcripts share too little to align, the transcript's
     lines are spread over the speech regions outside those stretches
     (`withoutSpans`), not over the whole chunk.
   - Speech nobody wrote down (`findUncoveredSpeech`): in clean audio, a
     stretch of speech that whisper put no words on is sent again on its own
     in the same way. This catches the end of a line in one language at the
     start of a chunk that continues in another, which both models skip.
   - The same next to a chunk cut under a background (`SeamGuard.findSeamGaps`):
     when the audio is not clean, only a stretch that touches the start or end
     of the chunk is sent again, and only if the denoised copy came out clean
     (see "Chunk seams").
   - Which audio the speech regions come from: lines timed by a model snap to
     regions of the original audio (as before); lines placed by pauses alone
     (text-only timing, left-out speech) use regions of the denoised copy,
     because under music the original has no pauses to find.
   - Other voices (`BackgroundVoices.dropBackgroundVoices`): a line timed by a model that is 10-25 dB
     quieter than the loudest line of the chunk, is a sentence of its own and touches louder speech
     without a pause is a second voice behind the main speaker and is left out. Speech that no model
     put words on is not sent again when it is 12 dB or more under the rest (`loudStretches`). See
     "Other voices" below.
   Then optional translation, decided per line (`isAlreadyInLanguage`: lines
   already in the target language are kept) → cues are appended to the track
   and `SubtitlesManager.refreshTrack` re-renders.
5. Results are stored in IndexedDB (`TranscriptCache`), keyed by video URL +
   duration + settings + `PIPELINE_VERSION`, so re-watching costs nothing.
   Skipped (near-silent) chunks are not stored, and bumping `PIPELINE_VERSION`
   makes results saved by older code be ignored.
6. `SubtitlesManager` renders once per video frame (`requestVideoFrameCallback`)
   while playing, and skips DOM work when the visible cues didn't change.

## 2. Mechanism (what kind of logic each part is)

| Part | Kind |
|---|---|
| Speech detection, cut points (`AudioChunker`) | Heuristic: frame energy in dBFS vs. a threshold derived from the noise floor (10th percentile + 12 dB). No ML. For look-ahead chunks, cut points and the pauses used by text-only timing and left-out speech come from the denoised copy; edge snapping of model-timed lines uses the original audio. |
| Denoiser (`denoise/GtcrnWasm`, `GtcrnModel`, `SpeechDenoiser`, `Stft`) | ML, run locally: GTCRN, a small neural network (about 48,000 weights, 195 KB) that takes the spectrum of 16 kHz audio and returns it with everything that isn't speech turned down. Published weights (trained by its authors on the DNS3 noisy-speech set), used unchanged; the forward pass is written for this extension, twice: as WebAssembly SIMD (`GtcrnWasm` + `gtcrn-simd.wasm`, what normally runs) and as plain JavaScript (`GtcrnModel`, the reference and the fallback). Both are checked against the original PyTorch model and against each other (`test/speech-denoiser.test.mjs`, `test/gtcrn-wasm.test.mjs`). What we don't know: how it treats sounds unlike its training data (singing, crowds) beyond what `e2e/faint` measured. |
| Blend for the model (`mixForModel`) | Exact rule: 0.5 × denoised + 0.5 × original, sample by sample. |
| Clean-audio check (`isCleanAudio`) | Heuristic on frame energy: in every 5 s block that holds sound, the loud frames (95th percentile) must stand at least 27 dB above the quiet ones (5th percentile). No ML. It decides whether the denoiser runs and whether energy regions can be trusted to be the speaker. |
| Speech nobody wrote down (`findUncoveredSpeech`) | Exact rule: whole energy regions (sound between two pauses) that whisper's segment times reach into by 0.2 s or less; neighbours joined across pauses up to 1 s; at least 1 s of speech. Only used when `isCleanAudio` said yes. |
| Damage measurements (`restore/AudioCondition`) | Exact rules on the samples and on a 512-point spectrum. Clipping: runs of 2+ samples within 0.1% of the chunk's largest sample. Spectral holes: share of frequency bins between 312 Hz and 2.5 kHz that sit more than 70 dB under the strongest bin of their frame, per 5 s block, smallest block reported. Band edge: top of the highest 250 Hz band within 55 dB of the strongest. Levels from 20 ms frames. No ML. |
| Repair choice (`restore/AudioRestorer.chooseRoute`) | Exact thresholds on those measurements (section 3). Heuristic in the sense that the thresholds were read off the test corpus. |
| Declipper (`restore/Declipper`) | Algorithm from the literature: A-SPADE (Kitić, Bertin, Gribonval 2015), which looks, frame by frame, for the signal with the fewest frequency components that equals the input wherever it was not clipped and lies at or beyond the rail wherever it was. Iterative, no ML, no trained data. What we don't know: how it behaves on clipping that was resampled or encoded afterwards (not detected today, see section 4). |
| Comfort noise (`restore/AudioRestorer.addComfortNoise`) | Exact rule: seeded pink noise 25 dB under the loud part of the quietest 5 s of the chunk, added to the main model's copy. |
| Clean-audio check (`isCleanAudio`) | Heuristic on frame energy: in every 5 s block that holds sound, the loud frames (95th percentile) must stand at least 30 dB above the quiet ones (5th percentile). No ML. It decides whether the denoiser runs and whether energy regions can be trusted to be the speaker. |
| Other voices (`BackgroundVoices`) | Exact rules on frame energy (20 ms frames, of the denoised copy when there is one) and on the lines' punctuation: level of a line = 90th percentile of its frames; background = 10-25 dB under the loudest line, a sentence of its own (the line before ended one; it does not run on into a louder line; it is not the first line of the chunk), no 0.2 s pause between it and louder speech. No ML, no speaker recognition. |
| Speech nobody wrote down (`findUncoveredSpeech`) | Exact rule: energy regions minus whisper's segment times (± 0.3 s); what is left, joined across pauses up to 1 s, with at least 1 s of speech. Only used when `isCleanAudio` said yes. |
| Speech at a chunk cut (`SeamGuard.findSeamGaps`, `writtenBeyondTiming`, `repeatsNeighbour`) | Exact rules, no ML: the uncovered rule above, kept only for stretches within 0.5 s of a chunk edge that is a cut, and only when the denoised copy passes `isCleanAudio`. Skipped when the transcript's sentence at that edge is missing from whisper's text (then it is already written). What comes back is dropped when at least half of its character trigrams are in the transcript or in the neighbouring chunk's text next to the cut. |
| Transcription | External service (OpenAI, Groq, Experiential Labs, or any OpenAI-compatible server). Internals unknown to us; we only rely on the documented request/response shape. |
| Translation | External LLM (chat completions, JSON mode). Recent lines go in the system message as context, apart from the lines to translate (see section 2, "Mixed-language fix"). |
| Which lines to translate (`isAlreadyInLanguage`) | Exact rule: keep a line only when the chunk's detected language is the target and the line's script agrees (CJK vs not). |
| Left-out speech (`findUnheardSpans`) | Exact algorithm: the same edit-distance alignment; whisper words with under half their characters matched, in runs ≥ 1 s and ≥ 8 characters. Duplicate check (`textOverlap`): share of character trigrams already in the transcript. |
| Hallucination filter (`CueBuilder`) | Exact rules: phrase blacklist, repetition-loop detection, plus Whisper's own confidence fields when present. |
| Text-only timing (`buildCuesFromText`) | Heuristic: text pieces spread across detected speech regions in proportion to character count. |
| Word timing (`buildCuesFromSegments`) | Uses the model's word timestamps (whisper models only). |
| Hybrid timing (`buildCuesFromAlignedText`) | Exact algorithm: Levenshtein (edit-distance) alignment of two transcripts; katakana folded to hiragana so spelling choices still match. Falls back to text-only timing when < 40% of characters match exactly. A line gets times only from exact matches in runs of ≥ 3 characters, and only when at least a quarter of it matches that way; lines whisper didn't hear share the time up to the next heard line (or the chunk end) by character count. |
| Edge snapping (`snapCuesToSpeech`) | Heuristic: move starts ≤ 1 s forward / ≤ 0.5 s back to an energy onset; extend ends ≤ 1 s to the end of the speech run. |
| Japanese line breaks (`wrapText`) | Heuristic score: balance line lengths, bonus after 、。, penalty for splitting kanji from following hiragana, bonus at hiragana→kanji/katakana. |
| TS demux | Exact parsing of the MPEG-TS format (PAT/PMT/PES). |

Verified on 2026-10-20 against the real OpenAI API: `whisper-1` returns word +
segment timestamps (`verbose_json`); `gpt-transcribe`, `gpt-4o-transcribe` and
`gpt-4o-mini-transcribe` only return `json`/`text` (no timestamps), but
`gpt-transcribe` was the fastest (~0.9 s for 8 s of audio) and most accurate on
Japanese in our test. Groq is configured from its OpenAI-compatible docs and
was **not** tested here.

### Experiential Labs model choice

Experiential Labs (`https://api.experientiallabs.ai/v1`) is a gateway: one
`xpl_` key reaches models from OpenAI, Google and others through the same
OpenAI-style endpoints. Checked live on 2026-11-15: `/audio/transcriptions`
serves `whisper-1` (word timestamps), `gpt-transcribe`, `gpt-4o-transcribe` and
`gpt-4o-mini-transcribe`; `/chat/completions` supports JSON mode. The preset
was picked to minimise latency and cost without losing accuracy.

Transcription, 8 s clips (English and Japanese, macOS `say`), 3 calls each:

| Model | Median latency | Price on the gateway | Text |
|---|---|---|---|
| `gpt-4o-mini-transcribe` (**chosen**) | 1.7–1.9 s | ≈ $0.002/min (billed per token; estimated from the returned usage) | exact on both clips |
| `gpt-4o-transcribe` | 1.8–2.0 s | ≈ $0.004/min (same token rates × 2) | exact |
| `gpt-transcribe` (OpenAI preset default) | 2.1–2.4 s | $0.0045/min | exact |
| `whisper-1` (timing model) | 3.2–3.5 s | $0.006/min | "harbour", "7" for "seven" |

Translation, the real `translate()` prompt, 4 language pairs:

| Model | Median latency | Cost per call | Result |
|---|---|---|---|
| `gemini-2.5-flash-lite` (**chosen**) | 1.3 s | ≈ $0.00003 | all lines aligned in every case |
| `gpt-4.1-mini` (OpenAI preset default) | 1.9 s (outliers to 7 s) | ≈ $0.00013 | all aligned |
| `hy-mt2-30b-a3b`, `mistral-small-3.2-24b` | 1.1–1.6 s | ≈ $0.00003 | translated the context line into line 1 (subtitles shift) |
| `gpt-4.1-nano`, `gemma-3-12b-it` | 2.8–2.9 s | ≈ $0.00002–0.00004 | translated the context line; every line shifted by one |

Per minute of video, with one translation call per chunk (~7.5/min):

| Setup | Cost/min |
|---|---|
| Old choice: `gpt-transcribe` + `whisper-1` timing + `gpt-4.1-mini` | ≈ $0.0115 |
| **Preset: `gpt-4o-mini-transcribe` + `whisper-1` timing + `gemini-2.5-flash-lite`** | ≈ $0.0082 |
| Preset with *Precise timing* off | ≈ $0.0022 |

E2E (`hls-fmp4`, 204 s, Japanese + English, through the gateway):

| Run | Lines ready before speech | ja CER | en WER | Median start error | Cues inside music |
|---|---|---|---|---|---|
| `gpt-transcribe` + whisper timing | 24/24 | 1.6% | 0% | 0.13 s | 0 |
| `gpt-4o-mini-transcribe` + whisper timing | 24/24 | 1.0% | 0% | 0.13 s | 2 (prompt echo, see below) |
| `gpt-4o-mini-transcribe`, precise timing off | 24/24 | 2.8% | 7.8% | 0.13 s | 2 |
| `gpt-4o-mini-transcribe` + whisper timing, after the `isPromptEcho` fix | 24/24 | 1.0% | 0% | 0.13 s | 0 |
| Same, translating to English with `gemini-2.5-flash-lite` | 23/24 (first line 0.66 s late) | n/a | n/a | 0.13 s | 0 |

On the music-only stretch, `gpt-4o-mini-transcribe` returned the previous
chunk's text (sent as `prompt`) as if it were new speech. `isPromptEcho` in
`CueBuilder` now drops such transcripts (rule in section 3). With translation
on, the first line after pressing play needs transcription *and* translation
inside the 2.5 s start gate, so it can arrive slightly late; later lines are
transcribed ahead and were all on time.

Precise timing stays on by default: without it, text-only timing put some
words in the wrong utterance (en WER 0% → 7.8%). Turn it off to cut the cost
about 4x when timing matters less.

Prices come from the gateway's `/v1/models` listing on 2026-11-15; latency
was measured from one home connection in India, so absolute numbers will vary.

### Mixed-language fix (2026-11-28)

Report: in a film mixing Japanese and English, with *Translate to* set, the
Japanese parts had no (or wrong) subtitles. Three causes, each reproduced
against the real API (`experientiallabs`):

1. **Translation returned the context instead of the lines.** The request held
   `{"context": [4 earlier lines], "lines": [...]}`; `gemini-2.5-flash-lite`
   often translated the context lines and returned them as the answer (6 of 57
   calls with all-Japanese context, temperature 0, repeatable). Only lines not
   already in the target language are sent, so only the Japanese lines were
   replaced, by earlier dialogue. Now the context sits in the system message
   with "do not translate or repeat them", and the user message is just the
   lines: 0 of 76 wrong for `gemini-2.5-flash-lite`, `gpt-4.1-mini` and
   `llama-3.3-70b-instruct`, and 0 of 38 English lines changed when mixed in.
2. **One language label per chunk.** `gpt-4o-mini-transcribe` returns no
   language, so whisper's is used, and whisper labels a whole mixed chunk with
   one language (`en` for two English lines + one Japanese line). The old check
   then skipped translating the whole chunk, Japanese line included. Now it is
   decided per line (`isAlreadyInLanguage`).
3. **The model writes only one language of a mixed chunk.** On
   English-Japanese-English audio `gpt-4o-mini-transcribe` wrote only the
   English, 4 of 4 times; whisper-1 heard the Japanese and wrote it in English.
   Over 70 random mixed chunks (190 lines) lines were lost as below. Sending the
   previous chunk's text as `prompt` made it worse for `gpt-4o-mini-transcribe`,
   so text-only models get no prompt now (whisper models still do; an English
   prompt didn't change whisper-1's Japanese output, 8 of 8 clips).

   | Model | No prompt: lost → after left-out step | Previous-chunk prompt: lost → after |
   |---|---|---|
   | `gpt-4o-mini-transcribe` | 1 → 1 | 7 → 3 |
   | `gpt-transcribe` | 3 → 2 | 5 → 3 |
   | `gpt-4o-transcribe` | 107 → 55 | 110 → 56 |

   What is still lost is speech that whisper dropped too (it decodes one
   language per request), so there is nothing to compare against.
   `gpt-4o-transcribe` usually keeps only one language of a mixed chunk; avoid it
   for mixed-language video.
4. **Lines whisper didn't hear were squeezed.** When whisper wrote a mixed
   chunk's Japanese line in English (or romaji, or not at all), that line
   aligned to nothing or to unrelated characters, and got 0.2–0.3 s slots after
   the last English word, or the English translation's times (3.75 s late).
   Also, when whisper's version was English or romaji, the neighbouring English
   line matched scattered single letters inside it at no extra edit cost and
   stretched over the Japanese line. Now only runs of ≥ 3 exact matches give
   times. And whisper-1 once timed a whole Japanese sentence as one 0.5 s word at
   the chunk end (35 chars/s), so the line flashed for 0.3 s, 2.5 s late; long
   words timed impossibly fast now give no times. Over 14 mixed test chunks
   (cached API results, same input both ways), lines with a cue over at least
   half their speech went 12 → 13 of 14 (the 14th is one the main model left
   out, handled by step 3), mean coverage 66% → 77%, median start error
   0.14 → 0.13 s.

### Faint and noisy speech (2026-11-28)

Goal: pick up quiet dialogue under music, noisy rooms, echo, clipping and
low-bitrate audio, in English and Japanese, without inventing lines on music.

**How it was measured.** `e2e/faint/make-corpus.mjs` builds 1589 clips (417 min):
81 lines (text-to-speech fixtures, FLEURS read speech, EARS and JVS recordings
of real whispering) under 24 degradations each (6 for the whispered ones), 20
"long" scenes (8 lines in a row over one continuous background, 60-70 s, so
chunk cutting is part of the test) under 9, and 41 background-only clips. The
two mixed-loudness scene conditions (40 clips) were added last and are
reported on their own row; the other tables cover the first 1549 clips. `degrade-bench.mjs` runs the
engine's per-chunk steps on every clip against the real API
(`gpt-4o-mini-transcribe` + `whisper-1` timing through Experiential Labs) and
scores word error rate (English) or character error rate (Japanese). "Change"
below is the mean per-clip difference with a 95% bootstrap interval (resample
the clips 2000 times); `*` = the interval excludes 0. Asking the API the same
thing twice moved the totals by under 0.1 points, so that is the noise floor.

**What the baseline already handled.** Level alone did nothing: speech at -30,
-40, -50 and -60 dBFS scored the same as at -23 (English 1.6%, Japanese
0.9-1.3%), so there is nothing for a volume boost or compressor to win. Mild
codecs (AAC 16k, Opus 6k) and short echo were also fine (1-4%). What hurt:
backgrounds as loud as the speech, a far microphone in an echoing room, heavy
clipping, MP3 at 8 kbit/s, other people talking, and above all long scenes
under music or noise, where the raw energy shows no pauses, chunks get cut in
mid-word, and words at the cut are lost or doubled.

**What changed** (pipeline version 4): a denoised copy of each look-ahead chunk
decides where to cut (and where the pauses are for lines that have no model
timing), and the main model hears half denoised, half original.

| Clips | Lang | n | Before | After | Change [95% interval] | Recovered (error ≤ 50%) |
|---|---|---|---|---|---|---|
| All speech clips | en | 608 | 10.7% | 8.9% | -1.8 [-2.6, -1.1] * | 569 → 577 |
| All speech clips | ja | 900 | 7.4% | 6.7% | -0.7 [-1.1, -0.3] * | 880 → 879 |
| Single lines only | en | 552 | 10.4% | 9.1% | -1.3 [-2.1, -0.5] * | 513 → 521 |
| Single lines only | ja | 816 | 7.1% | 6.7% | -0.4 [-0.8, 0.0] | 799 → 797 |
| Long scenes only | en | 56 | 13.9% | 7.1% | -6.8 [-8.7, -5.0] * | 56 → 56 |
| Long scenes only | ja | 84 | 11.1% | 7.2% | -3.9 [-5.0, -2.9] * | 81 → 82 |
| Mixed-loudness scenes | en | 16 | 8.2% | 5.5% | -2.8 [-5.7, 0.2] | 16 → 16 |
| Mixed-loudness scenes | ja | 24 | 6.6% | 3.4% | -3.1 [-5.1, -1.4] * | 24 → 24 |
| Background only (no speech) | | 41 | 0 got a subtitle | 0 got a subtitle | | |

Per degradation (en / ja error, before → after; only rows that moved or matter):

| Degradation | English | Japanese |
|---|---|---|
| clean, level -30 to -60 dBFS, AAC 16k, Opus 6k, echo 0.7 s | 1.0-1.7% → 1.2-1.7% | 0.9-3.7% → 0.9-3.6% |
| long scene, music as loud as speech | 8.9 → 1.3 * | 7.3 → 2.7 * |
| long scene, music 5 dB louder | 11.8 → 4.1 * | 9.5 → 6.8 * |
| long scene, music 10 dB louder | 16.5 → 7.7 * | 23.8 → 19.0 * |
| long scene, faint (-45 dBFS) + music 5 dB louder | 16.2 → 4.9 * | 12.8 → 6.4 * |
| long scene, pink noise as loud as speech | 27.4 → 17.3 * | 13.5 → 8.6 * |
| long scene, other voices 5 dB quieter | 15.3 → 13.0 | 9.2 → 5.3 * |
| long scene, every other line 30 dB quieter, no background | 3.9 → 4.1 | 2.4 → 2.6 |
| long scene, every other line 15 dB quieter, music between the two levels | 12.6 → 6.8 * | 10.7 → 4.3 * |
| one line, pink noise 5 dB louder | 55.6 → 43.5 * | 25.9 → 20.3 * |
| one line, pink noise as loud | 15.0 → 9.5 | 5.6 → 5.1 |
| one line, far microphone, echo 1.5 s | 20.1 → 12.1 * | 13.1 → 13.0 |
| real whisper + pink noise 5 dB quieter | 50.0 → 40.0 * | 18.2 → 17.3 |
| one line, music 5 dB louder | 9.8 → 8.1 * | 2.1 → 1.9 |
| one line, music as loud / 10 dB louder | 5.2 → 6.2 / 14.5 → 15.1 | 1.4 → 1.4 / 9.3 → 9.5 |
| other voices as loud (babble) | 36.1 → 34.5 | 33.1 → 33.1 |
| hard clipping +20 / +35 dB | 3.2 → 2.2 / 11.6 → 13.2 | 2.9 → 3.4 / 7.5 → 6.8 |
| MP3 8 kbit/s at 8 kHz | 4.2 → 3.6 | 12.7 → 13.0 |
| real whisper (alone, at -50 dBFS, + music, + AAC 16k) | 3.6-10.5 → 3.8-9.3 | 7.8-13.9 → 7.8-13.7 |

No degradation got significantly worse; three English rows went up by 0.3-1.0
points with intervals that start at 0 (music as loud as the speech, short
echo, faint speech after loud music). **Not helped:** clipping, MP3 8 kbit/s,
competing voices, and whispering in quiet (already 4-9%). The denoiser removes
what isn't speech; these are damage to the speech itself or more speech.

These numbers are from the final code, run on all 1589 clips.

**Where the gain comes from** (long scenes, each half alone): the denoised copy
for cuts with the raw audio sent gives 13.9 → 7.1 (en) and
11.1 → 6.9 (ja); the blend with raw-energy cuts gives 13.9 → 13.1 and
11.1 → 10.6 (neither interval excludes 0). So on long scenes nearly all of it
is cut placement. On single lines there is nothing to cut, and the gain there
(English -1.3 points) is the blend.

**Cost.** Same number of requests (2.07 → 2.04 per chunk) and the same audio
length, so no extra API cost. Local work: one denoiser pass per look-ahead
chunk in a worker, 0.33-0.46 s for a full 15.5 s window in Chromium (median of
23-24 chunks per run, on a server CPU; 0.34 s in Node on an Apple M1), about
4-5% of one core while playing (these are the figures of the first, plain
JavaScript version; the WebAssembly version takes about a fifth, see "Denoiser
speed" below). The chunk at the playhead has none: time from
`play()` to the first line was 1.57 s before and 1.58 s after (median of 12
runs each). Size: +195 KB (weights).

**Tried and rejected** (hard subset, 927 speech + 41 background clips, one
request per chunk; baseline en 14.5% / ja 9.1%; lower is better):

| Idea | en / ja | Why not |
|---|---|---|
| Send only the denoised audio | 22.0 / 21.8 | Much worse: the model was trained on raw audio, not denoiser output. |
| Blend 30% / **50%** / 75% denoised | 12.9 / 8.8, **12.7 / 8.6**, 13.1 / 9.3 | 50% kept. |
| Classical Wiener filter, alone / 50% blend | 14.7 / 9.5, 13.5 / 8.8 | Smaller gain than the network. |
| DeepFilterNet3 (bigger network), 50% blend | 12.3 / 8.3 | Not significantly better than GTCRN, with about 2 million weights against 48 thousand and a WebAssembly runtime to ship. |
| High-pass at 120 Hz | 15.1 / 10.3 | Worse. |
| De-clipping (rebuild flattened peaks) | clip +35: 82.5 / 86.5 | Destroyed heavily clipped speech. |
| Loudness normalisation (automatic gain) | not built | Nothing to win: the model scores the same from -23 down to -60 dBFS, and a line 30 dB quieter than its neighbours costs 1-2.5 points. A compressor was not tested on its own. |
| Silero VAD as a skip gate | | Missed real speech under music and whispers (see Decisions). |
| Retry with another model | `gpt-4o-transcribe` 21.0 / 9.5, `gpt-transcribe` 17.3 / 9.8, `whisper-1` 13.9 / 8.9 | Not better, and `gpt-4o-transcribe` / `whisper-1` invented lines on 14 / 10 of 41 background clips. |
| Vote between 3-5 transcripts of the same chunk | 12.3 / 7.9 (3), 11.6 / 7.7 (5) | 3-5× the requests for about a point. |
| Third request only when two transcripts disagree | 12.4-12.6 / 8.1-8.3 | 12-22% more requests for a few tenths. |
| Language hint | -0.1 / 0.0 | No effect. |
| Blend for `whisper-1` too | 14.1 / 9.2 vs 13.9 / 8.9 | No gain; the timing request keeps the original. |
| Token confidence to detect bad chunks | | The gateway rejects `logprobs` for these models. |

### Round 2: clean audio, speech nobody wrote down (2026-11-28)

**What changed** (pipeline version 5).

1. *Clean audio skips the denoiser* (`isCleanAudio`). The denoiser changed
   nothing measurable on clean audio and cost a third of a second per chunk.
2. *Speech nobody wrote down is sent again* (`findUncoveredSpeech`), in clean
   audio only. It fixes the mixed-language fixture: a three-sentence Japanese
   line was cut after its first sentence, and both models skipped the two
   Japanese sentences that opened the next, mostly English chunk.

**Measured** on the same corpus (1589 clips), version 4 → 5:

| | Version 4 | Version 5 |
|---|---|---|
| English WER, all speech (624) | 8.8% | 8.8% (change -0.0 [-0.2, 0.2]) |
| Japanese CER, all speech (924) | 6.6% | 6.7% (change +0.0 [-0.1, 0.2]) |
| Rows that changed significantly | | none of 78 |
| Background-only clips with a subtitle | 0 of 41 | 0 of 41 |
| Chunks denoised | 100% | 69% (the corpus is mostly noisy clips; single lines 50%, long scenes 87%) |
| Windows denoised in a clean 3-minute video (e2e) | 23-24 | 3-4 (the ones with music) |
| Requests per chunk | 2.04 | 2.08 |

The extra requests are almost all one corpus condition, a burst of loud music
right before a quiet line in otherwise silent audio (44 of 49 clips): the burst
is a region without words and is sent alone; the model returned nothing for
every one. Elsewhere it fired on 1 of 49 clean lines and 9 of 20 long clean
scenes, without moving any row's error. Fixture results are in section 6.

When the denoiser does run it costs what it did (0.33-0.46 s per 15.5 s
window), still over the 150 ms target.

**Looked at and left alone.** Four weak spots were worked on separately, each
with a proper attempt, and none produced a change worth shipping:

| Weak spot | What was tried | Result | Why not shipped |
|---|---|---|---|
| Clipping (+20 / +35 dB) | A-SPADE declipper (rebuilds clipped samples as the sparsest spectrum that agrees with the unclipped ones), on detected clipped frames only; alone and blended 50%; cubic interpolation | As signal repair it works at +20 dB (4.4 → 8.0 dB SI-SDR) and barely at +35 (1.6 → 3.3). Recognition with the blend: +20 dB en 2.2 → 1.6, ja 3.4 → 1.7 *; +35 dB en 13.2 → 10.1, ja 6.7 → 5.9; both pooled -1.5 [-3.2, 0.1], not significant. Cubic made +35 worse (en +5.1 *, ja +10.1 *) | 10-18 s of CPU per chunk (2.5 s at lower quality) against a 150 ms target, and the detector needs flat tops: after one resample or codec pass (always the case in the player) it fired on 0 of 10 clipped clips. At +35 dB, 80% of the loud samples are flat; there is little left to rebuild from |
| Very low bitrate (MP3 8 kbit/s: 3.6 / 13.0) | Bandwidth gate → whisper-1's text; comfort noise; band-flicker gate; spectral folding; 12 extra codec conditions | The cause is bit starvation, not bandwidth: a plain 3 kHz low-pass or telephone band scores 1.3-1.9 / 1.3-2.8. Whisper-1's own text is twice as good on starved MP3 (1.7 / 6.8), and low noise added before sending helps Japanese (13.0 → 6.0 *) | Every gate either fits one encoder's cut-off (fires on all plain low-passed audio, misses MP3 8k at 12/16 kHz and AAC 8k) or fires on clean and music clips, where whisper-1's text and added noise are worse (faint speech after loud music +7.8 * / +2.6 *) |
| Several voices (5.2-34.5%) | Error split; blend 0 / 0.3 / 0.75 / 1.0; prompt "only the main speaker"; whisper-1's text; level gates | With six voices behind the speaker, 91-100% of the error is the main speaker lost or garbled, not the background written down. With one quieter talker it is the reverse: 69-91% of the "error" is the second person transcribed correctly. Nothing improved the six-voice clips; the prompt is ignored | The one thing that works, dropping quiet lines whisper-1 did not hear, removes a talker 12 dB down (ja 38.7 → 13.8) but also real quiet lines (every other line 30 dB quieter: ja 2.6 → 3.8). That is the opposite of picking up faint speech |
| Whispering in quiet (4.3 / 8.3) | Loudness normalisation, pre-emphasis, shelves, word levelling, blend 0 / 1, bigger models | Nothing significant. The same speakers and sentences in a normal voice score 0.3 / 6.1: about two thirds of the Japanese number is spelling the scorer counts (かなえて / 叶えて); by reading it is 0.8 → 2.8. English loses about 4 points, 60% of it on one phrase that every model and variant gets wrong | No variant beat the baseline; fully denoised audio was worse (ja +12.7 *) |
### Denoiser speed (2026-11-28)

The first denoiser (plain JavaScript) took 0.33 s per 15.5 s window in Chromium,
0.38-0.46 s under load and up to 0.8 s for the first windows: 2-3 times the
150 ms budget. Now:

- **The network runs in WebAssembly SIMD** (`denoise/GtcrnWasm.mjs` +
  `gtcrn-simd.wasm`, 6 KB, hand-written WebAssembly text in
  `e2e/faint/build-gtcrn-wasm.mjs`). Every convolution is one kernel that adds
  weighted, shifted input rows into registers, four values per instruction;
  padding is zeros stored next to the data, and strided layers store their
  frequency axis split by phase, so no layer copies or branches. The recurrent
  layers along frequency run four frames at a time, those along time four
  frequency bins at a time. The sigmoid is computed instead of looked up.
- **A faster transform** (`denoise/Stft.mjs`): a frame is real, so its 512-point
  transform is one 256-point complex FFT (radix 4, all constants from tables),
  and the inverse overlap-adds straight into the output. 4-5 times faster than
  the old pair, same values to float32 rounding (the inverse: identical).
- **Warm-up in the worker** (`warmUp`): see `WARM_*` in section 3.

Measured with `e2e/faint/denoise-speed.mjs`: twelve 15.5 s windows of a real
clip (speech with music as loud), old and new code taking turns on the same
window in the same headless Chromium (156) or Node (26) process. The server
was shared with other jobs during all of these runs (load average 5-80 on 16
cores), so the milliseconds are inflated and the ratios are what to trust;
alone, the old code measured 0.27 s (Node) and 0.33 s (Chromium) per window on
this server.

| Where (load average) | Old, ms per window | New | Speed-up (median of per-window ratios) |
|---|---|---|---|
| Chromium worker (5-6) | 387 | 67.5 | 5.8x (first window 448 → 80) |
| Chromium worker (13-17) | 426 | 79 | 5.4x (first window 526 → 91) |
| Chromium worker (47-49) | 1432 | 266 | 5.1x (first window 1550 → 277) |
| Chromium worker (77-80) | 1482 | 302 | 5.2x (first window 2250 → 236) |
| Chromium, first job sent the moment the worker is created (5-6) | 538 round trip | 166 round trip (91 computing) | 3.2x; the rest is start-up and warm-up |
| Node (5-6) | 377 | 80 | 4.7x |
| Node (41-45) | 942 | 159 | 6.0x |
| Real extension, e2e `noisy-mp4`, 21 windows (10-27) | | median 95, 82-157 (first window 157) | |

Even the quietest run was not on an idle machine (the old code took 387 ms
there against 330 alone), so the new code's 67.5 ms is an upper bound; it
could not be measured on a quiet machine. Output: on those twelve windows the old and
new audio differ by at most 1.6e-6 (-112 dB), and after the blend and the
16-bit conversion 691 of 2,976,000 samples differ, each by one step; Chromium
and Node give byte-identical output. Against the original PyTorch model the
worst error went from 2.2e-4 to 5e-5 (float32 like PyTorch, and a computed
sigmoid instead of a table). Accuracy on 466 corpus clips (all long scenes, the
noisy single-line conditions, clean, all 41 background-only clips), old vs
new, paired: English 11.5% → 11.5% (change 0.0 [-0.4, 0.4]), Japanese 7.4% →
7.8% (+0.4 [-0.1, 1.0]), no background clip got a subtitle in either, no
chunk boundary moved. A quarter of the clips changed wording (the audio sent
differs in 1 sample of 4000, and the speech model does not give the same
answer twice at these noise levels). All of the Japanese +0.4 is one row
(pink noise 5 dB louder, +3.1 [-0.4, 8.3]) and most of that one clip; asked
again about identical audio, the API moved that row by +2.2 on its own. Over
the other 224 Japanese clips the change is 0.0.
### Chunk seams (2026-11-28)

A seam is the point where one chunk ends and the next begins. Problem: a cut can fall inside a line (a pause
between two sentences of one speaker looks like a pause between two speakers), and the piece left at the edge
of the next chunk is short and often in another language than the rest of that chunk. Both models then skip it.
In clean audio the "speech nobody wrote down" step already sends such a piece again. Under music or noise it
did not run at all, because there the energy regions are not only the speaker.

**What changed** (pipeline version 6, `SeamGuard.mjs`): under a background, a stretch of speech that whisper put
no words on is sent again on its own when (1) it touches a chunk edge that is a cut, (2) the denoised copy of the
chunk is clean by the same test as raw audio (`isCleanAudio`), and (3) the transcript's first (or last) sentence
is in whisper's text too; if it is not, the main model already wrote that stretch. What comes back is not added
when it repeats the transcript or the end of the neighbouring chunk.

**How it was measured.** `e2e/faint/seam-bench.mjs` runs the mixed-language programme (21 lines, 130 s) eight
times, each from a different start offset, so every line meets cuts at different places (54 Japanese and 105
English line results per condition), with music or pink noise mixed under it. Real API, cached. Recalled = at
least half of the line shown; "recall" = mean share of the line shown; `*` = the 95% bootstrap interval of the
paired change excludes 0.

| Programme | ja lines recalled | ja recall, change [95% interval] | en lines recalled | Requests per chunk |
|---|---|---|---|---|
| mixed, as recorded (clean) | 54 → 54 of 54 | 99.9% → 99.9% | 105 → 105 of 105 | 2.46 → 2.46 |
| mixed + pink noise 15 dB quieter | 53 → 53 | 95.2% → 95.2% | 103 → 103 | 2.22 → 2.22 |
| mixed + pink noise 5 dB quieter | 43 → 51 | 80.6% → 85.7%, +5.1 [1.9, 8.3] * | 102 → 102 | 2.49 → 2.57 |
| mixed + music as loud as the speech | 45 → 53 | 78.2% → 96.7%, +18.5 [10.3, 27.5] * | 105 → 105 | 2.09 → 2.29 |
| mixed + music 5 dB louder | 35 → 52 | 56.1% → 84.0%, +27.9 [19.2, 36.9] * | 105 → 105 | 2.13 → 2.39 |

The line at 118 s ("ありがとうございます。とても助かります。本当にいつもすみません。"), cut after its second sentence:
62% → 100% shown under music at both levels (all 8 offsets), 38% → 72% under pink noise 5 dB quieter. The same
line at 44 s: 13% → 100% (music as loud), 0% → 55% (music 5 dB louder). Every stretch sent again at a seam in
these runs gave new lines (9, 24 and 33 requests in the last three rows); none was sent in the first two.

Held-out check, run once after the code was final: another music track as loud as the speech and eight other
start offsets. Japanese lines recalled 40 → 52 of 54, recall 77.1% → 92.3%, +15.3 [8.3, 23.1] *; English
103 → 103 of 105; requests per chunk 2.07 → 2.17 (13 at a seam, all gave new lines).

Degradation corpus, long scenes (one language, 180 clips, about 1370 chunks): no row changed significantly
(English 6.6% → 6.7%, +0.1 [-0.1, 0.3]; Japanese 6.4% → 6.3%, -0.1 [-0.2, 0.0]), requests per chunk
2.05 → 2.14. Of the 126 extra requests there (1375 chunks), 108 came back empty (what the denoiser left of
the background at a chunk edge). Single lines are one chunk each and have no cut, so the rest of the corpus
is unchanged by construction (checked: none of the other 1409 clips changed its text or its request count,
and 0 of 41 background-only clips got a subtitle). Whole corpus: requests per chunk 2.14 → 2.19.

**The risk: other voices.** With people talking behind the speaker the denoised copy keeps them. The clean-copy
test rejects most such chunks, not all: where the other voices have gaps, the copy passes, and their words can
be added. Long scene with other voices 5 dB quieter: English 13.0% → 13.9%, +0.9 [-0.6, 2.8]; Japanese
5.3% → 5.4%. Worst case, built on purpose (single lines with other voices before and after, clip start and end
treated as cuts, pipeline `seams-alledges`): other voices 5 dB quieter, English 10.6% → 12.9%, +2.3 [0.0, 6.7],
Japanese 5.2% → 9.7%, +4.5 [1.3, 8.2] *; as loud as the speaker, +0.0 and +1.6 [0.0, 4.1]. Without the
clean-copy test the same worst case was +5.9 * / +9.3 * and +3.5 * / +8.3 *.

**Tried and rejected.**

| Idea | Result | Why not |
|---|---|---|
| Level guard: send a stretch only if its loud frames are within 6 dB of the written speech (denoised copy) | mixed + music as loud: ja recalled 45 → 45 of 54 (no gain); worst case other voices +1.7 / +1.6 | The denoiser turned the Japanese voice down 8-11 dB more than the English one under music, so the guard blocked exactly the pieces to recover. |
| No clean-copy test | same gains; worst case other voices 5 dB quieter +5.9 * (en), +9.3 * (ja) | Adds the other voices' words. |
| Send again anywhere in the chunk when the denoised copy is clean (not only at a cut) | mixed programme: same recall as at cuts only; long scene with other voices +1.2 (en), +0.9 (ja) | No gain measured, more risk. |
| Without the "already written" check (`writtenBeyondTiming`) | same recall; 39 requests that gave nothing new in the pink 15 dB row, and 9, 4 and 11 in the last three | Requests for nothing. |
| Without the neighbour check (`repeatsNeighbour`) | long scene, music as loud: English 1.3% → 1.6% | The end of a line the chunk before already had was shown twice ("...how they are written. How they are written."). |
| Cut rule that also asks the raw audio (`e2e/faint/cut-rules.mjs` `findSeamCut`: a pause of the denoised copy scores 0.3 s longer when the raw audio is at its quiet level there) | cuts inside a word (see below): 17.0% → 16.6% | No real change. |
| Other cut scores on the denoised copy: deeper pauses first, threshold 6 or 18 dB over the floor, pauses of 0.4 s first, weaker pull to the target length | cuts inside a word 16.9-18.2% against 17.0% | No real change. |

**Where cuts land** (`e2e/faint/cut-quality.mjs`, no API): the clean copy of each long scene shows where the
speaker really pauses. Under music 10 dB louder and pink noise as loud as the speech (40 scenes, 265 cuts; each
scene denoised in one piece, `--whole-clip`), 17% of the cuts made on the denoised copy fall inside a word (the clean copy is within 20 dB of its loud frames there), against 66% for cuts
made on the raw audio. None of the cut rules above lowered the 17%. They only reorder the quiet stretches the
denoised copy shows, and cannot tell a real pause from a place where the denoiser removed speech together with
the noise (whether that, or a window without any pause, is behind each bad cut was not measured). **Not built:** giving each chunk a
second of audio past both cuts and keeping only the words whose whisper times fall inside the chunk (about 25%
more audio per request, and a wrong alignment would lose or double words at seams that are fine today); it needs
its own measurement.
### Damaged audio: clipping and very-low-bitrate codecs (2026-11-28)

Goal: the three kinds of damage the denoiser did not help (hard clipping, very low bitrates, whispering in
a quiet room), each with its own repair, applied only where a measurement says the chunk has that damage.

**How it works** (pipeline version 6). Each look-ahead chunk is measured (`restore/AudioCondition`, about
10 ms of main-thread time for a 15.5 s window): share of samples flat against the chunk's maximum, share of
spectral holes, band edge, level, speech-to-floor ratio. `restore/AudioRestorer.chooseRoute` then picks, for
the copy the main model hears only:

| Measured | Repair | Why |
|---|---|---|
| At least 1% of the samples sit in flat runs at the rail | Declip (`restore/Declipper`, A-SPADE, in a worker): frames with up to 30% of their samples clipped are rebuilt, frames with 60% or more are left as they are | Rebuilding lightly clipped frames lowered the error a little at every overdrive level tested; rebuilding everything made heavy clipping much worse. |
| At least 5% spectral holes in every 5 s block, over a quiet floor | Pink noise 25 dB under the quiet part of the chunk | An MP3 encoder at 8 kbit/s sets whole bands to zero, frame by frame. With a steady floor under it the model made half as many errors. |
| Anything else (clean, quiet, whispered, narrowband, AAC, Opus, GSM, music or noise behind the speech) | Nothing | Nothing tried helped; see below. |

Pause detection, the skip gate, the timing model and the denoiser keep the original audio.

**How it was measured.** Same benchmark as above (`e2e/faint`, pipeline `restore` against `faint`), plus
extra sets built from the same 49 lines: clipping at more levels (the clean clips overdriven by 6, 12, 25
and 30 dB, the 20 long clean scenes by 20 and 35 dB, and clipping at 48 kHz followed by resampling to
16 kHz), eight more codecs and filters (plain low-pass at 2.5 / 3 / 4 kHz, MP3 16k at two sample rates,
telephone, GSM, Opus 8k), and MP3 8 kbit/s at 12 and 16 kHz sampling and AAC 8 kbit/s. "Change" is the mean
per-clip difference with a 95% bootstrap interval; `*` = the interval excludes 0.

| Clips | n (en / ja) | English WER % | Japanese CER % |
|---|---|---|---|
| MP3 8 kbit/s, three sampling rates pooled | 60 / 87 | 4.3 → 2.4 (-1.9 [-3.2, -0.7] *) | 12.9 → 6.0 (-7.0 [-10.7, -3.6] *) |
| of which the main-corpus row (8 kHz; not used to pick the noise level) | 20 / 29 | 4.2 → 2.5 (-1.7 [-4.2, 0.3]) | 12.7 → 7.3 (-5.4 [-10.7, -1.5] *) |
| MP3 16 kbit/s at 16 kHz (23 of 49 windows get noise) | 20 / 29 | 2.0 → 2.0 | 5.1 → 5.1 (+0.1 [-0.3, 0.5]) |
| AAC 8k / 16k, Opus 6k / 8k, GSM, telephone, low-pass 2.5 / 3 / 4 kHz, MP3 16k at 8 kHz | 20 / 29 each | not routed, identical | not routed, identical |
| Clipping, 6 dB over the peak | 20 / 29 | 1.6 → 1.6 | 0.9 → 1.2 (+0.2 [0.0, 0.7]) |
| Clipping, 12 dB | 20 / 29 | 1.6 → 1.3 (-0.3 [-0.8, 0.0]) | 1.1 → 1.1 |
| Clipping, 20 dB (main corpus) | 20 / 29 | 3.2 → 2.0 (-1.2 [-3.4, 0.0]) | 2.9 → 1.8 (-1.1 [-2.5, -0.1] *) |
| Clipping, 25 dB | 20 / 29 | 5.2 → 3.0 (-2.2 [-5.8, 0.0]) | 3.7 → 3.4 (-0.3 [-1.0, 0.4]) |
| Clipping, 30 dB | 20 / 29 | 8.4 → 7.4 (-1.1 [-6.1, 3.2]) | 8.2 → 6.9 (-1.4 [-4.6, 1.5]) |
| Clipping, 35 dB (main corpus) | 20 / 29 | 11.6 → 9.3 (-2.4 [-7.6, 1.9]) | 7.5 → 8.0 (+0.5 [-0.8, 1.9]) |
| Long scenes clipped, 20 dB | 8 / 12 | 1.8 → 1.0 (-0.8 [-1.9, 0.1]) | 2.6 → 2.2 (-0.4 [-0.9, 0.0]) |
| Long scenes clipped, 35 dB | 8 / 12 | 9.2 → 9.3 (+0.1 [-1.3, 1.6]) | 7.8 → 8.8 (+1.0 [-0.9, 3.1]) |
| All clipped clips pooled (334): 4.6 → 4.1 (-0.6 [-1.2, -0.0] *) | 136 / 198 | 5.3 → 4.2 (-1.1 [-2.3, 0.0]) | 4.2 → 3.9 (-0.3 [-0.8, 0.3]) |
| Clipped at 48 kHz, then resampled to 16 kHz (20 and 35 dB) | 40 / 58 | not detected, identical (2.8 / 12.8) | not detected, identical (2.7 / 7.3) |
| Whole main corpus (1589 clips; every row but clipping and MP3 8k is identical) | 624 / 924 | 8.8 → 8.6 (-0.2 [-0.4, -0.0] *) | 6.7 → 6.5 (-0.2 [-0.4, -0.0] *) |
| Background only (no speech) | 41 | 0 got a subtitle → 0 | |

Read the clipping rows with care. The gain is small, mostly English, and largest between 20 and 30 dB
of overdrive; mild clipping was already at the error of clean audio. The per-frame rule (30% / 60%) was
picked on the single lines; on the long scenes, which played no part in that choice, the change was
+0.0 [-0.6, 0.8] (20 clips better, 10 worse; better at 20 dB, worse at 35 dB). And clipping is only seen
when the flat tops survive to the 16 kHz samples: after resampling (and, not tested, after a lossy codec)
they do not, the chunk is not recognised as clipped, and nothing changes.

**Declipper check before any speech model.** Against the unclipped twin of each corpus clip (24 clips per
level, scale-invariant signal-to-distortion ratio): rebuilding every frame raised it from 4.65 to 8.11 dB at
20 dB overdrive and from 0.67 to 2.79 dB at 35 dB, in 1.4-1.8 s of CPU per 15 s (the earlier attempt: about
the same gain in 17 s). With the per-frame rule that ships, the ratio hardly moves at these levels (4.65 →
4.81 dB, 0.67 → 0.33 dB) because most voiced frames there are over the 30% limit and stay as recorded; what
is rebuilt is the lightly clipped part (syllable edges, quieter syllables). Samples that were not clipped
come back bit for bit, clipped ones only move outward (unit-tested). On a synthetic tone complex (20
equally spaced harmonics) the declipper made the waveform worse (23.1 → 18.8 dB): it is checked on speech
only. In headless Chromium (a plain page, synthetic 15.5 s chunk) the measurements took 7 ms and a
declipping job in the worker 0.1-0.25 s.

**Tried and rejected** (error before → after, English / Japanese; n = lines):

| Idea | Result | Why not |
|---|---|---|
| Rebuild every clipped frame | 20 dB: 3.2 / 2.9 → 2.5 / 2.1; 35 dB: 11.6 / 7.5 → 20.2 / 18.8 * | Best waveform, far worse transcripts on heavy clipping. |
| Rebuild every frame, then blend half and half with the clipped audio | 20 dB: → 1.1 / 2.8; 35 dB: → 12.6 / 9.0; six levels pooled -0.5 [-1.2, 0.3] | No better than the per-frame rule, worse at 35 dB, twice the CPU. |
| Per-frame rule 50% / 80% instead of 30% / 60% | 20 dB: → 1.6 / 1.8; 35 dB: → 9.9 / 8.0 | Same within noise; 30 / 60 rebuilds less and is faster. |
| Comfort noise for every chunk whose sound ends at or below 3.5 kHz (instead of holes) | MP3 8k: same gain; AAC 8k: 4.3 / 7.1 → 2.3 / 9.7 (-2.0 [-4.2, 0.1] / +2.6 [-0.0, 5.8]); low-pass 3 kHz: +0.2 / +0.9; 2.5 kHz: -0.4 / -1.0 | Helps one language and hurts the other on AAC 8k; plain narrowband speech needs nothing. Holes single out the MP3 damage. |
| Comfort noise under every chunk with a quiet floor, holes or not | clean: 1.6 / 0.9 → 1.6 / 1.3; AAC 16k: 1.4 / 2.9 → 2.0 / 2.2; Opus 6k: 1.7 / 3.7 → 2.1 / 4.7 (+1.0 [-0.1, 2.5]); pooled +0.1 / +0.1 | Slightly worse where there is nothing to fix; also the measured cost of a false alarm of the hole detector. |
| Comfort noise 30 / 35 / 40 dB under the quiet part instead of 25 | MP3 8k at 12 and 16 kHz (40 / 58 lines; before 4.3 / 13.0): 25 → 2.3 / 5.3, 30 → 3.0 / 6.7, 35 → 2.8 / 7.3, 40 → 3.4 / 8.7 | Less noise, less gain. |
| Holes counted over the whole window instead of per 5 s block | About half of the 49 "faint speech after loud music" windows measured over 5% holes (median 5.9%, up to 54%) and would get noise 5 dB louder than the speech | The music has holes, the speech does not. Not run through the models; per block, 0 of 49 are routed. |
| Whisper: bring every chunk to -23 dBFS | 4.0 / 8.7 → 4.5 / 9.0 (+0.4 [-0.3, 1.2]) | 64 real whispered lines (also at -50 dBFS); not better. |
| Whisper: pre-emphasis 0.97 / 0.6 | → 3.8 / 8.0 (-0.5 [-1.6, 0.4]); → 4.0 / 7.9 (-0.5 [-1.2, 0.0]) | Not significant. |
| Whisper: tilt down (de-emphasis 0.6); pre-emphasis 0.97 + level; pink noise 35 dB under | → 4.0 / 8.7; → 4.4 / 9.2; → 3.9 / 8.6 | No effect or worse. |
| Rail tolerance 0.1% | Half of the flat samples of the corpus clips missed | Noise at -75 dBFS on top of the flat tops. Now 0.4%. |

### Other voices (2026-11-28)

**Opt-in.** Everything in this section runs only with the "Hide quieter background voices" option on (off by default): it trades soft lines spoken over or straight after a louder voice for fewer background lines.

Goal: when somebody else talks behind the main speaker, show the main speaker's lines and not theirs.

**What the error is made of** (`e2e/faint/overlap-analysis.mjs`, pipeline version 5). "Lost" = the main
speaker's words missing or wrong; "added" = words put in; both as a share of the words (characters for
Japanese) the main speaker said. "Other voice" = shown words that are the second talker's; "best case" =
the error left if exactly those were removed. The one-voice clips are every normal line with one other
line of the same language under it, starting before it and running on about 3.5 s after it (147 clips).

| Clips | Lang | Error | Lost | Added | Other voice | Best case |
|---|---|---|---|---|---|---|
| one other voice, 6 dB quieter | en / ja | 53.5% / 73.3% | 11.9 / 14.8 | 57.8 / 80.1 | 64.1 / 86.7 | 15.8% / 19.8% |
| one other voice, 12 dB quieter | en / ja | 50.1% / 54.3% | 3.2 / 2.2 | 49.6 / 54.2 | 48.0 / 50.6 | 5.8% / 6.7% |
| one other voice, 20 dB quieter | en / ja | 44.8% / 44.7% | 1.3 / 1.0 | 41.4 / 42.3 | 38.5 / 37.7 | 4.4% / 6.6% |
| six voices at once, 5 dB quieter | en / ja | 10.6% / 5.2% | 8.7 / 3.5 | 1.1 / 1.1 | | |
| six voices at once, as loud | en / ja | 34.5% / 33.1% | 31.1 / 23.4 | 5.3 / 12.1 | | |
| long scene, six voices 5 dB quieter | en / ja | 13.0% / 5.3% | 12.6 / 4.4 | 0.4 / 0.8 | | |

Two different problems. One voice that can be understood: the main speaker's words are nearly all there,
and the error is the other voice's words being written down as well. Six voices at once (nobody can be
understood): little is added; the main speaker's words are lost or misheard, and no filter on the lines
brings those back.

Most of the added words came from the pipeline's own second pass, not from the model: the main model's
transcript alone had 5.4% / 6.8% error with the voice 20 dB down and 15.5% / 38.7% at 12 dB. The step that
re-sends speech "nobody wrote down" took the other voice (which both models had left out) for forgotten
speech and sent it again on its own, where it comes back as text. Audio with a second voice and nothing
else passes `isCleanAudio`, so the step was not held back.

**Policy.** Subtitles follow the loudest voice of the chunk. A second voice gets no subtitle when it is
10-25 dB quieter than the main one and talks behind it or straight on after it. It keeps its subtitle
when it starts after a pause, however quiet: that is what a line of dialogue from the far side of the
room looks like, and scenes where every other line is 15 or 30 dB quieter must stay whole (they do: see
the table). A voice less than 10 dB quieter is a second speaker, not a background: one speaker's own
lines differ by that much.

**What changed** (pipeline version 6, `BackgroundVoices.mjs`):

1. Speech that neither model put words on is only sent again when it is less than 12 dB under the speech
   that has words (`loudStretches`).
2. A line timed by a model is dropped when it is 10-25 dB under the loudest line of the chunk, is a
   sentence of its own, and there is no pause of 0.2 s between it and louder speech
   (`dropBackgroundVoices`); so is a quiet line right next to a dropped one at the same level.
   "A sentence of its own": the line before it ended a sentence, it does not run on into a louder line,
   and it is not the first line of the chunk (that one may be the quiet end of a sentence begun in the
   chunk before).

**Result** (before = version 5, after = version 6; change with a 95% bootstrap interval, `*` = excludes 0):

| Clips | Lang | n | Before | After | Change | Recovered (error ≤ 50%) |
|---|---|---|---|---|---|---|
| one other voice, 6 dB quieter | en | 20 | 53.5% | 49.9% | -3.5 [-8.1, 0.0] | 11 → 11 |
| one other voice, 6 dB quieter | ja | 29 | 73.3% | 71.0% | -2.2 [-6.7, 0.0] | 8 → 9 |
| one other voice, 12 dB quieter | en | 20 | 50.1% | 26.1% | -24.0 [-37.8, -11.1] * | 12 → 16 |
| one other voice, 12 dB quieter | ja | 29 | 54.3% | 27.8% | -26.5 [-37.7, -15.1] * | 14 → 24 |
| one other voice, 20 dB quieter | en | 20 | 44.8% | 13.1% | -31.7 [-46.4, -18.6] * | 14 → 19 |
| one other voice, 20 dB quieter | ja | 29 | 44.7% | 4.9% | -39.8 [-50.9, -28.9] * | 18 → 28 |
| six voices at once, 5 dB quieter / as loud | en | 20 | 10.6% / 34.5% | 10.6% / 34.5% | 0.0 | 18, 14 → 18, 14 |
| six voices at once, 5 dB quieter / as loud | ja | 29 | 5.2% / 33.1% | 5.2% / 33.1% | 0.0 | 29, 22 → 29, 22 |
| all 1548 speech clips of the degradation corpus | en / ja | 624 / 924 | 8.8% / 6.7% | 8.8% / 6.7% | 0.0 [0.0, 0.0] | 593, 903 → 593, 903 |
| background only | | 41 | 0 got a subtitle | 0 got a subtitle | | |

The main speaker's own words lost stayed the same in every one-voice row (11.9 / 14.8, 3.2 / 2.2, 1.3 / 1.0%):
what went is the other voice. Requests per chunk on these clips fell from 2.90 to 2.46. What is left at
12 dB is the other voice starting after a pause of its own (kept by policy) or written into the main
speaker's line; at 6 dB nearly all of it is left. On the 1589-clip degradation
corpus the text of one clip changed (a misheard fragment dropped, 11.9% → 11.2%) and 108 of 6022 requests
were saved; the mixed-loudness scenes (every other line 15 or 30 dB quieter) are character for character
the same. Six voices at once did not move: there the main speaker's words are lost, not somebody else's added.


**Tried and rejected** (same corpora and cached answers; most rows are the rule applied offline to the cues
and frame energies saved by one corpus run, `overlap-analysis.mjs --gate`; "full corpus" = the 1589 clips):

| Idea | Result | Why not |
|---|---|---|
| Drop every line 8 dB or more under the loudest, joined without a pause (no sentence rule) | 129 lines dropped in 119 clips of the full corpus, English +1.0 points [0.7, 1.3] | The dropped lines were sentence ends ("...global warming to" / "cope with the impacts."), up to 22 dB quieter than the start of their sentence. |
| Levels from the original audio instead of the denoised copy | scenes with every other line 15 dB quieter over music: English 6.8% -> 13.0% [+1.5, +11.7], Japanese 4.3% -> 6.8% | Music fills the pauses, so quiet lines look joined to loud ones. |
| The 10 dB check on all re-sent speech (also what whisper heard and the main model skipped) | voice 20 dB down, English 9.2% -> 7.9%; mixed-loudness scenes, English +1.3 points in both | That re-send is what brings back a quiet line the main model skipped. |
| Pause of 0.3 s instead of 0.2 s | voice 12 dB down, Japanese 25.8% -> 20.0%; mixed-loudness Japanese +1.2 points | Pauses between real lines start at 0.25 s. |
| "Is a second voice there at all": sound level in the gaps between and inside the main speaker's lines | 5th percentile of frames inside the loud lines, relative to their level: clean -56 / -44 / -25 dB (10th / 50th / 90th percentile of chunks), voice 20 dB down -47 / -33 / -25 dB | The ranges overlap; no threshold. |
| Second request with the original audio when the transcript and whisper disagree, keep the one closer to whisper | six voices as loud: English 35.8% -> 32.4%, Japanese 29.2% -> 30.2%; all single lines 8.8% -> 8.7%, 6.3% -> 6.3% for 64 extra requests on 1342 clips | No gain. Even always picking the better of the two only reaches 30.3% / 26.2%. |
| Show whisper-1's text when it differs | six voices as loud: Japanese 23.7% vs 29.2%, English 39.9% vs 35.8% | Better in one language, worse in the other. |
| Prompt "Transcribe only the main, loudest speaker."; 30% / 75% / 100% denoised in the blend | measured in an earlier round: no gain from the prompt; 30% helped six-voices-as-loud (34.5 -> 30.7, 33.1 -> 28.3) but not the 5 dB rows | Not re-run here. |
| Telling voices apart by pitch or timbre | not built | It would not change the policy: a quiet line after a pause may be another speaker and still be dialogue. It could protect one speaker's own quiet sentence right after a loud one, which this rule drops when no pause separates the two (its main risk; 0 such drops in the corpus). |

## 3. Rules and constants

| Constant | Value | Why |
|---|---|---|
| `FIRST_CHUNK` | 2–6 s, target 3.5 s | Short so the first line comes back fast, but ≥ 2 s so it isn't cut inside a phrase (1.2 s produced empty results in testing). |
| `NEXT_CHUNK` | 3–15 s, target 8 s | Long enough for context; cut at the longest pause so chunks line up with sentences (mixed-language chunks were mistimed otherwise). |
| Cut score | `min(pause, 1.5 s) − 0.1 × distance from target` | Long pauses outweigh hitting the target length. |
| `TIMING_MODEL` / `URGENT_TIMING_WAIT_MS` | `whisper-1` / 150 ms | Timing source for text-only models; the playhead chunk waits at most 150 ms for it, then gets re-timed later. |
| `SEEK_BACKOFF_SEC` | 1 s | After a seek, start a bit earlier so the first word isn't cut. |
| Prompt | previous chunk's text, whisper models only | Keeps names and spelling consistent. Text-only models get none: it made `gpt-4o-mini-transcribe` lose one language of mixed chunks more often (15 vs 4 of 380 lines) and was echoed back on music. |
| `PROMPT_ECHO_MIN_CHARS` / `PROMPT_ECHO_MIN_SHARE` | 12 chars / 50% | A transcript is dropped when, after `normalizeText`, it is inside the prompt and at least this long and this share of the prompt. Long enough that short real repeats ("thank you") survive. |
| `PIECE_MIN_EXACT_SHARE_INV` / `PIECE_MIN_RUN` | 4 (a quarter) / 3 chars | A line counts as heard by whisper when at least a quarter of its characters match exactly, in runs of ≥ 3 in a row. Spelling variants (美味しい / おいしい) share more; a line whisper wrote in English shares none, and scattered single-letter matches don't count. |
| `MAX_WORD_CPS_CJK` / `MAX_WORD_CPS` / `MIN_CHARS_FOR_CPS` | 20 / 40 chars/s, words ≥ 6 chars | A timed word faster than this has a broken timestamp and gives no times. Fast speech is about 12 (Japanese) and 20 (English) chars/s; short words are exempt because whisper often gives them near-zero durations. |
| `UNHEARD_MIN_SEC` / `UNHEARD_MIN_CHARS` | 1 s / 8 chars | Smallest run of unmatched whisper words treated as left-out speech; shorter runs are spelling differences ("7" / "seven"). |
| `UNHEARD_MAX_WIDEN_SEC` / `UNHEARD_EDGE_PAD_SEC` | 1 s / 0.1 s | A left-out stretch is widened to the pauses around it (whisper's times for a stretch it translated ran 0.8 s short), but by at most 1 s so speech already in the transcript isn't sent again. |
| `MAX_LEFT_OUT_PER_CHUNK` / `LEFT_OUT_DUPLICATE_SHARE` | 2 / 50% | At most 2 extra requests per chunk. A result with ≥ 50% of its character trigrams already in the transcript is not added (whisper had only translated speech the transcript has: 4 of 70 test chunks, each costing one short extra request). |
| `AUDIBLE_DB` / skip gate | -70 dBFS for ≥ 0.3 s | Only near-silence is skipped. The speech/no-speech call is left to the model: `e2e/faint/bench.mjs` (2026-11-24) showed `gpt-4o-mini-transcribe` and `whisper-1` transcribe lines spoken at -63 dBFS, which the old -60 gate partly dropped, and return no text for noise-only or music-only audio. |
| `PIPELINE_VERSION` | 6 | Part of the cache key. Version 1 cached gate-skipped chunks as empty, so faint speech stayed missing on replay even after the gate was loosened. Version 2 translations can hold re-translated earlier lines and miss left-out speech. Version 3 chunks were cut and sent without the denoiser. Version 4 denoised clean audio too and never re-sent speech nobody wrote down. Version 5 did not re-send speech at chunk cuts under a background, and sent clipped and codec-holed chunks unrepaired. The "hide quieter background voices" option adds `bgv` to the key. With the denoiser switched off the key also gets `raw`, so the two kinds of result are never mixed. |
| `denoise` (setting) | on | "Clean up noisy audio" in the options. Off = chunks are cut and sent as in version 3 (plus the re-send of speech nobody wrote down). |
| `CLEAN_BLOCK_SEC` / `CLEAN_RANGE_DB` / percentiles | 5 s / 27 dB / 95th and 5th | `isCleanAudio`. Measured on the `e2e/faint` corpus: with music, noise, other voices or long echo behind the speech the loud-to-quiet range of a window was 2-24 dB; without, 32 dB and up. 27 and 30 gave the same verdict on every window with a background (none judged clean); 27 was kept because blocks of dense clean speech in the e2e fixtures sit at 29-30 dB. Blocks of 5 s, because music that stops for a while would lend its silence to the part where it plays. The 5th percentile needs only 0.25 s of quiet per block, which the gaps inside fluent speech usually provide. A block with nothing above `AUDIBLE_DB` counts as clean. Result on the corpus: 0% of windows with a background judged clean, 96-100% of single clean lines, 78% of windows in long clean scenes (dense speech is denoised needlessly, which costs time, not accuracy). |
| `UNCOVERED_MIN_SEC` / `UNCOVERED_MAX_TOUCH_SEC` / `UNCOVERED_JOIN_SEC` | 1 s / 0.2 s / 1 s | `findUncoveredSpeech`. 1 s of speech is the same floor as `UNHEARD_MIN_SEC`. A region counts as transcribed as soon as whisper's segments reach more than 0.2 s into it: whisper's times often stop 1-2 s before the speech does (18 of 49 clean lines in the corpus), so "the part of a region after the last word" would re-send speech the text already has. 0.2 s allows for a segment edge that is a little off. Uncovered regions up to 1 s apart go out as one request (two short sentences came back as one answer). Shares the `MAX_LEFT_OUT_PER_CHUNK` limit. |
| `SEAM_EDGE_SEC` | 0.5 s | `findSeamGaps`. A stretch belongs to a cut when it starts within 0.5 s of the chunk start or ends within 0.5 s of its end. Cuts sit in the middle of a pause, so with the 0.15 s speech padding this means the pause at the cut was shorter than about 1.3 s; after a longer pause a new line starts, which is not a seam problem. Not tuned. |
| `SEAM_DUPLICATE_SHARE` / `SEAM_NEIGHBOUR_EXTRA_CHARS` | 50% / 10 chars | `repeatsNeighbour` and `writtenBeyondTiming`. Same share of character trigrams as `LEFT_OUT_DUPLICATE_SHARE`. The neighbouring chunk's text is only compared on the side of the cut: twice the length of the new text plus 10 characters, so a line that repeats something said much earlier still counts as new. Not tuned. |
| `SEAM_MIN_SENTENCE_CHARS` | 4 chars | `writtenBeyondTiming`: a first or last sentence shorter than this ("Oh.") is too short to say whether whisper has it. Not tuned. |
| `hideBackgroundVoices` (setting) | off | "Hide quieter background voices" in the options. Gates `dropBackgroundVoices` and `loudStretches` (the two rows below). Off by default because it can also hide a real soft line, e.g. one person muttering right after shouting, which works against picking up soft speech. |
| `dropDb` / `maxDropDb` (`VoiceGateDefaults`) | 10 dB / 25 dB | How far under the loudest line of its chunk a line must be to count as a background voice. Under 10 dB is one speaker's own range: of 5409 lines in the corpus without other voices, 6.8% were 6 dB or more under the loudest line of their chunk and 3.4% were 10 dB or more (nearly all of those are the trailing end of a sentence, which the sentence rule keeps); a second voice mixed 12 dB down measured 11-14 dB down. Over 25 dB the model no longer writes a voice that talks behind another one (20 dB down: after this change the other voice's words shown came to 3.5% / 10% of the main speaker's word count, Japanese / English), so such a line is a quiet line of dialogue, or the "loud" line next to it is music (speech at -50 dBFS after music at -15 dBFS was dropped without this limit). |
| `resendDb` | 12 dB | Speech that no model put words on is sent again only when it is less than 12 dB under the speech that has words. Wider than `dropDb` because the re-send exists for the second speaker of a dialogue, who can be that much quieter: in the mixed-language test video the Japanese voice is 7.5-9.4 dB under the English one, and its skipped line must come back. 10 instead of 12 changed one English row of the one-voice corpus by about 2 points (offline estimate); 15 let the voice 12 dB down back in (25.8% -> 31.3% Japanese, 21.3% -> 34.4% English). |
| `pauseDb` / `pauseSec` / `slackSec` | 6 dB / 0.2 s / 0.3 s | A pause between a quiet line and louder speech: 0.2 s of frames at least 6 dB under the quiet line's own level, looked for from 0.3 s before the earlier line's end to 0.3 s after the later line's start (model word times are off by that much). With a pause the quiet line is dialogue and stays. 0.3 s instead of 0.2 s removed more of the other voice (Japanese, voice 12 dB down: 25.8% -> 20.0%) but cost a real quiet line in the mixed-loudness scenes, whose pauses start at 0.25 s. |
| `chainDb` | 4 dB | A quiet line next to a dropped one and within 4 dB of it is the same voice going on, pause or not. |
| `firstCue` | off | The first line of a chunk is never dropped on its own: the quiet end of a sentence cut by the chunk border looks the same as a voice that was talking before the main one. Allowing it gained 1.7 points on two English rows (one clip each) of the one-voice corpus. |
| `minMainShare` / `minMainSec` | 40% / 1.5 s | The loud lines must hold this much of the chunk's subtitled time, or nothing is dropped: one loud word before a normal line is not a main speaker. Not tuned (no corpus clip is near the limit). |
| `MODEL_MIX` | 0.5 | Share of the denoised signal in what the main model hears. Measured: 0.5 beat 0.3 and 0.75 by a little, and 1.0 (denoised only) was far worse than no denoising (see "Faint and noisy speech"). |
| `TARGET_ACTIVE_DB` / `ACTIVE_RANGE_DB` / `MIN_LEVEL_DB` | -23 dBFS / 30 dB / -90 dBFS | Before the network, audio is scaled so its loud part (20 ms frames within 30 dB of the loudest) sits at -23 dBFS, an ordinary speech level, and scaled back after: the network was trained on audio at normal levels and removes less from very quiet input. Below -90 dBFS the audio is digital silence and is left alone. |
| STFT size / hop | 512 / 256 samples (32 / 16 ms), square-root Hann window | Fixed by how GTCRN was trained; not tunable. The transform is in `denoise/Stft.mjs`. |
| `SIGMOID_RANGE` / `SIGMOID_STEPS` | ±12 / 8192 | JavaScript network only: its sigmoid comes from a table with linear interpolation (error under 1e-6): `Math.exp` was a third of the run time. |
| Sigmoid in `gtcrn-simd.wasm` | `1 / (1 + exp(-x))`, x limited to ±87, exp = Cephes `expf` (power of two split off, degree-5 polynomial) | A table lookup cannot be done on four values at once; the polynomial can. Relative error about 1e-7. ±87 keeps `exp` inside what a 32-bit float holds. The coefficients are the published Cephes ones, not tuned. |
| `ROW` / `HISTORY` (`GtcrnWasm`) | 36 floats / 10 frames | Layout, not tuning. A row holds 33 frequency values with a zero before and after (the convolutions' padding), rounded up to a multiple of four floats. The dilated convolution looks back 2 × its dilation frames and the largest dilation is 5, so 10 zero frames sit in front of its input. |
| `WARM_SECONDS` / `WARM_MIN_RUNS` / `WARM_MAX_RUNS` / `WARM_SETTLED` / `WARM_BUDGET_MS` | 1 s / 6 / 16 / 1.15 / 500 ms | Warm-up when the worker starts (`warmUp`): the denoiser runs on one second of noise until a run is no longer 15% faster than the best before it. Browsers optimise busy code a moment after it first runs. Measured in Node: first run 20-30 ms, settled at 5-6 ms after three to six runs, so at least 6 are done; 16 runs or half a second is the limit on a slow machine (a chunk arriving meanwhile waits, and the wait must stay far below `DENOISE_TIMEOUT_MS`). Measured in Chromium: the first real window takes about as long as later ones (80 vs 67.5 ms; without warm-up the first windows took up to 2.5 times as long), and worker start-up including the warm-up takes about 75 ms. The values were chosen from these observations, not swept. |
| `DENOISE_TIMEOUT_MS` | 5 s | A 15.5 s window took about 0.33 s in Chromium on the test server with the JavaScript network and takes about a fifth of that with WebAssembly. Past 5 s the machine is far slower than that and waiting would hold chunks back longer than the request itself; the denoiser then stays off until the player is reloaded. Not re-tuned for the faster network: with the test server five times overloaded the JavaScript network ran into this limit (first window 3.7 s, then switched off), the WebAssembly one stayed at 0.2-1.3 s. |
| STFT size / hop | 512 / 256 samples (32 / 16 ms), square-root Hann window | Fixed by how GTCRN was trained; not tunable. |
| `SIGMOID_RANGE` / `SIGMOID_STEPS` | ±12 / 8192 | The network's sigmoid comes from a table with linear interpolation (error under 1e-6): `Math.exp` was a third of the run time. |
| `DENOISE_TIMEOUT_MS` | 5 s | A 15.5 s window takes about 0.35 s on a 2020 laptop (Apple M1). Past 5 s the machine is over ten times slower and waiting would hold chunks back longer than the request itself; the denoiser then stays off until the player is reloaded. |
| `CLIP_TOLERANCE` / `CLIP_MIN_RUN` / `CLIP_MIN_PEAK` | 0.4% / 2 samples / -60 dBFS | `measureClipping` (and the declipper's own mask). A sample is at the rail when it is within 0.4% (0.035 dB) of the chunk's largest sample; two or more in a row are a clipped run. Clipping gives identical values; 0.4% also covers 16-bit rounding and a faint noise floor added afterwards (with 0.1%, half of the flat samples of the corpus clips, which carry noise at -75 dBFS on top, were missed). Unclipped corpus windows had at most 0.02% of their samples in such runs (a synthetic sweep 0.07%). Chunks peaking under -60 dBFS are not examined. |
| `CLIP_MIN_RATIO` | 1% of samples | From this share of samples in clipped runs a chunk goes to the declipper. Measured per 15.5 s window: unclipped audio 0-0.07%; clipping 6 dB over the peak 0.1-3.9% (about half the windows pass, and nothing is lost on the others: their error is that of clean audio), 12 dB 1.1-16%, 20 dB 9-41%, 35 dB 26-72%. |
| Declipper: `FRAME` / `HOP` / `REDUNDANCY` | 512 / 256 samples / 2 | 32 ms frames (speech holds still that long), half overlapping, spectrum with twice as many bins as samples. Redundancy 1 restored less (signal-to-distortion gain at 20 / 35 dB overdrive +1.9 / +0.7 dB against +3.6 / +2.0), 4 no more; hop 128 gained 0.4 dB for twice the time. |
| Declipper: `SPARSITY_STEP` / `MAX_ITERATIONS` / `EPSILON` | 4 bins / 40 / 2% | Each iteration allows 4 more spectrum bins, up to 160 of 513; a frame is done when what lies outside the allowed bins is under 2% of it. Smaller steps restore more for proportionally more time (step 16 / 8 / 4 / 2: +1.8 / +2.9 / +4.0 / +5.0 dB at 20 dB overdrive, hop 128); 4 kept a fully clipped 15.5 s window at 1-2 s of worker time. |
| Declipper: `TRUST_BELOW` / `TRUST_NONE_AT` | 30% / 60% of a frame's samples clipped | Frames with up to 30% of their samples clipped are rebuilt in full, frames with 60% or more are left as recorded, in between the two are blended. Rebuilding every frame gave the best waveform (+3.5 dB at 20 dB overdrive, +2.1 dB at 35 dB) but worse transcripts on heavy clipping (35 dB: error 11.6% → 20.2% English, 7.5% → 18.8% Japanese): the model copes better with a square wave than with a wrong guess. Two settings were tried (30/60 and 50/80), on the same single-line clips the result is reported on; the long scenes were not used for the choice. |
| Declipper: `MAX_OVERSHOOT` / `PEAK_LIMIT` | 10× the rail / 0.98 | Rebuilt peaks are capped at 20 dB over the rail (beyond it the estimate is noise). They stand above full scale, so the repaired copy is turned down to peak at 0.98 before it becomes a 16-bit WAV (`limitPeak`); the models score the same from -23 to -60 dBFS. |
| `HOLE_BAND_HZ` / `HOLE_DEPTH_DB` / `HOLE_ACTIVE_RANGE_DB` / `HOLE_MIN_FRAMES` / `BLOCK_SEC` | 312-2500 Hz / 70 dB / 20 dB / 16 frames / 5 s | `measureSpectrum`: a frequency bin is a hole when it is more than 70 dB under the strongest bin of its frame, in the band where a voice has most of its energy, over frames within 20 dB of the block's loudest. 70 dB is deeper than the breath noise between the harmonics of a recorded voice. Judged per 5 s block (needs 0.5 s of loud frames) and the block with the fewest holes counts, so a pure tone or sparse music next to clean speech doesn't. |
| `HOLE_MIN_RATIO` | 5% of bins | From this share a chunk counts as damaged by a very-low-bitrate codec and gets comfort noise. Measured per window: MP3 at 8 kbit/s (8, 12 and 16 kHz sampling) 5.6-46%; clean, low-passed (2.5-4 kHz), AAC 8k / 16k, Opus 6k / 8k, GSM, telephone 0-4.2%; MP3 at 16 kbit/s 0.4-10% (a third of those windows pass; no change in error there). |
| `COMFORT_MIN_SNR_DB` | 35 dB | Comfort noise only over a quiet floor (loud part at least 35 dB over the 10th-percentile frame). With music or noise behind the speech the holes are already covered, and those chunks go through the denoiser instead. |
| `COMFORT_NOISE_DB` | -25 dB | Pink noise level relative to the loud part of the quietest 5 s block that holds sound (about 30 dB under the level of a single line). Measured on MP3 8 kbit/s (40 English + 58 Japanese lines; error before 4.3% / 13.0%): -25 → 2.3% / 5.3%, -30 → 3.0% / 6.7%, -35 → 2.8% / 7.3%, -40 → 3.4% / 8.7%. |
| `MIN_ACTIVE_DB` | -70 dBFS | Chunks whose loud part is under this get no repair, and a 5 s block whose loudest frame is under it is not judged: the level of the skip gate (`AUDIBLE_DB`). |
| `BANDWIDTH_DROP_DB` | 55 dB | `measureSpectrum` band edge. Reported with the other measurements and used to keep bins above the edge out of the hole count; no repair is chosen on it (see "Damaged audio"). |
| `START_GATE_MAX_MS` | 2.5 s | Longest `play()` waits for the first line (`waitForFirstLine` option). Measured 1.3–2.2 s in testing. |
| `AUTO_START_DELAY_MS` | 300 ms | Grace period for page-provided subtitles before auto-generation starts. |
| `lookaheadSeconds` | 120 (setting) | How far ahead to transcribe; capped by FastStream's buffer-ahead (300 s). |
| `concurrency` | 3 (setting) | Parallel API requests. |
| `MAX_ATTEMPTS` / `RETRY_DELAY_MS` | 3 / 3 s | Retry a failed chunk; 400/401/403/404 stop the engine instead. |
| Chunker: `minSilenceMs` / short pause | 250 / 100 ms | Prefer a real pause; else a gap between words; else the quietest point near the target. |
| Cue limits | 42 chars/line (16 for CJK), 2 lines, 0.8–7 s, 20 cps (8 for CJK) | Common broadcast subtitle rules. |
| Whisper filters | `no_speech_prob > 0.6` and `avg_logprob < -1`, or `compression_ratio > 2.4` | Same defaults as openai/whisper's own decoder. |
| Live tap | 7 s max chunk, emit after 0.45 s of trailing quiet | Keep live lag to about one sentence. |

## 4. Assumptions

- Fragment `start`/`end` times match the video timeline. True for DASH; for HLS
  they are summed `EXTINF` durations, which drift if the stream has
  discontinuities (cues would be offset by the drift).
- Audio is AAC/MP3 (TS) or anything Chrome's `decodeAudioData` handles
  (fMP4/WebM). AC-3/E-AC-3 in TS isn't extracted → engine falls back to live capture.
- DRM-encrypted audio can't be decoded (by design).
- The speech-energy threshold assumes speech is louder than the background.
  Look-ahead chunks are cut on the denoised copy, where that holds far more
  often. The chunk at the playhead and live capture still use the raw audio:
  loud music under speech lowers their cut quality (cuts still happen, at the
  quietest point).
- The denoiser assumes one main voice over a background that doesn't sound like
  speech. Other people talking are speech to it and stay (babble gained nothing
  in testing). If it is wrong, the model still hears the original at half
  strength, and the skip check never looks at the denoised copy, so a mistake
  can cost accuracy but can't silence a chunk.
- Other voices: the main speaker is the loudest voice of the chunk, and a background voice talks
  without waiting for the main one to finish. A quieter voice that starts after a pause is shown (it
  cannot be told from a quiet line of dialogue); so are a voice less than 10 dB down, a voice heard
  before the main speaker's first line of a chunk, and words of the other voice that the model wrote
  into the main speaker's own line. Punctuation decides what a
  sentence is: with a model that returns none, no line ends a sentence and nothing is dropped. Lines
  placed by pauses alone (precise timing off, or the transcripts too different to align) are never
  dropped: their times are guesses. Nor is anything dropped in audio that is not clean and has no
  denoised copy (a noisy chunk at the playhead, the denoiser switched off or timed out, live capture):
  music would hide the pauses that tell a line of dialogue from a background voice. The chunk at the playhead is checked when its timing arrives, so a
  background line there can show for a moment and then go.
- The denoiser needs a module Web Worker (Chrome 80+, Firefox 114+). Without
  one, or after one failure or timeout, chunks go out as in pipeline version 3.
- The fast network needs WebAssembly with 128-bit SIMD (Chrome 91+, Firefox
  89+, and a CPU with SSE4.1 or NEON) and a content security policy that allows
  WebAssembly (`'wasm-unsafe-eval'`, already in `manifest.json`). If the module
  cannot be fetched or compiled, or ever throws (for example its memory cannot
  grow), the worker uses the JavaScript network from then on.
- The WebAssembly network keeps its working memory: about 31 KB per 16 ms
  frame of the longest window it has seen, 30 MB for the engine's 15.5 s
  windows, held by the worker until the player closes.
- Clipping is only recognised when the flat tops survive to the 16 kHz samples the engine works
  on: runs of identical values. Audio that was clipped and then resampled or encoded with a lossy
  codec has ripples instead of flat tops; it is not detected and goes out as before (measured:
  clipping at 48 kHz followed by resampling to 16 kHz, 0 of 98 clips detected). The rail is taken to be
  the same on both sides (no DC offset).
- Comfort noise assumes holes mean a starved encoder. A chunk of nothing but pure tones over digital
  silence also has holes and gets noise under it; the model wrote nothing for such a clip in testing.
- The repair needs a module Web Worker for declipping only; without one, clipped chunks go out as
  they are. Like the denoiser, it never touches the chunk at the playhead or live capture.
- `isCleanAudio` assumes a background plays without gaps. Music or noise that
  falls silent for a quarter of a second in every 5 s block passes as clean;
  that window is then cut and sent raw, as in version 3. The other way round,
  fluent clean speech with no quarter-second gap in 5 s is denoised needlessly
  (slower, same result).
- Speech nobody wrote down is only looked for in clean audio. Behind a
  background the energy regions also hold the background, and with other
  voices even the denoised copy does: re-sending those stretches added the
  other voices' words (see "Round 2").
- The seam check assumes that a denoised copy which passes `isCleanAudio` holds the speaker and nothing else.
  Other voices with gaps between them pass too (see "Chunk seams"), and their words can then be added at a cut.
  It also needs the denoised copy: the chunk at the playhead and live capture have none and get no seam check,
  and neither does anything when the denoiser is off or has switched itself off.
- The seam check only finds a piece of at least 1 s of speech (`UNCOVERED_MIN_SEC`) that whisper put no words on.
  A word split by a cut is not found by it.
- Text-only models give no word timing; cue timing is then approximate (median
  start error ~0.1 s in testing, worse when speech has no pauses).
- Left-out speech is only found when whisper heard it. With precise timing off,
  or with a whisper main model (Groq), there is no second transcript; whisper
  decodes one language per request, so it can translate or drop the minority
  language of a mixed chunk itself.
- `isAlreadyInLanguage` only tells CJK from non-CJK script, so an English line
  in a chunk labelled e.g. French would be kept untranslated with target French.

## 5. Decisions

- **Transcribe from downloaded bytes, not live audio.** Gives negative latency
  and makes pause/seek/speed irrelevant. Live capture is only the fallback.
- **Call the API from the player page, not the background service worker.**
  Chrome serializes extension messages to JSON (an `ArrayBuffer` arrives empty),
  and MV3 service workers can be killed during long requests.
- **API key stored separately (`aiSubtitlesApiKey`)**, so the options Export
  file never contains it.
- **Energy VAD instead of the bundled Silero model** for cutting: deterministic,
  ~1 ms per chunk, no WASM on the main thread. Tried Silero as a "is there any
  speech" gate on the degradation corpus (2026-11-28): it never fired on the 41
  background-only clips, but it also found under 0.3 s of speech in 11 of 49
  lines under loud music and in 25 of 32 real whispers after AAC 16k, so
  gating on it would drop real speech. The speech models themselves returned
  nothing for all 41 background clips, so the gate stays as loose as it is.
- **Denoise for analysis, blend for the model.** Speech models are trained on
  raw audio; fed fully denoised audio `gpt-4o-mini-transcribe` got much worse.
  But the denoised copy shows where the pauses are, and a half-strength blend
  helps a little. So the copy decides cuts, and the model hears the blend.
  Cue edges of model-timed lines still snap to the original audio: on clean
  video that was slightly more exact (median start error 0.13 s vs 0.14 s, and
  1 point more on-screen coverage). With *Precise timing* off there is no
  model timing, and placing lines by the copy's pauses was better (clean
  fixture: Japanese error 5.8% → 2.8%, 18/19 → 19/19 lines; noisy fixture:
  start error 0.55 → 0.47 s).
- **Clean audio skips the denoiser.** On clean audio the denoiser changed
  nothing measurable (corpus: every clean, quiet, clipped, low-bitrate and
  short-echo row within noise of version 3) and cost a third of a second per
  chunk. A cheap energy check now decides: with it the corpus totals are the
  same as with the denoiser always on, and a clean 3-minute video denoises 3-4
  windows (the ones with music) instead of 23-24.
- **Speech nobody wrote down is re-sent only in clean audio.** Tried also on
  denoised copies: with other voices behind the speaker the stretches re-sent
  were those voices, and their words were added (other voices 5 dB quieter:
  English 10.6% → 16.5%, Japanese 5.2% → 14.5%; requests per chunk 2.04 →
  2.32). In clean audio the regions are the speaker.
- **The denoiser is hand-written, not an ONNX runtime.** The bundled
- **At a cut under a background, re-send; elsewhere under a background, don't.** A piece of a line left at a
  chunk edge is what the cut itself causes, and it is where the gain was (mixed programme under music: Japanese
  lines shown 78% → 97% and 56% → 84%). Away from the cuts the same step gained nothing and added other voices'
  words. The seam check never holds back a chunk at the playhead: such a chunk has no denoised copy, and a
  look-ahead chunk that the playhead has caught up with skips the check when it would delay its lines.

- **Subtitles follow the main voice; a quieter voice talking behind it gets none.** Decided by level,
  sentence and pause, not by who is speaking (see "Other voices"). Level alone is not enough: sentence
  ends trail off by up to 22 dB, and in a scene where every other line is spoken 15-30 dB quieter those
  lines are dialogue. What tells the two apart is that dialogue waits for a pause.
- **The denoiser is hand-written JavaScript, not an ONNX runtime.** The bundled
  `modules/vad` runtime is a minimal build without the operators GTCRN needs;
  the full onnxruntime-web WebAssembly file is 11 MB (the whole extension is
  9 MB). The network is small enough to write out: a 195 KB weights file, a
  6 KB WebAssembly module for the loops (`gtcrn-simd.wasm`, built from
  `e2e/faint/build-gtcrn-wasm.mjs`) and about 450 lines of JavaScript that do
  the same without it. No change to the manifest: its CSP already allowed
  WebAssembly (`'wasm-unsafe-eval'`).
- **WebAssembly SIMD for speed, JavaScript kept.** The JavaScript network took
  2-3 times the 150 ms budget per window. Its time was spread evenly (recurrent
  layers 26%, 1x1 convolutions 16%, strided convolutions 19%, layer norm 9%,
  FFT 5%), at about one multiply-add per nanosecond, which is what JavaScript
  can do without SIMD; so no single loop could be fixed, and the whole forward
  pass moved. The JavaScript version stays as the reference the other is tested
  against and as the fallback.
- **Windows are still denoised independently.** A streaming denoiser (state
  carried from one window to the next, each second denoised once instead of
  about twice) would halve the work again, but its output differs from today's
  (the network would start each chunk with history, and the level adjustment
  would have to become a running one), so it needs its own accuracy run. Not
  built.
  9 MB). The network is small enough to write out: about 450 lines and a 195 KB
  weights file, no WebAssembly, no change to the manifest or its CSP.
- **Repair by measured damage, and only what was measured to help.** A chunk is declipped or gets
  comfort noise only when its own samples show that damage (`restore/`); everything else goes to the
  model untouched, so results elsewhere cannot move. The declipper rebuilds lightly clipped frames
  only: the model reads heavily clipped speech better as it is than after a wrong guess, even though
  the guess is closer to the original waveform. Whispering in a quiet room gets nothing: level,
  spectral tilt and added noise were tried and none helped.
- **The repaired copy is for the main model only.** Pauses, the skip gate and `whisper-1` timing keep
  the original, as with the denoised copy: comfort noise would hide the pauses, and the timing model
  was not tested on repaired audio.
- **Playhead chunk stays raw.** Denoising takes a few hundred ms; the first
  line after start or seek matters more than its accuracy under music.
- **Left-out speech is re-sent alone, not taken from whisper.** Whisper often
  writes the left-out stretch in the other language (translated), so its text
  can't be shown as the transcript. Rejected: an instruction prompt ("write
  every language") — it lost as many lines (1–2 of 76) and gets echoed on music.
- **Rejected:** MediaRecorder upload (compressed, whole-file latency), one big
  upload per video (25 MB limit, minutes of wait), auto-locking the language
  after the first chunk (breaks mixed-language videos).

## 6. Test results (2026-10-20)

`e2e/runner/run.mjs` plays a 204 s Japanese/English test programme (24 lines,
two music-only sections, pink-noise bed) at 1x in Chromium with the unpacked
extension, against the real OpenAI API (`gpt-transcribe` + `whisper-1` timing):

| Packaging | Lines ready before spoken | Japanese CER | English WER | Median start error | Lines invented on music |
|---|---|---|---|---|---|
| HLS MPEG-TS disguised as `.jpeg` (+ seek 60→120 s) | 17/17 | 0.9% | 0% | 0.08 s | 0 |
| HLS fMP4, separate audio | 24/24 | 1.1% | 0% | 0.13 s | 0 |
| Progressive MP4 | 24/24 | 1.1% | 0% | 0.13 s | 0 |
| Obfuscated page (`e2e/site/tough.html`), auto-detected | 24/24 | 1.1% | 0% | 0.08 s | 0 |

CER = character error rate, WER = word error rate (lower is better). The
speech is macOS text-to-speech, which is much easier than real recordings;
expect higher error rates on real, noisy, overlapping speech.

### Mixed-language fix, e2e (2026-11-28)

`experientiallabs` preset (`gpt-4o-mini-transcribe` + `whisper-1` timing + `gemini-2.5-flash-lite`).
Recall = lines whose subtitles hold at least half of what was said (with *Translate to English*: half of the
line's `EN_KEYWORDS`, see `e2e/README.md`). `mixed-mp4` = `e2e/fixtures/make-mixed.mjs` (English-Japanese-English
blocks with 0.35 s pauses). Before = the code before this fix, same scorer, same day.

| Fixture | Translate | ja before → after | en before → after | Japanese left untranslated |
|---|---|---|---|---|
| hls-fmp4 | off | 19/19 → 19/19 | 5/5 → 5/5 | |
| hls-fmp4 | English | 15/19 → 19/19 | 4/5 → 5/5 | 0 → 0 |
| hls-ts-disguised | English | 13/19 → 19/19 | 4/5 → 5/5 | 0 → 0 |
| dash | English | 15/19 → 19/19 | 4/5 → 5/5 | 0 → 0 |
| mp4 | English | 14/19 → 19/19 | 4/5 → 5/5 | 0 → 0 |
| mixed-mp4 | off | 6/7 → 7/7 | 14/14 → 14/14 | |
| mixed-mp4 | English | 4/7 → 7/7 | 13/14 → 14/14 | 3 → 0 |

Without translation the four packagings were 19/19 + 5/5 before and after (Japanese CER 1.0% → 1.1%,
start error unchanged, no cues on music, no duplicates). The left-out step ran once in `mixed-mp4` (the line
at 98 s, which the model had dropped) and never on the other fixtures.

### Faint and noisy speech, e2e (2026-11-28)

Same preset and scorer, in headless Chromium on a 16-core server, several runs in parallel. Before = the
code before the denoiser, same day. `noisy-mp4` = the mp4 programme with real music 5 dB louder than the
speech under all of it (`e2e/fixtures/make-noisy.mjs`); for it, "before" is the new code with the denoiser
switched off (`--denoise off`), which takes the old path.

| Fixture | Translate | ja lines | en lines | ja CER | en WER | Ready before spoken | Median start error | On-screen coverage |
|---|---|---|---|---|---|---|---|---|
| hls-ts-disguised | off | 19/19 → 19/19 | 5/5 → 5/5 | 1.1% → 1.1% | 0% → 0% | 24/24 → 24/24 | 0.08 → 0.08 s | 94.6% → 95.9% |
| hls-fmp4 | off | 19/19 → 19/19 | 5/5 → 5/5 | 1.1% → 1.0% | 0% → 0% | 24/24 → 24/24 | 0.13 → 0.13 s | 94.7% → 94.5% |
| mp4 | off | 19/19 → 19/19 | 5/5 → 5/5 | 1.1% → 1.0% | 0% → 0% | 24/24 → 24/24 | 0.13 → 0.12 s | 94.7% → 94.4% |
| hls-ts-disguised | English | 19/19 → 19/19 | 5/5 → 5/5 | | 0% → 0% | 23/24 → 23/24 | 0.08 → 0.08 s | 94.7% → 91.5% |
| mp4 | English | 19/19 → 19/19 | 5/5 → 5/5 | | 0% → 0% | 24/24 → 23/24 | 0.13 → 0.12 s | 94.5% → 93.5% |
| hls-fmp4 | English | 19/19 → 19/19 | 5/5 → 5/5 | | 0% → 0% | 24/24 → 23/24 | 0.13 → 0.13 s | 94.6% → 94.1% |
| dash | English | 19/19 → 19/19 | 5/5 → 5/5 | | 0% → 0% | 24/24 → 24/24 | 0.17 → 0.17 s | 94.1% → 94.1% |
| mixed-mp4 | off | 7/7 → 6/7 | 14/14 → 14/14 | 13.0% → 13.8% | 1.8% → 0.9% | 21/21 → 21/21 | 0.13 → 0.13 s | 90.8% → 89.3% |
| mixed-mp4 | English | 7/7 → 6/7 | 14/14 → 14/14 | | 1.8% → 0.9% | 21/21 → 20/21 | 0.13 → 0.13 s | 90.6% → 88.3% |
| dash | off | 19/19 → 19/19 | 5/5 → 5/5 | 1.1% → 1.4% | 0% → 0% | 24/24 → 24/24 | 0.17 → 0.17 s | 94.5% → 93.5% |
| noisy-mp4 | off | 19/19 → 19/19 | 5/5 → 5/5 | 19.7% → 2.9% | 11.9% → 0% | 23/24 → 23/24 | 0.33 → 0.43 s | 93.2% → 91.5% |
| noisy-mp4 | English | 19/19 → 19/19 | 5/5 → 5/5 | | 11.9% → 0% | 24/24 → 23/24 | 0.33 → 0.43 s | 93.3% → 92.4% |

No cues inside the music-only sections and no duplicate cues in any run. On `noisy-mp4` the text went from
one line in five garbled to near-clean, while the median start error rose by 0.1 s and coverage fell by
1-2 points: with the denoiser off, chunks were cut in mid-speech and four or five left-out stretches per run
were re-sent, so the two runs do not hold the same cues.

- **mixed-mp4, 7/7 → 6/7 Japanese:** one line ("ありがとうございます。とても助かります。本当にいつもすみません。") is cut
  at a sentence pause inside it in both versions, and both models drop the Japanese left at the start of the
  next, mostly English chunk. Before, the cut fell after the second sentence (two of three shown); now it falls
  after the first (one of three shown, under the 50% that counts). The two pauses score almost the same, so
  which one wins is a coin flip that the denoised energy happened to turn. The English line "Sounds good. I
  will call…" used to have its first words placed over the Japanese line before it; that is fixed
  (`withoutSpans`).
- **Lines late at the very start** (ready 23/24): always the first line, when the first request (plus the
  translation request) takes longer than the 2.5 s start gate. Without translation there was no difference:
  time from `play()` to the first line over 12 paired runs was 1.57 s (median) before and 1.58 s after, over
  2.5 s in 1 of 12 before and 2 of 12 after. With *Translate to English* the first line came after its
  speech had started in 5 of 12 runs with the denoiser and 1 of 4 without; those batches ran under different
  machine load (up to six browsers plus benchmark jobs on one server), so this is **not settled**. The chunk
  at the playhead never goes through the denoiser, but the worker starts up and denoises the next windows
  while that first request is in flight.
- **Precise timing off** (one run each): on the clean mp4, denoiser on vs off gave Japanese 3.0% vs 3.2% and
  English 5.3% vs 7.8%; on `noisy-mp4`, 8.3% vs 48.0% and 0% vs 38.4%, with the median start error
  0.47 s vs 2.15 s.
- **Denoiser time in the browser:** median 0.38-0.46 s per 15.5 s window with four to six browsers sharing
  the machine, 0.33 s with one; the first one or two windows of a run take up to 0.8 s (worker start-up).
  (JavaScript network. For the WebAssembly one see "Denoiser speed".)


### Round 2, e2e (2026-11-28)

Version 4 → 5, same harness. The version 5 runs shared the server with other jobs (load average 30-80 on 16
cores) and the API key with other users.

| Fixture | Translate | ja lines | en lines | ja CER | en WER | Ready before spoken | Median start error | On-screen coverage | Windows denoised |
|---|---|---|---|---|---|---|---|---|---|
| mixed-mp4 | off | 6/7 → 7/7 | 14/14 → 14/14 | 13.8% → 4.5% | 0.9% → 0.9% | 21/21 → 21/21 | 0.13 → 0.13 s | 89.3% → 92.7% | 13 → 0 |
| mixed-mp4 | English | 6/7 → 7/7 | 14/14 → 14/14 | | 0.9% → 0.9% | 20/21 → 21/21 | 0.13 → 0.13 s | 88.3% → 92.4% | 13 → 0 |
| hls-ts-disguised | off | 19/19 → 19/19 | 5/5 → 5/5 | 1.1% → 1.1% | 0% → 0% | 24/24 → 24/24 | 0.08 → 0.08 s | 95.9% → 95.6% | 24 → 3 |
| hls-fmp4 | off | 19/19 → 19/19 | 5/5 → 5/5 | 1.0% → 1.1% | 0% → 0% | 24/24 → 24/24 | 0.13 → 0.13 s | 94.5% → 95.2% | 24 → 4 |
| dash | off | 19/19 → 19/19 | 5/5 → 5/5 | 1.4% → 1.1% | 0% → 0% | 24/24 → 24/24 | 0.17 → 0.17 s | 93.5% → 93.9% | 23 → 3 |
| mp4 | off | 19/19 → 19/19 | 5/5 → 5/5 | 1.0% → 1.1% | 0% → 0% | 24/24 → 24/24 | 0.12 → 0.13 s | 94.4% → 94.6% | 23 → 3 |
| mp4 | English | 19/19 → 19/19 | 5/5 → 5/5 | | 0% → 0% | 23/24 → 24/24 | 0.12 → 0.13 s | 93.5% → 94.8% | 23 → 3 |
| noisy-mp4 | off | 19/19 → 19/19 | 5/5 → 5/5 | 2.9% → 2.9% | 0% → 0% | 23/24 → 23/24 | 0.43 → 0.43 s | 91.5% → 91.4% | 24 → 24 |
| noisy-mp4 | English | 19/19 → 19/19 | 5/5 → 5/5 | | 0% → 0% | 23/24 → 23/24 | 0.43 → 0.43 s | 92.4% → 90.5% | 24 → 24 |

No cues inside the music-only sections and no duplicate cues in any run.

- **mixed-mp4:** the Japanese line at 118 s ("ありがとうございます。とても助かります。本当にいつもすみません。") is
  shown whole (0% error, on screen for 96-98% of it); version 4 showed its first sentence only. 7/7 and 14/14 in
  all four runs of the final code (and in the five runs of two earlier version 5 builds). In one of the four
  the first two lines came late (ready 19/21, 3.7 s late): the first request of that run was slow with the
  server at load 30.
- **One clean run was hit by the API rate limit** (`org_rate_limit`, 1,500 requests per minute for the whole
  organisation, with other jobs on the same key): a timing request failed, the chunk fell back to estimated
  timing, and one line scored 60% (Japanese error 4.2% for that run). Two reruns of the same fixture gave 1.1%.
- **Denoiser time** in these runs (0.5-3.5 s per window) reflects the loaded server, not the code; see the
  round 1 numbers.

### Chunk seams, e2e (2026-11-28)

Same preset and scorer, headless Chromium on a shared 16-core server. Before = the code before the seam check
(`run.mjs --ext <copy of the old chrome/>`). `mixed-noisy-mp4` = `mixed-mp4` with real music as loud as the
speech under it (`make-noisy.mjs --programme mixed`). Line at 44 s / 118 s = share of that line shown (with
*Translate to English*: share of its keywords).

| Fixture | Translate | Runs | ja lines | en lines | Line at 44 s | Line at 118 s | ja CER | Requests at a cut (gave new lines) |
|---|---|---|---|---|---|---|---|---|
| mixed-mp4 | off | 1 → 3 | 7/7 → 7/7 | 14/14 → 14/14 | 100% → 100% | 100% → 100% | 4.5% → 4.5% | 0 |
| mixed-mp4 | English | 1 → 3 | 7/7 → 7/7 | 14/14 → 14/14 | 100% → 100% | 100% → 100% | | 0 |
| mixed-noisy-mp4 | off | 2 → 4 | 6/7 → 6/7 | 13/14 → 13/14 | 66% → 100% | 62% → 100% | 46.1% → 33.3-33.7% | 3 (3) per run |
| mixed-noisy-mp4 | English | 2 → 3 | 5/7 → 6/7 | 13/14 → 13/14 | 67% → 100% | 67% → 100% | | 3 (3) per run |
| noisy-mp4 | off | 1 → 1 | 19/19 → 19/19 | 5/5 → 5/5 | | | 2.9% → 2.9% | 3 (0) |
| hls-fmp4, mp4, dash, hls-ts-disguised | off | 1 → 1 each | 19/19 → 19/19 | 5/5 → 5/5 | | | 1.1% → 1.1% | 0 |

Every repeated run gave the same line counts. No cue inside a music-only section and no duplicate cue in any run.

- **mixed-mp4** is clean audio in Chromium (no chunk denoised), so the seam check never runs there; the pieces
  left at its cuts were already recovered by the clean-audio step.
- **mixed-noisy-mp4:** the three requests at a cut returned "ありがとうございます。" (end of a chunk at 45.6 s),
  "川沿いの公園が" (end of a chunk at 61.7 s) and "本当にいつもすみません。" (start of a chunk at 121.1 s). Still
  missing before and after: the line at 6.6 s, in the middle of a chunk between two English lines; neither
  model wrote it and it is not at a cut.
- **noisy-mp4:** the three stretches sent again came back empty (two are next to the music-only sections).
- **Machine load.** For most of the session the server ran at 4-5 times its capacity. In the first noisy runs
  the denoiser passed its 5 s limit and switched itself off (those runs are not in the table). The noisy rows
  were then run from copies of the extension with the limit raised to 60 s (a window took 1.5-2.6 s there
  instead of 0.35 s); three more patched runs with the shipped 5 s limit on a quieter machine gave the same result.
  Readiness and first-line timing in these runs say more about the machine than about the code.

### Damaged audio, e2e (2026-11-28)

Same preset and scorer. The fixtures hold no clipped or codec-holed chunk, so this only checks that the new
measurement step changes nothing: 0 chunks were repaired in every run. Before = the code before this change,
after = with it; each pair started at the same moment on a shared server (ten browsers at once).

| Fixture | ja lines | en lines | ja CER | en WER | Ready before spoken | Median start error | On-screen | Cues in music | Duplicates | play() → first line | Chunks repaired |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hls-fmp4 | 19/19 → 19/19 | 5/5 → 5/5 | 1.1 → 1.1% | 0.0 → 0.0% | 24/24 → 24/24 | 0.13 → 0.13 s | 94.9 → 94.7% | 0 → 0 | 0 → 0 | 2889 → 2990 ms | 0 |
| hls-ts-disguised | 19/19 → 19/19 | 5/5 → 5/5 | 1.1 → 1.1% | 0.0 → 0.0% | 23/24 → 24/24 | 0.08 → 0.08 s | 95.3 → 95.5% | 0 → 0 | 0 → 0 | 2706 → 2796 ms | 0 |
| dash | 19/19 → 19/19 | 5/5 → 5/5 | 1.1 → 1.1% | 0.0 → 0.0% | 24/24 → 24/24 | 0.17 → 0.17 s | 94.8 → 94.5% | 0 → 0 | 0 → 0 | 2909 → 2899 ms | 0 |
| mp4 | 19/19 → 19/19 | 5/5 → 5/5 | 1.1 → 1.1% | 0.0 → 0.0% | 23/24 → 24/24 | 0.13 → 0.13 s | 94.5 → 94.7% | 0 → 0 | 0 → 0 | 2998 → 3395 ms | 0 |
| mixed-mp4 | 7/7 → 7/7 | 14/14 → 14/14 | 4.5 → 4.5% | 0.9 → 0.9% | 20/21 → 21/21 | 0.13 → 0.13 s | 92.1 → 92.5% | 0 → 0 | 0 → 0 | 2313 → 3694 ms | 0 |

Lines, error rates, start error and cues inside music are the same. `play()` to the first line is slow in
both columns because of the shared machine (1.5-2.1 s in a first "before" batch earlier the same day,
with five browsers instead of ten); over this batch and a second paired one the difference between after and before ranged from
-0.8 s to +1.8 s per pair, mean +0.15 s, median +0.04 s, which is the run-to-run spread of the first
request, not a measurable cost. `noisy-mp4` was not run (the fixture and ffmpeg were missing on the test
machine), and translated runs gave no result (the API account ran out of credits during them).
