# e2e test environment

Synthetic video programme with exact ground truth, packaged as HLS, disguised HLS, fMP4 HLS, DASH and MP4, plus a static server and test pages.

## Regenerate fixtures

Needs `ffmpeg`/`ffprobe` in `/usr/local/bin` (libx264, aac, drawtext) and macOS `say` (voices Kyoko and Samantha). No npm packages.

```sh
node e2e/fixtures/make-fixtures.mjs
```

Output goes to `e2e/fixtures/out/` (git-ignored). The run takes about 35 s and ends with a verification table. It exits non-zero if a check fails.

Key outputs:

- `out/groundtruth.json`: `{duration, utterances:[{start,end,text,lang}], music:[{start,end}]}`. Times are seconds on the final timeline, placed at exact sample positions (48 kHz).
- `out/mp4/video.mp4`: the master (H.264 High 3.1, AAC 128k 48 kHz, GOP 100 closed). All packagings are `-c copy` from it.
- `out/work/`: intermediate files, plus a server log and sample frames.

### Mixed-language fixture

```sh
node e2e/fixtures/make-mixed.mjs   # after make-fixtures.mjs; needs ffmpeg only
```

Writes `out/mixed/video.mp4` (130 s) and `out/mixed/groundtruth.json`: seven English-Japanese-English blocks
with 0.35 s pauses inside a block, built from `out/work/uNN.aiff`, so most chunks hold both languages.
Run it with `node e2e/runner/run.mjs --variant mixed-mp4`.

### Noisy fixture

```sh
node e2e/fixtures/make-noisy.mjs --music some-instrumental.mp3 --snr -5   # after make-fixtures.mjs; needs ffmpeg only
```

Writes `out/noisy/video.mp4`: the mp4 programme (same timeline and `groundtruth.json`) with a background under
all of it. `--snr` is the speech level minus the background level in dB (0 = equally loud, -5 = background
5 dB louder); without `--music` the background is seeded pink noise. No music file is shipped with the repo.
Run it with `node e2e/runner/run.mjs --variant noisy-mp4`, and once more with `--denoise off` to compare.

`--programme mixed` does the same to the mixed-language programme and writes `out/mixed-noisy/video.mp4` (ground
truth: `out/mixed/groundtruth.json`); run it with `--variant mixed-noisy-mp4`. There chunk cuts fall inside lines
under a background, which is what the seam check in `SeamGuard.mjs` is for.

`run.mjs --ext <dir>` loads another unpacked copy of the extension (e.g. `git archive <commit> chrome | tar -x -C <dir>`),
so the code before and after a change can play the same fixture side by side.

### Two-voices fixture

```sh
node e2e/fixtures/make-voices.mjs --delay 5 --db -12   # after make-fixtures.mjs; needs ffmpeg only
```

Writes `out/voices/video.mp4`: the mp4 programme with a copy of itself under it, 5 s late and 12 dB quieter,
so another line of the same voices is heard behind each line and goes on in the pauses. Same timeline and
`groundtruth.json`; the copy's lines are not in the ground truth, so every subtitle that holds them is an
addition. Run it with `node e2e/runner/run.mjs --variant voices-mp4` (checks `BackgroundVoices` end to end:
the console lines "left out N line(s) of a quieter voice" are in the result file).

## Run the server

```sh
node e2e/server.mjs --port 8765            # serves e2e/ on 8765 and 8766
LATENCY_MS=60 THROTTLE_KBPS=0 node e2e/server.mjs
```

Open `http://localhost:8765/site/index.html`.

- CORS on every response, OPTIONS preflight returns 204.
- Range requests return 206 with Content-Range. Invalid ranges return 416.
- `.jpeg` segments are served as `image/jpeg`, the same as real sites do.
- `LATENCY_MS` (default 60) delays every response. `THROTTLE_KBPS` (default off) limits body speed.
- Each request is logged: method, path, range, status, time.
- Port+1 serves the same tree, so `tough-iframe.html` embeds `tough.html` cross-origin.

## What each packaging tests

| Path | Tests |
|---|---|
| `hls-ts/master.m3u8` → `video.m3u8` | Plain HLS with MPEG-TS, audio muxed in. Master has `CODECS` and `RESOLUTION`. |
| `hls-ts-disguised/` | Same TS, but segments are `segNNN.jpeg` with a 100-byte PNG prefix. Tests whether the extension finds TS inside an image-typed file. hls.js does not parse this, on purpose. |
| `hls-fmp4/master.m3u8` | fMP4 HLS with a separate audio rendition (`EXT-X-MEDIA TYPE=AUDIO`, GROUP-ID `group_aud`). |
| `dash/manifest.mpd` | DASH with separate video and audio adaptation sets (SegmentTimeline). |
| `mp4/video.mp4` | Progressive MP4 with `+faststart`. Used by `plain-mp4.html`. |

## Pages (`e2e/site/`)

- `index.html`: links to every page and manifest.
- `tough.html`: nested divs, overlays, an ad banner, a fake control bar. The HLS URL is built at runtime from shuffled base64 fragments. Plays `hls-ts-disguised` with the vendored hls.js (`vendor/hls.mjs`, copied unmodified from `chrome/player/modules/hls.mjs`). Logs the URL and hls.js errors to the console.
- `tough-iframe.html`: iframe with `tough.html` from port+1.
- `plain-mp4.html`: `<video controls>` with `mp4/video.mp4`.

## Checks

The generator prints these:

- Each packaging's duration is within 0.2 s of `groundtruth.duration`. For DASH, the check reads the MPD's video SegmentTimeline. ffprobe's DASH demuxer reports about 0.9 s short for this file, so it is not used.
- Each disguised segment starts with the PNG signature, the PNG ends at its IEND chunk, and every 188-byte TS packet after it starts with `0x47`.

## Scoring (`runner/run.mjs`)

Per utterance, the cues overlapping it are joined and compared with the ground truth:

- `jaCER` / `enWER`: character / word error rate.
- `recall`: share of the spoken line found in the subtitles, in order (characters for Japanese, words for
  English). With `--translate English`, a Japanese line is scored by `EN_KEYWORDS` instead: content words any
  reasonable translation contains ("umbrella", "restaurant"). A line counts as recalled at 50% or more.
  `summary.recall` gives `recalled` ("x/n") and the mean per language and overall.
- `jaLeftUntranslated`: Japanese lines still shown in Japanese in a translated run.
- `promptEchoDrops`, `leftOutRequests`, `leftOutAdded`: counted from the engine's console lines, all of which
  are saved in the result JSON (`console`).
- `unwrittenRequests` / `unwrittenAdded`: stretches of speech neither model put words on that were sent again on
  their own, and how many gave new lines; `seamRequests` / `seamAdded`: those of them that sat next to a chunk cut
  in audio with a background; `chunksSent`: chunks that went to the model. Extra requests per chunk =
  (`leftOutRequests` + `unwrittenRequests`) / `chunksSent`.
- `denoise`, `denoisedChunks`, `denoiseMsMedian`, `denoiseMsMax`, `denoiserFailed`: whether the denoiser was on
  (`--denoise off` switches it off), how many chunks went through it, and how long each took in the browser
  (from the engine's "denoised 15.5 s of audio in N ms" console lines).

## Degradation benchmark (`e2e/faint/`)

Measures how well subtitles survive bad audio, without a browser: it repeats the engine's per-chunk steps in
Node with the same modules (`AudioChunker`, `CueBuilder`, `denoise/`), against the real API.

```sh
# 1. Build the corpus: every speech clip under every degradation, plus background-only clips.
node e2e/faint/make-corpus.mjs --out /some/dir --extra recordings.tsv --music-dir /dir/with/instrumentals
# 2. Run a pipeline over it (answers are cached on disk, so a second pipeline only pays for audio that differs).
node e2e/faint/degrade-bench.mjs --corpus /some/dir --pipeline current --tag before
node e2e/faint/degrade-bench.mjs --corpus /some/dir --pipeline faint --tag after
# 3. Compare, per degradation and language, with a paired bootstrap confidence interval.
node e2e/faint/compare.mjs /some/dir/results/result-before.json /some/dir/results/result-after.json
```

- `make-corpus.mjs` (uses `dsp.mjs`): 24 degradations per normal line (level -30 to -60 dBFS, music / pink
  noise / babble at several speech-to-background ratios, hard clipping, AAC 16k / Opus 6k / MP3 8k, reverb,
  faint speech right after loud music, combinations), 6 per whispered line, 7 "long" conditions (8 lines in a
  row with 0.25-1 s pauses over one continuous background, longer than one chunk, so they also test where
  chunks get cut), and background-only clips (silence, noise, music, sound effects) that must stay
  subtitle-free. The fixture voices are text-to-speech; real recordings come in through `--extra` (tab-separated:
  path, `en`|`ja`, `normal`|`whisper`, set name, reference text). Seeded, so the same inputs give the same files.
- `degrade-bench.mjs` + `pipelines.mjs`: `current` = raw audio everywhere (pipeline v3); `faint-v4` = denoised
  copy for cut points, half-denoised blend to the main model, on every chunk (pipeline v4); `faint` = the
  engine as it is (pipeline v5): v4 only where `isCleanAudio` says the audio is not clean, plus the re-send
  of speech neither model put words on; `faint-no-resend` is v5 without that re-send; `faint-cuts-only` and
  `faint-mix-only` switch one half of v4 off; `text-only` is one request per chunk for quick model
  comparisons. `--pipelines some.mjs` adds pipelines from another module (exporting `PIPELINES`) for trying
  things without editing `pipelines.mjs`. `restore` = `faint` plus the repair of damaged audio for the main
  model (`restore/`: declip clipped windows, comfort noise under windows full of codec holes); `seams` = `faint`
  plus the seam re-send (`SeamGuard.mjs`); `v6` = both, as shipped. `--cache-ro dir,dir` reads answers from
  other caches (e.g. another corpus's `api-cache`) while new ones go to `--cache`; `--results dir` says where
  the result file goes.
  Scores: WER (English) / CER (Japanese) per clip, "recovered" = error at most 50%, how many background-only
  clips got any subtitle, local processing time per chunk, requests per chunk.
- Pipelines since then: `faint` = the engine as it is now (pipeline v6: v5 without the lines of a quieter voice
  behind the main speaker, see `BackgroundVoices.mjs`); `faint-v5` = the same without that; `faint-dump` = v5
  text plus, in each row's `notes`, the frame energies, cues and whisper words of every chunk.
- `--shard k/n` runs every n-th clip only. The local processing is single-threaded, so start n processes side by
  side and join their result files with `merge-results.mjs <out.json> <part.json>...` (compare.mjs reads the result).
- `overlap-analysis.mjs --corpus <dir> --result <result.json>`: for competing voices, splits each condition's error
  into the main speaker's words lost (deleted + substituted) and words added; when the manifest names the second
  talker's text (`bgText`), also how many shown words are that talker's and the error left if exactly those were
  removed. With a `faint-dump` result, `--gate '<json>'` applies `dropBackgroundVoices` with other settings to the
  dumped cues offline (seconds instead of a corpus run; `--out` writes a file for compare.mjs) and `--cues` lists
  every cue with its level and whose words it holds. The one-voice clips used for this were built outside this
  folder (a manifest in the same format with `bgText` and `mainEndSec`); the builder is not in the repository.
- `export-gtcrn-weights.py`: rebuilds `denoise/gtcrn-dns3.weights` and `test/fixtures/gtcrn-reference.bin`
  from the GTCRN repository (needs Python with torch; only for regenerating those two files).
- `build-gtcrn-wasm.mjs`: builds `denoise/gtcrn-simd.wasm` (the denoiser's loops as WebAssembly SIMD) from
  the WebAssembly text inside it, with `wabt` (`npm install --no-save wabt@1.0.39`; nothing of it ships). `--check` only
  compares with the committed binary (a unit test does that), `--wat file` also writes the text out.
- `denoise-speed.mjs`: denoiser time per 15.5 s window in headless Chromium (the real worker, served with
  the extension's CSP) or Node, for one or two copies of the repository taking turns on the same windows
  (`--roots old,new`), and `--compare` for how far two sets of outputs are apart. The benchmark pipelines use
  the WebAssembly network like the extension; `FAINT_DENOISER=js` in the environment forces the JavaScript one.
- `bench.mjs`, `clip-check.mjs`: the earlier, smaller checks (faint speech vs. the skip gate; clipping).

### Seam benchmark (`seam-bench.mjs`, `cut-quality.mjs`)

Chunk cuts ("seams") only lose speech when they fall in the wrong place, and one run of one programme only tries
one set of cuts. Two tools look at seams on purpose:

```sh
# 1. One programme, many sets of cuts: start it at several offsets (as after a seek), score every line each time.
#    The PCM is the fixture's audio at 16 kHz mono (ffmpeg -i out/mixed/video.mp4 -ac 1 -ar 16000 -f f32le mixed16k.f32).
node e2e/faint/seam-bench.mjs --pcm mixed16k.f32 --truth e2e/fixtures/out/mixed/groundtruth.json \
  --pipeline faint --offsets 0,1.1,2.3,3.4,4.6,5.7,6.9,8.2 --bed music.f32 --bed-snr 0 --tag before --results out/
node e2e/faint/seam-bench.mjs ... --pipeline seams --tag after --results out/
node e2e/faint/seam-bench.mjs --compare out/seam-before.json out/seam-after.json   # paired, bootstrap interval
# 2. Where do cuts land? No API calls: the clean copy of each "long" corpus scene says where the real pauses are.
node e2e/faint/cut-quality.mjs --corpus /some/dir --rules denoised,raw,both [--whole-clip]
```

- `seam-bench.mjs` plans like the engine (first chunk short and raw, then look-ahead chunks), runs the pipeline's
  per-chunk steps with the same cached API calls as `degrade-bench.mjs`, and scores each line the way
  `runner/run.mjs` does (cues overlapping the line against its text; recalled = at least half of it shown).
  `--bed`/`--bed-snr` or `--pink-snr` put a background under the programme. `--verbose` prints every chunk: its
  cut, the pause the cut sits in, what each model said and what was sent again.
- `cut-quality.mjs` reports, per cut rule, how many cuts fall inside a word (the clean copy is within 20 dB of its
  loud frames at the cut), through any sound, or in a real pause of at least half a second.
- Pipelines for this in `pipelines.mjs`: `seams` (= the engine, pipeline v6), `seams-noguard` (without the
  clean-copy check), `seams-no-neighbour` (without the comparison with the chunk before), `seams-no-written`
  (without skipping stretches the transcript already has), `seams-whole` (anywhere in the chunk, not only at
  cuts), `seams-alledges` (start and end of every clip treated as cuts: the worst case for single lines with
  other voices behind them).
  `DENOISE_CACHE=<dir>` keeps denoised audio on disk between runs (the denoiser is most of the CPU time).
- `cut-rules.mjs`: `describeCut` (pause length at a cut) and `findSeamCut`, a cut rule that was tried and rejected.
