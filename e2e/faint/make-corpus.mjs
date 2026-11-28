#!/usr/bin/env node
// Builds the degradation corpus for degrade-bench.mjs: every speech clip (with its
// reference text) under every degradation, plus background-only clips that must
// stay subtitle-free. Deterministic: the same inputs give the same files.
//
// Usage: node e2e/faint/make-corpus.mjs --out <dir> [--extra list.tsv] [--music-dir dir]
//   --extra      tab-separated rows: path, lang (en|ja), style (normal|whisper), set name, text.
//                Real recordings go here (the fixtures are text-to-speech only).
//   --music-dir  extra instrumental tracks (anything ffmpeg decodes) next to the fixture music.
// Needs: e2e/fixtures/out/work (node e2e/fixtures/make-fixtures.mjs) and ffmpeg with aac, libopus, libmp3lame.

import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {SR, activeDb, codecRoundTrip, convolve, decodeTo16k, hardClip, lin, makeRng, pinkNoise, pool,
  resampleLinear, rms, syntheticRir, toActiveDb, toRmsDb, whisperize, writeF32} from './dsp.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const WORK = path.join(HERE, '../fixtures/out/work');
const argv = process.argv.slice(2);
const flag = (name, def) => {
  const i = argv.indexOf(`--${name}`);
  return i === -1 ? def : argv[i + 1];
};
const OUT = flag('out', '');
if (!OUT) {
  console.error('Usage: node e2e/faint/make-corpus.mjs --out <dir> [--extra list.tsv] [--music-dir dir]');
  process.exit(2);
}

// Silence before and after the speech that still carries the background, like a real chunk.
const PAD_SEC = 0.7;
const BED_ONLY_SEC = 8;

// speechDb = level of the spoken part (activeDb); bedDb = RMS of the background.
// "snr N" means speechDb - bedDb = N dB.
const NORMAL_CONDS = [
  {name: 'clean', speechDb: -23, bed: 'pink', bedDb: -75},
  {name: 'level -30', speechDb: -30, bed: 'pink', bedDb: -60},
  {name: 'level -40', speechDb: -40, bed: 'pink', bedDb: -70},
  {name: 'level -50', speechDb: -50, bed: 'pink', bedDb: -80},
  {name: 'level -60', speechDb: -60, bed: 'pink', bedDb: -90},
  {name: 'music snr 0', speechDb: -30, bed: 'music', bedDb: -30},
  {name: 'music snr -5', speechDb: -30, bed: 'music', bedDb: -25},
  {name: 'music snr -10', speechDb: -30, bed: 'music', bedDb: -20},
  {name: 'faint -45 + music snr -5', speechDb: -45, bed: 'music', bedDb: -40},
  {name: 'pink snr 5', speechDb: -30, bed: 'pink', bedDb: -35},
  {name: 'pink snr 0', speechDb: -30, bed: 'pink', bedDb: -30},
  {name: 'pink snr -5', speechDb: -30, bed: 'pink', bedDb: -25},
  {name: 'babble snr 5', speechDb: -30, bed: 'babble', bedDb: -35},
  {name: 'babble snr 0', speechDb: -30, bed: 'babble', bedDb: -30},
  {name: 'clip +20', speechDb: -23, bed: 'pink', bedDb: -75, clipDb: 20},
  {name: 'clip +35', speechDb: -23, bed: 'pink', bedDb: -75, clipDb: 35},
  {name: 'aac 16k', speechDb: -23, bed: 'pink', bedDb: -75, codec: 'aac16'},
  {name: 'opus 6k', speechDb: -23, bed: 'pink', bedDb: -75, codec: 'opus6'},
  {name: 'mp3 8k @8kHz', speechDb: -23, bed: 'pink', bedDb: -75, codec: 'mp3-8'},
  {name: 'reverb rt60 0.7', speechDb: -26, bed: 'pink', bedDb: -65, reverb: {rt60: 0.7, drrDb: 0}},
  {name: 'reverb rt60 1.5 far', speechDb: -35, bed: 'pink', bedDb: -50, reverb: {rt60: 1.5, drrDb: -6}},
  {name: 'faint -50 after loud music -15', speechDb: -50, bed: 'pink', bedDb: -80, loudDb: -15},
  {name: 'faint + music + aac 16k', speechDb: -45, bed: 'music', bedDb: -40, codec: 'aac16'},
  {name: 'synthetic whisper -35', speechDb: -35, bed: 'pink', bedDb: -65, whisper: true},
];
// For recordings of people actually whispering (--extra rows with style "whisper").
const WHISPER_CONDS = [
  {name: 'real whisper', speechDb: -30, bed: 'pink', bedDb: -70},
  {name: 'real whisper -50', speechDb: -50, bed: 'pink', bedDb: -85},
  {name: 'real whisper + music snr 5', speechDb: -30, bed: 'music', bedDb: -35},
  {name: 'real whisper + music snr 0', speechDb: -30, bed: 'music', bedDb: -30},
  {name: 'real whisper + pink snr 5', speechDb: -30, bed: 'pink', bedDb: -35},
  {name: 'real whisper + aac 16k', speechDb: -30, bed: 'pink', bedDb: -70, codec: 'aac16'},
];

// Several lines in a row with natural pauses and one continuous background, like a real
// scene. These clips are longer than one chunk, so they also test where chunks get cut.
const LONG_CONDS = [
  {name: 'long: clean', speechDb: -23, bed: 'pink', bedDb: -75},
  {name: 'long: music snr 0', speechDb: -30, bed: 'music', bedDb: -30},
  {name: 'long: music snr -5', speechDb: -30, bed: 'music', bedDb: -25},
  {name: 'long: music snr -10', speechDb: -30, bed: 'music', bedDb: -20},
  {name: 'long: faint -45 + music snr -5', speechDb: -45, bed: 'music', bedDb: -40},
  {name: 'long: pink snr 0', speechDb: -30, bed: 'pink', bedDb: -30},
  {name: 'long: babble snr 5', speechDb: -30, bed: 'babble', bedDb: -35},
];
// Mixed loudness inside one scene: every second line is spoken much more quietly than its
// neighbours (an aside, someone further away). Kept in a list of their own, added after the
// others, so earlier clips keep their file names.
const LONG_CONDS_QUIET_LINES = [
  {name: 'long: every other line 30 dB quieter', speechDb: -23, bed: 'pink', bedDb: -75, quietDb: -30},
  {name: 'long: every other line 15 dB quieter + music', speechDb: -25, bed: 'music', bedDb: -35, quietDb: -15},
];
const LONG_LINES = 8;
const LONG_ROUNDS = 4;
const LONG_GAP_SEC = [0.25, 1.0];

function loop(src, n, offset) {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = src[(offset + i) % src.length];
  return out;
}

async function loadSources() {
  const utts = [];
  const gt = JSON.parse(fs.readFileSync(path.join(WORK, '../groundtruth.json'), 'utf8'));
  for (let i = 0; i < gt.utterances.length; i++) {
    const id = String(i + 1).padStart(2, '0');
    utts.push({
      id: `tts-u${id}`, set: 'tts', style: 'normal', lang: gt.utterances[i].lang,
      text: fs.readFileSync(path.join(WORK, `text/u${id}.txt`), 'utf8').replace(/\s*\n\s*/g, ' ').trim(),
      file: path.join(WORK, `u${id}.aiff`),
    });
  }
  const extra = flag('extra', '');
  if (extra) {
    const seen = new Map();
    for (const line of fs.readFileSync(extra, 'utf8').split('\n')) {
      const [file, lang, style, set, text] = line.split('\t');
      if (!text) continue;
      const n = (seen.get(set) || 0) + 1;
      seen.set(set, n);
      utts.push({id: `${set}-${String(n).padStart(2, '0')}`, set, style, lang, text: text.trim(), file});
    }
  }
  await pool(utts.map((u) => async () => {
    u.pcm = trimSilence(await decodeTo16k(u.file));
  }), 8);

  const music = [{name: 'fixture-synth', pcm: await decodeTo16k(path.join(WORK, 'music.f32'), ['-f', 'f32le', '-ar', '48000', '-ac', '2'])}];
  const musicDir = flag('music-dir', '');
  if (musicDir) {
    for (const f of fs.readdirSync(musicDir).sort()) {
      music.push({name: path.parse(f).name, pcm: await decodeTo16k(path.join(musicDir, f))});
    }
  }
  return {utts, music};
}

// Cuts leading/trailing near-silence (below -50 dB relative to the clip's loudest part).
function trimSilence(a) {
  const thr = lin(activeDb(a) - 40);
  const win = Math.round(0.02 * SR);
  let s = 0;
  let e = a.length;
  while (s + win < e && rms(a.subarray(s, s + win)) < thr) s += win;
  while (e - win > s && rms(a.subarray(e - win, e)) < thr) e -= win;
  return a.slice(Math.max(0, s - win), Math.min(a.length, e + win));
}

function musicBed(music, n, levelDb, seed) {
  const track = music[seed % music.length];
  // Start at 20/45/70% of the track so intros and fades are avoided.
  const offset = Math.floor(track.pcm.length * [0.2, 0.45, 0.7][Math.floor(seed / music.length) % 3]);
  return {bed: toRmsDb(loop(track.pcm, n, offset), levelDb), track: track.name};
}

function babbleBed(pool_, n, levelDb, seed, skipId) {
  // Six other talkers at slightly different speeds, overlapping; nobody stays intelligible.
  const rand = makeRng(seed);
  const out = new Float32Array(n);
  const others = pool_.filter((u) => u.id !== skipId && u.style === 'normal');
  for (let k = 0; k < 6; k++) {
    const u = others[Math.floor(rand() * others.length)];
    const voice = toActiveDb(resampleLinear(u.pcm, 0.88 + 0.24 * rand()), -30);
    const offset = Math.floor(rand() * voice.length);
    for (let i = 0; i < n; i++) out[i] += voice[(offset + i) % voice.length];
  }
  return toRmsDb(out, levelDb);
}

async function degrade(u, cond, ctx, seed) {
  let speech = u.pcm;
  // speechDb stays the level of the loud lines: measured before the quiet ones are turned down.
  const levelBefore = activeDb(speech);
  if (cond.quietDb && u.lines) {
    speech = Float32Array.from(speech);
    u.lines.forEach(([from, to], index) => {
      if (index % 2 === 1) for (let i = from; i < to; i++) speech[i] *= lin(cond.quietDb);
    });
  }
  if (cond.whisper) speech = whisperize(speech, seed);
  if (cond.clipDb) speech = hardClip(speech, cond.clipDb);
  const pad = Math.round(PAD_SEC * SR);
  if (cond.reverb) {
    const h = syntheticRir({...cond.reverb, seed});
    const level = activeDb(speech);
    speech = toActiveDb(convolve(speech, h), level);
  }
  const n = speech.length + 2 * pad;
  let out;
  let track;
  if (cond.bed === 'music') ({bed: out, track} = musicBed(ctx.music, n, cond.bedDb, seed));
  else if (cond.bed === 'babble') out = babbleBed(ctx.utts, n, cond.bedDb, seed, u.id);
  else out = toRmsDb(pinkNoise(n, seed), cond.bedDb);
  const g = cond.clipDb ? 1 : lin(cond.speechDb - (cond.quietDb ? levelBefore : activeDb(speech)));
  for (let i = 0; i < speech.length; i++) out[pad + i] += speech[i] * g;
  if (cond.loudDb) {
    // 2 s of loud music before the speech and 1 s after, in the same chunk.
    const pre = musicBed(ctx.music, 2 * SR, cond.loudDb, seed).bed;
    const post = musicBed(ctx.music, SR, cond.loudDb, seed + 1).bed;
    const joined = new Float32Array(pre.length + out.length + post.length);
    joined.set(pre, 0);
    joined.set(out, pre.length);
    joined.set(post, pre.length + out.length);
    out = joined;
  }
  if (cond.codec) out = await codecRoundTrip(out, cond.codec);
  return {pcm: out, track};
}

// Lines of one language back to back, each at the same level, separated by short pauses.
// Round 0 takes the lines in order; later rounds shuffle them first, so the same lines meet
// different neighbours, pauses and stretches of the background.
function sequences(utts) {
  const out = [];
  for (let round = 0; round < LONG_ROUNDS; round++) {
    for (const lang of ['en', 'ja']) {
      const lines = utts.filter((u) => u.style === 'normal' && u.lang === lang);
      if (round > 0) {
        const shuffle = makeRng(7000 + round);
        for (let i = lines.length - 1; i > 0; i--) {
          const j = Math.floor(shuffle() * (i + 1));
          [lines[i], lines[j]] = [lines[j], lines[i]];
        }
      }
      for (let i = 0; i + LONG_LINES <= lines.length; i += LONG_LINES) {
        const part = lines.slice(i, i + LONG_LINES);
        const rand = makeRng(900 + out.length);
        const pieces = [];
        for (const u of part) {
          pieces.push(toActiveDb(u.pcm, -23));
          pieces.push(new Float32Array(Math.round((LONG_GAP_SEC[0] + (LONG_GAP_SEC[1] - LONG_GAP_SEC[0]) * rand()) * SR)));
        }
        const pcm = new Float32Array(pieces.reduce((n, a) => n + a.length, 0));
        const ranges = []; // sample range of each spoken line
        let at = 0;
        pieces.forEach((a, index) => {
          pcm.set(a, at);
          if (index % 2 === 0) ranges.push([at, at + a.length]);
          at += a.length;
        });
        out.push({id: `seq-${lang}-${out.length + 1}`, set: 'seq', style: 'normal', lang, text: part.map((u) => u.text).join(' '), pcm, lines: ranges});
      }
    }
  }
  return out;
}

function sfx(kind, n, seed) {
  const rand = makeRng(seed);
  const out = new Float32Array(n);
  if (kind === 'beeps') {
    for (let i = 0; i < n; i++) out[i] = (Math.floor(i / (0.4 * SR)) % 2 === 0 ? 1 : 0) * Math.sin((2 * Math.PI * 1000 * i) / SR);
  } else if (kind === 'sweep') {
    for (let i = 0; i < n; i++) out[i] = Math.sin(2 * Math.PI * (200 + 1800 * ((i / SR) % 2) / 2) * (i / SR));
  } else if (kind === 'hum') {
    for (let i = 0; i < n; i++) out[i] = Math.sin((2 * Math.PI * 50 * i) / SR) + 0.5 * Math.sin((2 * Math.PI * 150 * i) / SR) + 0.3 * Math.sin((2 * Math.PI * 250 * i) / SR);
  } else if (kind === 'claps') {
    const dry = new Float32Array(n);
    for (let t = 0.5; t < n / SR - 1; t += 0.6 + rand()) {
      const at = Math.round(t * SR);
      for (let i = 0; i < 0.01 * SR; i++) dry[at + i] = (rand() * 2 - 1) * (1 - i / (0.01 * SR));
    }
    out.set(convolve(dry, syntheticRir({rt60: 0.6, drrDb: 3, seed})).subarray(0, n));
  }
  return out;
}

async function main() {
  fs.mkdirSync(path.join(OUT, 'clips'), {recursive: true});
  const ctx = await loadSources();
  console.log(`sources: ${ctx.utts.length} utterances (${ctx.utts.filter((u) => u.style === 'whisper').length} whispered), ${ctx.music.length} music tracks`);
  const clips = [];
  const tasks = [];
  const add = (meta, make) => {
    const file = `clips/${String(clips.length).padStart(5, '0')}.f32`;
    const clip = {file, ...meta};
    clips.push(clip);
    tasks.push(async () => {
      const {pcm, track} = await make();
      if (track) clip.track = track;
      clip.dur = Number((pcm.length / SR).toFixed(2));
      writeF32(path.join(OUT, file), pcm);
    });
  };

  ctx.utts.forEach((u, ui) => {
    const conds = u.style === 'whisper' ? WHISPER_CONDS : NORMAL_CONDS;
    conds.forEach((cond, ci) => {
      add({group: 'speech', cond: cond.name, id: u.id, set: u.set, style: u.style, lang: u.lang, text: u.text},
          () => degrade(u, cond, ctx, 1000 * (ci + 1) + ui));
    });
  });

  // Background only. `prompt` is what the engine would send along: the previous chunk's
  // text, which gpt-4o-mini-transcribe has been seen to repeat over music.
  const prompts = [
    'Did you get a chance to look at the new menu yet? I heard the lunch specials are really good this week.',
    '今度、一緒に行きましょうよ。次は私がお店を予約しておきますから。',
    '',
  ];
  let bedIndex = 0;
  const addBed = (cond, make) => {
    const prompt = prompts[bedIndex++ % prompts.length];
    add({group: 'bed', cond, prompt}, async () => ({pcm: await make()}));
  };
  const n = BED_ONLY_SEC * SR;
  addBed('silence', () => new Float32Array(n));
  for (const db of [-30, -50, -70]) {
    for (let k = 0; k < 2; k++) addBed(`pink only ${db}`, () => toRmsDb(pinkNoise(n, 500 + db + k), db));
  }
  ctx.music.forEach((m, mi) => {
    for (let k = 0; k < 3; k++) addBed('music only -20', () => musicBed(ctx.music, n, -20, mi + k * ctx.music.length).bed);
    addBed('music only -40', () => musicBed(ctx.music, n, -40, mi + ctx.music.length).bed);
    addBed('music only clipped +20', () => hardClip(musicBed(ctx.music, n, -20, mi).bed, 20));
    addBed('music only aac 16k', () => codecRoundTrip(musicBed(ctx.music, n, -20, mi + 2 * ctx.music.length).bed, 'aac16'));
  });
  for (const kind of ['beeps', 'sweep', 'hum', 'claps']) addBed(`sfx ${kind}`, () => toRmsDb(sfx(kind, n, 77), -25));

  // Appended last so earlier clips keep their file names (and their cached API answers).
  const scenes = sequences(ctx.utts);
  scenes.forEach((u, ui) => {
    LONG_CONDS.forEach((cond, ci) => {
      add({group: 'speech', cond: cond.name, id: u.id, set: u.set, style: u.style, lang: u.lang, text: u.text},
          () => degrade(u, cond, ctx, 50000 + 1000 * ci + ui));
    });
  });
  scenes.forEach((u, ui) => {
    LONG_CONDS_QUIET_LINES.forEach((cond, ci) => {
      add({group: 'speech', cond: cond.name, id: u.id, set: u.set, style: u.style, lang: u.lang, text: u.text},
          () => degrade(u, cond, ctx, 50000 + 1000 * (LONG_CONDS.length + ci) + ui));
    });
  });

  await pool(tasks, 8);
  fs.writeFileSync(path.join(OUT, 'manifest.json'), JSON.stringify({sr: SR, padSec: PAD_SEC, clips}, null, 1));
  const minutes = clips.reduce((s, c) => s + c.dur, 0) / 60;
  console.log(`wrote ${clips.length} clips (${minutes.toFixed(0)} min of audio) to ${OUT}`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
