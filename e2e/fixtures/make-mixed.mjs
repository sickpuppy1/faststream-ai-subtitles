// Mixed-language fixture: English-Japanese-English blocks with short (0.35 s) pauses, so most
// chunks hold both languages. Built from the speech clips make-fixtures.mjs already made
// (out/work/uNN.aiff), so it needs ffmpeg but not macOS `say`. Run make-fixtures.mjs first.
//
// Usage: node e2e/fixtures/make-mixed.mjs  ->  out/mixed/video.mp4 + out/mixed/groundtruth.json
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const execFileP = promisify(execFile);
const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT = path.join(HERE, 'out');
const DIR = path.join(OUT, 'mixed');
const FFMPEG = process.env.FFMPEG || '/usr/local/bin/ffmpeg';
const SR = 48000;
const LEAD_IN = 0.8;
const INNER_GAP = 0.35; // pause inside a block: too short to be the chunk cut every time
const BLOCK_GAP = 1.5;
const NOISE_DB = -45;
// Clip ids (utterance numbers in groundtruth.json). Each block is English, Japanese, English;
// these Japanese lines were left out by gpt-4o-mini-transcribe or whisper-1 in such blocks during testing.
const BLOCKS = [['10', '06', '15'], ['04', '14', '10'], ['20', '17', '24'], ['24', '22', '15'], ['15', '03', '10'], ['04', '05', '15'], ['24', '17', '10']];

async function readClip(id) {
  // Trim the silence `say` leaves at both ends.
  const trim = 'silenceremove=start_periods=1:start_threshold=-50dB';
  const {stdout} = await execFileP(FFMPEG, ['-v', 'error', '-i', path.join(OUT, 'work', `u${id}.aiff`),
    '-af', `${trim},areverse,${trim},areverse`, '-ac', '1', '-ar', String(SR), '-f', 'f32le', '-'], {encoding: 'buffer', maxBuffer: 1 << 28});
  return new Float32Array(stdout.buffer, stdout.byteOffset, stdout.byteLength / 4).slice();
}

async function main() {
  const source = JSON.parse(await fs.readFile(path.join(OUT, 'groundtruth.json'), 'utf8'));
  await fs.mkdir(DIR, {recursive: true});
  const pieces = [];
  const utterances = [];
  let t = LEAD_IN;
  for (const block of BLOCKS) {
    for (let i = 0; i < block.length; i++) {
      const clip = await readClip(block[i]);
      const u = source.utterances[Number(block[i]) - 1];
      utterances.push({start: Number(t.toFixed(3)), end: Number((t + clip.length / SR).toFixed(3)), text: u.text, lang: u.lang});
      pieces.push({at: t, clip});
      t += clip.length / SR + (i < block.length - 1 ? INNER_GAP : 0);
    }
    t += BLOCK_GAP;
  }
  const duration = Number((t - BLOCK_GAP + 1).toFixed(3));
  const mix = new Float32Array(Math.ceil(duration * SR));
  // Seeded white noise at NOISE_DB RMS (uniform noise RMS = amplitude / sqrt(3)).
  const amp = 10 ** (NOISE_DB / 20) * Math.sqrt(3);
  let a = 12345;
  for (let i = 0; i < mix.length; i++) {
    a = (Math.imul(a, 1103515245) + 12345) >>> 0;
    mix[i] = (a / 4294967296 * 2 - 1) * amp;
  }
  for (const p of pieces) mix.set(p.clip.map((v, i) => v + mix[Math.round(p.at * SR) + i]), Math.round(p.at * SR));

  const raw = path.join(DIR, 'audio.f32');
  await fs.writeFile(raw, Buffer.from(mix.buffer));
  await execFileP(FFMPEG, ['-y', '-v', 'error', '-f', 'lavfi', '-i', `color=c=0x101418:s=640x360:r=25:d=${duration}`,
    '-f', 'f32le', '-ar', String(SR), '-ac', '1', '-i', raw, '-map', '0:v', '-map', '1:a', '-t', String(duration),
    '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '30', '-pix_fmt', 'yuv420p', '-g', '100',
    '-c:a', 'aac', '-b:a', '128k', '-ac', '2', '-movflags', '+faststart', path.join(DIR, 'video.mp4')]);
  await fs.rm(raw);
  await fs.writeFile(path.join(DIR, 'groundtruth.json'), JSON.stringify({duration, utterances, music: []}, null, 2));
  console.log(`out/mixed: ${duration.toFixed(1)} s, ${utterances.length} lines (${utterances.filter((u) => u.lang === 'ja').length} ja)`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
