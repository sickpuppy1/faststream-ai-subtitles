// Two-voices fixture: the mp4 programme with a quieter copy of itself under it, a few seconds late, so
// another line of the same voices is heard behind each line and goes on in the pauses (to check
// BackgroundVoices end to end). Same timeline as out/groundtruth.json; the copy's lines are not in it.
// Run make-fixtures.mjs first; needs ffmpeg only.
//
// Usage: node e2e/fixtures/make-voices.mjs [--delay 5] [--db -12]  ->  out/voices/video.mp4
//   --delay  seconds the second copy starts after the first (default 5)
//   --db     level of the second copy relative to the first, in dB (default -12)
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const execFileP = promisify(execFile);
const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT = path.join(HERE, 'out');
const FFMPEG = process.env.FFMPEG || '/usr/local/bin/ffmpeg';
const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, all) => {
  if (a.startsWith('--')) acc.push([a.slice(2), all[i + 1] ?? true]);
  return acc;
}, []));
const delayMs = Math.round(Number(args.delay ?? 5) * 1000);
const db = Number(args.db ?? -12);

await fs.mkdir(path.join(OUT, 'voices'), {recursive: true});
const target = path.join(OUT, 'voices', 'video.mp4');
await execFileP(FFMPEG, ['-v', 'error', '-y', '-i', path.join(OUT, 'mp4', 'video.mp4'),
  '-filter_complex', `[0:a]asplit=2[a][b];[b]adelay=${delayMs}:all=1,volume=${db}dB[d];[a][d]amix=inputs=2:normalize=0:duration=first[m]`,
  '-map', '0:v', '-c:v', 'copy', '-map', '[m]', '-c:a', 'aac', '-b:a', '128k', '-ar', '48000', '-movflags', '+faststart', target]);
console.log(`out/voices/video.mp4: the programme plus itself ${delayMs / 1000} s late at ${db} dB`);
