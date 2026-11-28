#!/usr/bin/env node
// Joins result files of degrade-bench.mjs runs that each covered a part of the clips (--shard k/n)
// into one file that compare.mjs reads.
// Usage: node e2e/faint/merge-results.mjs <out.json> <part.json> [<part.json> ...]

import fs from 'node:fs';

const [outFile, ...parts] = process.argv.slice(2);
if (!outFile || !parts.length) {
  console.error('Usage: node e2e/faint/merge-results.mjs <out.json> <part.json> [<part.json> ...]');
  process.exit(2);
}
const loaded = parts.map((f) => JSON.parse(fs.readFileSync(f, 'utf8')));
const rows = loaded.flatMap((r) => r.rows).sort((a, b) => (a.file < b.file ? -1 : a.file > b.file ? 1 : 0));
const mean = (xs) => (xs.length ? xs.reduce((s, x) => s + x, 0) / xs.length : NaN);
const summary = [];
for (const cond of [...new Set(rows.map((r) => r.cond))]) {
  for (const lang of ['en', 'ja']) {
    const rs = rows.filter((r) => r.cond === cond && r.group === 'speech' && r.lang === lang);
    if (!rs.length) continue;
    const chunks = rs.reduce((s, r) => s + r.chunks, 0);
    summary.push({
      cond, lang, n: rs.length,
      recovered: rs.filter((r) => r.err <= 0.5).length,
      err: Number(mean(rs.map((r) => r.err)).toFixed(4)),
      empty: rs.filter((r) => !r.text).length,
      localMsPerChunk: Number((rs.reduce((s, r) => s + r.localMs, 0) / chunks).toFixed(1)),
      requestsPerChunk: Number((rs.reduce((s, r) => s + r.requests, 0) / chunks).toFixed(2)),
    });
  }
}
const beds = rows.filter((r) => r.group === 'bed');
const speech = rows.filter((r) => r.group === 'speech');
const totals = {};
for (const lang of ['en', 'ja']) {
  const rs = speech.filter((r) => r.lang === lang);
  if (rs.length) totals[lang] = {n: rs.length, recovered: rs.filter((r) => r.err <= 0.5).length, err: Number(mean(rs.map((r) => r.err)).toFixed(4))};
}
const chunksTotal = rows.reduce((s, r) => s + r.chunks, 0);
const sum = (key) => loaded.reduce((s, r) => s + (r.overall[key] || 0), 0);
const overall = {
  pipeline: loaded[0].overall.pipeline, model: loaded[0].overall.model, clips: rows.length, totals,
  inventedOnBackground: beds.filter((r) => r.text).length, backgroundClips: beds.length,
  localMsPerChunk: Number((rows.reduce((s, r) => s + r.localMs, 0) / chunksTotal).toFixed(1)),
  requestsPerChunk: Number((rows.reduce((s, r) => s + r.requests, 0) / chunksTotal).toFixed(3)),
  newApiCalls: sum('newApiCalls'), cachedCalls: sum('cachedCalls'), newAudioMinutes: Number(sum('newAudioMinutes').toFixed(1)),
  failedRequests: sum('failedRequests'),
};
fs.writeFileSync(outFile, JSON.stringify({overall, summary, rows}, null, 1));
console.log(`merged ${parts.length} files, ${rows.length} clips -> ${outFile}`);
console.log(JSON.stringify(overall));
