#!/usr/bin/env node
// Side-by-side table of degrade-bench.mjs results: one row per degradation and language,
// one column per result file (mean error rate, lines recovered).
// Usage: node e2e/faint/compare.mjs <result.json> [<result.json> ...] [--paired] [--conds regex]
//   --paired  also compare every later file with the first one clip by clip: mean change in
//             error rate (percentage points, negative = better) with a 95% bootstrap interval.
//             An interval that excludes 0 is a difference the corpus can actually show.
//   --conds   only degradations whose name matches.

import fs from 'node:fs';
import path from 'node:path';

const argv = process.argv.slice(2);
const condsAt = argv.indexOf('--conds');
const condRe = new RegExp(condsAt === -1 ? '.' : argv[condsAt + 1]);
const paired = argv.includes('--paired');
const files = argv.filter((a, i) => !a.startsWith('--') && !(condsAt !== -1 && i === condsAt + 1));
if (!files.length) {
  console.error('Usage: node e2e/faint/compare.mjs <result.json> [<result.json> ...] [--paired] [--conds regex]');
  process.exit(2);
}
const results = files.map((f) => {
  const r = JSON.parse(fs.readFileSync(f, 'utf8'));
  return {name: path.basename(f).replace(/^result-|\.json$/g, ''), ...r, summary: r.summary.filter((x) => condRe.test(x.cond))};
});
const keys = [];
for (const r of results) {
  for (const s of r.summary) {
    const k = `${s.cond}|${s.lang}`;
    if (!keys.includes(k)) keys.push(k);
  }
}
const W = 16;
console.log('err% (recovered/n)'.padEnd(38) + results.map((r) => r.name.slice(0, W - 1).padEnd(W)).join(''));
const totals = results.map(() => ({en: [0, 0, 0], ja: [0, 0, 0]}));
for (const k of keys) {
  const [cond, lang] = k.split('|');
  // Totals only count rows every result has, so columns stay comparable.
  const cells = results.map((r) => r.summary.find((s) => s.cond === cond && s.lang === lang));
  const everywhere = cells.every(Boolean);
  console.log(`${cond.padEnd(34)}${lang}  ` + cells.map((s, i) => {
    if (!s) return '-'.padEnd(W);
    if (everywhere) {
      totals[i][lang][0] += s.err * s.n;
      totals[i][lang][1] += s.recovered;
      totals[i][lang][2] += s.n;
    }
    return `${(s.err * 100).toFixed(1).padStart(5)} (${s.recovered}/${s.n})`.padEnd(W);
  }).join(''));
}
for (const lang of ['en', 'ja']) {
  console.log(`${'ALL shared rows'.padEnd(34)}${lang}  ` + totals.map((t) => {
    const [e, rec, n] = t[lang];
    return n ? `${((e / n) * 100).toFixed(1).padStart(5)} (${rec}/${n})`.padEnd(W) : '-'.padEnd(W);
  }).join(''));
}
console.log(`${'invented on background'.padEnd(38)}` + results.map((r) => `${r.overall.inventedOnBackground}/${r.overall.backgroundClips}`.padEnd(W)).join(''));
console.log(`${'local ms per chunk'.padEnd(38)}` + results.map((r) => String(r.overall.localMsPerChunk).padEnd(W)).join(''));
console.log(`${'requests per chunk'.padEnd(38)}` + results.map((r) => String(r.overall.requestsPerChunk).padEnd(W)).join(''));

if (paired && results.length > 1) {
  // Bootstrap: resample the clips with replacement 2000 times and take the middle 95% of the means.
  let seed = 12345;
  const rand = () => {
    seed = (seed + 0x6d2b79f5) >>> 0;
    let t = Math.imul(seed ^ (seed >>> 15), seed | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const interval = (d) => {
    const means = [];
    for (let k = 0; k < 2000; k++) {
      let sum = 0;
      for (let i = 0; i < d.length; i++) sum += d[Math.floor(rand() * d.length)];
      means.push(sum / d.length);
    }
    means.sort((x, y) => x - y);
    return [means[50], means[1949]];
  };
  const pct = (x) => (x * 100).toFixed(1);
  const base = results[0];
  for (const other of results.slice(1)) {
    const byFile = new Map(other.rows.map((r) => [r.file, r]));
    console.log(`\npaired: ${other.name} minus ${base.name} (error rate, percentage points; negative = better)`);
    console.log('condition'.padEnd(34) + 'lang  n    before  after   change [95% interval]');
    const line = (label, lang, rows) => {
      const pairs = rows.filter((r) => byFile.has(r.file)).map((r) => [r.err, byFile.get(r.file).err]);
      if (!pairs.length) return;
      const d = pairs.map(([a, b]) => b - a);
      const mean = (xs) => xs.reduce((sum, x) => sum + x, 0) / xs.length;
      const [lo, hi] = interval(d);
      console.log(`${label.padEnd(34)}${lang}    ${String(pairs.length).padEnd(5)}${pct(mean(pairs.map((q) => q[0]))).padStart(5)}   ${pct(mean(pairs.map((q) => q[1]))).padStart(5)}   ` +
        `${(mean(d) >= 0 ? '+' : '') + pct(mean(d))} [${pct(lo)}, ${pct(hi)}]${lo > 0 || hi < 0 ? ' *' : ''}`);
    };
    const speech = base.rows.filter((r) => r.group === 'speech' && condRe.test(r.cond));
    for (const k of keys) {
      const [cond, lang] = k.split('|');
      line(cond, lang, speech.filter((r) => r.cond === cond && r.lang === lang));
    }
    for (const lang of ['en', 'ja']) line('ALL', lang, speech.filter((r) => r.lang === lang));
  }
}
