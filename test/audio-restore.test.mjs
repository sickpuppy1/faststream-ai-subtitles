import {test} from 'node:test';
import assert from 'node:assert/strict';
import {BLOCK_SEC, measureClipping, measureCondition, measureLevel, measureSpectrum} from '../chrome/player/transcription/restore/AudioCondition.mjs';
import {CLIP_MIN_RATIO, COMFORT_MIN_SNR_DB, COMFORT_NOISE_DB, HOLE_MIN_RATIO, PEAK_LIMIT, addComfortNoise, chooseRoute, finishRestoration,
  limitPeak, pinkNoise, planRestoration} from '../chrome/player/transcription/restore/AudioRestorer.mjs';

const SR = 16000;

// Deterministic noise in -1..1.
function noise(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (((t ^ (t >>> 14)) >>> 0) / 4294967296) * 2 - 1;
  };
}

// A "voice": harmonics of 140 Hz with a slow tremolo, plus white noise at `breath` (linear).
function voice(seconds, level, breath, seed = 1) {
  const rnd = noise(seed);
  const out = new Float32Array(Math.round(seconds * SR));
  for (let i = 0; i < out.length; i++) {
    const t = i / SR;
    let v = 0;
    for (let h = 1; h <= 20; h++) v += Math.sin(2 * Math.PI * 140 * h * t + h) / h;
    out[i] = level * 0.4 * v * (0.6 + 0.4 * Math.sin(2 * Math.PI * 3 * t)) + breath * rnd();
  }
  return out;
}

// What a starved encoder leaves: a few strong partials (400 and 1800 Hz) in one-second "words" with
// half a second of silence between them, and digital silence in the bands between the partials
// unless `breath` (linear white noise, only while a word sounds) fills them.
function gutted(seconds, level, breath = 0, seed = 1) {
  const rnd = noise(seed);
  const out = new Float32Array(Math.round(seconds * SR));
  for (let i = 0; i < out.length; i++) {
    const t = i / SR;
    if (t % 1.5 >= 1) continue;
    const v = Math.sin(2 * Math.PI * 400 * t) + 0.5 * Math.sin(2 * Math.PI * 1800 * t);
    out[i] = level * 0.5 * v * (0.6 + 0.4 * Math.sin(2 * Math.PI * 3 * t)) + breath * rnd();
  }
  return out;
}

function rmsDb(a) {
  let sum = 0;
  for (const v of a) sum += v * v;
  return 10 * Math.log10(sum / a.length);
}

function clip(a, rail) {
  return a.map((v) => Math.max(-rail, Math.min(rail, v)));
}

test('measureClipping: unclipped audio has no clipped runs', () => {
  const m = measureClipping(voice(3, 0.5, 0.01));
  assert.equal(m.runs, 0);
  assert.equal(m.ratio, 0);
  assert.ok(m.level > 0.1);
});

test('measureClipping: flat tops are found at any output level', () => {
  const clipped = clip(voice(3, 0.5, 0.01), 0.1);
  const m = measureClipping(clipped);
  assert.ok(Math.abs(m.level - 0.1) < 1e-6);
  assert.ok(m.ratio > 0.2, `ratio ${m.ratio}`);
  assert.ok(m.longestRun >= 3);
  // The same audio turned down afterwards (as the corpus does, x0.7) clips at the new rail.
  const quieter = measureClipping(clipped.map((v) => v * 0.07));
  assert.ok(Math.abs(quieter.level - 0.007) < 1e-7);
  assert.ok(Math.abs(quieter.ratio - m.ratio) < 1e-9);
});

test('measureClipping: silence and empty input are not clipped', () => {
  const nothing = {level: 0, ratio: 0, activeRatio: 0, runs: 0, longestRun: 0};
  assert.deepEqual(measureClipping(new Float32Array(1000)), nothing);
  assert.deepEqual(measureClipping(new Float32Array(0)), nothing);
  // A square wave at -80 dBFS is all "flat", but too quiet to be worth repairing.
  assert.equal(measureClipping(new Float32Array(1000).fill(1e-4)).ratio, 0);
});

test('measureLevel: loud part, quiet floor and the quietest block that holds sound', () => {
  const loud = voice(5, 0.5, 0.0005, 1);
  const faint = voice(5, 0.005, 0.000005, 2);
  const both = new Float32Array(loud.length + faint.length);
  both.set(loud, 0);
  both.set(faint, loud.length);
  const m = measureLevel(both, SR);
  const loudOnly = measureLevel(loud, SR);
  assert.ok(Math.abs(m.activeDb - loudOnly.activeDb) < 1.5, `${m.activeDb} vs ${loudOnly.activeDb}`);
  assert.ok(Math.abs(m.quietActiveDb - (loudOnly.activeDb - 40)) < 1.5, `quiet ${m.quietActiveDb}`);
  assert.equal(measureLevel(new Float32Array(SR), SR).snrDb, 0);
  assert.equal(BLOCK_SEC, 5);
});

test('measureSpectrum: full-band noise reaches the Nyquist frequency and has no holes', () => {
  const rnd = noise(3);
  const white = Float32Array.from({length: 4 * SR}, () => 0.2 * rnd());
  const m = measureSpectrum(white, SR);
  assert.equal(m.bandwidthHz, 8000);
  assert.ok(m.holeRatio < 0.001);
});

test('measureSpectrum: finds the band edge of band-limited audio', () => {
  // Harmonics of 140 Hz up to 2.8 kHz and nothing above.
  const m = measureSpectrum(voice(4, 0.5, 0), SR);
  assert.ok(m.bandwidthHz >= 2750 && m.bandwidthHz <= 3250, `bandwidth ${m.bandwidthHz}`);
});

test('measureSpectrum: sound with a noise floor has no holes, the same sound with digital silence between its partials does', () => {
  assert.ok(measureSpectrum(voice(6, 0.5, 0.002), SR).holeRatio < HOLE_MIN_RATIO / 2);
  const filled = measureSpectrum(gutted(6, 0.5, 0.01), SR);
  const empty = measureSpectrum(gutted(6, 0.5), SR);
  assert.ok(filled.holeRatio < HOLE_MIN_RATIO / 2, `filled ${filled.holeRatio}`);
  assert.ok(empty.holeRatio > 2 * HOLE_MIN_RATIO, `empty ${empty.holeRatio}`);
});

test('measureSpectrum: holes in one block only (a tone before clean speech) do not count', () => {
  const tone = gutted(5, 0.5);
  assert.ok(measureSpectrum(tone, SR).holeRatio > 2 * HOLE_MIN_RATIO);
  const speech = voice(5, 0.05, 0.0005, 5);
  const both = new Float32Array(tone.length + speech.length);
  both.set(tone, 0);
  both.set(speech, tone.length);
  assert.ok(measureSpectrum(both, SR).holeRatio < HOLE_MIN_RATIO / 2);
});

test('measureSpectrum: too little audio gives zeros', () => {
  assert.deepEqual(measureSpectrum(new Float32Array(100), SR), {bandwidthHz: 0, holeRatio: 0});
  assert.deepEqual(measureSpectrum(new Float32Array(SR), SR), {bandwidthHz: 0, holeRatio: 0});
});

test('chooseRoute: only clipped audio is declipped, only holed audio over a quiet floor gets comfort noise', () => {
  const ok = {clipRatio: 0, holeRatio: 0.01, bandwidthHz: 8000, snrDb: 50, activeDb: -23, quietActiveDb: -25};
  assert.deepEqual(chooseRoute(ok), {declip: false, comfortNoise: false});
  assert.deepEqual(chooseRoute({...ok, clipRatio: CLIP_MIN_RATIO}), {declip: true, comfortNoise: false});
  assert.deepEqual(chooseRoute({...ok, clipRatio: CLIP_MIN_RATIO / 2}), {declip: false, comfortNoise: false});
  assert.deepEqual(chooseRoute({...ok, clipRatio: 0.9}), {declip: true, comfortNoise: false});
  assert.deepEqual(chooseRoute({...ok, clipRatio: 0.5}, {clipMaxRatio: 0.2}), {declip: false, comfortNoise: false});
  assert.deepEqual(chooseRoute({...ok, holeRatio: HOLE_MIN_RATIO}), {declip: false, comfortNoise: true});
  // Music or noise behind the speech already fills the holes.
  assert.deepEqual(chooseRoute({...ok, holeRatio: 0.5, snrDb: COMFORT_MIN_SNR_DB - 1}), {declip: false, comfortNoise: false});
  // Near-silence is left alone.
  assert.deepEqual(chooseRoute({...ok, clipRatio: 0.5, holeRatio: 0.5, activeDb: -80}), {declip: false, comfortNoise: false});
});

test('pinkNoise: repeatable, unit level, more power at low frequencies', () => {
  const a = pinkNoise(SR, 7);
  const b = pinkNoise(SR, 7);
  assert.deepEqual(a, b);
  assert.notDeepEqual(a, pinkNoise(SR, 8));
  assert.ok(Math.abs(rmsDb(a)) < 0.01);
  // First difference (a high-pass) of pink noise is much weaker than of white noise at the same level.
  let diff = 0;
  for (let i = 1; i < a.length; i++) diff += (a[i] - a[i - 1]) ** 2;
  assert.ok(diff / a.length < 1, `difference power ${diff / a.length}`);
  assert.equal(pinkNoise(0).length, 0);
});

test('addComfortNoise: adds noise at the asked level and leaves the input alone', () => {
  const silence = new Float32Array(SR);
  const out = addComfortNoise(silence, -40);
  assert.ok(Math.abs(rmsDb(out) + 40) < 0.01);
  assert.ok(silence.every((v) => v === 0));
});

test('planRestoration + finishRestoration: clean audio comes back as null', () => {
  const samples = voice(6, 0.3, 0.002);
  const plan = planRestoration(samples, SR);
  assert.deepEqual(plan.route, {declip: false, comfortNoise: false});
  assert.equal(finishRestoration(samples, plan, null), null);
});

test('planRestoration + finishRestoration: holed audio gets noise COMFORT_NOISE_DB under its quiet part', () => {
  const samples = gutted(6, 0.3);
  const plan = planRestoration(samples, SR);
  assert.deepEqual(plan.route, {declip: false, comfortNoise: true});
  const out = finishRestoration(samples, plan, null);
  assert.equal(out.length, samples.length);
  const added = out.map((v, i) => v - samples[i]);
  assert.ok(Math.abs(rmsDb(added) - (plan.condition.quietActiveDb + COMFORT_NOISE_DB)) < 0.1);
  // The repaired copy no longer counts as holed.
  assert.ok(measureCondition(out, SR).holeRatio < HOLE_MIN_RATIO);
});

test('planRestoration + finishRestoration: clipped audio is replaced by the declipped copy, or left alone without one', () => {
  const samples = clip(voice(6, 0.5, 0.002), 0.1);
  const plan = planRestoration(samples, SR);
  assert.equal(plan.route.declip, true);
  assert.ok(Math.abs(plan.condition.clipLevel - 0.1) < 1e-6);
  // No declipped copy (worker failed): nothing to send instead.
  assert.equal(finishRestoration(samples, plan, null), null);
  const declipped = samples.map((v) => v * 2);
  assert.deepEqual(finishRestoration(samples, plan, declipped), declipped);
  const half = finishRestoration(samples, plan, declipped, {declipMix: 0.5});
  for (let i = 0; i < half.length; i += 997) assert.ok(Math.abs(half[i] - 1.5 * samples[i]) < 1e-6);
  // A copy of the wrong length is ignored.
  assert.equal(finishRestoration(samples, plan, declipped.subarray(1)), null);
});

test('limitPeak: only audio that would not fit a WAV file is turned down', () => {
  const fits = Float32Array.from([0.5, -0.9, 0.1]);
  assert.equal(limitPeak(fits), fits);
  const hot = Float32Array.from([0.5, -3, 1.5]);
  const out = limitPeak(hot);
  assert.ok(Math.abs(out[1] + PEAK_LIMIT) < 1e-6);
  assert.ok(Math.abs(out[0] / out[1] - hot[0] / hot[1]) < 1e-6);
  assert.equal(hot[1], -3);
});

test('the router and the declipper agree on what counts as clipped', async () => {
  const {CLIP_TOLERANCE: declipperTolerance, declip} = await import('../chrome/player/transcription/restore/Declipper.mjs');
  const {CLIP_TOLERANCE} = await import('../chrome/player/transcription/restore/AudioCondition.mjs');
  assert.equal(CLIP_TOLERANCE, declipperTolerance);
  // End to end on a clipped synthetic voice: what the router hands over is what the declipper returns,
  // which only moves clipped samples, and only outward. (How close it gets to the original is tested
  // in declipper.test.mjs and measured on real speech in e2e/faint.)
  const original = voice(2, 0.5, 0.002);
  const rail = 0.5 * original.reduce((peak, v) => Math.max(peak, Math.abs(v)), 0);
  const clipped = clip(original, rail);
  const plan = planRestoration(clipped, SR);
  assert.equal(plan.route.declip, true);
  assert.ok(Math.abs(plan.condition.clipLevel - rail) < 1e-6);
  const restored = finishRestoration(clipped, plan, declip(clipped, plan.condition.clipLevel));
  let moved = 0;
  for (let i = 0; i < clipped.length; i++) {
    if (Math.abs(clipped[i]) < rail * (1 - CLIP_TOLERANCE)) assert.equal(restored[i], clipped[i]);
    else {
      assert.ok(Math.abs(restored[i]) >= Math.abs(clipped[i]) - 1e-6 && Math.sign(restored[i]) === Math.sign(clipped[i]));
      if (Math.abs(restored[i]) > Math.abs(clipped[i]) + 1e-4) moved++;
    }
  }
  assert.ok(moved > 100, `only ${moved} clipped samples were rebuilt`);
});

test('RestoreClient: repairs through its worker, and a missing or silent worker only leaves the chunk as it is', async () => {
  const {RestoreClient} = await import('../chrome/player/transcription/restore/RestoreClient.mjs');
  const {declip} = await import('../chrome/player/transcription/restore/Declipper.mjs');
  // Stands in for the Web Worker: answers each job on the next tick.
  class FakeWorker {
    postMessage(job) {
      setTimeout(() => this.onmessage({data: {id: job.id, declipped: declip(job.samples, job.clipLevel), ms: 1}}), 0);
    }
    terminate() {}
  }
  const original = voice(2, 0.5, 0.002);
  const clipped = clip(original, 0.5 * original.reduce((peak, v) => Math.max(peak, Math.abs(v)), 0));
  const client = new RestoreClient(() => new FakeWorker());
  const restored = await client.restore(clipped, SR);
  assert.equal(restored.length, clipped.length);
  assert.ok(restored.some((v, i) => Math.abs(v) > Math.abs(clipped[i]) + 1e-4));
  // Clean audio: nothing to do, no copy made, no worker needed.
  const idle = new RestoreClient(() => {
    throw new Error('must not be started for clean audio');
  });
  assert.equal(await idle.restore(original, SR), null);
  assert.equal(idle.failed, false);
  // No worker available: the clipped chunk goes out as it is, and the client stops trying.
  assert.equal(await idle.restore(clipped, SR), null);
  assert.equal(idle.failed, true);
  // A worker that never answers: given up after the timeout.
  const stuck = new RestoreClient(() => ({postMessage() {}, terminate() {}}), 30);
  assert.equal(await stuck.restore(clipped, SR), null);
  assert.equal(stuck.failed, true);
});
