/**
 * Main-thread side of the repair of damaged audio (see AudioRestorer.mjs): measures a chunk,
 * decides what it needs, and returns the copy the main model should hear, or null for "send
 * it as it is". Measuring and comfort noise are cheap and run here; declipping runs in
 * RestoreWorker.mjs, which is only started when the first clipped chunk shows up. A missing,
 * failing or slow worker only means clipped chunks go out unrepaired.
 */

import {finishRestoration, planRestoration} from './AudioRestorer.mjs';

// Give up on a declipping job after this long. A fully clipped 15.5 s window takes about a second
// on a server CPU; past this, waiting would hold the chunk back longer than its speech request takes.
export const DECLIP_TIMEOUT_MS = 6000;

export class RestoreClient {
  /**
   * @param {function(): Worker} [createWorker] For tests; defaults to the bundled module worker.
   * @param {number} [timeoutMs]
   */
  constructor(createWorker, timeoutMs = DECLIP_TIMEOUT_MS) {
    this.createWorker = createWorker || (() => new Worker(new URL('./RestoreWorker.mjs', import.meta.url), {type: 'module'}));
    this.timeoutMs = timeoutMs;
    this.worker = null;
    this.jobs = new Map();
    this.nextId = 1;
    // Set on the first failure or timeout; declipping then stays off until the player is reloaded.
    this.failed = false;
  }

  /**
   * @param {Float32Array} samples 16 kHz mono; not modified.
   * @param {number} sampleRate
   * @return {Promise<?Float32Array>} Repaired copy (same length) for the main model, or null when the
   *   chunk needs nothing (the usual case) or could not be repaired.
   */
  async restore(samples, sampleRate) {
    try {
      const plan = planRestoration(samples, sampleRate);
      if (!plan.route.declip && !plan.route.comfortNoise) return null;
      const declipped = plan.route.declip ? await this.declip(samples, plan.condition.clipLevel) : null;
      const restored = finishRestoration(samples, plan, declipped);
      if (restored) {
        console.debug(`[AI subtitles] repaired ${(samples.length / sampleRate).toFixed(1)} s of audio for the model: ` +
          [declipped && `clipping (${(plan.condition.clipRatio * 100).toFixed(1)}% of samples flat)`,
            plan.route.comfortNoise && `codec holes (${(plan.condition.holeRatio * 100).toFixed(0)}% of the spectrum empty)`].filter(Boolean).join(', '));
      }
      return restored;
    } catch (e) {
      // A repair that fails must never cost the chunk its subtitle.
      console.warn('[AI subtitles] audio repair failed; the chunk is sent as it is', e);
      return null;
    }
  }

  /**
   * @param {Float32Array} samples
   * @param {number} clipLevel The rail (largest absolute sample).
   * @return {Promise<?Float32Array>} Declipped copy, or null if the worker is unavailable.
   */
  declip(samples, clipLevel) {
    if (!this.failed && !this.worker) {
      try {
        this.worker = this.createWorker();
        this.worker.onmessage = (event) => this.onMessage(event.data);
        this.worker.onerror = (event) => this.fail(event?.message || 'worker error');
      } catch (e) {
        this.fail(e.message);
      }
    }
    if (this.failed) return Promise.resolve(null);
    return new Promise((resolve) => {
      const id = this.nextId++;
      const timer = setTimeout(() => this.fail(`no answer within ${this.timeoutMs} ms`), this.timeoutMs);
      this.jobs.set(id, {resolve, timer});
      // A copy is sent: `samples` is usually a view into a larger buffer the caller keeps using.
      const copy = samples.slice();
      try {
        this.worker.postMessage({id, samples: copy, clipLevel}, [copy.buffer]);
      } catch (e) {
        this.fail(e.message);
      }
    });
  }

  onMessage({id, declipped, ms, error}) {
    const job = this.jobs.get(id);
    if (!job) return;
    if (error || !declipped) {
      this.fail(error || 'empty answer');
      return;
    }
    clearTimeout(job.timer);
    this.jobs.delete(id);
    console.debug(`[AI subtitles] declipped ${(declipped.length / 16000).toFixed(1)} s of audio in ${Math.round(ms)} ms`);
    job.resolve(declipped);
  }

  fail(reason) {
    if (!this.failed) console.warn(`[AI subtitles] declipper switched off (${reason}); clipped chunks are sent as they are`);
    this.failed = true;
    try {
      this.worker?.terminate();
    } catch (e) {
      // Already gone.
    }
    this.worker = null;
    for (const job of this.jobs.values()) {
      clearTimeout(job.timer);
      job.resolve(null);
    }
    this.jobs.clear();
  }
}
