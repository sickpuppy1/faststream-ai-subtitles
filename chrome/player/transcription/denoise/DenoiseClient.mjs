/**
 * Main-thread side of the speech denoiser: hands audio to DenoiseWorker.mjs and gives back
 * the denoised copy, or null when that isn't possible. Callers treat null as "use the audio
 * as it is", so a missing or slow denoiser can only cost quality, never subtitles.
 */

// Give up on a job after this long. A full 15.5 s window takes well under 0.1 s with the
// WebAssembly network and about a third of a second with the JavaScript one, so this is a
// machine many times slower (or far too busy), where waiting would hold chunks back longer
// than the speech request itself takes.
export const DENOISE_TIMEOUT_MS = 5000;

export class DenoiseClient {
  /**
   * @param {function(): Worker} [createWorker] For tests; defaults to the bundled module worker.
   * @param {number} [timeoutMs]
   */
  constructor(createWorker, timeoutMs = DENOISE_TIMEOUT_MS) {
    this.createWorker = createWorker || (() => new Worker(new URL('./DenoiseWorker.mjs', import.meta.url), {type: 'module'}));
    this.timeoutMs = timeoutMs;
    this.worker = null;
    this.jobs = new Map();
    this.nextId = 1;
    // Set on the first failure or timeout; the denoiser then stays off until the player is reloaded.
    this.failed = false;
  }

  /** Starts the worker (which loads the weights) ahead of the first job. */
  warmUp() {
    if (this.failed || this.worker) return;
    try {
      this.worker = this.createWorker();
      this.worker.onmessage = (event) => this.onMessage(event.data);
      this.worker.onerror = (event) => this.fail(event?.message || 'worker error');
    } catch (e) {
      this.fail(e.message);
    }
  }

  /**
   * @param {Float32Array} samples 16 kHz mono; not modified.
   * @return {Promise<?Float32Array>} Denoised copy (same length), or null if the denoiser is unavailable.
   */
  clean(samples) {
    this.warmUp();
    if (this.failed) return Promise.resolve(null);
    return new Promise((resolve) => {
      const id = this.nextId++;
      const timer = setTimeout(() => this.fail(`no answer within ${this.timeoutMs} ms`), this.timeoutMs);
      this.jobs.set(id, {resolve, timer, seconds: samples.length / 16000});
      // A copy is sent: `samples` is usually a view into a larger buffer the caller keeps using.
      const copy = samples.slice();
      try {
        this.worker.postMessage({id, samples: copy}, [copy.buffer]);
      } catch (e) {
        this.fail(e.message);
      }
    });
  }

  onMessage({id, clean, ms, error}) {
    const job = this.jobs.get(id);
    if (!job) return;
    if (error || !clean) {
      this.fail(error || 'empty answer');
      return;
    }
    clearTimeout(job.timer);
    this.jobs.delete(id);
    console.debug(`[AI subtitles] denoised ${job.seconds.toFixed(1)} s of audio in ${Math.round(ms)} ms`);
    job.resolve(clean);
  }

  fail(reason) {
    if (!this.failed) console.warn(`[AI subtitles] denoiser switched off (${reason}); chunks are sent as they are`);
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
