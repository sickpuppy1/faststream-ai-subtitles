/**
 * Web Worker (a script on its own thread) that rebuilds clipped audio, so up to a second or
 * two of number crunching per clipped chunk never blocks the player. See RestoreClient.mjs.
 * Message in: {id, samples: Float32Array (16 kHz mono), clipLevel}; out: {id, declipped, ms} or {id, error}.
 */

import {declip} from './Declipper.mjs';

self.onmessage = (event) => {
  const {id, samples, clipLevel} = event.data;
  try {
    const started = performance.now();
    const declipped = declip(samples, clipLevel);
    self.postMessage({id, declipped, ms: performance.now() - started}, [declipped.buffer]);
  } catch (e) {
    self.postMessage({id, error: String(e?.message || e)});
  }
};
