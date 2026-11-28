/**
 * Web Worker (a script on its own thread) that runs the speech denoiser, so the number
 * crunching for each chunk never blocks the player. See DenoiseClient.mjs.
 * Message in: {id, samples: Float32Array (16 kHz mono)}; out: {id, clean, ms} or {id, error}.
 */

import {createDenoiseModel, withFallback} from './GtcrnWasm.mjs';
import {denoise, warmUp} from './SpeechDenoiser.mjs';

function load(name) {
  return fetch(new URL(name, import.meta.url)).then((response) => {
    if (!response.ok) throw new Error(`could not load ${name} (HTTP ${response.status})`);
    return response.arrayBuffer();
  });
}

// Loaded and warmed up once, when the worker starts, so the first chunk waits for neither.
// Without the .wasm file (or WebAssembly SIMD) the plain JavaScript network is used: slower, same result.
const ready = Promise.all([load('./gtcrn-dns3.weights'), load('./gtcrn-simd.wasm').catch(() => null)]).then(([weights, wasm]) => {
  const state = {model: createDenoiseModel(weights, wasm), weights};
  withFallback(state, (model) => warmUp(model));
  return state;
});
ready.catch(() => {}); // reported with the first job instead of as an unhandled rejection

self.onmessage = async (event) => {
  const {id, samples} = event.data;
  try {
    const state = await ready;
    const started = performance.now();
    const clean = withFallback(state, (model) => denoise(model, samples));
    self.postMessage({id, clean, ms: performance.now() - started}, [clean.buffer]);
  } catch (e) {
    self.postMessage({id, error: String(e?.message || e)});
  }
};
