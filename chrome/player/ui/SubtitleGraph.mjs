import {computeSpeechDensity, densityToSvgPath} from '../utils/SubtitleDensity.mjs';
import {Utils} from '../utils/Utils.mjs';
import {DOMElements} from './DOMElements.mjs';

// Graph height in px. The SVG viewBox uses the same pixel size, so the path maps 1:1.
const GRAPH_HEIGHT = 36;
// One density bucket per this many px of progress bar width.
const PX_PER_BUCKET = 4;
const MIN_BUCKETS = 40;
const MAX_BUCKETS = 300;
// At most one redraw per this many ms (trailing), because live AI tracks append cues often.
const REDRAW_INTERVAL_MS = 500;

/**
 * "Most replayed"-style graph above the seek bar. Height = speech density
 * computed from the text of every loaded subtitle track.
 * Shown/hidden on hover purely by CSS (see .subtitle_graph in fluidplayer.css);
 * this class only draws the path and hides the SVG when there is nothing to draw.
 */
export class SubtitleGraph {
  constructor(client) {
    this.client = client;
    this.redrawTimeout = null;
    this.lastRedrawTime = 0;
  }

  setupUI() {
    this.svg = DOMElements.subtitleGraph;
    this.path = this.svg.querySelector('path');
    this.hide();

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => this.scheduleRedraw());
      this.resizeObserver.observe(DOMElements.progressContainer);
    }
  }

  reset() {
    this.hide();
    this.scheduleRedraw();
  }

  /**
   * Requests a redraw. Calls are coalesced: at most one redraw runs per
   * REDRAW_INTERVAL_MS, and the last request in a burst always gets one
   * (it reads the latest tracks when it runs).
   */
  scheduleRedraw() {
    if (this.redrawTimeout !== null) return;
    const wait = Math.max(0, this.lastRedrawTime + REDRAW_INTERVAL_MS - performance.now());
    this.redrawTimeout = setTimeout(() => {
      this.redrawTimeout = null;
      this.redraw();
    }, wait);
  }

  redraw() {
    this.lastRedrawTime = performance.now();
    if (!this.svg) return;

    const tracks = this.client.interfaceController?.subtitlesManager?.tracks || [];
    const duration = this.client.duration;
    const width = Math.round(DOMElements.progressContainer.clientWidth);

    if (!this.client.options.showSubtitleGraph || !tracks.length ||
        !Number.isFinite(duration) || duration <= 0 || width <= 0) {
      this.hide();
      return;
    }

    const bucketCount = Utils.clamp(Math.round(width / PX_PER_BUCKET), MIN_BUCKETS, MAX_BUCKETS);
    const values = computeSpeechDensity(tracks, duration, {bucketCount});
    if (!values.some((v) => v > 0)) {
      this.hide();
      return;
    }

    const d = densityToSvgPath(values, width, GRAPH_HEIGHT);
    if (!d) {
      this.hide();
      return;
    }

    this.svg.setAttribute('width', width);
    this.svg.setAttribute('height', GRAPH_HEIGHT);
    this.svg.setAttribute('viewBox', `0 0 ${width} ${GRAPH_HEIGHT}`);
    this.path.setAttribute('d', d);
    this.svg.style.display = '';
  }

  hide() {
    if (!this.svg) return;
    this.svg.style.display = 'none';
    this.path.setAttribute('d', '');
  }
}
