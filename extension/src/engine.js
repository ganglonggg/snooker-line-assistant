/*
 * Engine side of the overlay: receives video frames from the content script (postMessage
 * with a transferred RGBA buffer), runs the analyzer, and posts back a plain-data snapshot.
 *
 * Messages in  (from the parent page's content script):
 *   {type: 'frame', w, h, buf, analysisWidth, t}   RGBA pixels of one video frame, t in seconds
 *   {type: 'select', x, y}          Alt+click in frame pixels
 *   {type: 'clear' | 'reset' | 'orientation'}
 * Messages out: {type: 'ready'} | {type: 'state', snap, w, h, ms, selected?} | {type: 'error', error}
 */
(function () {
  'use strict';
  const IN = 'snooker-in', OUT = 'snooker-out';
  let analyzer = null, frameW = 0, frameH = 0, lastMs = null;

  function post(msg) { window.parent.postMessage({ channel: OUT, msg }, '*'); }

  function cvReady() {
    return new Promise(resolve => {
      // The module object is a thenable that never settles cleanly; wait for the runtime instead
      if (self.cv && self.cv.Mat) { delete self.cv.then; resolve(); return; }
      self.cv.onRuntimeInitialized = () => { delete self.cv.then; resolve(); };
    });
  }

  function state(extra = {}) {
    post(Object.assign({ type: 'state', snap: analyzer.snapshot(), w: frameW, h: frameH, ms: lastMs }, extra));
  }

  function handle(m) {
    switch (m.type) {
      case 'frame': {
        const t0 = performance.now();
        const rgba = new cv.Mat(m.h, m.w, cv.CV_8UC4);
        rgba.data.set(new Uint8Array(m.buf));
        const full = new cv.Mat(), small = new cv.Mat();
        try {
          cv.cvtColor(rgba, full, cv.COLOR_RGBA2RGB);
          const width = Math.min(m.w, m.analysisWidth || 1280, 1280);
          let frame = full;
          if (width < m.w) {
            cv.resize(full, small, new cv.Size(width, Math.round(m.h * width / m.w)), 0, 0, cv.INTER_AREA);
            frame = small;
          }
          analyzer.process(frame, m.t, full);
          frameW = frame.cols; frameH = frame.rows;
        } finally {
          rgba.delete(); small.delete(); full.delete();
        }
        lastMs = performance.now() - t0;
        state();
        break;
      }
      case 'select': {
        const t = analyzer.selectTarget([m.x, m.y]);
        state({ selected: t ? t.colour : null });
        break;
      }
      case 'clear': analyzer.clearTarget(); state(); break;
      case 'reset': analyzer.reset(); state(); break;
      case 'orientation': analyzer.toggleOrientation(); state(); break;
    }
  }

  cvReady().then(() => {
    analyzer = new Snooker.SnookerAnalyzer();
    window.addEventListener('message', e => {
      if (e.source !== window.parent) return;
      const d = e.data;
      if (!d || d.channel !== IN || !d.msg) return;
      try {
        handle(d.msg);
      } catch (err) {
        post({ type: 'error', error: String(err && err.message || err) });
      }
    });
    post({ type: 'ready' });
  });
})();
