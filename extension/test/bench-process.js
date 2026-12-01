/* Whole analyzer timing, including view recognition and detection. Optional source directory
 * permits comparison against a saved pre-change JS snapshot without altering the worktree. */
'use strict';
const fs = require('fs'), path = require('path'), zlib = require('zlib');
const root = path.resolve(__dirname, '../..');
const src = fs.readFileSync(path.join(__dirname, 'run-tests.js'), 'utf8');
const readPNG = eval('(' + src.slice(src.indexOf('function readPNG'), src.indexOf('// ---- OpenCV.js')) + ')');
const cv = require('../lib/opencv.js');
cv.onRuntimeInitialized = () => {
  delete cv.then; globalThis.cv = cv;
  for (const f of ['vision', 'geometry', 'tracking', 'analyzer']) require(path.resolve(process.argv[2] || path.join(__dirname, '../src'), f + '.js'));
  for (const file of Object.keys(require('./accuracy.js').CASES)) {
    const p = readPNG(path.join(root, file));
    const raw = cv.matFromArray(p.height, p.width, cv.CV_8UC3, p.data), full = new cv.Mat(), frame = new cv.Mat();
    const k = Math.min(1, 1920 / p.width), s = Math.min(1, 1280 / p.width);
    cv.resize(raw, full, new cv.Size(Math.round(p.width * k), Math.round(p.height * k)), 0, 0, cv.INTER_AREA);
    cv.resize(raw, frame, new cv.Size(Math.round(p.width * s), Math.round(p.height * s)), 0, 0, cv.INTER_AREA);
    const a = new Snooker.SnookerAnalyzer();
    for (let i = 0; i < 15; i++) a.process(frame, i, full);
    const times = [], detect = [], engine = [];
    const rgba = new cv.Mat();
    cv.cvtColor(process.argv[3] === 'legacy' ? frame : full, rgba, cv.COLOR_RGB2RGBA);
    const pixels = Uint8Array.from(rgba.data);
    const original = a._detect.bind(a);
    a._detect = (...args) => { const t = performance.now(); const r = original(...args); detect.push(performance.now() - t); return r; };
    for (let i = 15; i < 40; i++) {
      const start = performance.now();
      const input = new cv.Mat(rgba.rows, rgba.cols, cv.CV_8UC4), rgb = new cv.Mat(), small = new cv.Mat();
      input.data.set(pixels); cv.cvtColor(input, rgb, cv.COLOR_RGBA2RGB);
      let detection = rgb;
      if (rgb.cols > 1280) { cv.resize(rgb, small, new cv.Size(1280, Math.round(rgb.rows * 1280 / rgb.cols)), 0, 0, cv.INTER_AREA); detection = small; }
      const t = performance.now(); a.process(detection, i, rgb); times.push(performance.now() - t);
      input.delete(); rgb.delete(); small.delete(); engine.push(performance.now() - start);
    }
    rgba.delete();
    const avg = x => (x.reduce((s, v) => s + v, 0) / x.length).toFixed(2);
    console.log(`${file}: process ${avg(times)} ms, _detect ${avg(detect)} ms, engine CPU ${avg(engine)} ms (${times.length} frames)`);
    a.lock.reset(); a.vision._setOwnMask(null); raw.delete(); full.delete(); frame.delete();
  }
};
