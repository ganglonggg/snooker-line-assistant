/* Temporal accuracy and engine transport contract. No screenshot truth/acceptance edits.
 * Optional pre-change src directory prints the same temporal diagnostics for comparison. */
'use strict';
const assert = require('assert'), fs = require('fs'), path = require('path'), vm = require('vm');
const sourceDir = process.argv[2] || path.resolve(__dirname, '../src');
const scope = {};
vm.runInNewContext(fs.readFileSync(path.join(sourceDir, 'tracking.js'), 'utf8'), scope);
const Tracker = scope.Snooker.BallTracker;
function convergence() {
  const t = new Tracker(); let version = -1, planned = null;
  for (let i = 0; i < 100; i++) {
    t.update([[100, 100 + (i < 6 ? 1.2 : 0), 10, 'white']], i * 0.2, () => false);
    if (t.settled(i * 0.2) && t.version !== version) { planned = t.balls()[0].pos.slice(); version = t.version; }
  }
  const estimate = t.balls()[0].pos[1] - 100, planError = planned[1] - 100;
  console.log(`initial 1.2 px bias, then 94 exact samples: estimate ${estimate.toFixed(4)} px, cached plan ${planError.toFixed(4)} px (${(planError * 16).toFixed(2)} mm at 16 mm/px)`);
  if (!process.argv[2]) { assert(Math.abs(planError) < 0.3); assert(Math.abs(estimate) < 0.1); }
  t.update([[105, 105, 10, 'white']], 21, () => true);
  t.update([[110, 110, 10, 'white']], 21.2, () => true);
  assert(!t.settled(21.2));
  if (!process.argv[2]) assert.equal(t.balls()[0].positionSamples, 1);
}
function noise() {
  let seed = 7, sum = 0;
  const rand = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
  for (let run = 0; run < 100; run++) {
    const t = new Tracker();
    for (let i = 0; i < 100; i++) t.update([[100 + 2 * rand() - 1, 100 + 2 * rand() - 1, 10, 'white']], i * 0.2, () => false);
    const p = t.balls()[0].pos; sum += (p[0] - 100) ** 2 + (p[1] - 100) ** 2;
  }
  const rms = Math.sqrt(sum / 200);
  console.log(`100 stationary sequences, 100 samples each, uniform +/-1 px noise: per-axis RMS ${rms.toFixed(4)} px`);
  if (!process.argv[2]) assert(rms < 0.08);
}
convergence(); noise();
if (process.argv[2]) process.exit(0);
// Isolated candidates refine; touching balls, occlusion, and missing native data fall back.
const env = { Snooker: {} };
vm.runInNewContext(fs.readFileSync(path.join(sourceDir, 'analyzer.js'), 'utf8'), env);
const a = Object.create(env.Snooker.SnookerAnalyzer.prototype);
let calls = 0, result, covered = false, failed = false;
a.geometry = { playingArea: () => [], ballRadiusPx: () => 10, atPocketMouth: () => false };
a.vision = {
  findBalls: () => [[25, 30, 10, 'blue'], [70, 30, 10, 'red'], [90, 30, 10, 'red']],
  trackingOccluderMask: () => () => covered,
  refineBallCentre: (_, x, y) => { calls++; return failed ? null : [x + 1, y + 1]; },
  isClothAt: () => false,
};
a.tracker = { tracks: new Map(), update: dets => { result = dets; } };
const frame = { cols: 100, rows: 100 }, full = { cols: 200, rows: 200 };
a._detect(frame, 0, full); assert.equal(calls, 1); assert.equal(result[0][0], 25.25); assert.equal(result[1][0], 70);
a._detect(frame, 1); assert.equal(calls, 1); assert.equal(result[0][0], 25);
covered = true; a._detect(frame, 2, full); assert.equal(calls, 1); assert.equal(result[0][0], 25);
covered = false; failed = true; a._detect(frame, 3, full); assert.equal(calls, 2); assert.equal(result[0][0], 25);
console.log('PASS: touching/occluded/missing-native/failed-fit fallbacks and coordinate fusion');
const cv = require('../lib/opencv.js');
cv.onRuntimeInitialized = async () => {
  delete cv.then;
  let listener, observed, reply;
  const parent = { postMessage: m => { reply = m.msg; } };
  const window = { parent, addEventListener: (_, cb) => { listener = cb; } };
  class Analyzer {
    process(frame, now, full) { observed = { w: frame.cols, h: frame.rows, fw: full.cols, fh: full.rows, same: frame === full, now, pixel: Array.from(full.data.slice(0, 3)) }; }
    snapshot() { return {}; }
  }
  vm.runInNewContext(fs.readFileSync(path.join(sourceDir, 'engine.js'), 'utf8'), { cv, self: { cv }, window, performance, Uint8Array, Snooker: { SnookerAnalyzer: Analyzer } });
  await Promise.resolve();
  for (const [w, h] of [[1920, 1080], [1280, 720]]) {
    const buf = new ArrayBuffer(w * h * 4); const data = new Uint8Array(buf); data.set([10, 20, 30, 255]);
    listener({ source: parent, data: { channel: 'snooker-in', msg: { type: 'frame', w, h, buf, analysisWidth: 1280, t: 123 } } });
    assert.equal(reply.type, 'state'); assert.equal(reply.w, 1280); assert.equal(reply.h, 720);
    assert.deepEqual(observed, { w: 1280, h: 720, fw: w, fh: h, same: w === 1280, now: 123, pixel: [10, 20, 30] });
  }
  console.log('PASS: temporal convergence, motion reset, native/small RGB engine contract');
};
