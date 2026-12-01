/*
 * Position accuracy, measured against the table's spots.
 *
 * A colour ball sitting on a spot is at a position known to the millimetre, so screenshots with
 * several balls on spots are real ground truth. Whether "the white can reach the ghost ball in a
 * straight line" depends on where balls are RELATIVE to each other, so the main figure is the
 * error left after removing the offset common to all spotted balls in the picture (a shift of
 * the whole table moves every ball alike and changes no decision).
 *
 * "across" is across the table's width (left-right in the broadcast view, well resolved);
 * "along" is down its length (squeezed by the camera angle: one pixel is many millimetres).
 *
 * Usage (from the project folder):  node extension/test/accuracy.js
 * The analyzer is fed the picture scaled to each analysis width, and also the native-resolution
 * picture as process()'s third argument, as the overlay does.
 */
'use strict';
const fs = require('fs'), path = require('path'), zlib = require('zlib');
const PROJECT = path.resolve(__dirname, '..', '..'), EXT = path.resolve(__dirname, '..');
const testSrc = fs.readFileSync(path.join(__dirname, 'run-tests.js'), 'utf8');
const readPNG = eval('(' + testSrc.slice(testSrc.indexOf('function readPNG'), testSrc.indexOf('// ---- OpenCV.js')) + ')');

const SPOTS = { yellow: [889 - 292, 737], brown: [889, 737], green: [889 + 292, 737],
                blue: [889, 1784.5], pink: [889, 2676.75], black: [889, 3245] };
// image -> {ball colour: [the spot it sits on, approximate pixel position at native size]}
const CASES = {
  '梯形桌面截屏.png': { yellow: ['yellow', [1037, 233]], brown: ['brown', [1224, 233]], green: ['green', [1412, 233]], blue: ['blue', [1222, 513]] },
  'test_data/直播实测_主视角_球员遮挡.png': { pink: ['brown', [519, 356]], green: ['green', [586, 356]], blue: ['blue', [521, 434]],
                                         brown: ['pink', [519, 512]], black: ['black', [520, 569]] },
  'test_data/直播实测_绿色背景墙.png': { yellow: ['yellow', [659, 376]], brown: ['brown', [771, 377]], green: ['green', [885, 377]],
                                       blue: ['blue', [772, 491]], black: ['black', [773, 677]] },
};
const WIDTHS = [1920, 1280];   // analysis widths to try (skipped when the picture is smaller)

function measure(S, cv, image, spots, width, frames = 40) {
  const p = readPNG(path.join(PROJECT, image));
  const full = cv.matFromArray(p.height, p.width, cv.CV_8UC3, p.data);
  const k = Math.min(1, width / p.width);
  const m = new cv.Mat();
  if (k < 1) cv.resize(full, m, new cv.Size(Math.round(p.width * k), Math.round(p.height * k)), 0, 0, cv.INTER_AREA);
  else full.copyTo(m);
  const a = new S.SnookerAnalyzer();
  for (let i = 0; i < frames; i++) a.process(m, i * 0.1, full);
  const g = a.geometry;
  const errs = [];
  for (const [colour, [spot, px]] of Object.entries(spots)) {
    let best = null;
    for (const t of a.tracker.balls()) {
      const d = Math.hypot(t.pos[0] - px[0] * k, t.pos[1] - px[1] * k);
      if (d < 2 * t.r && (!best || d < best[0])) best = [d, t];
    }
    if (!best) continue;
    const td = g.ballToTopDown(best[1].pos);
    errs.push({ colour, e: [td[0] / g.scale - g.RAIL - SPOTS[spot][0], td[1] / g.scale - g.RAIL - SPOTS[spot][1]] });
  }
  m.delete(); full.delete();
  if (errs.length < 2) return null;
  const mean = [0, 1].map(i => errs.reduce((s, r) => s + r.e[i], 0) / errs.length);
  const rel = errs.map(r => [r.e[0] - mean[0], r.e[1] - mean[1]]);
  const rms = i => Math.sqrt(rel.reduce((s, r) => s + r[i] * r[i], 0) / rel.length);
  let worstPair = 0;   // largest error in the vector between any two spotted balls
  for (let i = 0; i < errs.length; i++) for (let j = i + 1; j < errs.length; j++)
    worstPair = Math.max(worstPair, Math.hypot(errs[i].e[0] - errs[j].e[0], errs[i].e[1] - errs[j].e[1]));
  return { n: errs.length, of: Object.keys(spots).length, offset: mean, across: rms(0), along: rms(1), worstPair,
           width: Math.round(p.width * k) };
}

function run(S, cv, log = console.log) {
  const rows = [];
  for (const [image, spots] of Object.entries(CASES)) {
    const seen = new Set();
    for (const w of WIDTHS) {
      const r = measure(S, cv, image, spots, w);
      if (!r || seen.has(r.width)) continue;
      seen.add(r.width);
      rows.push(Object.assign({ image }, r));
      log(`${image} @${r.width}px  ${r.n}/${r.of} spotted balls  relative error: across ${r.across.toFixed(1)} mm, along ${r.along.toFixed(1)} mm, worst pair ${r.worstPair.toFixed(1)} mm` +
          `   (common offset ${r.offset.map(v => v.toFixed(0)).join(', ')} mm)`);
    }
  }
  const avg = f => rows.reduce((s, r) => s + f(r), 0) / rows.length;
  log(`\nMEAN  across ${avg(r => r.across).toFixed(1)} mm   along ${avg(r => r.along).toFixed(1)} mm   worst pair ${avg(r => r.worstPair).toFixed(1)} mm   (largest worst pair ${Math.max(...rows.map(r => r.worstPair)).toFixed(1)} mm)`);
  return rows;
}

if (require.main === module) {
  const cv = require(path.join(EXT, 'lib', 'opencv.js'));
  cv.onRuntimeInitialized = () => {
    delete cv.then;
    globalThis.cv = cv;
    for (const f of ['vision.js', 'geometry.js', 'tracking.js', 'analyzer.js']) require(path.join(EXT, 'src', f));
    run(globalThis.Snooker, cv);
  };
}
module.exports = { run, measure, CASES, SPOTS };
