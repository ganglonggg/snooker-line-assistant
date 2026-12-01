/*
 * Stage timings for SnookerVision.findBalls. Wraps methods; does not edit src/.
 *
 * Usage (from the project folder):  node extension/test/bench-detect.js
 */
'use strict';
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

const PROJECT = path.resolve(__dirname, '..', '..');
const EXT = path.resolve(__dirname, '..');
const RUNS = 25;

function readPNG(file) {
  const buf = fs.readFileSync(file);
  let pos = 8, width, height, bitDepth, colorType, interlace;
  const idat = [];
  while (pos < buf.length) {
    const len = buf.readUInt32BE(pos), type = buf.toString('ascii', pos + 4, pos + 8);
    const data = buf.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0); height = data.readUInt32BE(4);
      bitDepth = data[8]; colorType = data[9]; interlace = data[12];
    } else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') break;
    pos += 12 + len;
  }
  if (bitDepth !== 8 || (colorType !== 2 && colorType !== 6) || interlace) throw new Error(`unsupported PNG: ${file}`);
  const bpp = colorType === 6 ? 4 : 3, stride = width * bpp;
  const raw = zlib.inflateSync(Buffer.concat(idat));
  const out = new Uint8Array(width * height * 3);
  const prev = new Uint8Array(stride), cur = new Uint8Array(stride);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    const line = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    for (let i = 0; i < stride; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0, b = prev[i], c = i >= bpp ? prev[i - bpp] : 0;
      let v = line[i];
      if (filter === 1) v += a;
      else if (filter === 2) v += b;
      else if (filter === 3) v += (a + b) >> 1;
      else if (filter === 4) { const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c); v += pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
      cur[i] = v & 255;
    }
    for (let x = 0; x < width; x++) for (let k = 0; k < 3; k++) out[(y * width + x) * 3 + k] = cur[x * bpp + k];
    prev.set(cur);
  }
  return { width, height, data: out };
}

function loadCV() {
  const cv = require(path.join(EXT, 'lib', 'opencv.js'));
  return new Promise(resolve => {
    if (cv.Mat) { delete cv.then; resolve(cv); return; }
    cv.onRuntimeInitialized = () => { delete cv.then; resolve(cv); };
  });
}

const STAGES = ['detectBalls', 'detectCueBall', 'refineCircle', 'classifyBalls', 'ballColorFeatures', 'findGreenBall', 'occluderMask', 'isClothAt'];

function installTimers(vision) {
  const stats = {};
  for (const name of ['findBalls', ...STAGES]) stats[name] = { inclusive: 0, exclusive: 0, calls: 0 };
  const stack = [];
  const wrap = (name) => {
    const orig = vision[name].bind(vision);
    vision[name] = function (...args) {
      const parent = stack[stack.length - 1];
      const frame = { name, t0: performance.now(), child: 0 };
      stack.push(frame);
      try {
        return orig(...args);
      } finally {
        const dt = performance.now() - frame.t0;
        stack.pop();
        const s = stats[name];
        s.inclusive += dt;
        s.exclusive += dt - frame.child;
        s.calls += 1;
        if (parent) parent.child += dt;
      }
    };
  };
  wrap('findBalls');
  for (const name of STAGES) wrap(name);
  return {
    stats,
    reset() { for (const s of Object.values(stats)) { s.inclusive = 0; s.exclusive = 0; s.calls = 0; } },
  };
}

function settle(analyzer, frame) {
  let t = 0;
  for (let i = 0; i < Math.trunc(2.0 * 20); i++) { analyzer.process(frame, t); t += 0.05; }
  return analyzer.state;
}

function benchOne(cv, S, rel) {
  const png = readPNG(path.join(PROJECT, rel));
  const src = cv.matFromArray(png.height, png.width, cv.CV_8UC3, png.data);
  const w = 1280, h = Math.max(1, Math.round(png.height * (1280 / png.width)));
  const frame = new cv.Mat();
  cv.resize(src, frame, new cv.Size(w, h), 0, 0, png.width > w ? cv.INTER_AREA : cv.INTER_LINEAR);
  src.delete();

  const a = new S.SnookerAnalyzer();
  const state = settle(a, frame);
  if (!a.lock.locked || !a.lock.mask) {
    frame.delete();
    return { rel, src: `${png.width}x${png.height}`, frame: `${w}x${h}`, state, error: 'table not locked' };
  }

  const vision = a.vision;
  const timers = installTimers(vision);
  const geo = a.geometry;
  const call = () => {
    vision.tableMask = a.lock.mask;
    return vision.findBalls(frame, geo.playingArea(), (x, y) => geo.ballRadiusPx(x, y), (x, y) => geo.atPocketMouth(x, y));
  };

  call(); // JIT / cache warmup, not counted
  timers.reset();
  let balls = 0;
  const walls = [];
  for (let i = 0; i < RUNS; i++) {
    const t0 = performance.now();
    const dets = call();
    walls.push(performance.now() - t0);
    balls = dets.length;
  }
  frame.delete();

  const total = timers.stats.findBalls.inclusive / RUNS;
  const rows = [];
  const self = timers.stats.findBalls.exclusive / RUNS;
  rows.push({ stage: 'findBalls 自身（亮度/缩放/收尾，不含下列方法）', ms: self, calls: timers.stats.findBalls.calls / RUNS });
  for (const name of STAGES) {
    const s = timers.stats[name];
    rows.push({ stage: name, ms: s.exclusive / RUNS, inclusive: s.inclusive / RUNS, calls: s.calls / RUNS });
  }
  const sum = rows.reduce((a, r) => a + r.ms, 0);
  return {
    rel, src: `${png.width}x${png.height}`, frame: `${w}x${h}`, state,
    balls, runs: RUNS,
    wall: walls.reduce((a, b) => a + b, 0) / RUNS,
    findBalls: total,
    sumExclusive: sum,
    rows: rows.map(r => ({ ...r, pct: total ? 100 * r.ms / total : 0 })),
  };
}

function printReport(rep) {
  console.log(`\n=== ${rep.rel} ===`);
  console.log(`源图 ${rep.src} → ${rep.frame}  state=${rep.state}  检出球=${rep.balls}  次数=${rep.runs}`);
  if (rep.error) { console.log(rep.error); return; }
  console.log(`findBalls 墙钟平均 ${rep.findBalls.toFixed(1)} ms（外层调用 ${rep.wall.toFixed(1)} ms）`);
  console.log('阶段'.padEnd(42) + '排他ms'.padStart(10) + '占比'.padStart(8) + '次/帧'.padStart(8) + '含内层ms'.padStart(10));
  for (const r of rep.rows) {
    const inc = r.inclusive != null && Math.abs(r.inclusive - r.ms) > 0.05 ? r.inclusive.toFixed(1) : '';
    console.log(
      r.stage.padEnd(42) +
      r.ms.toFixed(1).padStart(10) +
      (r.pct.toFixed(1) + '%').padStart(8) +
      r.calls.toFixed(1).padStart(8) +
      String(inc).padStart(10)
    );
  }
  console.log('排他合计'.padEnd(42) + rep.sumExclusive.toFixed(1).padStart(10));
}

(async () => {
  const cv = await loadCV();
  globalThis.cv = cv;
  for (const f of ['vision.js', 'geometry.js', 'tracking.js', 'analyzer.js']) require(path.join(EXT, 'src', f));
  const S = globalThis.Snooker;
  const images = ['梯形桌面截屏.png', 'test_data/直播实测_主视角_球员遮挡.png'];
  for (const rel of images) printReport(benchOne(cv, S, rel));
})().catch(err => { console.error(err); process.exit(1); });
