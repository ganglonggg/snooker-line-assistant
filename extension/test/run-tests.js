/*
 * Tests for the extension's recognition code (src/*.js) in Node, on the same screenshots and
 * ground truth as the Python version's test_stream.py, so both implementations are held to
 * the same expectations.
 *
 * Usage (from the project folder):  node extension/test/run-tests.js
 */
'use strict';
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

const PROJECT = path.resolve(__dirname, '..', '..');
const EXT = path.resolve(__dirname, '..');

// ---- tiny PNG reader (8-bit RGB/RGBA, non-interlaced: what screenshots are) ------------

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

// ---- OpenCV.js + extension code ---------------------------------------------------------

function loadCV() {
  const cv = require(path.join(EXT, 'lib', 'opencv.js'));
  return new Promise(resolve => {
    // The module object is a thenable that never settles cleanly; wait for the runtime instead
    if (cv.Mat) { delete cv.then; resolve(cv); return; }
    cv.onRuntimeInitialized = () => { delete cv.then; resolve(cv); };
  });
}

const failures = [];
function check(name, ok, detail = '') {
  console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name}${detail ? `  (${detail})` : ''}`);
  if (!ok) failures.push(name);
}

(async () => {
  const cv = await loadCV();
  globalThis.cv = cv;
  for (const f of ['vision.js', 'geometry.js', 'tracking.js', 'analyzer.js']) require(path.join(EXT, 'src', f));
  const S = globalThis.Snooker;

  const imread = rel => { const p = readPNG(path.join(PROJECT, rel)); return cv.matFromArray(p.height, p.width, cv.CV_8UC3, p.data); };
  const resized = (m, w, h, interp = cv.INTER_LINEAR) => { const o = new cv.Mat(); cv.resize(m, o, new cv.Size(w, h), 0, 0, interp); return o; };
  const gt = JSON.parse(fs.readFileSync(path.join(PROJECT, 'test_data', 'ground_truth.json'), 'utf8')).images;

  // ---------------- simulated stream --------------------------------------------------
  function removeBall(img, x, y, r) {
    const mask = cv.Mat.zeros(img.rows, img.cols, cv.CV_8UC1);
    cv.circle(mask, new cv.Point(Math.trunc(x), Math.trunc(y + r * 0.3)), Math.trunc(r * 1.7), new cv.Scalar(255), -1);
    const out = new cv.Mat();
    cv.inpaint(img, mask, out, 7, cv.INPAINT_TELEA);
    mask.delete();
    return out;
  }
  function moveBall(img, x, y, r, nx, ny) {
    const k = Math.trunc(r * 1.3);
    const patch = img.roi(new cv.Rect(Math.trunc(x) - k, Math.trunc(y) - k, 2 * k, 2 * k)).clone();
    const out = removeBall(img, x, y, r);
    const disc = cv.Mat.zeros(2 * k, 2 * k, cv.CV_8UC1);
    cv.circle(disc, new cv.Point(k, k), Math.trunc(r * 1.05), new cv.Scalar(255), -1);
    const region = out.roi(new cv.Rect(Math.trunc(nx) - k, Math.trunc(ny) - k, 2 * k, 2 * k));
    patch.copyTo(region, disc);
    region.delete(); patch.delete(); disc.delete();
    return out;
  }

  function streamTest() {
    console.log('Simulated stream (main view: 梯形桌面截屏.png)');
    const main = imread('梯形桌面截屏.png');
    const h = main.rows, w = main.cols, S112 = 1.12;
    const blue = [1091 * S112, 458 * S112];
    const crop = main.roi(new cv.Rect(Math.trunc(w * 0.35), Math.trunc(h * 0.55), Math.trunc(w * 0.8) - Math.trunc(w * 0.35), h - Math.trunc(h * 0.55)));
    const closeup = resized(crop, w, h); crop.delete();
    const overhead0 = imread('斯诺克.png'), overhead = resized(overhead0, w, h); overhead0.delete();
    const page0 = imread('huya.png'), page = resized(page0, w, h); page0.delete();

    const a = new S.SnookerAnalyzer();
    let t = 0;
    const play = (frame, seconds) => { for (let i = 0; i < Math.trunc(seconds * 20); i++) { a.process(frame, t); t += 0.05; } return a; };

    play(main, 0.2);
    check('not drawing before the table is learned', a.state === 'locking', a.state);
    play(main, 1.5);
    check('table learned and balls settled', a.state === 'settled', a.state);
    check('19 balls tracked', a.tracker.balls().length === 19, String(a.tracker.balls().length));
    const cue = a.cueBall;
    check('cue ball found', !!cue && Math.hypot(cue.pos[0] - 1113 * S112, cue.pos[1] - 889 * S112) < 15);
    const sel = a.selectTarget([blue[0] - 10, blue[1] + 8]);
    check('click selects the blue', !!sel && sel.colour === 'blue', sel ? sel.colour : 'none');
    play(main, 0.1);
    check('blue shot is blocked', !!a.plan && a.plan.blocked, a.plan ? `${a.plan.blockers.length} blockers` : 'no plan');

    for (const [name, frame] of [['player close-up / part of table', closeup], ['overhead camera', overhead], ['non-table frame', page]]) {
      play(frame, 0.6);
      check(`cut to ${name}: lines hidden`, a.state === 'other_view' && !a.plan, a.state);
    }
    play(main, 0.1);
    check('cut back: main view recognised immediately', a.state === 'settled', a.state);
    check('cut back: blue still selected and plan shown', !!a.target && a.target.colour === 'blue' && !!a.plan);

    // Moving player, hand and cue crossing the red cluster, sampled every 0.1 s.
    {
      const b = new S.SnookerAnalyzer();
      let tb = 0;
      for (let i = 0; i < 20; i++, tb += 0.1) b.process(main, tb);
      b.selectTarget(blue);
      check('selection immediately produces a plan', !!b.snapshot().plan);
      const states = [], counts = [], plans = [];
      for (let i = 0; i < 36; i++, tb += 0.1) {
        const f = main.clone();
        // Enter from the right, pause, then leave; the hand and cue move with the body.
        const progress = i < 12 ? (i + 1) / 12 : i < 22 ? 1 : Math.max(0, 1 - (i - 21) / 14);
        const x = Math.round(w - progress * 900);
        cv.rectangle(f, new cv.Point(x, 760), new cv.Point(x + 380, 1100), new cv.Scalar(35, 32, 38), -1);
        cv.ellipse(f, new cv.Point(x - 25, 850), new cv.Size(70, 32), 15, 0, 360, new cv.Scalar(190, 135, 105), -1);
        cv.line(f, new cv.Point(x - 250, 750), new cv.Point(x + 60, 870), new cv.Scalar(220, 200, 164), 7);
        b.process(f, tb); f.delete();
        states.push(b.state); counts.push(b.tracker.balls().length); plans.push(!!b.plan);
      }
      for (let i = 0; i < 10; i++, tb += 0.1) b.process(main, tb);
      check('moving player: always settled', states.every(s => s === 'settled'), states.join(','));
      check('moving player: plan always present', plans.every(Boolean), `${plans.filter(Boolean).length}/${plans.length}`);
      check('moving player: balls retained', counts.every(n => n === 19), counts.join(','));
      check('moving player: no ghost balls afterwards', b.tracker.balls().length === 19, String(b.tracker.balls().length));
      const movingStates = [];
      let lastFrame = null;
      for (let i = 1; i <= 5; i++) {
        const f = moveBall(main, blue[0], blue[1], 18.5, blue[0] + i * 40, blue[1] - i * 25);
        cv.rectangle(f, new cv.Point(w - 900, 760), new cv.Point(w - 520, 1100), new cv.Scalar(35, 32, 38), -1);
        cv.ellipse(f, new cv.Point(w - 925, 850), new cv.Size(70, 32), 15, 0, 360, new cv.Scalar(190, 135, 105), -1);
        cv.line(f, new cv.Point(w - 1150, 750), new cv.Point(w - 840, 870), new cv.Scalar(220, 200, 164), 7);
        for (let j = 0; j < 2; j++, tb += 0.1) { b.process(f, tb); movingStates.push(b.state); }
        if (lastFrame) lastFrame.delete();
        lastFrame = f;
      }
      check('ball rolls while player is present: lines hidden', movingStates.includes('moving') && !b.plan, movingStates.join(','));
      const stoppedAt = tb;
      while (tb - stoppedAt <= 1.0 && b.state !== 'settled') { b.process(lastFrame, tb); tb += 0.1; }
      check('ball settles within 1.0 s of stopping', b.state === 'settled' && tb - stoppedAt <= 1.00001, `${(tb - stoppedAt).toFixed(1)} s`);
      lastFrame.delete();
    }

    const covered = main.clone();
    cv.rectangle(covered, new cv.Point(Math.trunc(1060 * S112), Math.trunc(700 * S112)), new cv.Point(Math.trunc(1320 * S112), Math.trunc(830 * S112)), new cv.Scalar(30, 30, 30), -1);
    play(covered, 1.0);
    check('player covering reds: still settled', a.state === 'settled', a.state);
    check('covered reds remembered', a.tracker.balls().length === 19, String(a.tracker.balls().length));
    check('covered reds still block the shot', !!a.plan && a.plan.blocked);
    play(main, 0.5);

    const r = a.target.r;
    let moved = null;
    const states = [];
    for (let i = 1; i <= 5; i++) {
      const frame = moveBall(main, blue[0], blue[1], r, blue[0] + 40 * i, blue[1] - 25 * i);
      play(frame, 0.2);
      states.push(a.state);
      if (moved) moved.delete();
      moved = frame;
    }
    check('while the blue rolls: lines hidden', states.includes('moving') && !a.plan, states.join(','));
    check('blue moved away: selection cleared', a.target === null);
    play(moved, 1.0);
    check('balls settle again', a.state === 'settled', a.state);

    // The cue ball comes to rest touching a red, then rolls away: the marker must follow the white
    {
      const b2 = new S.SnookerAnalyzer();
      let t2 = 0;
      const play2 = (frame, seconds) => { for (let i = 0; i < Math.trunc(seconds * 20); i++) { b2.process(frame, t2); t2 += 0.05; } };
      const cue0 = [1113 * S112, 889 * S112], red = [1227 * S112, 972 * S112], rr = 18.5;
      const dv = [cue0[0] - red[0], cue0[1] - red[1]], dl = Math.hypot(...dv);
      const touching = [red[0] + dv[0] / dl * 2 * rr, red[1] + dv[1] / dl * 2 * rr];
      let f = moveBall(main, cue0[0], cue0[1], rr, touching[0], touching[1]);
      play2(f, 2.0); f.delete();
      let c = b2.cueBall;
      check('cue ball resting against a red: found', !!c && Math.hypot(c.pos[0] - touching[0], c.pos[1] - touching[1]) < 12,
            c ? `at ${c.pos.map(Math.round)}` : 'none');
      for (const i of [1, 2, 3]) {
        const q = [touching[0] + (cue0[0] - touching[0]) * i / 4, touching[1] + (cue0[1] - touching[1]) * i / 4];
        f = moveBall(main, cue0[0], cue0[1], rr, q[0], q[1]); play2(f, 0.2); f.delete();
      }
      play2(main, 1.5);
      c = b2.cueBall;
      check('cue ball rolls away from the red: marker follows the white', !!c && Math.hypot(c.pos[0] - cue0[0], c.pos[1] - cue0[1]) < 12,
            c ? `at ${c.pos.map(Math.round)}` : 'none');
      const nearRed = b2.tracker.balls().filter(t => Math.hypot(t.pos[0] - red[0], t.pos[1] - red[1]) < 12);
      check('the red it touched is still a red', nearRed.length === 1 && nearRed[0].colour === 'red', nearRed.map(t => t.colour).join(','));
    }

    const pink = [549 * S112, 898 * S112];
    const potted = removeBall(moved, pink[0], pink[1], r * 1.1);
    play(potted, 1.0);
    const colours = a.tracker.balls().map(b => b.colour);
    check('potted pink forgotten', !colours.includes('pink') && colours.length === 18, `${colours.length} balls`);
    for (const m of [main, closeup, overhead, page, covered, moved, potted]) m.delete();
  }

  // Real-image regressions: bridge hand at the cue, and a target moved under cover.
  function occlusionTest() {
    console.log('Occlusion evidence (real-image simulations)');
    const main = imread('梯形桌面截屏.png');
    const blue = [1091 * 1.12, 458 * 1.12];
    const warm = () => {
      const a = new S.SnookerAnalyzer();
      for (let i = 0; i < 12; i++) a.process(main, i * 0.25);
      a.selectTarget(blue);
      return a;
    };
    const a = warm(), cue = a.cueBall, [cx, cy] = cue.pos, r = cue.r;
    const bridge = f => {
      cv.rectangle(f, new cv.Point(cx + 65, cy + 35), new cv.Point(cx + 260, cy + 150), new cv.Scalar(35, 32, 38), -1);
      cv.ellipse(f, new cv.Point(cx, cy + 60), new cv.Size(90, 34), 0, 0, 360, new cv.Scalar(190, 135, 105), -1);
      cv.line(f, new cv.Point(cx + 180, cy + 85), new cv.Point(cx + 24, cy + 3), new cv.Scalar(220, 200, 164), 7);
      return f;
    };
    const ready = bridge(main.clone());
    for (let i = 0; i < 4; i++) a.process(ready, 3 + i * 0.25);
    check('bridge hand and cue beside still white: settled with plan', a.state === 'settled' && !!a.plan);
    // Cold start in this view: a tentative white beside the bridge must remain usable.
    const cold = new S.SnookerAnalyzer();
    for (let i = 0; i < 12; i++) cold.process(ready, i * 0.25);
    check('view learned with bridge hand: cue still found', !!cold.cueBall && Math.hypot(cold.cueBall.pos[0] - cx, cold.cueBall.pos[1] - cy) < r);
    // The same cold start, but the white is struck while its track is still tentative.
    const cold2 = new S.SnookerAnalyzer();
    for (let i = 0; i < 11; i++) cold2.process(ready, i * 0.25);
    const tentative = !!cold2.cueBall && cold2.cueBall.uncertain && cold2.state === 'settled';
    const coldStates = [];
    for (let i = 1; i <= 4; i++) {
      const f = bridge(moveBall(main, cx, cy, r, cx - i * 40, cy));
      cold2.process(f, 2.75 + i * 0.25); coldStates.push(cold2.state); f.delete();
    }
    check('tentative white struck beside bridge hand: judged moving', tentative && coldStates.slice(1).every(s => s === 'moving'), `tentative=${tentative} ${coldStates.join(',')}`);
    ready.delete();
    const states = [], lines = [];
    for (let i = 1; i <= 5; i++) {
      const f = bridge(moveBall(main, cx, cy, r, cx - i * 40, cy));
      if (i === 1) {
        const mask = a.vision.trackingOccluderMask(f, a.geometry.playingArea(), (x, y) => a.geometry.ballRadiusPx(x, y), a.tracker.tracks.values());
        check('struck white fixture: old position is occluded-near but bare cloth', mask(cx, cy) && a.vision.isClothAt(f, cx, cy, r));
      }
      a.process(f, 4 + i * 0.25); states.push(a.state); lines.push(!!a.plan); f.delete();
    }
    check('white struck beside bridge hand: moving at every sampled roll, lines hidden', states.every(s => s === 'moving') && lines.every(p => !p), states.join(','));
    check('white struck beside bridge hand: motion diagnostics retained', !!a.tracker.motionEvent && ['reason', 'x', 'y', 't'].every(k => k in a.tracker.motionEvent));

    const b = warm(), target = b.target, id = target.id, origin = target.pos.slice();
    const cover = f => {
      cv.rectangle(f, new cv.Point(origin[0] - 70, origin[1] - 55), new cv.Point(origin[0] + 170, origin[1] + 70), new cv.Scalar(35, 32, 38), -1);
      return f;
    };
    const hidden = cover(main.clone());
    for (let i = 0; i < 4; i++) b.process(hidden, 3 + i * 0.25);
    check('target covered before shot: selection and plan retained', b.targetId === id && !!b.plan && b.state === 'settled' && !b.target.visible);
    const gone = removeBall(main, origin[0], origin[1], target.r);
    const hiddenGone = cover(gone.clone());
    for (let i = 0; i < 4; i++) b.process(hiddenGone, 4 + i * 0.25);
    check('target moved under opaque cover: no unsupported motion claim', b.state === 'settled' && b.targetId === id);
    b.process(gone, 5);
    check('cover leaves missing target: immediately moving, selection and lines cleared', b.state === 'moving' && b.target === null && !b.plan);
    for (let i = 1; i <= 5; i++) b.process(gone, 5 + i * 0.25);
    check('cover leaves missing target: no ghost at old position', !b.tracker.tracks.has(id) && b.tracker.balls().length === 18 && !b.tracker.balls().some(t => Math.hypot(t.pos[0] - origin[0], t.pos[1] - origin[1]) < target.r));
    for (const f of [main, hidden, gone, hiddenGone]) f.delete();
  }

  function trackingOcclusionTest() {
    console.log('Tracking evidence (controlled detections)');
    const tr = new S.BallTracker(), ball = [100, 100, 10, 'blue'];
    for (let i = 0; i < 6; i++) tr.update([ball], i * 0.2, () => false);
    const established = tr.balls()[0], lastMotion = tr.lastMotion;
    for (const [i, dx] of [8, 8, 22, 22, 3, 4].entries()) {
      tr.update([[100 + dx, 100, 10, 'blue']], 2 + i * 0.2, () => false, () => true);
    }
    check('covered first/second-pass shifts and small drift: position held, hidden, no motion', established.pos[0] === 100 && !established.visible && tr.lastMotion === lastMotion);
    tr.update([[122, 100, 10, 'blue']], 4, () => true, () => true);
    check('old position bare inside occlusion mask: movement still counts', established.pos[0] === 122 && tr.lastMotion === 4);
    tr.update([[145, 100, 10, 'blue']], 5, () => false, x => x < 140);
    check('destination outside occlusion: second-pass movement still counts', established.pos[0] === 145 && tr.lastMotion === 5);

    const u = new S.BallTracker();
    for (let i = 0; i < 5; i++) u.update([[100 + i * 20, 100, 10, 'pink']], i * 0.25, () => false, () => true);
    check('tentative skin track: appearance and movement do not count or block', u.lastMotion === 0 && u.balls().length === 0 && [...u.tracks.values()].some(t => t.uncertain));
    u.update([], 2, () => false, () => true);
    check('tentative skin disappears under cover: removed without motion or ghost', u.tracks.size === 0 && u.lastMotion === 0);
    for (let i = 0; i < 3; i++) u.update([[200, 100, 10, 'white']], 3 + i * 0.25, () => false, () => true);
    check('tentative white can be found without becoming a blocker', !!u.cueBall() && u.balls().length === 0);
    for (let i = 0; i < 2; i++) u.update([[200, 100, 10, 'white']], 4 + i * 0.25, () => false);
    check('tentative track needs three consecutive stable clear sightings', u.balls().length === 0);
    u.update([[200, 100, 10, 'white']], 4.5, () => false);
    check('stable clear track promoted without a motion event', u.balls().length === 1 && u.lastMotion === 0);

    const transient = new S.BallTracker();
    transient.update([ball], 0, () => false);
    transient.update([ball], 1, () => false);
    transient.update([ball, [300, 100, 10, 'red']], 2, () => false);
    transient.update([ball], 2.25, x => x === 300);
    check('single one-off detection on open cloth (noise): no motion', transient.lastMotion === 0 && transient.uncertainEvent.reason === 'transient-once');
    transient.update([ball, [340, 100, 10, 'red']], 2.5, () => false);
    transient.update([ball], 2.75, x => x === 340);
    check('one-off detections twice running (a rolling ball): positive motion evidence', transient.lastMotion === 2.75 && transient.motionEvent.reason === 'transient-cleared' && !transient.settled(2.75));
    const sporadic = new S.BallTracker();
    sporadic.update([ball], 0, () => false);
    sporadic.update([ball], 1, () => false);
    for (const t0 of [2, 4, 6]) { sporadic.update([ball, [300, 100, 10, 'red']], t0, () => false); sporadic.update([ball], t0 + 0.25, x => x === 300); }
    check('sporadic one-off detections seconds apart: never motion', sporadic.lastMotion === 0);
    const pack = new S.BallTracker();
    const packDets = [[100, 100, 10, 'red'], [120, 100, 10, 'red'], [110, 117, 10, 'red']];
    for (let i = 0; i < 8; i++) pack.update(packDets, i * 0.2, () => false, () => true);
    check('touching balls inside the mask, still for a while: not yet balls', pack.balls().length === 0);
    pack.update(packDets, 1.6, () => false, () => true);
    check('touching balls inside the mask, still long enough: established without motion', pack.balls().length === 3 && pack.lastMotion === 0);
    const appearing = new S.BallTracker();
    appearing.update([ball], 0, () => false);
    appearing.update([ball], 1, () => false);
    appearing.update([ball, [300, 100, 10, 'red']], 2, () => false);
    appearing.update([ball, [300, 100, 10, 'red']], 2.25, () => false);
    check('new clear ball confirmation alone does not restart settling', appearing.balls().length === 2 && appearing.lastMotion === 0 && appearing.settled(2.25));
    appearing.update([ball, [300, 100, 10, 'red'], [500, 100, 10, 'pink']], 3, () => false);
    appearing.update([ball, [300, 100, 10, 'red']], 3.25, () => false, x => x > 400);
    appearing.update([ball, [300, 100, 10, 'red']], 4, x => x > 400);
    check('one-off patch then covered: later cloth is not delayed rolling evidence', appearing.tracks.size === 2 && appearing.lastMotion === 0);
  }

  // ---------------- robustness ----------------------------------------------------------
  function robustnessTest() {
    console.log('Robustness: detection + colour labels on degraded copies');
    const variants = {
      'original': m => m.clone(),
      'half size': m => resized(m, Math.round(m.cols * 0.5), Math.round(m.rows * 0.5), cv.INTER_AREA),
      'darker (x0.6)': m => { const o = new cv.Mat(); cv.convertScaleAbs(m, o, 0.6, 0); return o; },
      'brighter (x1.3)': m => { const o = new cv.Mat(); cv.convertScaleAbs(m, o, 1.3, 0); return o; },
      'blurry': m => { const o = new cv.Mat(); cv.GaussianBlur(m, o, new cv.Size(7, 7), 2.5); return o; },
    };
    for (const img of gt) {
      const base = imread(img.image);
      for (const [vname, fn] of Object.entries(variants)) {
        const im = fn(base), k = im.cols / base.cols;
        const v = new S.SnookerVision(), g = new S.SnookerGeometry();
        g.setOrientation(img.portrait);
        const { ok, quad } = v.detectMainView(im);
        if (!ok) { check(`${img.image} ${vname}: table found`, false); im.delete(); continue; }
        g.updateHomography(S.TableLock.sortCorners(quad));
        const found = v.findBalls(im, g.playingArea(), (x, y) => g.ballRadiusPx(x, y));
        let nFound = 0, right = 0;
        const wrong = [];
        for (const b of img.balls) {
          const x = b.x * k, y = b.y * k;
          let best = null;
          found.forEach((f, i) => { const d = Math.hypot(f[0] - x, f[1] - y); if (!best || d < best[0]) best = [d, i]; });
          if (best && best[0] < 12 * k + 4) {
            nFound++;
            if (found[best[1]][3] === b.colour) right++; else wrong.push(`${b.colour}->${found[best[1]][3]}`);
          }
        }
        const extra = found.length - nFound;
        check(`${img.image} ${vname}: ${nFound}/${img.balls.length} found, ${right}/${img.balls.length} colours right, ${extra} extra`,
              nFound === img.balls.length && right === img.balls.length && extra === 0, wrong.join(', '));
        im.delete();
      }
      base.delete();
    }
  }

  function palePinkTest() {
    console.log('Pale pink vs cue ball (test_data/直播实测_主视角_球员遮挡.png)');
    const base = imread('test_data/直播实测_主视角_球员遮挡.png');
    const pink = [519, 356], cue = [683, 549];
    for (const wash of [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]) {
      const im = base.clone();
      const d = im.data, w = im.cols;
      for (let y = pink[1] - 8; y <= pink[1] + 8; y++) for (let x = pink[0] - 8; x <= pink[0] + 8; x++) {
        if ((x - pink[0]) ** 2 + (y - pink[1]) ** 2 > 64) continue;
        for (let c = 0; c < 3; c++) { const i = (y * w + x) * 3 + c; d[i] = Math.trunc(d[i] * (1 - wash) + 255 * wash); }
      }
      const v = new S.SnookerVision(), g = new S.SnookerGeometry();
      const { quad } = v.detectMainView(im);
      g.updateHomography(S.TableLock.sortCorners(quad));
      const found = v.findBalls(im, g.playingArea(), (x, y) => g.ballRadiusPx(x, y));
      const at = p => found.filter(b => Math.hypot(b[0] - p[0], b[1] - p[1]) < 8).map(b => b[3]);
      check(`pink washed ${Math.round(wash * 100)}% towards white: still pink, cue ball still white`,
            at(pink).join() === 'pink' && at(cue).join() === 'white', `pink -> ${at(pink)}, cue -> ${at(cue)}`);
      im.delete();
    }
    base.delete();
  }

  const SPOTS_MM = { yellow: [889 - 292, 737], brown: [889, 737], green: [889 + 292, 737],
                     blue: [889, 1784.5], pink: [889, 2676.75], black: [889, 3245] };

  // A green sponsor wall behind the table, about as big as the cloth itself.
  function greenWallTest() {
    console.log('Green wall behind the table (test_data/直播实测_绿色背景墙.png)');
    const img = imread('test_data/直播实测_绿色背景墙.png');
    const onTable = q => !!q && q.every(([x, y]) => y > 250 && y < 780 && x > 280 && x < 1260);
    const v = new S.SnookerVision();
    const plain = v.detectMainView(img);
    check('table found, not the wall', plain.ok && onTable(plain.quad), JSON.stringify(plain.quad));
    // The same wall with the commentator box and the logo lettering greened over: clearly the biggest green area
    const bigger = img.clone();
    cv.rectangle(bigger, new cv.Point(0, 20), new cv.Point(img.cols - 1, 270), new cv.Scalar(40, 170, 60), -1);
    const res = v.detectMainView(bigger);
    check('wall bigger than the table: table still found', res.ok && onTable(res.quad), JSON.stringify(res.quad));
    const a = new S.SnookerAnalyzer();
    const states = [];
    for (let i = 0; i < 30; i++) { a.process(i % 2 ? bigger : img, i * 0.1); states.push(a.state); }
    check('wall and table trading places as the biggest green area: view stays locked',
      states.indexOf('settled') > 0 && !states.slice(states.indexOf('settled')).some(s => s !== 'settled'), states.map(s => s[0]).join(''));
    check('balls found on that table', a.tracker.balls().length >= 10 && !!a.cueBall, String(a.tracker.balls().length));
    img.delete(); bigger.delete();
  }

  // People and things around the table must not make a learned view come and go.
  function backgroundTest() {
    console.log('Background changes around a learned view (test_data/直播实测_主视角_球员遮挡.png)');
    const base = imread('test_data/直播实测_主视角_球员遮挡.png');
    const warm = new S.SnookerAnalyzer();
    for (let i = 0; i < 20; i++) warm.process(base, i * 0.1);
    const [tl, tr, br, bl] = warm.lock.corners, W = tr[0] - tl[0], H = bl[1] - tl[1];
    const dark = new cv.Scalar(28, 28, 34), green = new cv.Scalar(40, 170, 60);
    const scenes = {
      'person at the near cushion, over the cloth': (f, u) => { const x = bl[0] + u * (br[0] - bl[0] - 0.3 * W); cv.rectangle(f, new cv.Point(x, bl[1] - 0.22 * H), new cv.Point(x + 0.3 * W, f.rows - 1), dark, -1); },
      'something green right behind the far cushion': (f, u) => { const x = tl[0] + u * W; cv.rectangle(f, new cv.Point(x, tl[1] - 0.5 * H), new cv.Point(x + 0.15 * W, tl[1] - 0.01 * H), green, -1); },
      'person along the right rail, leaning in': (f, u) => { const y = tr[1] + u * 0.6 * H, x = tr[0] + (br[0] - tr[0]) * u; cv.rectangle(f, new cv.Point(x - 0.10 * W, y), new cv.Point(x + 0.25 * W, y + 0.35 * H), dark, -1); },
    };
    for (const [name, paint] of Object.entries(scenes)) {
      const a = new S.SnookerAnalyzer();
      let t = 0;
      for (let i = 0; i < 20; i++, t += 0.1) a.process(base, t);
      a.selectTarget(a.tracker.balls().find(b => b.colour === 'blue').pos);
      const states = [], lines = [];
      for (let i = 0; i < 30; i++, t += 0.1) {
        const f = base.clone(); paint(f, i / 29); a.process(f, t); f.delete();
        states.push(a.state[0]); lines.push(!!a.plan);
      }
      check(`${name}: lines never drop`, states.every(s => s === 's') && lines.every(Boolean), states.join(''));
    }
    // ... while a real change of picture is still noticed: a close-up of the same table, and a pan
    const a = new S.SnookerAnalyzer();
    let t = 0;
    for (let i = 0; i < 20; i++, t += 0.1) a.process(base, t);
    const roi = base.roi(new cv.Rect(Math.round(base.cols * 0.19), Math.round(base.rows * 0.19), Math.round(base.cols * 0.62), Math.round(base.rows * 0.62)));
    const close = resized(roi, base.cols, base.rows); roi.delete();
    a.process(close, t); t += 0.1;
    check('close-up of the same table: lines hidden', a.state === 'other_view', a.state);
    a.process(base, t);
    check('back from the close-up: view recognised at once', a.state !== 'other_view' && a.state !== 'locking', a.state);
    base.delete(); close.delete();

    const g = new S.BallTracker(), gb = [100, 100, 10, 'green'], rb = [200, 100, 10, 'red'];
    for (let i = 0; i < 4; i++) g.update([gb, rb], i * 0.2, () => true);
    g.update([rb], 1.0, () => true);
    check('green ball missed for one detection (cloth-coloured spot): kept, no motion', g.balls().length === 2 && g.lastMotion === 0);
    g.update([gb, rb], 1.2, () => true);
    g.update([rb], 1.4, () => true); g.update([rb], 1.6, () => true);
    check('green ball missed twice running: still kept', g.balls().length === 2 && g.lastMotion === 0);
    g.update([rb], 1.8, () => true);
    check('green ball missed three times running: gone, counts as motion', g.balls().length === 1 && g.lastMotion === 1.8);
    g.update([], 2.0, () => true);
    check('any other ball missed once over bare cloth: gone at once', g.balls().length === 0 && g.lastMotion === 2.0);
  }

  // A cream cue ball on a broadcast with a strong green cast: much more saturated than a neutral white.
  function creamCueTest() {
    console.log('Cream cue ball with a green cast (test_data/直播实测_偏黄白球.png)');
    const img = imread('test_data/直播实测_偏黄白球.png');
    const v = new S.SnookerVision();
    const label = (x, y, r) => v.classifyBalls(img, [[x, y, r]], 59)[0];
    const tries = [];
    for (const [dx, dy] of [[0, 0], [2, 0], [-2, 0], [0, 2], [0, -2], [0, 3]]) for (const r of [8, 9, 10]) tries.push(label(360 + dx, 548 + dy, r));
    check('cream cue ball: white wherever the detected centre lands', tries.every(l => l === 'white'), [...new Set(tries)].join(','));
    check('yellow ball on the same picture: still yellow', label(522, 268, 7) === 'yellow', label(522, 268, 7));
    check('red ball on the same picture: still reddish', ['red', 'reddish'].includes(label(369, 344, 7)), label(369, 344, 7));
    img.delete();
  }

  function calibrationTest() {
    console.log('Calibration against the spots');
    const cases = {
      '梯形桌面截屏.png': { yellow: [1037, 233], brown: [1224, 233], green: [1412, 233], blue: [1222, 513] },
      // by spot occupied, whatever the ball's colour
      'test_data/直播实测_主视角_球员遮挡.png': { brown: [519, 356], green: [586, 356], blue: [521, 434], pink: [519, 512], black: [520, 569] },
    };
    for (const [name, onSpots] of Object.entries(cases)) {
      const im = imread(name);
      const v = new S.SnookerVision(), g = new S.SnookerGeometry();
      const { quad } = v.detectMainView(im);
      g.updateHomography(S.TableLock.sortCorners(quad));
      const found = v.findBalls(im, g.playingArea(), (x, y) => g.ballRadiusPx(x, y));
      const errs = Object.entries(onSpots).map(([spot, approx]) => {
        const b = found.reduce((a, f) => Math.hypot(f[0] - approx[0], f[1] - approx[1]) < Math.hypot(a[0] - approx[0], a[1] - approx[1]) ? f : a);
        const td = g.ballToTopDown(b);
        return Math.hypot(td[0] / g.scale - g.RAIL - SPOTS_MM[spot][0], td[1] / g.scale - g.RAIL - SPOTS_MM[spot][1]);
      });
      const mean = errs.reduce((a, b) => a + b, 0) / errs.length;
      check(`${name}: balls on spots map within half a ball of the spots`, mean < 20 && Math.max(...errs) < 35,
            `mean ${mean.toFixed(0)} mm, worst ${Math.max(...errs).toFixed(0)} mm`);
      im.delete();
    }
  }

  function pocketAimTest() {
    console.log('Pocket aiming');
    const g = new S.SnookerGeometry();
    g.updateHomography(g.dstPts);
    const m = g.CUSHION * g.scale, R = g.ballRadius, centre = [g.targetW / 2, g.targetH / 2];
    const far = p => Math.hypot(p[0] - centre[0], p[1] - centre[1]);
    for (let i = 0; i < 6; i++) {
      const [j1, j2] = g.pocketJaws(i), ax = g.pocketAxis(i), ref = g.pockets[i];
      const t = [ref[0] - ax[0] * 600 * g.scale, ref[1] - ax[1] * 600 * g.scale];   // straight in
      const a = g.pocketAim(i, t);
      const from = p => Math.hypot(p[0] - t[0], p[1] - t[1]);
      check(`pocket ${i}: straight in, aim at the middle of the opening, line ends further out in the hole`,
            Math.hypot(a.aim[0] - (j1[0] + j2[0]) / 2, a.aim[1] - (j1[1] + j2[1]) / 2) < 0.02 * g.scale * 10 && from(a.end) > from(a.aim) + 5);
    }
    {
      // Along the left cushion into the top-left corner. Touching it: roll parallel to it.
      const ref = g.pockets[0], t = [m + R, ref[1] + 900 * g.scale], a = g.pocketAim(0, t, true);
      check('ball touching a cushion: rolls parallel to it',
            Math.abs(a.aim[0] - t[0]) / g.scale < 0.5 && g._pathEnters(0, t, a.aim), `${((a.aim[0] - t[0]) / g.scale).toFixed(1)} mm sideways`);
      // Just off it: aim at the outer side of the opening, never along or into the cushion.
      const h = [m + R + 8 * g.scale, ref[1] + 900 * g.scale], b = g.pocketAim(0, h);
      const offMid = (b.aim[0] - (ref[0] + 31.5 * g.scale)) / g.scale;
      check('ball just off a cushion: aim at the outer side, still clear of the cushion',
            offMid > 2 && g._pathEnters(0, h, b.aim), `aim ${offMid.toFixed(1)} mm off the middle, away from the cushion`);
      const t2 = [ref[0] + 300 * g.scale, ref[1] + 800 * g.scale], a2 = g.pocketAim(0, t2);
      const t3 = [ref[0] + 150 * g.scale, ref[1] + 800 * g.scale], a3 = g.pocketAim(0, t3);
      const shift = q => Math.hypot(q.aim[0] - ref[0] - 31.5 * g.scale, q.aim[1] - ref[1] - 31.5 * g.scale) / g.scale;
      check('the steeper the angle, the further out the aim', shift(a3) > shift(a2) && shift(a2) > 0.5,
            `${shift(a2).toFixed(1)} mm < ${shift(a3).toFixed(1)} mm`);
    }
    const straight = g.pocketAim(0, [300, 300]).margin, along = g.pocketAim(0, [m + R + 1, 600]).margin;
    check('corner pocket: more room from the diagonal than from along the cushion, both possible',
          straight > along && along > S.SnookerGeometry.MIN_POCKET_MARGIN, `${straight.toFixed(0)} mm vs ${along.toFixed(0)} mm each side`);
    const square = g.pocketAim(4, [300, g.targetH / 2]).margin, angled = g.pocketAim(4, [300, g.targetH / 2 - 250]).margin;
    const steep = g.pocketAim(4, [m + 40, 300]).margin;
    check('middle pocket: opening narrows with the angle and closes when too steep',
          square > angled && angled > 0 && steep < 0, `${square.toFixed(0)} / ${angled.toFixed(0)} / ${steep.toFixed(0)} mm`);
    const plan = g.planShot([400, 900], [300, 400], []);
    const a = g.pocketAim(plan.pocketIndex, [300, 400]);
    const d1 = [a.aim[0] - 300, a.aim[1] - 400], d2 = [a.end[0] - a.aim[0], a.end[1] - a.aim[1]];
    check('drawn pot line is one straight line through the aim point to the hole',
          Math.hypot(plan.pocket[0] - a.end[0], plan.pocket[1] - a.end[1]) < 0.5 && Math.abs(d1[0] * d2[1] - d1[1] * d2[0]) < 1e-6 * Math.hypot(...d1));
  }

  function pocketOpeningTest() {
    console.log('Pocket holes vs the picture');
    for (const [name, portrait, covered] of [['梯形桌面截屏.png', true, []], ['test_data/直播实测_主视角_球员遮挡.png', true, [2, 5]]]) {
      const im = imread(name);
      const vis = new S.SnookerVision(), g = new S.SnookerGeometry();
      const { quad } = vis.detectMainView(im);
      g.setOrientation(portrait);
      g.updateHomography(S.TableLock.sortCorners(quad));
      const refs = g.pockets.map(p => g.toCamera(p));
      vis.pocketOpenings(im, refs, (x, y) => g.ballRadiusPx(x, y)).forEach((opening, i) => {
        if (covered.includes(i)) { check(`${name} pocket ${i} covered by the player: not detected`, !opening); return; }
        const hole = g.toCamera(g.pocketHole(i));
        const off = opening ? Math.hypot(opening[0] - hole[0], opening[1] - hole[1]) / g.ballRadiusPx(refs[i][0], refs[i][1]) : null;
        check(`${name} pocket ${i}: hole within 2.5 ball radii of the dark opening seen`, off !== null && off < 2.5,
              off === null ? 'not found' : `${off.toFixed(1)} radii`);
      });
      im.delete();
    }
  }

  function pocketChoiceTest() {
    console.log('Pocket choice (top-down coordinates)');
    const g = new S.SnookerGeometry();
    g.updateHomography(g.dstPts);  // camera == top-down
    let plan = g.planShot([300, 1000], [200, 800], []);
    check('close middle pocket beats a far corner with a thinner cut', plan.pocketIndex === 4, `pocket ${plan.pocketIndex}, cut ${Math.round(plan.cutDeg)}`);
    plan = g.planShot([70, 150], [60, 400], []);
    check('steep angle into a middle pocket is not offered', !plan || plan.pocketIndex !== 4, plan ? `pocket ${plan.pocketIndex}` : 'none');
    const first = g.planShot([355, 900], [355, 500], []);
    const other = 1 - first.pocketIndex;
    const again = g.planShot([355, 900], [355, 500], [], other);
    check('near-equal pockets: the previous choice is kept', again.pocketIndex === other, `first ${first.pocketIndex}, kept ${again.pocketIndex}`);
  }

  function jitterTest() {
    console.log('Jitter on still balls');
    let seed = 1;
    const rand = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
    const balls = [[200, 300, 'red'], [260, 340, 'red'], [400, 500, 'blue'], [520, 610, 'black'], [330, 700, 'white'], [600, 250, 'pink']];
    const tr = new S.BallTracker();
    let t = 0, movingAfterSettle = 0;
    const versions = [];
    for (let i = 0; i < 50; i++) {
      const r = 10;
      const dets = balls.map(([x, y, c]) => [x + (rand() * 0.6 - 0.3) * r, y + (rand() * 0.6 - 0.3) * r, r, c]);
      if (i % 7 === 3) dets[i % dets.length][0] += 0.8 * r;  // a one-frame outlier now and then
      tr.update(dets, t, () => false);
      if (t > 1.5 && !tr.settled(t)) movingAfterSettle++;
      versions.push(tr.version);
      t += 0.2;
    }
    check('jittering still balls never count as moving', movingAfterSettle === 0, `${movingAfterSettle} moving updates`);
    check("jitter doesn't replan every update", versions[49] - versions[10] < 20, `${versions[49] - versions[10]} replans in 8 s`);
  }

  function pocketLeatherTest() {
    console.log('Pocket leather (test_data/直播实测_主视角_球员遮挡.png)');
    const base = imread('test_data/直播实测_主视角_球员遮挡.png');
    for (const [name, rgb] of [['cream', [235, 225, 200]], ['off-white', [230, 225, 215]]]) {
      const im = base.clone();
      cv.circle(im, new cv.Point(316, 305), 8, new cv.Scalar(...rgb), -1);
      const a = new S.SnookerAnalyzer();
      let t = 0;
      for (let i = 0; i < 40; i++) { a.process(im, t); t += 0.05; }
      const balls = a.tracker.balls();
      const atPocket = balls.filter(b => Math.hypot(b.pos[0] - 316, b.pos[1] - 305) < 10).map(b => b.colour);
      const cue = a.cueBall, pink = balls.find(b => b.colour === 'pink');
      check(`${name} leather at a pocket: not a ball, cue ball and pink unaffected`,
            !atPocket.length && !!cue && Math.hypot(cue.pos[0] - 683, cue.pos[1] - 549) < 8 && !!pink && Math.hypot(pink.pos[0] - 519, pink.pos[1] - 356) < 8,
            `at pocket: ${atPocket}, cue: ${cue ? cue.pos.map(Math.round) : 'none'}`);
      im.delete();
    }
    base.delete();
  }

  function duplicateTest() {
    console.log('Duplicate balls');
    const neverCloth = () => false;  // the old spot is never bare: worst case for phantoms
    let tr = new S.BallTracker();
    ['white', 'white', 'white', 'brown', 'white', 'white', 'brown', 'brown', 'white'].forEach((c, i) =>
      tr.update([[683, 549, 8, c], [520, 569, 7, 'black']], i * 0.2, neverCloth));
    check('colour label flickering on one ball: still one ball', tr.balls().length === 2, tr.balls().map(t => t.colour).join(', '));
    tr = new S.BallTracker();
    let x = 683;
    for (let i = 0; i < 12; i++) {
      if (i >= 4 && i < 8) x += 14;  // rolls ~1.75 radii between detections, then stops
      tr.update([[x, 549, 8, 'white'], [520, 569, 7, 'black']], i * 0.2, neverCloth);
    }
    check('ball rolling to a stop leaves no phantom behind', tr.balls().length === 2, tr.balls().map(t => `${t.colour}@${Math.round(t.pos[0])}`).join(', '));
    const im = imread('test_data/直播实测_主视角_球员遮挡.png');
    const a = new S.SnookerAnalyzer();
    let t = 0;
    for (let i = 0; i < 40; i++) { a.process(im, t); t += 0.05; }
    im.delete();
    const plan = a.geometry.planShot([683, 549], [520, 569], [[683, 549], [687, 554], [520, 569]]);
    check("a double detection of the cue ball doesn't block its own path", !plan.blocked);
  }

  function cueCentreTest() {
    console.log('Cue ball centre');
    for (const [image, portrait, truth] of [['梯形桌面截屏.png', true, [1246.6, 995.7]], ['test_data/直播实测_主视角_球员遮挡.png', true, [683, 549]]]) {
      const im = imread(image);
      const v = new S.SnookerVision(), g = new S.SnookerGeometry();
      g.setOrientation(portrait);
      const { quad } = v.detectMainView(im);
      g.updateHomography(S.TableLock.sortCorners(quad));
      const whites = v.findBalls(im, g.playingArea(), (x, y) => g.ballRadiusPx(x, y)).filter(b => b[3] === 'white');
      const err = whites.length ? Math.hypot(whites[0][0] - truth[0], whites[0][1] - truth[1]) : null;
      check(`${image}: cue ball centre within 2 px`, err !== null && err < 2, err === null ? 'not found' : `${err.toFixed(1)} px off`);
      im.delete();
    }
  }

  // The four broadcast crops don't contain the whole table, so detectMainView locks onto the picture
  // edge and the homography is meaningless. Ball centres below are the marked balls (white ring = cue,
  // yellow ring = object) placed on the calibrated table in the same arrangement the pictures show.
  function shotRegressionTest() {
    console.log('Cushion balls, blockers behind the object ball, narrow corner');
    const g = new S.SnookerGeometry();
    g.updateHomography(g.dstPts);
    const m = g.CUSHION * g.scale, R = g.ballRadius, s = g.scale;
    // Both crops have the object ball on the left cushion (nose at x = m). The pot line must clear
    // the cushions and jaws, and leave that cushion rather than run into it: the effective pocket
    // centre for a cushion ball is the middle of the lines that go in, which drifts off the rail.
    const cushionCheck = (name, pocket, target, cue) => {
      const plan = g.planShot(cue, target, [cue, target]);
      const aimed = g.pocketAim(pocket, target);
      const off = p => (p[0] - m) / s;
      const ok = plan && !plan.blocked && plan.pocketIndex === pocket && g._pathEnters(pocket, target, aimed.aim) &&
        off(aimed.aim) >= off(target) - 0.5 && aimed.margin >= SnookerGeometryMinMargin(g);
      check(`${name}: pot line clears the cushion, never runs into it, margin either side`, ok,
            plan ? `pocket ${plan.pocketIndex} off-rail ${off(target).toFixed(1)} -> ${off(aimed.aim).toFixed(1)} mm margin ${aimed.margin.toFixed(1)} cut ${plan.cutDeg.toFixed(1)}` : 'no plan');
    };
    const SnookerGeometryMinMargin = () => S.SnookerGeometry.MIN_POCKET_MARGIN;
    // 贴库球_左上角袋: object ball on the left cushion into the top-left pocket.
    cushionCheck('贴库球_左上角袋', 0, [m + R, 280], [m + 80 * s, 500]);
    // 贴库球_左下角袋: same, into the bottom-left pocket.
    {
      const jaw = g.pocketJaws(3)[1];
      cushionCheck('贴库球_左下角袋', 3, [m + R, jaw[1] - 200 * s], [m + 90 * s, jaw[1] - 420 * s]);
    }
    // 误判_贴球_无阻挡: a red touching the object ball on the side the pot leaves behind.
    {
      const target = [m + R + 30 * s, 220], cue = [m + 80 * s, 500];
      const aimed = g.pocketAim(0, target);
      const d = [aimed.aim[0] - target[0], aimed.aim[1] - target[1]];
      const len = Math.hypot(d[0], d[1]);
      const u = [d[0] / len, d[1] / len], n = [-u[1], u[0]];
      const ang = 100 * Math.PI / 180;
      const beside = [target[0] + (Math.cos(ang) * u[0] + Math.sin(ang) * n[0]) * 1.95 * R,
                      target[1] + (Math.cos(ang) * u[1] + Math.sin(ang) * n[1]) * 1.95 * R];
      const plan = g.planShot(cue, target, [cue, target, beside]);
      const ahead = [target[0] + u[0] * 60 * s, target[1] + u[1] * 60 * s];
      const blocked = g.planShot(cue, target, [cue, target, ahead]);
      check('误判_贴球_无阻挡: ball behind the pot is not a blocker',
            plan && !plan.blocked && plan.pocketIndex === 0, plan ? `blocked ${plan.blocked} pocket ${plan.pocketIndex}` : 'no plan');
      check('a ball genuinely in front of the object ball still blocks',
            blocked && blocked.blocked && blocked.pocketIndex === 0, blocked ? `blocked ${blocked.blocked}` : 'no plan');
    }
    // 误判_贴库角袋_勉强能进: a ball clips the centre of the mouth; a line to one side still goes.
    {
      const target = [g.targetW - 200, g.targetH - 250], cue = [g.targetW - 400, g.targetH - 500];
      const aimed = g.pocketAim(2, target);
      const d = [aimed.aim[0] - target[0], aimed.aim[1] - target[1]];
      const len = Math.hypot(d[0], d[1]);
      const u = [d[0] / len, d[1] / len], n = [-u[1], u[0]];
      const clip = [aimed.aim[0] - u[0] * 3 * R + n[0] * 48 * s, aimed.aim[1] - u[1] * 3 * R + n[1] * 48 * s];
      const plan = g.planShot(cue, target, [cue, target, clip]);
      const leather = g.pockets[2];
      const hole = g.pocketHole(2);
      const skin = [leather[0] + (hole[0] - leather[0]) * 0.3, leather[1] + (hole[1] - leather[1]) * 0.3];
      const clean = g.planShot(cue, target, [cue, target, skin]);
      check('误判_贴库角袋_勉强能进: a line inside the window is not blocked',
            plan && !plan.blocked && plan.pocketIndex === 2 && plan.marginMm > 0 && plan.marginMm < aimed.margin,
            plan ? `blocked ${plan.blocked} pocket ${plan.pocketIndex} margin ${plan.marginMm.toFixed(2)} cut ${plan.cutDeg.toFixed(1)}` : 'no plan');
      check('pocket leather on the mouth is not a blocker',
            clean && !clean.blocked && g.atPocketMouth(skin[0], skin[1]), clean ? `blocked ${clean.blocked}` : 'no plan');
    }
  }


  // The playing area's corners found in real broadcast frames (checked by eye against the cushions'
  // feet and the middle pockets' jaws), from several venues and cameras. A player covering a
  // corner: not found, and the outline with the usual cushion width is used instead.
  function noseTest() {
    console.log('Cushion noses in real broadcast frames');
    const expected = {"test_data/全台_2.png": [[423, 144], [1075, 150], [1358, 940], [137, 928]], "test_data/全台_3.png": [[345, 125], [1189, 127], [1335, 736], [208, 733]], "test_data/全台_4.png": [[565, 167], [1421, 170], [1797, 1205], [186, 1195]], "test_data/全台_丁俊晖_贴库绿球.png": [[430, 208], [1580, 210], [1772, 1066], [234, 1060]], "test_data/全台_1.png": null};
    for (const [name, want] of Object.entries(expected)) {
      const im = imread(name);
      const vis = new S.SnookerVision(), g = new S.SnookerGeometry();
      const { quad } = vis.detectMainView(im);
      const outline = S.TableLock.sortCorners(quad);
      g.calibrate(outline);
      const got = vis.findNoses(im, outline, (x, y) => g.ballRadiusPx(x, y));
      if (!want) { check(`${name}: corner covered, noses not used`, got === null); im.delete(); continue; }
      const err = got ? Math.max(...got.map((p, i) => Math.hypot(p[0] - want[i][0], p[1] - want[i][1]))) : null;
      check(`${name}: playing-area corners within 3 px`, err !== null && err <= 3, err === null ? 'not found' : `${err.toFixed(1)} px`);
      im.delete();
    }
    // The analyzer maps a real frame from the noses it found
    const im = imread('test_data/全台_4.png'), a = new S.SnookerAnalyzer();
    for (let i = 0, t = 0; i < 40; i++, t += 0.05) a.process(im, t);
    check('analyzer calibrates from the cushion noses in the main view', a.geometry.RAIL === 0 && a.state === 'settled', `state ${a.state} rail ${a.geometry.RAIL}`);
    im.delete();
  }


  // Whether a ball is against a cushion, judged from the picture: no cloth between them.
  // 全台_黑球重复识别: the black ball's lit top and shaded bottom were found as two balls (12 shown live
  // for 8 on the table). One ball, one detection; touching balls still count as two.
  function splitBallTest() {
    console.log('One ball found twice');
    const im = imread('test_data/全台_黑球重复识别.png');
    const a = new S.SnookerAnalyzer();
    for (let i = 0; i < 60; i++) a.process(im, i * 0.05);
    const balls = a.tracker.balls();
    const near = balls.filter(b => Math.hypot(b.pos[0] - 783, b.pos[1] - 627) < 20);
    check('全台_黑球重复识别: 8 balls on the table, 8 found', balls.map(b => b.colour).sort().join() === ['black', 'blue', 'brown', 'green', 'pink', 'red', 'white', 'yellow'].join(), balls.map(b => b.colour).join(', '));
    check('the black ball is one ball', near.length === 1 && near[0].colour === 'black', near.map(b => b.colour).join(', '));
    const kept = S.SnookerVision.dropDuplicates([[100, 100, 9, 'red'], [111, 100, 9, 'red'], [300, 100, 9, 'unknown'], [300, 110, 8, 'black']]);
    check('touching reds stay two, even foreshortened; a split ball keeps its colour', kept.length === 3 && kept[2][3] === 'black', kept.map(b => b[3]).join(', '));
    im.delete();
  }

  // 库边重叠_红球左底袋_去线: the near cushion's nose samples were 28 of 43 on one line, but the fit
  // started from all of them, was pulled off by the strays and gave up; the 35 mm fallback put the
  // left cushion too far out and the red's pot line ran over it.
  function strayNoseTest() {
    console.log('Cushion lines with stray samples');
    const im = imread('test_data/库边重叠_红球左底袋_去线.png'), vis = new S.SnookerVision(), g = new S.SnookerGeometry();
    const outline = S.TableLock.sortCorners(vis.detectMainView(im).quad);
    g.calibrate(outline);
    const noses = vis.findNoses(im, outline, (x, y) => g.ballRadiusPx(x, y));
    check('库边重叠: all four cushion lines found', !!noses, noses ? JSON.stringify(noses.map(p => p.map(Math.round))) : 'null');
    if (noses) {
      g.calibrate(outline, noses);
      const red = g.toTopDown([468, 850]), aim = g.pocketAim(3, red);
      const R = g.ballRadius, s = g.scale;
      // The ball's edge along the whole pot line stays off the left cushion (nose at x = 0 here)
      const clear = Math.min(red[0], aim.aim[0]) - R;
      check('red near the left cushion: its path into the corner stays off the cushion',
            clear > 0 && g._pathEnters(3, red, aim.aim), `closest ${(clear / s).toFixed(1)} mm`);
    }
    im.delete();
    // 库边重叠_蓝球右底袋: the near cushion's top is brighter than the bed on the left, the same in
    // the middle and darker on the right, so its line can't be found; that one side is estimated
    // from the outline and the right cushion, found, keeps the blue's pot line off it.
    const im2 = imread('test_data/库边重叠_蓝球右底袋.png'), g2 = new S.SnookerGeometry();
    const outline2 = S.TableLock.sortCorners(vis.detectMainView(im2).quad);
    g2.calibrate(outline2);
    const noses2 = vis.findNoses(im2, outline2, (x, y) => g2.ballRadiusPx(x, y));
    check('库边重叠_蓝球: one side estimated, the other three found', !!noses2);
    if (noses2) {
      g2.calibrate(outline2, noses2);
      const blue = g2.toTopDown([1330, 590]), aim = g2.pocketAim(2, blue), R = g2.ballRadius;
      const clear = g2.targetW - Math.max(blue[0], aim.aim[0]) - R;
      check('blue near the right cushion: its path into the corner stays off the cushion',
            clear > 0 && g2._pathEnters(2, blue, aim.aim), `closest ${(clear / g2.scale).toFixed(1)} mm`);
    }
    im2.delete();
  }

  function touchTest() {
    console.log('Balls against a cushion, from the picture');
    const frames = {};
    const setup = name => {
      if (frames[name]) return frames[name];
      const im = imread(name), vis = new S.SnookerVision(), g = new S.SnookerGeometry();
      const { quad } = vis.detectMainView(im);
      const outline = S.TableLock.sortCorners(quad);
      g.calibrate(outline);
      g.calibrate(outline, vis.findNoses(im, outline, (x, y) => g.ballRadiusPx(x, y)));
      const balls = vis.findBalls(im, g.playingArea(), (x, y) => g.ballRadiusPx(x, y));
      return (frames[name] = { im, vis, g, balls });
    };
    for (const [name, pt, want, label] of [["test_data/全台_丁俊晖_贴库绿球.png", [402, 425], true, "绿球"], ["test_data/全台_丁俊晖_贴库绿球.png", [458, 405], false, "咖啡球"], ["test_data/全台_2.png", [666, 917], true, "红球贴底库"], ["test_data/全台_2.png", [310, 582], false, "蓝球靠边库"], ["test_data/全台_4.png", [1143, 176], true, "白球贴顶库"], ["梯形桌面截屏.png", [1376, 1090], false, "红球靠底库"]]) {
      const { im, vis, g, balls } = setup(name);
      const b = balls.reduce((p, q) => Math.hypot(q[0] - pt[0], q[1] - pt[1]) < Math.hypot(p[0] - pt[0], p[1] - pt[1]) ? q : p);
      const got = vis.touchesCushion(im, [b[0], b[1]], b[2], g.playingArea());
      check(`${name} ${label}: ${want ? 'touching' : 'gap seen'}`, got === want, `touching ${got}`);
    }
    // The green ball touches the left cushion: its pot line runs parallel to it. The brown one,
    // off the cushion, angles in.
    const { im, vis, g, balls } = setup('test_data/全台_丁俊晖_贴库绿球.png');
    const cue = vis.detectCueBall(im);
    for (const [pt, label, parallel] of [[[402, 425], '绿球', true], [[458, 405], '咖啡球', false]]) {
      const b = balls.reduce((p, q) => Math.hypot(q[0] - pt[0], q[1] - pt[1]) < Math.hypot(p[0] - pt[0], p[1] - pt[1]) ? q : p);
      const touching = vis.touchesCushion(im, [b[0], b[1]], b[2], g.playingArea());
      const plan = g.planShot([cue[0], cue[1]], [b[0], b[1]], balls.map(q => [q[0], q[1]]), null, 75, touching);
      const t = g.ballToTopDown([b[0], b[1]]), a = g.toTopDown(plan.aimPoint);
      const drift = Math.abs(a[0] - t[0]) / g.scale;
      check(`${label}: pot line ${parallel ? 'parallel to the cushion' : 'angled off it'}`,
            plan.pocketIndex === 0 && !plan.blocked && (parallel ? drift < 1 : drift > 2), `sideways ${drift.toFixed(1)} mm`);
    }
    for (const f of Object.values(frames)) f.im.delete();
  }

  const t0 = Date.now();
  cueCentreTest();
  duplicateTest();
  calibrationTest();
  greenWallTest();
  creamCueTest();
  backgroundTest();
  pocketAimTest();
  shotRegressionTest();
  noseTest();
  touchTest();
  splitBallTest();
  strayNoseTest();
  pocketOpeningTest();
  pocketChoiceTest();
  jitterTest();
  pocketLeatherTest();
  streamTest();
  occlusionTest();
  trackingOcclusionTest();
  robustnessTest();
  palePinkTest();
  console.log(`\n${failures.length ? `${failures.length} failed` : 'All passed'}  (${((Date.now() - t0) / 1000).toFixed(1)} s)`);
  process.exit(failures.length ? 1 : 0);
})();
