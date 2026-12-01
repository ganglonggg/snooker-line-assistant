/*
 * Table and ball recognition. JavaScript port of vision.py (same logic and thresholds),
 * running on OpenCV.js. Frames are RGB cv.Mat (CV_8UC3); HSV/Lab values match the
 * Python version, which works on BGR with the BGR conversions.
 *
 * Memory: every cv.Mat created here is deleted here, except the table mask that
 * detectMainView() leaves in this.tableMask (owned by the vision object).
 */
(function (root) {
  'use strict';
  const S = root.Snooker = root.Snooker || {};

  const GREEN_LO = [35, 40, 40], GREEN_HI = [85, 255, 255];
  const WHITE_LO = [0, 0, 170], WHITE_HI = [180, 90, 255];

  // ---- small helpers ------------------------------------------------------

  function del(...mats) { for (const m of mats) if (m && !m.isDeleted()) m.delete(); }

  function toHSV(rgb) { const m = new cv.Mat(); cv.cvtColor(rgb, m, cv.COLOR_RGB2HSV); return m; }
  function toLab(rgb) { const m = new cv.Mat(); cv.cvtColor(rgb, m, cv.COLOR_RGB2Lab); return m; }

  /** Per-pixel range test on a 3-channel Mat -> CV_8UC1 mask (255 inside). */
  function inRange3(src, lo, hi) {
    const dst = new cv.Mat(src.rows, src.cols, cv.CV_8UC1);
    const s = src.data, d = dst.data;
    for (let i = 0, j = 0; j < d.length; i += 3, j++) {
      const a = s[i], b = s[i + 1], c = s[i + 2];
      d[j] = (a >= lo[0] && a <= hi[0] && b >= lo[1] && b <= hi[1] && c >= lo[2] && c <= hi[2]) ? 255 : 0;
    }
    return dst;
  }

  function andInPlace(a, b) { const x = a.data, y = b.data; for (let i = 0; i < x.length; i++) x[i] = x[i] & y[i]; }

  /** numpy-style median (mean of the two middle values for even counts). */
  function median(values) {
    const n = values.length;
    if (!n) return NaN;
    const s = Float64Array.from(values).sort();
    return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
  }

  /** Median of a uint8 channel over masked pixels, via a histogram. */
  function maskedMedian(src3, channel, mask) {
    const hist = new Uint32Array(256);
    const s = src3.data, m = mask.data;
    let n = 0;
    for (let j = 0, i = channel; j < m.length; j++, i += 3) if (m[j]) { hist[s[i]]++; n++; }
    if (!n) return NaN;
    const kth = k => { let acc = 0; for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc > k) return v; } return 255; };
    return n % 2 ? kth((n - 1) / 2) : (kth(n / 2 - 1) + kth(n / 2)) / 2;
  }

  function polyMat(points) {
    const flat = [];
    for (const [x, y] of points) flat.push(Math.trunc(x), Math.trunc(y));  // like np.int32
    return cv.matFromArray(points.length, 1, cv.CV_32SC2, flat);
  }

  function fillPolyMask(rows, cols, points) {
    const mask = cv.Mat.zeros(rows, cols, cv.CV_8UC1);
    const pts = polyMat(points), vec = new cv.MatVector();
    vec.push_back(pts);
    cv.fillPoly(mask, vec, new cv.Scalar(255));
    vec.delete(); pts.delete();
    return mask;
  }

  function contoursOf(mask) {
    const contours = new cv.MatVector(), hier = new cv.Mat();
    cv.findContours(mask, contours, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    hier.delete();
    const list = [];
    for (let i = 0; i < contours.size(); i++) list.push(contours.get(i));
    contours.delete();
    return list;  // caller deletes each
  }

  /** Bounding cv.Rect of a mask's non-zero pixels, grown by margin and kept inside the mask. */
  function tableBox(mask, margin) {
    const r = cv.boundingRect(mask);
    const x = Math.max(r.x - margin, 0), y = Math.max(r.y - margin, 0);
    const x1 = Math.min(r.x + r.width + margin, mask.cols), y1 = Math.min(r.y + r.height + margin, mask.rows);
    return new cv.Rect(x, y, Math.max(x1 - x, 1), Math.max(y1 - y, 1));
  }

  /** A continuous copy of mat inside rect (the ROI view itself would keep the whole mat alive). */
  function cropped(mat, rect) {
    const view = mat.roi(rect), out = view.clone();
    view.delete();
    return out;
  }

  /** True if cream/white pocket leather sits within radius of point. at(x, y) reads HSV. */
  function leatherNear(at, cols, rows, point, radius) {
    const x = Math.round(point[0]), y = Math.round(point[1]), rad = Math.round(radius);
    for (let yy = Math.max(0, y - rad); yy < Math.min(rows, y + rad); yy++) {
      for (let xx = Math.max(0, x - rad); xx < Math.min(cols, x + rad); xx++) {
        const [hue, sat, val] = at(xx, yy);
        if (val >= 175 && sat <= 90 && (hue <= 40 || hue >= 160)) return true;
      }
    }
    return false;
  }

  function morphOpen(mask, kernel) {
    const out = new cv.Mat();
    cv.morphologyEx(mask, out, cv.MORPH_OPEN, kernel);
    return out;
  }

  /** Convex polygon grown outwards by d pixels (each side pushed out, neighbours intersected). */
  function expandPolygon(poly, d) {
    const n = poly.length;
    let area2 = 0;
    for (let i = 0; i < n; i++) area2 += poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1];
    const sign = area2 > 0 ? 1 : -1;
    const lines = poly.map((p, i) => {
      const q = poly[(i + 1) % n], e = [q[0] - p[0], q[1] - p[1]];
      const len = Math.max(Math.hypot(e[0], e[1]), 1e-9);
      const nx = sign * e[1] / len, ny = -sign * e[0] / len;   // points outwards
      return [[p[0] + nx * d, p[1] + ny * d], e];
    });
    return lines.map((_, i) => {
      const [p1, d1] = lines[(i - 1 + n) % n], [p2, d2] = lines[i];
      const denom = d1[0] * d2[1] - d1[1] * d2[0];
      if (Math.abs(denom) < 1e-9) return p2;
      const t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / denom;
      return [p1[0] + t * d1[0], p1[1] + t * d1[1]];
    });
  }


  /** Line {p, u} through pts, refitted on the points within tol[i] of it; null when under 60% agree. */
  // Refits on the points within tol of the line through the kept ones until it settles: {p, u},
  // or null when fewer than the fraction need of the points agree.
  function refineLine(pts, tol, keep, need) {
    let p = null, u = null;
    for (let iter = 0; iter < 6; iter++) {
      const sel = pts.filter((_, i) => keep[i]);
      if (sel.length < 2) return null;
      p = [sel.reduce((s, q) => s + q[0], 0) / sel.length, sel.reduce((s, q) => s + q[1], 0) / sel.length];
      let sxx = 0, sxy = 0, syy = 0;
      for (const q of sel) { const dx = q[0] - p[0], dy = q[1] - p[1]; sxx += dx * dx; sxy += dx * dy; syy += dy * dy; }
      const ang = 0.5 * Math.atan2(2 * sxy, sxx - syy);
      u = [Math.cos(ang), Math.sin(ang)];
      const next = pts.map((q, i) => Math.abs((q[0] - p[0]) * -u[1] + (q[1] - p[1]) * u[0]) <= tol[i]);
      if (next.every((v, i) => v === keep[i])) break;
      keep = next;
    }
    if (keep.filter(Boolean).length < need * pts.length) return null;
    return { p, u };
  }

  // Line {p, u} through pts, refitted on the points within tol of it; null when too few agree.
  // With a direction (the green outline's side the samples were taken from), the first fit is the
  // line that way through the median sample, so strays (a ball, a highlight) can't pull it off
  // before it starts. The nose isn't quite parallel to the outline in the picture, so if that
  // start finds too few, the line through the two samples most others agree with is tried, kept
  // only if it is close to the outline's direction and most samples agree. Port of _robust_line.
  function robustLine(pts, tol, direction = null) {
    tol = tol.map(t => Math.max(t, 1));
    if (!direction) return refineLine(pts, tol, pts.map(() => true), 0.6);
    const len = Math.hypot(direction[0], direction[1]), d = [direction[0] / len, direction[1] / len], n = [-d[1], d[0]];
    const off = pts.map(q => q[0] * n[0] + q[1] * n[1]), mid = median(off);
    const line = refineLine(pts, tol, off.map((o, i) => Math.abs(o - mid) <= tol[i]), 0.6);
    if (line) return line;
    const cosMax = Math.cos(SnookerVision.NOSE_MAX_TILT * Math.PI / 180);
    let best = null, most = 0;
    for (let i = 0; i < pts.length; i++) for (let j = i + 1; j < pts.length; j++) {
      const vx = pts[j][0] - pts[i][0], vy = pts[j][1] - pts[i][1], l = Math.hypot(vx, vy);
      if (l === 0 || Math.abs(vx * d[0] + vy * d[1]) / l < cosMax) continue;
      const k = pts.map((q, m) => Math.abs((q[0] - pts[i][0]) * -vy + (q[1] - pts[i][1]) * vx) / l <= tol[m]);
      const c = k.filter(Boolean).length;
      if (c > most) { most = c; best = k; }
    }
    if (!best || most < SnookerVision.PAIR_AGREE * pts.length) return null;
    const second = refineLine(pts, tol, best, SnookerVision.PAIR_AGREE);
    if (!second || Math.abs(second.u[0] * d[0] + second.u[1] * d[1]) < cosMax) return null;
    return second;
  }

  function intersectLines(l1, l2) {
    const det = l1.u[0] * -l2.u[1] - l1.u[1] * -l2.u[0];
    if (Math.abs(det) < 1e-9) return null;
    const qx = l2.p[0] - l1.p[0], qy = l2.p[1] - l1.p[1];
    const t = (qx * -l2.u[1] - qy * -l2.u[0]) / det;
    return [l1.p[0] + l1.u[0] * t, l1.p[1] + l1.u[1] * t];
  }

  const hypot = Math.hypot;

  // ---- SnookerVision ------------------------------------------------------

  class SnookerVision {
    constructor() {
      this.tableMask = null;   // CV_8UC1 table area (may point at a TableLock view's mask)
      this._ownMask = null;    // the mask this object allocated and must free
    }

    _setOwnMask(m) { del(this._ownMask); this._ownMask = m; this.tableMask = m; }

    /** Returns {ok, quad} where quad is 4 [x, y] corners (any order) of the full table. */
    detectMainView(frame) {
      this._setOwnMask(null);
      this.greenSmall = null;
      const hsv = toHSV(frame);
      const mask = inRange3(hsv, GREEN_LO, GREEN_HI);
      hsv.delete();
      this.greenSmall = TableLock.small(mask);   // for TableLock: is a known view still in place?
      const total = mask.rows * mask.cols;
      // The table can be small when the capture covers a whole web page around the player
      if (cv.countNonZero(mask) / total < SnookerVision.MIN_TABLE_AREA) { mask.delete(); return { ok: false }; }

      const contours = contoursOf(mask);
      // The table is not always the biggest green thing in the picture (a green sponsor wall
      // behind it can be just as big). Among the big green areas prefer the one that looks like
      // a table: solid (a wall with lettering is full of holes) and clear of the frame edges.
      const cands = [];
      for (const c of contours) {
        const area = cv.contourArea(c);
        if (area < total * SnookerVision.MIN_TABLE_AREA) continue;
        const hull = new cv.Mat();
        cv.convexHull(c, hull, false, true);   // balls are holes in the green contour, so use the hull
        const hullArea = cv.contourArea(hull);
        const r = cv.boundingRect(c);
        const atEdge = r.x <= 1 || r.y <= 1 || r.x + r.width >= frame.cols - 1 || r.y + r.height >= frame.rows - 1;
        cands.push({ hull, score: area * (hullArea > 0 ? area / hullArea : 0) * (atEdge ? 0.5 : 1) });
      }
      cands.sort((p, q) => q.score - p.score);
      const result = (() => {
        for (const { hull } of cands) {
          const quad = SnookerVision.fitQuad(hull, frame.rows, frame.cols);
          if (!quad) continue;
          // The table area is the corner quadrilateral, which also covers a corner hidden by a player
          this._setOwnMask(fillPolyMask(frame.rows, frame.cols, quad));
          return { ok: true, quad };
        }
        return { ok: false };
      })();
      for (const { hull } of cands) hull.delete();
      for (const c of contours) c.delete();
      mask.delete();
      return result;
    }

    /**
     * Four table corners from the outline even when a player or caption hides one:
     * the four longest sides of the finely simplified outline, neighbours intersected.
     */
    static fitQuad(hull, rows, cols) {
      const peri = cv.arcLength(hull, true);
      const approx = new cv.Mat();
      cv.approxPolyDP(hull, approx, 0.01 * peri, true);
      const d = approx.data32S, poly = [];
      for (let i = 0; i < d.length; i += 2) poly.push([d[i], d[i + 1]]);
      approx.delete();
      const n = poly.length;
      if (n < 4 || n > 12) return null;
      if (n === 4) return poly;

      const sides = poly.map((p, i) => [hypot(poly[(i + 1) % n][0] - p[0], poly[(i + 1) % n][1] - p[1]), i]);
      const keep = sides.slice().sort((a, b) => b[0] - a[0] || b[1] - a[1]).slice(0, 4).map(s => s[1]).sort((a, b) => a - b);
      const lines = keep.map(i => [poly[i], poly[(i + 1) % n]]);
      const corners = [];
      for (let k = 0; k < 4; k++) {
        const [p1, p2] = lines[k], [p3, p4] = lines[(k + 1) % 4];
        const d1 = [p2[0] - p1[0], p2[1] - p1[1]], d2 = [p4[0] - p3[0], p4[1] - p3[1]];
        const denom = d1[0] * d2[1] - d1[1] * d2[0];
        if (Math.abs(denom) < 1e-6) return null;
        const t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / denom;
        corners.push([p1[0] + t * d1[0], p1[1] + t * d1[1]]);
      }
      for (const [x, y] of corners) {
        if (x < -0.1 * cols || x > 1.1 * cols || y < -0.1 * rows || y > 1.1 * rows) return null;
      }
      const cm = cv.matFromArray(4, 1, cv.CV_32FC2, corners.flat());
      const convex = cv.isContourConvex(cm);
      cm.delete();
      if (!convex) return null;
      return corners.map(([x, y]) => [Math.round(x), Math.round(y)]);
    }

    /** Largest roughly-circular bright, low-saturation blob in the table area -> [x, y, r] or null. */
    detectCueBall(frame) {
      if (!this.tableMask) return null;
      const hsv = toHSV(frame);
      const raw = inRange3(hsv, WHITE_LO, WHITE_HI);
      hsv.delete();
      andInPlace(raw, this.tableMask);
      const kernel = cv.Mat.ones(3, 3, cv.CV_8U);
      const mask = morphOpen(raw, kernel);
      del(raw, kernel);
      const contours = contoursOf(mask);
      mask.delete();
      let best = null;
      for (const c of contours) {
        const area = cv.contourArea(c);
        if (area >= 20) {
          const { center, radius } = cv.minEnclosingCircle(c);
          if (area / (Math.PI * radius * radius) >= 0.45 && (!best || area > best[0])) best = [area, center.x, center.y, radius];
        }
        c.delete();
      }
      return best ? best.slice(1) : null;
    }

    /** Every ball on the playing surface -> list of [x, y, r]. */
    detectBalls(frame, innerPoly, radiusAt) {
      const h = frame.rows, w = frame.cols;
      const radii = innerPoly.map(([x, y]) => radiusAt(x, y));
      const rMin = Math.trunc(Math.min(...radii) * 0.6), rMax = Math.trunc(Math.max(...radii) * 1.46);
      if (rMin < 3) return [];

      // Edges away from the table (web page text, crowd, captions) can't be balls and make
      // circle detection slow, so they are blanked out of the edge map below
      const play = fillPolyMask(h, w, innerPoly);
      const nearPlay = fillPolyMask(h, w, expandPolygon(innerPoly, rMax + 2));

      // Compare against the local cloth colour in Lab (the green ball is close to the cloth in hue)
      const lab = toLab(frame);
      const small = new cv.Mat();
      cv.resize(lab, small, new cv.Size(Math.floor(w / 4), Math.floor(h / 4)), 0, 0, cv.INTER_AREA);
      const k = Math.max(Math.floor(w / 4 / 37) | 1, 5);
      cv.medianBlur(small, small, k);
      const cloth = new cv.Mat();
      cv.resize(small, cloth, new cv.Size(w, h), 0, 0, cv.INTER_LINEAR);
      small.delete();
      const diff = new cv.Mat(h, w, cv.CV_8UC1);
      {
        const a = lab.data, b = cloth.data, d = diff.data, n = nearPlay.data;
        for (let i = 0, j = 0; j < d.length; i += 3, j++) {
          if (!n[j]) { d[j] = 0; continue; }
          const x = a[i] - b[i], y = a[i + 1] - b[i + 1], z = a[i + 2] - b[i + 2];
          d[j] = Math.min(255, Math.sqrt(x * x + y * y + z * z) * 3);
        }
      }
      del(lab, cloth, nearPlay);

      const blurred = new cv.Mat();
      cv.GaussianBlur(diff, blurred, new cv.Size(5, 5), 1.5);
      diff.delete();
      const circles = new cv.Mat();
      cv.HoughCircles(blurred, circles, cv.HOUGH_GRADIENT_ALT, 1.5, rMin * 1.5, 150, 0.6, rMin, rMax);

      const pd = play.data, cd = circles.data32F;
      const balls = [];
      for (let i = 0; i + 2 < cd.length; i += 3) {
        const x = cd[i], y = cd[i + 1], r = cd[i + 2];
        const xi = Math.trunc(x), yi = Math.trunc(y);
        if (!(yi >= 0 && yi < h && xi >= 0 && xi < w) || pd[yi * w + xi] === 0) continue;
        // Reject circles that aren't ball-sized for this spot (gaps between clustered reds, chalk marks)
        const ratio = r / radiusAt(x, y);
        if (ratio < 0.7 || ratio > 1.35) continue;
        balls.push([x, y, r]);
      }
      circles.delete();
      this._recoverBlobs(blurred, play, radiusAt, balls);
      del(play, blurred);
      return balls;
    }

    /**
     * Circle detection on a small, dark ball far from the camera (the brown on the baulk line)
     * can miss it outright, depending on the exact scale. Such a ball is still a solid, round
     * patch far from the cloth colour: add ball-sized round patches no circle covers.
     */
    _recoverBlobs(diff, play, radiusAt, balls) {
      // Only the playing area can hold one: work on its bounding box, offset by (ox, oy)
      const box = tableBox(play, 4), ox = box.x, oy = box.y;
      const subDiff = diff.roi(box), subPlay = cropped(play, box);
      const mask = new cv.Mat();
      cv.threshold(subDiff, mask, SnookerVision.BLOB_MIN_DIFF, 255, cv.THRESH_BINARY);
      del(subDiff);
      andInPlace(mask, subPlay);
      subPlay.delete();
      const kernel = cv.Mat.ones(3, 3, cv.CV_8U);
      const opened = morphOpen(mask, kernel);
      del(mask, kernel);
      const contours = contoursOf(opened);
      opened.delete();
      for (const c of contours) {
        const { center, radius: r } = cv.minEnclosingCircle(c);
        const area = cv.contourArea(c);
        c.delete();
        const x = center.x + ox, y = center.y + oy, rExp = radiusAt(x, y);
        if (r < 0.7 * rExp || r > 1.25 * rExp) continue;
        if (area / (Math.PI * r * r) < SnookerVision.BLOB_MIN_FILL) continue;
        if (balls.some(b => hypot(x - b[0], y - b[1]) < b[2] + r)) continue;
        balls.push([x, y, r]);
      }
    }

    /**
     * Full ball pass: detection + colour labels, robust to brightness and resolution.
     * Returns a list of [x, y, r, colour] in frame pixels. Uses this.tableMask.
     */
    findBalls(frame, innerPoly, radiusAt, exclude = null) {
      if (!this.tableMask) return [];
      const tableMask = this.tableMask;
      const owned = [];   // temporary mats to free at the end

      // Brightness: scale the frame so the cloth always has about the same brightness
      const hsv = toHSV(frame);
      const cloth = inRange3(hsv, GREEN_LO, GREEN_HI);
      andInPlace(cloth, tableMask);
      let clothHue = null, clothSat = null;
      if (cv.countNonZero(cloth) > 100) {
        clothHue = maskedMedian(hsv, 0, cloth);
        clothSat = maskedMedian(hsv, 1, cloth);
        const gain = Math.min(2.0, Math.max(0.6, SnookerVision.CLOTH_BRIGHTNESS / Math.max(maskedMedian(hsv, 2, cloth), 1)));
        if (Math.abs(gain - 1) > 0.05) {
          const f = new cv.Mat();
          cv.convertScaleAbs(frame, f, gain, 0);
          owned.push(f); frame = f;
        }
      }
      del(hsv, cloth);

      // Resolution: small balls are unreliable for circle detection, so upscale first
      const smallest = Math.min(...innerPoly.map(([x, y]) => radiusAt(x, y)));
      let k = Math.min(3.0, Math.max(1.0, SnookerVision.MIN_DETECT_RADIUS / Math.max(smallest, 1)));
      if (k > 1.05) {
        const f = new cv.Mat();
        cv.resize(frame, f, new cv.Size(0, 0), k, k, cv.INTER_CUBIC);
        owned.push(f); frame = f;
        const m = new cv.Mat();
        cv.resize(tableMask, m, new cv.Size(frame.cols, frame.rows), 0, 0, cv.INTER_NEAREST);
        owned.push(m); this.tableMask = m;
      } else {
        k = 1.0;
      }
      let balls, labels, occluded;
      try {
        const poly = innerPoly.map(([x, y]) => [x * k, y * k]);
        const rAt = (x, y) => radiusAt(x / k, y / k) * k;
        balls = this.detectBalls(frame, poly, rAt);
        // The colour searches below only look inside the table, and on an upscaled frame most of
        // the picture is crowd and captions: run them on the table's bounding box (same result,
        // everything outside is masked off anyway). Positions in it are offset by (ox, oy).
        const box = tableBox(this.tableMask, 8);
        const ox = box.x, oy = box.y;
        const sub = cropped(frame, box), subMask = cropped(this.tableMask, box);
        owned.push(sub, subMask);
        const subPoly = poly.map(([x, y]) => [x - ox, y - oy]);
        const subR = (x, y) => rAt(x + ox, y + oy);
        const toSub = list => list.map(b => [b[0] - ox, b[1] - oy, ...b.slice(2)]);
        const fromSub = b => b && [b[0] + ox, b[1] + oy, ...b.slice(2)];
        const fullMask = this.tableMask;
        this.tableMask = subMask;
        const cue = fromSub(this.detectCueBall(sub));
        this.tableMask = fullMask;
        if (cue) {
          // A specular highlight on a coloured ball is bright but much smaller than the ball,
          // and it sits on a ball already found. Only add a cue the highlight doesn't overlap.
          const expect = rAt(cue[0], cue[1]);
          const clear = balls.every(b => hypot(b[0] - cue[0], b[1] - cue[1]) > Math.max(cue[2], 0.85 * expect));
          if (clear) balls.push(this.refineCircle(frame, cue[0], cue[1], expect) || cue);
        }
        // Spots that can't hold a ball (pocket mouths) go before colours are assigned, so a
        // look-alike there can't take the one-of-each colour slot from a real ball
        if (exclude) balls = balls.filter(b => !exclude(b[0] / k, b[1] / k));
        labels = this.classifyBalls(frame, balls, clothHue);
        if (!labels.includes('green') && clothHue !== null) {
          const green = fromSub(this.findGreenBall(sub, subPoly, subR, clothHue, clothSat, toSub(balls)));
          if (green && !(exclude && exclude(green[0] / k, green[1] / k))) { balls.push(green); labels.push('green'); }
        }
        if (!labels.includes('blue') && clothHue !== null) {
          const blue = fromSub(this.findBlueBall(sub, subPoly, subR, clothHue, toSub(balls)));
          if (blue && !(exclude && exclude(blue[0] / k, blue[1] / k))) { balls.push(blue); labels.push('blue'); }
        }
        // Only consulted for unrecognised circles, and slow on the upscaled frame: skip it otherwise
        occluded = labels.includes('unknown') ? this.occluderMask(frame, smallest * k) : null;
      } finally {
        this.tableMask = tableMask;
        del(...owned);
      }
      const out = [];
      balls.forEach(([x, y, r], i) => {
        const label = labels[i];
        if (label === 'cloth') return;
        // An unrecognisable "ball" inside a player's body or arm reaching over the table
        if (label === 'unknown') {
          const yi = Math.min(Math.trunc(y), occluded.rows - 1), xi = Math.min(Math.trunc(x), occluded.cols - 1);
          if (occluded.data[yi * occluded.cols + xi]) return;
        }
        out.push([x / k, y / k, r / k, label]);
      });
      return SnookerVision.dropDuplicates(out);
    }

    /** A ball-sized blob far bluer than the cloth (more than the green ball ever is): the blue ball. */
    findBlueBall(frame, innerPoly, radiusAt, clothHue, known) {
      const h = frame.rows, w = frame.cols;
      const hsv = toHSV(frame);
      const raw = new cv.Mat(h, w, cv.CV_8UC1);
      {
        const s = hsv.data, d = raw.data, lo = clothHue + SnookerVision.GREEN_MAX_HUE_ABOVE_CLOTH;
        for (let i = 0, j = 0; j < d.length; i += 3, j++) d[j] = (s[i] > lo && s[i] <= 130 && s[i + 1] >= 80 && s[i + 2] >= 45) ? 255 : 0;
      }
      hsv.delete();
      const play = fillPolyMask(h, w, innerPoly);
      andInPlace(raw, play);
      play.delete();
      const kernel = cv.Mat.ones(3, 3, cv.CV_8U);
      const mask = morphOpen(raw, kernel);
      del(raw, kernel);
      const contours = contoursOf(mask);
      mask.delete();
      let best = null;
      for (const c of contours) {
        const { center, radius: r } = cv.minEnclosingCircle(c);
        const x = center.x, y = center.y, rExp = radiusAt(x, y), area = cv.contourArea(c);
        c.delete();
        if (r < 0.4 * rExp || r > 1.4 * rExp || area < 0.2 * Math.PI * rExp * rExp) continue;
        if (area / (Math.PI * r * r) < 0.45) continue;
        if (known.some(b => hypot(x - b[0], y - b[1]) < b[2])) continue;
        if (!best || area > best[0]) best = [area, x, y, rExp];
      }
      return best ? best.slice(1) : null;
    }

    /**
     * One ball found twice: a dark ball's lit top and shaded bottom read as two circles. Its
     * colour goes to one of them and the other is left unrecognised, overlapping it. Distance
     * alone can't tell this from two touching balls (seen from the side of the table, touching
     * balls look as close as this), so only an unrecognised circle on top of another ball goes.
     */
    static dropDuplicates(balls) {
      const kept = balls.map((b, i) => i).filter(i => balls[i][3] !== 'unknown');
      for (let i = 0; i < balls.length; i++) {
        if (balls[i][3] !== 'unknown') continue;
        const [x, y, r] = balls[i];
        if (kept.every(j => hypot(balls[j][0] - x, balls[j][1] - y) >= SnookerVision.DUPLICATE_GAP * Math.max(r, balls[j][2]))) kept.push(i);
      }
      return kept.sort((i, j) => i - j).map(i => balls[i]);
    }

    /**
     * True if the ball at centre (camera px, on-screen radius px) is against a cushion: looking
     * from its edge to the foot of the nearest cushion (a side of area, the playing area's corners
     * in camera px), the picture shows no cloth as bright as the bed around the ball. A ball with
     * a gap shows a strip of bed between them, however narrow; one touching shows only its own
     * edge and the cushion's shadow. Judged from the picture alone, so it holds for any table and
     * camera. Port of vision.py touches_cushion.
     */
    touchesCushion(frame, centre, radius, area) {
      const c = centre, r = radius;
      let best = null;
      for (let k = 0; k < area.length; k++) {
        const a = area[k], b = area[(k + 1) % area.length];
        const len = hypot(b[0] - a[0], b[1] - a[1]);
        const u = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
        const t = (c[0] - a[0]) * u[0] + (c[1] - a[1]) * u[1];
        if (t < 0 || t > len) continue;
        const foot = [a[0] + u[0] * t, a[1] + u[1] * t];
        const dist = hypot(foot[0] - c[0], foot[1] - c[1]);
        if (!best || dist < best.dist) best = { dist, d: [(foot[0] - c[0]) / Math.max(dist, 1e-9), (foot[1] - c[1]) / Math.max(dist, 1e-9)] };
      }
      if (!best || best.dist - r > 2 * r) return false;
      const { dist, d } = best;
      const gray = new cv.Mat(), hsv = toHSV(frame);
      cv.cvtColor(frame, gray, cv.COLOR_RGB2GRAY);
      const G = gray.data, H = hsv.data, width = gray.cols, height = gray.rows;
      const at = (x, y) => {
        const xi = Math.round(x), yi = Math.round(y);
        return xi >= 0 && yi >= 0 && xi < width && yi < height ? yi * width + xi : -1;
      };
      try {
        // The bed's brightness around the ball, away from the cushion
        const side = [-d[1], d[0]], samples = [];
        for (const dir of [[-d[0], -d[1]], side, [-side[0], -side[1]]]) {
          for (let s = 1.5 * r; s < 2.5 * r; s++) {
            const i = at(c[0] + dir[0] * s, c[1] + dir[1] * s);
            if (i >= 0) samples.push(G[i]);
          }
        }
        if (!samples.length) return false;
        const bed = median(samples);
        let run = 0;
        for (let s = r + 1.5; s <= dist + Math.min(3, 0.3 * r) + 0.01; s++) {
          const i = at(c[0] + d[0] * s, c[1] + d[1] * s);
          if (i < 0) break;
          const hue = H[3 * i], sat = H[3 * i + 1];
          const cloth = hue >= 35 && hue <= 85 && sat >= 40;
          if (cloth && G[i] >= bed - SnookerVision.GAP_TOLERANCE) {
            if (++run >= 2) return false;
          } else run = 0;
        }
        return true;
      } finally {
        del(gray, hsv);
      }
    }

    /**
     * The playing area's corners in camera pixels (TL, TR, BR, BL): where the four cushion nose
     * lines meet, found in the picture rather than assumed a fixed distance in from the green
     * outline (that distance looks different on every table and from every camera).
     *
     * quad: the green outline's corners TL, TR, BR, BL in the main broadcast view (far cushion at
     * the top). Each side is sampled along its length, looking inwards for the foot of the cushion:
     *   far cushion   its face is towards the camera and in shadow: the nose is where that dark
     *                 band gives way to the bed
     *   near cushion  only its top shows: the nose is where that bright band drops to the bed
     *   side cushions the shadow line along the foot of the cushion, the darkest point
     * A straight line is fitted to each side's samples, ignoring strays (a ball, a hand, a pocket).
     * One side with too few samples on a line is taken the usual cushion width in from the
     * outline instead; null if more than one is. Port of vision.py find_noses.
     */
    findNoses(frame, quad, radiusAt) {
      const gray = new cv.Mat(), blur = new cv.Mat();
      cv.cvtColor(frame, gray, cv.COLOR_RGB2GRAY);
      cv.GaussianBlur(gray, blur, new cv.Size(5, 5), 0);
      const data = blur.data, width = blur.cols, height = blur.rows;
      del(gray, blur);
      const c = quad.map(p => [p[0], p[1]]);
      const centre = [(c[0][0] + c[1][0] + c[2][0] + c[3][0]) / 4, (c[0][1] + c[1][1] + c[2][1] + c[3][1]) / 4];
      const [loR, hiR] = SnookerVision.NOSE_SEARCH;
      const lines = [];
      let missing = 0;
      const estimated = [false, false, false, false];
      for (let k = 0; k < 4; k++) {
        const a = c[k], b = c[(k + 1) % 4];
        const len = hypot(b[0] - a[0], b[1] - a[1]);
        const d = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
        let n = [-d[1], d[0]];
        if ((centre[0] - (a[0] + b[0]) / 2) * n[0] + (centre[1] - (a[1] + b[1]) / 2) * n[1] < 0) n = [-n[0], -n[1]];
        const pts = [], radii = [];
        for (let i = 0; i < 43; i++) {
          const t = 0.08 + 0.84 * i / 42;
          if ((k === 1 || k === 3) && Math.abs(t - 0.5) < 0.09) continue;   // the middle pocket
          const p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
          const r = radiusAt(p[0], p[1]);
          const length = Math.trunc(hiR * r);
          const prof = [];
          for (let step = 0; step < length; step++) {
            const x = Math.round(p[0] + n[0] * step), y = Math.round(p[1] + n[1] * step);
            if (x < 0 || y < 0 || x >= width || y >= height) break;
            prof.push(data[y * width + x]);
          }
          if (prof.length < length) continue;
          const lo = Math.trunc(loR * r);
          let best = lo;
          if (k === 0 || k === 2) {
            // far: steepest rise; near: steepest fall
            let bestG = k === 0 ? -Infinity : Infinity;
            for (let s = lo; s < prof.length - 1; s++) {
              const gr = prof[s + 1] - prof[s];
              if (k === 0 ? gr > bestG : gr < bestG) { bestG = gr; best = s; }
            }
          } else {
            let bestV = Infinity;
            for (let s = lo; s < length - Math.trunc(r); s++) if (prof[s] < bestV) { bestV = prof[s]; best = s; }
          }
          pts.push([p[0] + n[0] * best, p[1] + n[1] * best]);
          radii.push(r);
        }
        let line = pts.length >= 8 ? robustLine(pts, radii.map(r => r * SnookerVision.NOSE_INLIER), d) : null;
        if (!line) {
          // One side the picture doesn't show clearly (uneven light along it, a player in the way)
          // is taken the usual cushion width in from the outline, so the other three are still
          // used. Two or more missing: the outline isn't to be trusted either.
          estimated[k] = true;
          if (++missing > 1) return null;
          const inset = SnookerVision.RAIL_OUTLINE_RADII, ra = radiusAt(a[0], a[1]), rb = radiusAt(b[0], b[1]);
          const q0 = [a[0] + n[0] * inset * ra, a[1] + n[1] * inset * ra], q1 = [b[0] + n[0] * inset * rb, b[1] + n[1] * inset * rb];
          const l = hypot(q1[0] - q0[0], q1[1] - q0[1]);
          line = { p: [(q0[0] + q1[0]) / 2, (q0[1] + q1[1]) / 2], u: [(q1[0] - q0[0]) / l, (q1[1] - q0[1]) / l] };
        }
        lines.push(line);
      }
      if (missing) {
        // The main camera is square on to the table: the far and near noses run the same way, the
        // side ones mirror each other. An estimated side that doesn't (the outline bent by a player
        // over it) is as wrong as that outline.
        const k = estimated.indexOf(true), u = lines[k].u, o = lines[(k + 2) % 4].u;
        const w = k % 2 ? [-o[0], o[1]] : o;
        if (Math.abs(u[0] * w[0] + u[1] * w[1]) < Math.cos(SnookerVision.NOSE_MAX_TILT * Math.PI / 180)) return null;
      }
      const corners = [0, 1, 2, 3].map(i => intersectLines(lines[(i + 3) % 4], lines[i]));
      return corners.some(p => !p) ? null : corners;
    }

    /**
     * Where each pocket opening actually is on this frame, or null when a player covers it.
     * The jaw is still on the cloth; the opening is a short dark run just outside it, always
     * next to the light pocket leather. A dark mass with no leather nearby is not a hole.
     * jaws: camera-view points. radiusAt(x, y): expected ball radius in pixels.
     */
    pocketOpenings(frame, jaws, radiusAt) {
      const hsv = toHSV(frame);
      const data = hsv.data, cols = hsv.cols, rows = hsv.rows;
      const at = (x, y) => {
        const i = (y * cols + x) * 3;
        return [data[i], data[i + 1], data[i + 2]];
      };
      const centre = jaws.reduce((s, p) => [s[0] + p[0], s[1] + p[1]], [0, 0]).map(v => v / jaws.length);
      const openings = jaws.map(jaw => {
        const radius = Math.max(radiusAt(jaw[0], jaw[1]), 6);
        let away = [jaw[0] - centre[0], jaw[1] - centre[1]];
        const n = Math.hypot(away[0], away[1]);
        if (n < 1) return null;
        away = [away[0] / n, away[1] / n];
        let run = null, hit = null;
        for (let dist = 0; dist < 4.5 * radius; dist++) {
          const x = Math.round(jaw[0] + away[0] * dist), y = Math.round(jaw[1] + away[1] * dist);
          if (x < 1 || y < 1 || x >= cols - 1 || y >= rows - 1) break;
          const [hue, sat, val] = at(x, y);
          const cloth = hue >= 32 && hue <= 95 && sat >= 45;
          const dark = val < 115 && !cloth && val < 170;
          // The leather facing of a middle pocket is only a pixel or two past the gap
          const leather = val >= 175 && sat <= 90 && (hue <= 40 || hue >= 160);
          if (dark) {
            if (run === null) run = dist;
            if (dist - run >= 3 && run >= 0.4 * radius) {
              hit = [jaw[0] + away[0] * (run + 0.4 * radius), jaw[1] + away[1] * (run + 0.4 * radius)];
              break;
            }
          } else if (run !== null && leather && run >= 0.35 * radius) {
            hit = [jaw[0] + away[0] * run, jaw[1] + away[1] * run];
            break;
          } else {
            run = null;
          }
        }
        if (hit && !leatherNear(at, cols, rows, hit, 1.3 * radius)) hit = null;
        return hit;
      });
      hsv.delete();
      return openings;
    }

    /**
     * Areas covered by something reaching in over the table edge (a player, an arm):
     * big non-cloth regions touching the table edge. Thin cues are opened away first.
     * Returns {rows, cols, data: Uint8Array} (1 = covered).
     */
    occluderMask(frame, ballR) {
      const hsv = toHSV(frame);
      const nonCloth = inRange3(hsv, GREEN_LO, GREEN_HI);
      hsv.delete();
      {
        const d = nonCloth.data, t = this.tableMask.data;
        for (let i = 0; i < d.length; i++) d[i] = (255 - d[i]) & t[i];
      }
      const size = Math.max(Math.trunc(ballR * 0.8) | 1, 3);
      const kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(size, size));
      const opened = morphOpen(nonCloth, kernel);
      del(nonCloth, kernel);
      const k7 = cv.Mat.ones(7, 7, cv.CV_8U), eroded = new cv.Mat();
      cv.erode(this.tableMask, eroded, k7);
      const labels = new cv.Mat(), stats = new cv.Mat(), cents = new cv.Mat();
      const n = cv.connectedComponentsWithStats(opened, labels, stats, cents);
      const minArea = 6 * Math.PI * ballR * ballR;
      const touches = new Uint8Array(n);
      const L = labels.data32S, T = this.tableMask.data, E = eroded.data;
      for (let i = 0; i < L.length; i++) if (L[i] && T[i] && !E[i]) touches[L[i]] = 1;
      const big = new Uint8Array(n);
      const st = stats.data32S;
      for (let i = 1; i < n; i++) big[i] = touches[i] && st[i * 5 + cv.CC_STAT_AREA] >= minArea ? 1 : 0;
      const data = new Uint8Array(L.length);
      for (let i = 0; i < L.length; i++) data[i] = big[L[i]];
      const out = { rows: opened.rows, cols: opened.cols, data };
      del(opened, k7, eroded, labels, stats, cents);
      return out;
    }

    /**
     * Tracking-only uncertainty mask. Work at <=480 px wide: unlike occluderMask,
     * this includes disconnected hands/cues and must not change findBalls output.
     * Remove established balls before measuring connected non-cloth components.
     * Returns a pixel lookup in ORIGINAL frame coordinates; owns no live cv.Mat.
     */
    trackingOccluderMask(frame, innerPoly, radiusAt, tracks) {
      const scale = Math.min(1, 480 / frame.cols);
      const small = new cv.Mat();
      cv.resize(frame, small, new cv.Size(Math.round(frame.cols * scale), Math.round(frame.rows * scale)), 0, 0, cv.INTER_NEAREST);
      const sx = small.cols / frame.cols, sy = small.rows / frame.rows;
      const hsv = toHSV(small), raw = inRange3(hsv, GREEN_LO, GREEN_HI);
      const play = fillPolyMask(small.rows, small.cols, innerPoly.map(([x, y]) => [x * sx, y * sy]));
      const d = raw.data, p = play.data;
      for (let i = 0; i < d.length; i++) d[i] = p[i] & (255 - d[i]);
      let established = 0;
      for (const t of tracks) {
        if (!t.confirmed || t.uncertain) continue;
        established++;
        cv.circle(raw, new cv.Point(Math.round(t.pos[0] * sx), Math.round(t.pos[1] * sy)),
                  Math.ceil(t.r * scale * 1.25), new cv.Scalar(0), -1);
      }
      const labels = new cv.Mat(), stats = new cv.Mat(), centres = new cv.Mat();
      const n = cv.connectedComponentsWithStats(raw, labels, stats, centres);
      const big = new Uint8Array(n), st = stats.data32S, c = centres.data64F;
      for (let i = 1; i < n; i++) {
        const r = radiusAt(c[2 * i] / sx, c[2 * i + 1] / sy) * scale;
        // Before any tracks are established, touching reds still form multi-ball
        // components. Once their discs can be removed, smaller clipped hands count.
        const ballAreas = established ? 3 : 6;
        big[i] = st[i * 5 + cv.CC_STAT_AREA] > ballAreas * Math.PI * r * r ? 255 : 0;
      }
      const L = labels.data32S;
      for (let i = 0; i < d.length; i++) d[i] = big[L[i]];
      const radius = Math.ceil(1.5 * scale * Math.max(...innerPoly.map(([x, y]) => radiusAt(x, y))));
      const kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(2 * radius + 1, 2 * radius + 1));
      const grown = new cv.Mat();
      cv.dilate(raw, grown, kernel);
      const data = Uint8Array.from(grown.data), rows = small.rows, cols = small.cols;
      del(small, hsv, raw, play, labels, stats, centres, kernel, grown);
      return (x, y) => {
        const xx = Math.floor(x * sx), yy = Math.floor(y * sy);
        return xx >= 0 && yy >= 0 && xx < cols && yy < rows && data[yy * cols + xx] !== 0;
      };
    }

    /**
     * Second look for the green ball (faint edge: blur, small size, compression). It is either
     * clearly bluer than the cloth, or only a little bluer but greyer, depending on the broadcast.
     */
    findGreenBall(frame, innerPoly, radiusAt, clothHue, clothSat, known) {
      const h = frame.rows, w = frame.cols;
      const hsv = toHSV(frame);
      const raw = new cv.Mat(h, w, cv.CV_8UC1);
      {
        const s = hsv.data, d = raw.data;
        for (let i = 0, j = 0; j < d.length; i += 3, j++) {
          const hue = s[i], sat = s[i + 1], val = s[i + 2];
          const bluer = hue >= clothHue + 8;
          const greyer = hue >= clothHue + 4 && sat <= 0.9 * clothSat;
          d[j] = ((bluer || greyer) && hue <= 95 && sat >= 60 && val >= 45) ? 255 : 0;
        }
      }
      // The middle of a candidate is as blue as the blue ball: it is that ball, its circle missed
      const hueAt = (x, y, rr) => {
        const vals = [];
        for (let yy = Math.round(y - rr); yy <= Math.round(y + rr); yy++) for (let xx = Math.round(x - rr); xx <= Math.round(x + rr); xx++) {
          if (xx < 0 || yy < 0 || xx >= w || yy >= h || (xx - x) ** 2 + (yy - y) ** 2 > rr * rr) continue;
          vals.push(hsv.data[3 * (yy * w + xx)]);
        }
        return vals.length ? median(vals) : 0;
      };
      const play = fillPolyMask(h, w, innerPoly);
      andInPlace(raw, play);
      play.delete();
      const kernel = cv.Mat.ones(3, 3, cv.CV_8U);
      const mask = morphOpen(raw, kernel);
      del(raw, kernel);
      const contours = contoursOf(mask);
      mask.delete();
      let best = null;
      for (const c of contours) {
        const { center, radius: r } = cv.minEnclosingCircle(c);
        const x = center.x, y = center.y, rExp = radiusAt(x, y), area = cv.contourArea(c);
        c.delete();
        // Roughly ball-sized (the shaded half may be lost) and roundish
        if (r < 0.4 * rExp || r > 1.4 * rExp || area < 0.2 * Math.PI * rExp * rExp) continue;
        if (area / (Math.PI * r * r) < 0.45) continue;
        if (known.some(b => hypot(x - b[0], y - b[1]) < b[2])) continue;
        if (hueAt(x, y, 0.5 * rExp) > clothHue + SnookerVision.GREEN_MAX_HUE_ABOVE_CLOTH) continue;
        if (!best || area > best[0]) best = [area, x, y, rExp];
      }
      hsv.delete();
      return best ? best.slice(1) : null;
    }

    /**
     * Fits the whole outline of the ball near (x, y): a ball's lower half is in shade, so a
     * bright-patch detection sits too high and too small. Looks for a ball-sized circle in the colour
     * difference from the surrounding cloth (upscaled first if the ball is small). Returns [x, y, r] or null.
     */
    refineCircle(frame, x, y, rExp, fitRadius = 14) {
      const h = frame.rows, w = frame.cols;
      const R = Math.trunc(2.5 * rExp) + 2;
      const x0 = Math.max(Math.trunc(x) - R, 0), y0 = Math.max(Math.trunc(y) - R, 0);
      const x1 = Math.min(Math.trunc(x) + R, w), y1 = Math.min(Math.trunc(y) + R, h);
      if (x1 - x0 < 8 || y1 - y0 < 8) return null;
      const view = frame.roi(new cv.Rect(x0, y0, x1 - x0, y1 - y0));
      const k = Math.max(1, fitRadius / rExp);
      let roi;
      if (k > 1) { roi = new cv.Mat(); cv.resize(view, roi, new cv.Size(0, 0), k, k, cv.INTER_CUBIC); }
      else roi = view.clone();
      view.delete();
      const rk = rExp * k;
      const hsv = toHSV(roi), lab = toLab(roi);
      const cloth = inRange3(hsv, GREEN_LO, GREEN_HI);
      hsv.delete();
      if (cv.countNonZero(cloth) < 10) { del(roi, lab, cloth); return null; }
      const ref = [0, 1, 2].map(c => maskedMedian(lab, c, cloth));
      const diff = new cv.Mat(roi.rows, roi.cols, cv.CV_8UC1);
      {
        const a = lab.data, d = diff.data;
        for (let i = 0, j = 0; j < d.length; i += 3, j++) {
          const p = a[i] - ref[0], q = a[i + 1] - ref[1], s = a[i + 2] - ref[2];
          d[j] = Math.min(255, Math.sqrt(p * p + q * q + s * s) * 3);
        }
      }
      del(roi, lab, cloth);
      const blurred = new cv.Mat(), circles = new cv.Mat();
      cv.GaussianBlur(diff, blurred, new cv.Size(5, 5), 1.5);
      cv.HoughCircles(blurred, circles, cv.HOUGH_GRADIENT_ALT, 1.5, rk, 150, 0.4, Math.trunc(rk * 0.75), Math.ceil(rk * 1.25));
      del(diff, blurred);
      const cd = circles.data32F, cx = (x - x0) * k, cy = (y - y0) * k;
      let best = null;
      for (let i = 0; i + 2 < cd.length; i += 3) {
        const d = hypot(cd[i] - cx, cd[i + 1] - cy);
        if (!best || d < best[0]) best = [d, cd[i], cd[i + 1], cd[i + 2]];
      }
      circles.delete();
      if (!best || best[0] > 0.8 * rk) return null;
      return [best[1] / k + x0, best[2] / k + y0, best[3] / k];
    }

    /** A second, finer Hough grid for a native-resolution patch. The caller only uses
     * this when native pixels add information, and fuses it with the first estimate. */
    refineBallCentre(frame, x, y, r) {
      const fit = this.refineCircle(frame, x, y, r, 28);
      return fit && hypot(fit[0] - x, fit[1] - y) <= 0.3 * r ? fit : null;
    }

    /** True if the ball-sized disc at (x, y) is almost entirely bare cloth. */
    isClothAt(frame, x, y, r) {
      const h = frame.rows, w = frame.cols;
      const rr = Math.max(Math.trunc(r * 0.8), 2);
      const x0 = Math.max(Math.trunc(x) - rr, 0), y0 = Math.max(Math.trunc(y) - rr, 0);
      const x1 = Math.min(Math.trunc(x) + rr + 1, w), y1 = Math.min(Math.trunc(y) + rr + 1, h);
      if (x1 <= x0 || y1 <= y0) return false;
      const roi = frame.roi(new cv.Rect(x0, y0, x1 - x0, y1 - y0));
      const hsv = toHSV(roi);
      const g = inRange3(hsv, GREEN_LO, GREEN_HI);
      const frac = cv.countNonZero(g) / (g.rows * g.cols);
      del(roi, hsv, g);
      return frac > 0.85;
    }

    /** Median HSV and Lab of the ball's inner disc, ignoring specular highlights. */
    ballColorFeatures(frame, x, y, r) {
      const h = frame.rows, w = frame.cols;
      const rr = Math.max(Math.trunc(r * 0.6), 2);
      const x0 = Math.max(Math.trunc(x) - rr, 0), y0 = Math.max(Math.trunc(y) - rr, 0);
      const x1 = Math.min(Math.trunc(x) + rr + 1, w), y1 = Math.min(Math.trunc(y) + rr + 1, h);
      if (x1 <= x0 || y1 <= y0) return null;
      const roi = frame.roi(new cv.Rect(x0, y0, x1 - x0, y1 - y0));
      const patch = roi.clone();
      roi.delete();
      const disc = cv.Mat.zeros(patch.rows, patch.cols, cv.CV_8UC1);
      cv.circle(disc, new cv.Point(Math.trunc(x) - x0, Math.trunc(y) - y0), rr, new cv.Scalar(255), -1);
      const hsv = toHSV(patch), lab = toLab(patch);
      const H = hsv.data, Lb = lab.data, D = disc.data;
      let pix = [];
      for (let j = 0; j < D.length; j++) {
        if (D[j]) pix.push([H[3 * j], H[3 * j + 1], H[3 * j + 2], Lb[3 * j], Lb[3 * j + 1], Lb[3 * j + 2]]);
      }
      del(patch, disc, hsv, lab);
      const keep = pix.filter(p => !(p[2] > 220 && p[1] < 70));
      if (keep.length > 5) pix = keep;
      const med = c => median(pix.map(p => p[c]));
      return { hsv: [med(0), med(1), med(2)], lab: [med(3), med(4), med(5)] };
    }

    /**
     * Colour labels: red, yellow, green, brown, blue, pink, black, white, unknown, or "cloth"
     * (not a ball). Red/pink/brown are judged relative to the median red-ish ball; only one
     * ball of each colour exists, so duplicates keep the strongest candidate.
     */
    classifyBalls(frame, balls, clothHue = null) {
      const feats = balls.map(b => this.ballColorFeatures(frame, b[0], b[1], b[2]));
      const labels = [], scores = [], reddish = [];
      feats.forEach((f, i) => {
        if (!f) { labels.push('unknown'); scores.push(0); return; }
        const [hh, ss, vv] = f.hsv, [L, A, B] = f.lab;
        let label = 'unknown', score = 0;
        if (clothHue !== null && vv < 45 && ss > 230 && Math.abs(hh - clothHue) < 12) {
          label = 'cloth';                  // deep-green darkness: shadow between clustered balls
        } else if (vv < 45) {
          label = 'black'; score = 45 - vv;
        } else if (L > 150 && ss < 120) {
          // Bright and pale: the cue ball, or a glossy pink washed out by strong lighting. The white
          // is neutral-to-cream (Lab a* 110-124; an over-exposed white reads 128 but has no colour),
          // while a pink keeps a red tint however pale it gets.
          if (A < 126 || (A < 130 && ss < 12)) { label = 'white'; score = (130 - A) * 4 + (L - ss) / 10; }  // least red wins
          else { label = 'reddish'; reddish.push(i); }
        } else if (L > 140 && ss < 160 && A < 122 && B < 188 && hh >= 25 && hh <= 50) {
          // A cream cue ball under a green cast (cloth reflected in it, a tinted broadcast): far more
          // saturated than a neutral white, but still yellow-green and with no red in it at all.
          // The yellow ball is more orange and far more saturated; over-exposed it loses its orange
          // (hue 30, a* 110) but stays strongly yellow (sat 167+, Lab b* 200+; this white: b* ~172).
          label = 'white'; score = (130 - A) * 4 + (L - ss) / 10;
        } else if (ss < 60 && vv < 150) {
          label = 'cloth';                  // dark grey: no ball is grey (clothing, cue, shadowed hand)
        } else if (hh >= 95 && hh <= 130) {
          label = 'blue'; score = ss;
        } else if (clothHue !== null && Math.abs(hh - clothHue) < 8) {
          label = 'cloth';
        } else if (hh >= 50 && hh < 95) {
          label = 'green'; score = ss;
        } else if (hh >= 16 && hh < 40 && vv > 170) {
          label = 'yellow'; score = vv;
        } else if (hh < 40 || hh >= 140) {
          label = 'reddish'; reddish.push(i);  // includes dull orange/olive: the brown
        }
        labels.push(label); scores.push(score);
      });

      let ref = SnookerVision.DEFAULT_RED_LAB;
      if (reddish.length >= 4) ref = [0, 1, 2].map(c => median(reddish.map(i => feats[i].lab[c])));
      for (const i of reddish) {
        const [L, A, B] = feats[i].lab;
        const pinkScore = (ref[2] - B) + 0.3 * (L - ref[0]);
        const brownScore = ref[1] - A;
        if (ref[2] - B > 10 && L > ref[0]) { labels[i] = 'pink'; scores[i] = pinkScore; }
        else if (brownScore > 10) { labels[i] = 'brown'; scores[i] = brownScore; }
        else { labels[i] = 'red'; scores[i] = 0; }
      }

      for (const colour of ['white', 'yellow', 'green', 'brown', 'blue', 'pink', 'black']) {
        const idx = labels.map((l, i) => l === colour ? i : -1).filter(i => i >= 0);
        if (idx.length > 1) {
          const best = idx.reduce((a, b) => scores[b] > scores[a] ? b : a);
          for (const i of idx) if (i !== best) labels[i] = (colour === 'pink' || colour === 'brown') ? 'red' : 'unknown';
        }
      }
      return labels;
    }
  }
  SnookerVision.MIN_TABLE_AREA = 0.08;
  SnookerVision.CLOTH_BRIGHTNESS = 145.0;
  SnookerVision.MIN_DETECT_RADIUS = 11.0;
  SnookerVision.DEFAULT_RED_LAB = [90.0, 178.0, 165.0];

  // ---- TableLock ------------------------------------------------------------

  /**
   * Remembers the camera views that show the whole table (up to maxViews). A view is
   * learned when the same full-table outline holds steady for a few frames (corners =
   * median over them); later frames match a known view by overlap of the table area.
   */
  class TableLock {
    constructor(framesNeeded = 8, iouThreshold = 0.8, maxViews = 4) {
      this.framesNeeded = framesNeeded;
      this.iouThreshold = iouThreshold;
      this.maxViews = maxViews;
      this.views = [];
      this.reset();
    }

    reset() {
      for (const v of this.views || []) del(v.fullMask);
      this.views = [];       // {corners, fullMask (cv.Mat), small (Uint8Array)}
      this.active = null;
      this._candidates = [];
    }

    get locked() { return this.views.length > 0; }
    get corners() { return this.active !== null ? this.views[this.active].corners : null; }
    get mask() { return this.active !== null ? this.views[this.active].fullMask : null; }

    static small(mask) {
      const m = new cv.Mat();
      cv.resize(mask, m, new cv.Size(TableLock.SMALL_W, TableLock.SMALL_H), 0, 0, cv.INTER_NEAREST);
      const out = Uint8Array.from(m.data, v => v > 0 ? 1 : 0);
      m.delete();
      return out;
    }

    _addView(corners, rows, cols) {
      // Use the corner quadrilateral as the table area: the outline in this frame may lack a hidden corner
      const fullMask = fillPolyMask(rows, cols, corners.map(([x, y]) => [Math.round(x), Math.round(y)]));
      if (this.views.length >= this.maxViews) del(this.views.shift().fullMask);
      const small = TableLock.small(fullMask);
      this.views.push({ corners, fullMask, small, ring: TableLock.ring(small) });
      this.active = this.views.length - 1;
    }

    lockManual(corners, rows, cols) {
      this.reset();
      this._addView(corners.map(([x, y]) => [x, y]), rows, cols);
    }

    /** The thin band a little outside a view's table area (small-mask pixels): rail, not cloth. */
    static ring(small) {
      const W = TableLock.SMALL_W, H = TableLock.SMALL_H, out = new Uint8Array(small.length);
      const within = (x, y, R) => {
        for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
          const xx = x + dx, yy = y + dy;
          if (xx >= 0 && yy >= 0 && xx < W && yy < H && small[yy * W + xx]) return true;
        }
        return false;
      };
      // A little way out, so the cloth's own ragged edge doesn't fall in the band
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        if (!small[y * W + x] && !within(x, y, TableLock.RING_GAP) && within(x, y, TableLock.RING_GAP + TableLock.RING)) out[y * W + x] = 1;
      }
      return out;
    }

    /**
     * Is this known view still what the camera shows? Judged from where the green is, not from
     * the table's outline, which people around the table keep breaking: the table area must still
     * be mostly cloth (players cover part of it), and the band just outside it must still be rail
     * rather than cloth (in a close-up of the table, or from another camera, cloth runs across it).
     */
    _inPlace(view, green) {
      let area = 0, cloth = 0, band = 0, bandCloth = 0;
      for (let j = 0; j < green.length; j++) {
        if (view.small[j]) { area++; cloth += green[j]; }
        else if (view.ring[j]) { band++; bandCloth += green[j]; }
      }
      if (!area || !band) return false;
      // How much cloth the band shows in this view normally (remembered from the first look)
      if (view.bandRef === undefined) view.bandRef = bandCloth / band;
      return cloth / area >= TableLock.MIN_CLOTH && bandCloth / band <= view.bandRef + TableLock.MAX_BAND_CLOTH;
    }

    static sortCorners(quad) {
      const pts = quad.slice().sort((a, b) => a[1] - b[1]);
      const top = pts.slice(0, 2).sort((a, b) => a[0] - b[0]);
      const bottom = pts.slice(2).sort((a, b) => b[0] - a[0]);
      return [...top, ...bottom].map(([x, y]) => [x, y]);
    }

    _plausibleFullTable(corners, rows, cols, portrait) {
      if (!portrait) return true;
      const [tl, tr, br, bl] = corners;
      // Broadcast views look down the table: a trapezoid narrowing towards the far end
      if (hypot(tr[0] - tl[0], tr[1] - tl[1]) > 0.9 * hypot(br[0] - bl[0], br[1] - bl[1])) return false;
      // A table cut off by the frame edge (zoomed-in shot) has fake corners
      const margin = 0.01 * Math.max(rows, cols);
      return corners.every(([x, y]) => x >= margin && y >= margin && x <= cols - margin && y <= rows - margin);
    }

    /** Feed one frame's detection. Returns true if the frame shows a known full-table view. */
    observe(isTable, quad, tableMask, portrait, green = null, rows = 0, cols = 0) {
      const was = this.active;
      this.active = null;
      // A known view still in place: no need for this frame's outline at all
      if (green && this.views.length) {
        const order = this.views.map((_, i) => i).sort((a, b) => (b === was) - (a === was));
        for (const i of order) {
          const v = this.views[i];
          if (v.fullMask.rows === rows && v.fullMask.cols === cols && this._inPlace(v, green)) {
            this.active = i; this._candidates = []; return true;
          }
        }
      }
      if (!isTable || !tableMask) { this._candidates = []; return false; }

      const small = TableLock.small(tableMask);
      let best = null, bestIou = 0;
      this.views.forEach((v, i) => {
        if (v.fullMask.rows !== tableMask.rows || v.fullMask.cols !== tableMask.cols) return;
        let inter = 0, union = 0;
        for (let j = 0; j < small.length; j++) { const a = v.small[j], b = small[j]; inter += a & b; union += a | b; }
        const iou = union ? inter / union : 0;
        if (iou > bestIou) { best = i; bestIou = iou; }
      });
      if (best !== null && bestIou >= this.iouThreshold) { this.active = best; this._candidates = []; return true; }

      if (!quad || quad.length !== 4) { this._candidates = []; return false; }
      const corners = TableLock.sortCorners(quad);
      if (!this._plausibleFullTable(corners, tableMask.rows, tableMask.cols, portrait)) { this._candidates = []; return false; }
      const diag = hypot(tableMask.rows, tableMask.cols);
      const last = this._candidates[this._candidates.length - 1];
      if (last && Math.max(...corners.map((c, i) => hypot(c[0] - last[i][0], c[1] - last[i][1]))) > 0.015 * diag) {
        this._candidates = [];  // camera still moving, start over
      }
      this._candidates.push(corners);
      if (this._candidates.length < this.framesNeeded) return false;
      const med = [0, 1, 2, 3].map(i => [median(this._candidates.map(c => c[i][0])), median(this._candidates.map(c => c[i][1]))]);
      this._addView(med, tableMask.rows, tableMask.cols);
      this._candidates = [];
      return true;
    }
  }

  TableLock.SMALL_W = 480; TableLock.SMALL_H = 270;
  TableLock.RING_GAP = 1;          // small-mask pixels between the table area and the band
  TableLock.RING = 2;              // band width in small-mask pixels
  TableLock.MIN_CLOTH = 0.55;      // of the table area still showing cloth
  TableLock.MAX_BAND_CLOTH = 0.25; // more of the band showing cloth than usual: not this view

  // Where to look for each cushion's nose, in ball radii in from the green outline, and how far
  // off the fitted line (radii) a sample may be and still count
  SnookerVision.NOSE_SEARCH = [0.4, 4.0];
  SnookerVision.NOSE_INLIER = 0.3;
  // A side whose nose can't be found: the usual cushion width in from the outline (geometry's
  // RAIL_OUTLINE, 35 mm), in ball radii (26.25 mm)
  SnookerVision.RAIL_OUTLINE_RADII = 35 / 26.25;
  // The green ball's hue above the cloth's: 10-25 in the test broadcasts, the blue ball's 39-48
  SnookerVision.GREEN_MAX_HUE_ABOVE_CLOTH = 32;
  // The second try at a cushion line: how far its direction may be off the outline's (degrees) and
  // how many of the samples must agree. A player over a corner bends the outline and leaves a
  // minority of samples on the wrong edge, tilted against it: 全台_1, 67% and 3.7 degrees.
  SnookerVision.NOSE_MAX_TILT = 2.5;
  SnookerVision.PAIR_AGREE = 0.7;
  // Grey levels below the bed's brightness that still count as bed when looking for a gap between a
  // ball and a cushion
  SnookerVision.GAP_TOLERANCE = 4;
  // An unrecognised circle whose centre is closer than this many radii to another ball is part of it
  SnookerVision.DUPLICATE_GAP = 1.2;
  // _recoverBlobs: a patch at least this far from the cloth (3 x Lab distance) and this solid
  SnookerVision.BLOB_MIN_DIFF = 90;
  SnookerVision.BLOB_MIN_FILL = 0.6;

  S.SnookerVision = SnookerVision;
  S.TableLock = TableLock;
  S.median = median;
  S.expandPolygon = expandPolygon;
})(typeof self !== 'undefined' ? self : globalThis);
