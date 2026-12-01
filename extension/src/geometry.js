/*
 * Table geometry and shot planning. JavaScript port of geometry.py.
 * Points are [x, y] arrays. "Top-down" coordinates are millimetres x scale on a
 * flat table; "camera" coordinates are frame pixels.
 */
(function (root) {
  'use strict';
  const S = root.Snooker = root.Snooker || {};

  const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1]];
  const mul = (a, k) => [a[0] * k, a[1] * k];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
  const norm = a => Math.hypot(a[0], a[1]);
  const cross = (a, b) => a[0] * b[1] - a[1] * b[0];
  const pointSegDist = (p, a, b) => {
    const ab = sub(b, a), l2 = dot(ab, ab);
    const t = l2 === 0 ? 0 : Math.min(1, Math.max(0, dot(sub(p, a), ab) / l2));
    return norm(sub(p, add(a, mul(ab, t))));
  };
  /** Shortest distance between segments p1-q1 and p2-q2 (0 if they cross). */
  const segDist = (p1, q1, p2, q2) => {
    const r = sub(q1, p1), s = sub(q2, p2), den = cross(r, s);
    if (Math.abs(den) > 1e-12) {
      const t = cross(sub(p2, p1), s) / den, u = cross(sub(p2, p1), r) / den;
      if (t >= 0 && t <= 1 && u >= 0 && u <= 1) return 0;
    }
    return Math.min(pointSegDist(p1, p2, q2), pointSegDist(q1, p2, q2), pointSegDist(p2, p1, q1), pointSegDist(q2, p1, q1));
  };

  function applyH(M, p) {
    const x = p[0], y = p[1];
    const w = M[6] * x + M[7] * y + M[8];
    return [(M[0] * x + M[1] * y + M[2]) / w, (M[3] * x + M[4] * y + M[5]) / w];
  }

  function perspective(src, dst) {
    const a = cv.matFromArray(4, 1, cv.CV_32FC2, src.flat());
    const b = cv.matFromArray(4, 1, cv.CV_32FC2, dst.flat());
    const M = cv.getPerspectiveTransform(a, b);
    const out = Array.from(M.data64F);
    a.delete(); b.delete(); M.delete();
    return out;
  }

  /**
   * Maps between the broadcast picture and a flat, top-down table in real millimetres (x scale).
   * All shot geometry is done top-down and only the results are mapped back to the picture.
   *
   * Calibration, measured against colours sitting on their spots in real frames:
   * - The four corners found in the picture are the outer edge of the green cushion cloth. That edge
   *   is up at about ball-centre height, so the mapping is the plane ball centres move in: a ball's
   *   visible centre maps straight to its table position (mean error ~12 mm).
   * - That outer edge is RAIL mm outside the cushion nose (the edge of the playing area).
   */
  class SnookerGeometry {
    constructor() {
      this.TABLE_WIDTH = 3569;   // playing area between cushion noses, mm
      this.TABLE_HEIGHT = 1778;
      // Cushion nose to the outer edge of the green found in the picture, when the corners mapped
      // are that outline; 0 when they are the playing area's own corners (see calibrate)
      this.RAIL_OUTLINE = 35;
      this.RAIL = this.RAIL_OUTLINE;
      this.CUSHION = this.RAIL;  // from the mapped rectangle's edge to the playing area
      this.scale = 0.4;
      this.portrait = true;
      this.M = null;
      this.Minv = null;
      this._updateDst();
    }

    _updateDst() {
      // The main broadcast camera looks down the length of the table: TL->TR is a short side
      const long = Math.trunc((this.TABLE_WIDTH + 2 * this.RAIL) * this.scale);
      const short = Math.trunc((this.TABLE_HEIGHT + 2 * this.RAIL) * this.scale);
      [this.targetW, this.targetH] = this.portrait ? [short, long] : [long, short];
      const w = this.targetW, h = this.targetH;
      this.dstPts = [[0, 0], [w, 0], [w, h], [0, h]];
      // Pocket reference points: the corners of the playing area (where the two cushion nose lines
      // meet) and the middle of each long-side nose line. See pocketAim for the opening.
      const m = this.CUSHION * this.scale;
      const middles = this.portrait ? [[m, h / 2], [w - m, h / 2]] : [[w / 2, m], [w / 2, h - m]];
      this.pockets = [[m, m], [w - m, m], [w - m, h - m], [m, h - m], ...middles];
    }

    /**
     * Maps the table from the camera view. outline: the green outline's corners (the outer edge of
     * the cushions), whose playing area is RAIL_OUTLINE mm further in on every side. noses: the
     * playing area's own corners where they could be found in the picture (vision.findNoses);
     * those are used when given, with nothing assumed about the cushions' width.
     */
    calibrate(outline, noses = null) {
      this.RAIL = noses ? 0 : this.RAIL_OUTLINE;
      this.CUSHION = this.RAIL;
      this._updateDst();
      this.updateHomography(noses || outline);
    }

    setOrientation(portrait, srcPts = null) {
      this.portrait = portrait;
      this._updateDst();
      if (srcPts) this.updateHomography(srcPts);
    }

    get ballRadius() { return 52.5 / 2 * this.scale; }

    updateHomography(srcPts) {
      if (!srcPts || srcPts.length !== 4) return false;
      this.M = perspective(srcPts, this.dstPts);
      this.Minv = perspective(this.dstPts, srcPts);
      return true;
    }

    clearHomography() { this.M = null; this.Minv = null; }

    toTopDown(p) { return this.M ? applyH(this.M, p) : null; }
    toCamera(p) { return this.Minv ? applyH(this.Minv, p) : null; }

    /** Table position of a ball from its visible centre (the mapping is the ball-centre plane). */
    ballToTopDown(p) { return this.toTopDown([p[0], p[1]]); }
    /** Picture position of a ball centre at a table position. */
    ballToCamera(td) { return this.toCamera(td); }

    /** Camera-view polygon of the playing area (inside the cushion noses). */
    playingArea() {
      const m = this.CUSHION * this.scale, w = this.targetW, h = this.targetH;
      return [[m, m], [w - m, m], [w - m, h - m], [m, h - m]].map(p => this.toCamera(p));
    }

    /** Top-down positions of the two jaw points of a pocket: the ends of its opening. */
    pocketJaws(index) {
      const ref = this.pockets[index], w = this.targetW, h = this.targetH;
      if (index < 4) {
        const a = SnookerGeometry.CORNER_JAW * this.scale;
        return [[ref[0] + (ref[0] < w / 2 ? a : -a), ref[1]], [ref[0], ref[1] + (ref[1] < h / 2 ? a : -a)]];
      }
      const half = SnookerGeometry.MIDDLE_OPENING / 2 * this.scale;
      return this.portrait ? [[ref[0], ref[1] - half], [ref[0], ref[1] + half]] : [[ref[0] - half, ref[1]], [ref[0] + half, ref[1]]];
    }

    /** Top-down middle of the hole itself, out past the jaws: where a potted ball ends up. */
    pocketHole(index) {
      const ref = this.pockets[index];
      const sx = Math.sign(ref[0] - this.targetW / 2), sy = Math.sign(ref[1] - this.targetH / 2);
      const out = index < 4 ? [sx, sy] : (this.portrait ? [sx, 0] : [0, sy]);
      return add(ref, mul(out, SnookerGeometry.HOLE_DEPTH * this.scale / norm(out)));
    }

    /** Mouth segment a ball centre may cross: at least a radius in from both jaws. Null if narrower than the ball. */
    pocketGate(index) {
      const [j1, j2] = this.pocketJaws(index);
      const gap = sub(j2, j1), glen = norm(gap), R = this.ballRadius;
      if (glen <= 2 * R) return null;
      const u = mul(gap, 1 / glen);
      return [add(j1, mul(u, R)), sub(j2, mul(u, R))];
    }

    /**
     * The cushion noses either side of a pocket, as segments running from each jaw away from the
     * opening. Only these exist: across the mouth itself there is no cushion to hit.
     */
    pocketCushions(index) {
      const ref = this.pockets[index], L = this.targetW + this.targetH;
      return this.pocketJaws(index).map(j => {
        const d = sub(j, ref);
        return [j, add(j, mul(d, L / norm(d)))];
      });
    }

    /**
     * True if a ball centre running from target through mouth point G (and on into the pocket,
     * a diameter past the mouth, by which point it is dropping) stays a radius clear of both
     * cushions and their jaw ends. A ball run along a cushion is limited by that cushion on one
     * side and by the far jaw on the other.
     */
    _pathEnters(index, target, G) {
      const d = sub(G, target), n = norm(d);
      if (n < 1e-9) return false;
      const end = add(G, mul(d, 2 * this.ballRadius / n));
      return this.pocketCushions(index).every(([a, b]) => segDist(target, end, a, b) >= this.ballRadius - 1e-6);
    }

    /**
     * Where to send a ball at `target` (top-down) to pot it in pocket `index`.
     *
     * A ball has a width, so a pocket is not a point to aim at: the ball's centre can cross the
     * mouth anywhere along a stretch that keeps it a radius clear of the cushions and jaws (see
     * _pathEnters). Which part of that stretch to aim at depends on the angle, as any player
     * knows: straight in, the middle; coming in at an angle, towards the outer side, the jaw away
     * from the cushion the ball runs along, because touching the near jaw or cushion knocks the
     * ball out. The shift grows with the angle, OUTER_BIAS of the way to the outer end at 45
     * degrees. A ball touching a cushion is the exception: it simply rolls parallel to it.
     *
     * Returns {aim, end, margin, gate0, gate1}: the centre's path runs target -> aim and on to end
     * inside the pocket; gate0/gate1 is the stretch of the mouth that goes in from here (null, with
     * negative margin, when none does); margin is its half-width in mm, how much room there is.
     */
    pocketAim(index, target, touching = false) {
      const gate = this.pocketGate(index);
      if (!gate) return null;
      const [g0, g1] = gate, span = sub(g1, g0), N = 80;
      let lo = -1, hi = -1;
      for (let i = 0; i <= N; i++) {
        if (!this._pathEnters(index, target, add(g0, mul(span, i / N)))) continue;
        if (lo < 0) lo = i;
        hi = i;
      }
      let aim, margin, fg0 = null, fg1 = null;
      if (lo < 0) {
        aim = mul(add(g0, g1), 0.5);
        margin = -1;
      } else {
        fg0 = add(g0, mul(span, lo / N));
        fg1 = add(g0, mul(span, hi / N));
        const centre = mul(add(fg0, fg1), 0.5);
        margin = this._lateralRoom(target, centre, fg0, fg1) / this.scale;
        aim = this._outerAim(index, target, centre, fg0, fg1, touching);
      }
      let d = sub(aim, target);
      const dist = norm(d);
      if (dist < 1e-6) return null;
      d = mul(d, 1 / dist);
      // Draw on to the point of the path nearest the middle of the hole the ball drops into
      const end = add(aim, mul(d, Math.max(dot(sub(this.pocketHole(index), aim), d), 0)));
      return { aim, end, margin, gate0: fg0, gate1: fg1 };
    }

    /** Direction straight into pocket `index` (top-down unit vector, pointing out of the table). */
    pocketAxis(index) {
      const ref = this.pockets[index];
      const sx = Math.sign(ref[0] - this.targetW / 2), sy = Math.sign(ref[1] - this.targetH / 2);
      const out = index < 4 ? [sx, sy] : (this.portrait ? [sx, 0] : [0, sy]);
      return mul(out, 1 / norm(out));
    }

    /**
     * The aim within the stretch fg0-fg1 that goes in: its middle for a straight-in ball, moved
     * towards the outer end (the end on the far side of the pocket's axis from the ball) as the
     * angle of approach grows, OUTER_BIAS of the way there at 45 degrees and beyond.
     */
    _outerAim(index, target, centre, fg0, fg1, touching = false) {
      const along = touching ? this._frozenLine(index, target, fg0, fg1) : null;
      if (along) return along;
      const axis = this.pocketAxis(index);
      const d = sub(centre, target), n = norm(d);
      if (n < 1e-9) return centre;
      const angle = Math.acos(Math.min(1, Math.max(-1, dot(d, axis) / n)));
      const f = Math.min(angle / (Math.PI / 4), 1) * SnookerGeometry.OUTER_BIAS;
      const side = cross(axis, sub(target, centre));
      const outer = Math.sign(cross(axis, sub(fg0, centre))) === -Math.sign(side) ? fg0 : fg1;
      return add(centre, mul(sub(outer, centre), f));
    }

    /**
     * For a ball touching a cushion (the picture shows no cloth between them, see
     * vision.touchesCushion): it rolls along that cushion, so its line is the one through the ball
     * parallel to the nearer of this pocket's cushions, where that crosses the stretch that goes in.
     * Null if that line misses the stretch.
     */
    _frozenLine(index, target, fg0, fg1) {
      let near = null;
      for (const [a, b] of this.pocketCushions(index)) {
        const u = mul(sub(b, a), 1 / norm(sub(b, a)));
        const off = Math.abs(cross(u, sub(target, a)));
        if (dot(sub(target, a), u) > 0 && (!near || off < near.off)) near = { off, u };
      }
      // Only the cushion the ball is actually against: within a ball's width of it
      if (!near || near.off > 2 * this.ballRadius) return null;
      const u = near.u, g = sub(fg1, fg0), den = cross(u, g);
      if (Math.abs(den) < 1e-9) return null;
      const t = cross(u, sub(target, fg0)) / den;
      // The stretch is sampled, so a ball just touching can land a hair outside it
      if (t < -0.05 || t > 1.05) return null;
      return add(fg0, mul(g, Math.min(1, Math.max(0, t))));
    }

    /** Half-width (top-down units) of the mouth segment about `aim`, seen across the path from target. */
    _lateralRoom(target, aim, g0, g1) {
      const d = sub(aim, target);
      const nlen = norm(d);
      if (nlen < 1e-9 || !g0 || !g1) return -this.ballRadius;
      const n = [-d[1] / nlen, d[0] / nlen];
      const w0 = Math.abs(dot(sub(g0, aim), n));
      const w1 = Math.abs(dot(sub(g1, aim), n));
      return Math.min(w0, w1);
    }

    /**
     * True if a camera-view point sits in a pocket (from the nose reference point out to the hole).
     * No resting ball can be centred there, but the cream pocket leather of some venues looks just
     * like a ball. A ball against both cushions in a corner is ~1.41 radii from the corner point;
     * against a cushion, 1 radius from a middle one.
     */
    atPocketMouth(x, y) {
      const p = this.toTopDown([x, y]);
      return this.pockets.some((ref, i) => {
        const seg = sub(this.pocketHole(i), ref);
        const t = Math.min(1, Math.max(0, dot(sub(p, ref), seg) / Math.max(dot(seg, seg), 1e-9)));
        return norm(sub(p, add(ref, mul(seg, t)))) < (i < 4 ? 1.3 : 0.9) * this.ballRadius;
      });
    }

    /**
     * How hard it is to pot target into pocket `index` from cue (top-down), or null if it can't go.
     * Aiming error grows with both distances and with 1 / cos(cut), and matters more the less spare
     * opening the pocket shows from the ball's angle. Returns {difficulty, cut, aim, end, margin}.
     */
    pocketDifficulty(cue, target, index, maxCutDeg = 75, touching = false) {
      const aimed = this.pocketAim(index, target, touching);
      if (!aimed || aimed.margin < SnookerGeometry.MIN_POCKET_MARGIN) return null;
      const shot = sub(target, cue), pot = sub(aimed.aim, target);
      const d1 = norm(shot), d2 = norm(pot);
      if (d1 === 0 || d2 === 0) return null;
      const cut = Math.acos(Math.min(1, Math.max(-1, dot(shot, pot) / (d1 * d2)))) * 180 / Math.PI;
      if (cut > maxCutDeg) return null;
      const difficulty = (d1 + this.ballRadius) * d2 / (Math.cos(cut * Math.PI / 180) * aimed.margin);
      return Object.assign({ difficulty, cut }, aimed);
    }

    /** Expected on-screen ball radius at a camera-view position. */
    ballRadiusPx(x, y) {
      const c = this.toTopDown([x, y]);
      const a = this.toCamera([c[0] - this.ballRadius, c[1]]);
      const b = this.toCamera([c[0] + this.ballRadius, c[1]]);
      return norm(sub(a, b)) / 2;
    }

    /** Where a ball rolling from start along direction first touches a cushion (top-down). */
    rayToCushion(start, direction) {
      const m = this.CUSHION * this.scale + this.ballRadius;
      const lo = [m, m], hi = [this.targetW - m, this.targetH - m];
      let tMax = Infinity;
      for (const axis of [0, 1]) {
        if (direction[axis] > 0) tMax = Math.min(tMax, (hi[axis] - start[axis]) / direction[axis]);
        else if (direction[axis] < 0) tMax = Math.min(tMax, (lo[axis] - start[axis]) / direction[axis]);
      }
      if (!isFinite(tMax)) return start;
      return add(start, mul(direction, Math.max(tMax, 0)));
    }

    /**
     * Indices of balls (top-down) a ball rolling start->end would hit: within one diameter of its path.
     * Only balls in front of the start count (t > 0). A ball touching the start from behind, or sitting
     * just off to the side behind the direction of travel, is not in the way — projection used to be
     * clamped into [0, 1], so a ball a shade under one diameter behind the object ball was called a
     * blocker. A ball overlapping the end point still counts (the ghost-ball position is occupied).
     */
    blockers(start, end, balls) {
      const seg = sub(end, start), len2 = dot(seg, seg);
      const hits = [];
      const limit = 2 * this.ballRadius;
      balls.forEach((b, i) => {
        if (len2 < 1e-12) return;
        const t = dot(sub(b, start), seg) / len2;
        if (t <= 1e-6) return;
        const closest = t >= 1 ? end : add(start, mul(seg, t));
        if (norm(sub(closest, b)) < limit) hits.push(i);
      });
      return hits;
    }

    /** Camera-view polygon of the one-ball-wide strip swept from start to end. */
    corridor(start, end) {
      const d = sub(end, start), n = norm(d);
      if (n === 0) return null;
      const side = mul([-d[1], d[0]], this.ballRadius / n);
      return [add(start, side), add(end, side), sub(end, side), sub(start, side)].map(p => this.toCamera(p));
    }

    /** Aim / pot lines and the stun (90 degree) cue-ball path, all top-down. */
    calculateTrajectories(cue, target, pocket) {
      const potVec = sub(pocket, target), potDist = norm(potVec);
      if (potDist === 0) return null;
      const potUnit = mul(potVec, 1 / potDist);
      const impact = sub(target, mul(potUnit, this.ballRadius * 2));   // ghost-ball position
      const coll = sub(target, impact), cu = mul(coll, 1 / norm(coll));
      let tangent = [-cu[1], cu[0]];
      if (dot(tangent, sub(impact, cue)) < 0) tangent = mul(tangent, -1);
      return { impact, cuePath: [impact, this.rayToCushion(impact, tangent)] };
    }

    /**
     * Centre line, or another line in the feasible mouth interval if the centre is blocked.
     * The replacement maximises the smaller of "room to the interval edge" and "room past the
     * nearest ball", so it stays clear of both the blocker and the jaw/cushion limit.
     * Balls here are top-down centres, already with pocket-leather detections removed.
     */
    _pickPath(cue, target, index, rated, balls) {
      const evalAim = (aim) => {
        const res = this.calculateTrajectories(cue, target, aim);
        if (!res) return null;
        const aimHits = this.blockers(cue, res.impact, balls);
        const potHits = this.blockers(target, aim, balls);
        const shot = sub(target, cue), pot = sub(aim, target);
        const d1 = norm(shot), d2 = norm(pot);
        if (d1 === 0 || d2 === 0) return null;
        const cut = Math.acos(Math.min(1, Math.max(-1, dot(shot, pot) / (d1 * d2)))) * 180 / Math.PI;
        // The centre line keeps the interval half-width as its margin. A line moved off it to dodge
        // a ball only keeps the room left to the nearer edge.
        const edge = this._lateralRoom(target, aim, rated.gate0, rated.gate1) / this.scale;
        const margin = norm(sub(aim, rated.aim)) < 1e-4 ? rated.margin : edge;
        const limit = 2 * this.ballRadius;
        let slack = Infinity;
        for (const [a, b] of [[cue, res.impact], [target, aim]]) {
          const seg = sub(b, a), len2 = dot(seg, seg);
          if (len2 < 1e-12) continue;
          for (const ball of balls) {
            const t = dot(sub(ball, a), seg) / len2;
            if (t <= 1e-6) continue;
            const closest = t >= 1 ? b : add(a, mul(seg, t));
            slack = Math.min(slack, (norm(sub(closest, ball)) - limit) / this.scale);
          }
        }
        const dir = mul(pot, 1 / d2);
        const end = add(aim, mul(dir, Math.max(dot(sub(this.pocketHole(index), aim), dir), 0)));
        return {
          aim, end, res, aimHits, potHits, cut, margin, slack,
          blocked: aimHits.length + potHits.length > 0,
          difficulty: (d1 + this.ballRadius) * d2 / (Math.cos(cut * Math.PI / 180) * Math.max(margin, 0.25)),
          score: Math.min(margin, slack),
        };
      };
      const centre = evalAim(rated.aim);
      if (!centre) return null;
      if (!centre.blocked || !rated.gate0) return centre;
      let best = null;
      const span = sub(rated.gate1, rated.gate0);
      for (let i = 0; i <= 24; i++) {
        const ev = evalAim(add(rated.gate0, mul(span, i / 24)));
        if (!ev || ev.blocked) continue;
        if (!best || ev.score > best.score) best = ev;
      }
      return best || centre;
    }

    /**
     * Chooses a pocket and checks both ball paths for obstructions (camera coordinates in/out).
     * Picks the easiest pot whose paths are clear; if all are blocked, the easiest with blocked=true.
     * prefer: the pocket index chosen last time, kept unless another is clearly easier, so the
     * drawing doesn't flip between two similar pockets from frame to frame.
     * touching: the object ball is against a cushion in the picture (vision.touchesCushion), so it
     * rolls along it.
     */
    planShot(cueCam, targetCam, ballsCam, prefer = null, maxCutDeg = 75, touching = false) {
      const cue = this.ballToTopDown(cueCam), target = this.ballToTopDown(targetCam);
      const others = [];
      for (const b of ballsCam) {
        const td = this.ballToTopDown(b);
        // Skip the cue ball and the object ball themselves (and any double detection of them). Checked
        // on screen too: along the table's length the picture is so foreshortened that a few pixels of
        // detection noise is more than a ball's width on the table.
        const nearTd = Math.min(norm(sub(td, cue)), norm(sub(td, target))) <= this.ballRadius * 1.5;
        const nearPx = [cueCam, targetCam].some(c => norm(sub(b, c)) <= 1.5 * this.ballRadiusPx(c[0], c[1]));
        if (!(nearTd || nearPx)) others.push([td, b]);
      }
      const othersTd = others.map(o => o[0]);
      const plans = [];
      this.pockets.forEach((_, index) => {
        const rated = this.pocketDifficulty(cue, target, index, maxCutDeg, touching);
        if (!rated || !rated.gate0) return;
        // Pocket leather is not a ball. atPocketMouth is the same test vision uses to drop it;
        // a detection that still lands on the leather must not block the pot.
        const live = [];
        others.forEach((o, i) => { if (!this.atPocketMouth(o[1][0], o[1][1])) live.push(i); });
        const chosen = this._pickPath(cue, target, index, rated, live.map(i => othersTd[i]));
        const aimHits = chosen.aimHits.map(k => live[k]);
        const potHits = chosen.potHits.map(k => live[k]);
        const hitIds = [...new Set([...aimHits, ...potHits])].sort((a, b) => a - b);
        const endCam = this.toCamera(chosen.end);
        plans.push({
          pocketIndex: index,
          difficulty: chosen.difficulty,
          cutDeg: chosen.cut,
          marginMm: chosen.margin,
          pocket: endCam,
          aimPoint: this.toCamera(chosen.aim),
          jaws: this.pocketJaws(index).map(j => this.toCamera(j)),
          aim: [cueCam, this.toCamera(chosen.res.impact)],
          pot: [targetCam, endCam],
          cuePath: chosen.res.cuePath.map(p => this.toCamera(p)),
          aimCorridor: this.corridor(cue, chosen.res.impact),
          potCorridor: this.corridor(target, chosen.aim),
          blockers: hitIds.map(i => others[i][1]),
          blocked: hitIds.length > 0,
          aimBlocked: aimHits.length > 0,
          potBlocked: potHits.length > 0,
        });
      });
      if (!plans.length) return null;
      plans.sort((a, b) => (a.blocked - b.blocked) || (a.difficulty - b.difficulty));
      const best = plans[0];
      const kept = plans.find(p => p.pocketIndex === prefer && p.blocked === best.blocked && p.difficulty <= 1.3 * best.difficulty);
      return kept || best;
    }
  }
  // Pocket openings (mm). A corner pocket's jaws leave the nose lines CORNER_JAW from the corner, an
  // opening of CORNER_JAW * sqrt(2) = 89 mm across; a middle pocket is MIDDLE_OPENING wide.
  SnookerGeometry.CORNER_JAW = 63;
  SnookerGeometry.MIDDLE_OPENING = 105;
  SnookerGeometry.MIN_POCKET_MARGIN = 4;   // mm of spare opening needed either side of the ball's path
  SnookerGeometry.HOLE_DEPTH = 45;         // mm from the nose lines out to the middle of the hole
  // How far towards the outer end of the stretch that goes in to aim a ball run along a cushion
  // (0 = always the middle, 1 = the very edge, just clearing the far jaw)
  SnookerGeometry.OUTER_BIAS = 0.7;

  S.SnookerGeometry = SnookerGeometry;
})(typeof self !== 'undefined' ? self : globalThis);
