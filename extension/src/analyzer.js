/*
 * Per-frame pipeline for a live stream. JavaScript port of analyzer.py.
 * All coordinates are frame pixels; `now` is in seconds.
 *
 * States:
 *   locking     no full-table view learned yet
 *   other_view  camera is on a player, a close-up, or part of the table: draw nothing
 *   moving      evidence of balls rolling: draw nothing until they settle
 *   settled     balls are still: plan and draw the selected shot
 */
(function (root) {
  'use strict';
  const S = root.Snooker = root.Snooker || {};

  class SnookerAnalyzer {
    constructor(detectInterval = 0.2) {
      this.detectInterval = detectInterval;
      this.vision = new S.SnookerVision();
      this.geometry = new S.SnookerGeometry();
      this.lock = new S.TableLock();
      this.tracker = new S.BallTracker();
      this.reset();
    }

    reset() {
      this.lock.reset();
      this.tracker.reset();
      this.geometry.clearHomography();
      this.clearTarget();
      this.state = 'locking';
      this._lastDetect = null;
      this._frameShape = null;
      this._view = null;
      this._carryTarget = null;  // {pos: top-down, colour} to re-find after a camera switch
      this._cueSeen = null;      // {id, pos} of the cue ball on the previous frame
    }

    clearTarget() {
      this._pocketPref = null;  // pocket chosen for the current target, kept while it stays sensible
      this.targetId = null;
      this._targetStart = null;
      this.plan = null;
      this._planKey = null;
      this.noPocket = false;
    }

    // --- user actions ----------------------------------------------------

    toggleOrientation() {
      this.geometry.portrait = !this.geometry.portrait;
      this._calibrate(this._view);
      this._planKey = null;
    }

    /**
     * Maps the table for a view: from the cushion noses found in the picture when this is the
     * main broadcast view and they could be found (once per view, from its first frame), else
     * from the green outline with the usual cushion width assumed.
     */
    _calibrate(view, frame = null) {
      const outline = this.lock.corners;
      this.geometry.calibrate(outline);
      if (view && frame && this.geometry.portrait && view.noses === undefined) {
        view.noses = this.vision.findNoses(frame, outline, (x, y) => this.geometry.ballRadiusPx(x, y));
      }
      const noses = view && this.geometry.portrait ? view.noses : null;
      if (noses) this.geometry.calibrate(outline, noses);
    }

    /** Selects the ball nearest to a click (frame pixels). Returns the track or null. */
    selectTarget(point) {
      const track = this.tracker.nearest(point);
      const cue = this.cueBall;
      if (!track || (cue && track.id === cue.id)) return null;
      this.targetId = track.id;
      this._targetStart = track.pos.slice();
      this._planKey = null;
      this._pocketPref = null;
      if (this.state === 'settled') this._updatePlan();
      return track;
    }

    get target() { return this.targetId !== null ? (this.tracker.tracks.get(this.targetId) || null) : null; }
    get cueBall() { return this.tracker.cueBall(); }

    // --- per frame ---------------------------------------------------------

    /** frame: detection RGB cv.Mat; full: optional same-frame native RGB, same aspect ratio.
     * Both mats are borrowed, never retained. Without additional pixels the existing
     * upscaled detector remains the estimate; interpolating it again is not new evidence. */
    process(frame, now, full = null) {
      const shape = frame.rows + 'x' + frame.cols;
      if (this._frameShape !== null && shape !== this._frameShape) this.reset();
      this._frameShape = shape;

      const { ok, quad } = this.vision.detectMainView(frame);
      const isMain = this.lock.observe(ok, quad, this.vision.tableMask, this.geometry.portrait,
                                        this.vision.greenSmall, frame.rows, frame.cols);
      if (isMain) {
        const view = this.lock.views[this.lock.active];
        if (view !== this._view) this._switchView(view, frame);
      }
      if (!isMain) {
        this.state = this.lock.locked ? 'other_view' : 'locking';
        this.plan = null;
        this._planKey = null;
        return;
      }

      // Detect inside the locked table area, so a player leaning over doesn't reshape it
      this.vision.tableMask = this.lock.mask;
      if (this._lastDetect === null || now - this._lastDetect >= this.detectInterval) {
        this._lastDetect = now;
        this._detect(frame, now, full);
      }

      if (this._carryTarget && this.tracker.balls().length) this._refindTarget();

      // The selected ball was potted or knocked away: drop the selection
      let target = this.target;
      if (this.targetId !== null &&
          (!target || Math.hypot(target.pos[0] - this._targetStart[0], target.pos[1] - this._targetStart[1]) > target.r)) {
        this.clearTarget();
        target = null;
      }

      // The ball the lines start from has jumped: that is movement even while its track is
      // still tentative (a cue ball first seen beside the bridge hand, then struck).
      const cueNow = this.cueBall;
      if (cueNow && this._cueSeen && this._cueSeen.id === cueNow.id &&
          Math.hypot(cueNow.pos[0] - this._cueSeen.pos[0], cueNow.pos[1] - this._cueSeen.pos[1]) > cueNow.r) {
        this.tracker.noteMotion(now, 'cue-jumped', cueNow.pos[0], cueNow.pos[1]);
      }
      this._cueSeen = cueNow ? { id: cueNow.id, pos: cueNow.pos.slice() } : null;

      if (!this.tracker.settled(now)) {
        this.state = 'moving';
        this.plan = null;
        this._planKey = null;
        return;
      }
      this.state = 'settled';

      this._updatePlan(frame);
    }

    /** frame: this frame's picture, to see whether the object ball is against a cushion. Without
     * it (a click between frames) the plan is drawn now and redone on the next frame. */
    _updatePlan(frame = null) {
      const target = this.target, cue = this.cueBall;
      if (!target || !cue) { this.plan = null; return; }
      const key = [this.tracker.version, this.targetId, cue.id, this.geometry.portrait].join('/');
      if (key !== this._planKey) {
        const touching = frame
          ? this.vision.touchesCushion(frame, target.pos, target.r, this.geometry.playingArea())
          : false;
        this._planKey = frame ? key : null;
        this.plan = this.geometry.planShot(cue.pos, target.pos, this.tracker.balls().map(t => t.pos),
                                           this._pocketPref, 75, touching);
        this.noPocket = this.plan === null;
        if (this.plan) this._pocketPref = this.plan.pocketIndex;
      }
    }


    _switchView(view, frame = null) {
      // A different camera angle: ball positions on screen all change
      const target = this.target;
      if (target && this.geometry.M) this._carryTarget = { pos: this.geometry.toTopDown(target.pos), colour: target.colour };
      this._view = view;
      this._calibrate(view, frame);
      this.tracker.reset();
      this.targetId = null;
      this._targetStart = null;
      this._planKey = null;
      this._lastDetect = null;
      this._cueSeen = null;
    }

    _refindTarget() {
      const { pos, colour } = this._carryTarget;
      this._carryTarget = null;
      let best = null;
      for (const t of this.tracker.balls()) {
        if (t.colour !== colour) continue;
        const td = this.geometry.toTopDown(t.pos);
        const d = Math.hypot(td[0] - pos[0], td[1] - pos[1]);
        if (d < 2 * this.geometry.ballRadius && (!best || d < best[0])) best = [d, t];
      }
      if (best) { this.targetId = best[1].id; this._targetStart = best[1].pos.slice(); }
    }

    _detect(frame, now, full = null) {
      const geo = this.geometry;
      const area = geo.playingArea(), radiusAt = (x, y) => geo.ballRadiusPx(x, y);
      const dets = this.vision.findBalls(frame, area, radiusAt,
                                         (x, y) => geo.atPocketMouth(x, y));
      const native = full || frame, sx = native.cols / frame.cols, sy = native.rows / frame.rows;
      const occluded = this.vision.trackingOccluderMask(frame, area, radiusAt, this.tracker.tracks.values());
      const isolated = dets.map(b => !dets.some(other => other !== b && Math.hypot(other[0] - b[0], other[1] - b[1]) < 1.25 * (other[2] + b[2])));
      for (const [i, b] of sx > 1 ? dets.entries() : []) {
        // Touching/overlapping silhouettes cannot safely determine an individual centre.
        if (!isolated[i] || occluded(b[0], b[1])) continue;
        const centre = this.vision.refineBallCentre(native, (b[0] + 0.5) * sx - 0.5, (b[1] + 0.5) * sy - 0.5, radiusAt(b[0], b[1]) * sx);
        // Pixel-centre resize convention, then equal-weight fusion: both estimates have
        // silhouette/lighting bias, so a second fit must not wholly replace the first.
        if (centre) { b[0] = (b[0] + (centre[0] + 0.5) / sx - 0.5) / 2; b[1] = (b[1] + (centre[1] + 0.5) / sy - 0.5) / 2; }
      }
      this.tracker.update(dets, now, (x, y, r) => this.vision.isClothAt(frame, x, y, r), occluded);
    }

    /** Plain-data snapshot for the page overlay. */
    snapshot() {
      const cue = this.cueBall, target = this.target;
      return {
        state: this.state,
        lastMotion: this.tracker.motionEvent,
        lastUncertain: this.tracker.uncertainEvent,
        views: this.lock.views.length,
        corners: this.lock.corners,
        balls: this.tracker.balls().map(t => ({ id: t.id, x: t.pos[0], y: t.pos[1], r: t.r, colour: t.colour, visible: t.visible })),
        cueId: cue ? cue.id : null,
        targetId: target ? target.id : null,
        targetColour: target ? target.colour : null,
        plan: this.state === 'settled' ? this.plan : null,
        noPocket: this.state === 'settled' && this.noPocket,
        portrait: this.geometry.portrait,
      };
    }
  }

  S.SnookerAnalyzer = SnookerAnalyzer;
})(typeof self !== 'undefined' ? self : globalThis);
