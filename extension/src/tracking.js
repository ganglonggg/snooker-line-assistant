/*
 * Ball tracking across frames of a live stream. JavaScript port of tracking.py.
 * - Balls keep a stable id and a colour decided by majority vote over recent frames; a
 *   detection only continues a track of a compatible colour (a white is never a red).
 * - A vanished ball is only forgotten when bare cloth shows where it was (potted/moved);
 *   if something covers it (a player leaning over), its last position is kept.
 * - "Settled" means nothing moved for settleTime seconds; lines are only drawn then.
 */
(function (root) {
  'use strict';
  const S = root.Snooker = root.Snooker || {};

  // Colours that one ball can plausibly flicker between from frame to frame
  const FAMILY = { red: 'reddish', pink: 'reddish', brown: 'reddish' };
  /** Can a track labelled a be the same ball as a detection labelled b? */
  function compatible(a, b) {
    if (a === 'unknown' || b === 'unknown') return true;
    return (FAMILY[a] || a) === (FAMILY[b] || b);
  }

  class Track {
    constructor(id, pos, r, colour, now, uncertain = false) {
      this.id = id;
      this.pos = pos.slice();
      this.positionSamples = 1;
      this.shown = pos.slice();   // position the last shot plan was computed from
      this.suspect = false;       // last detection was a jump: move if it happens again
      this.uncertain = uncertain; // born beside an occluder; cannot assert motion or block a shot
      this.clearHits = uncertain ? 0 : 1;
      this.stillHits = 0;         // detections running at the same spot while uncertain
      this.r = r;
      this.votes = new Map([[colour, 1]]);
      this.recent = [colour];   // latest labels (up to 15); the colour follows these
      this.hits = 1;
      this.misses = 0;            // detections running in which it wasn't found (see greenMissesNeeded)
      this.lastSeen = now;
      this.visible = true;
    }
    get colour() {
      // Majority of the recent labels, ignoring "unknown" unless that's all there is
      const counts = new Map();
      for (const c of this.recent) counts.set(c, (counts.get(c) || 0) + 1);
      const sorted = [...counts.entries()].sort((a, b) => b[1] - a[1] || this.recent.indexOf(a[0]) - this.recent.indexOf(b[0]));
      for (const [c] of sorted) if (c !== 'unknown') return c;
      return 'unknown';
    }
    get confirmed() { return this.hits >= 2; }
    vote(colour) {
      this.votes.set(colour, (this.votes.get(colour) || 0) + 1);
      this.recent.push(colour);
      if (this.recent.length > 15) this.recent.shift();
    }
    recentCount(colour) { return this.recent.filter(c => c === colour).length; }
  }

  class BallTracker {
    // moveTol: movement (in ball radii) between detections that counts as moving. Smaller shifts are
    // detection noise on a still ball and are smoothed out instead of making the lines jump.
    constructor(moveTol = 0.6, settleTime = 0.6, matchRadius = 1.5) {
      this.moveTol = moveTol;
      this.settleTime = settleTime;
      this.matchRadius = matchRadius;
      this.stillHitsNeeded = 8;    // about 1.6 s at the usual detection interval
      this.minGain = 1 / 60;       // floor on the averaging gain for a still ball's position
      this.greenMissesNeeded = 3;  // detections running without the green ball before it counts as gone
      this.transientWindow = 0.5;  // seconds; a little over two detection intervals
      this.reset();
    }

    reset() {
      this.tracks = new Map();
      this.nextId = 0;
      this.lastMotion = null;
      this.motionEvent = null;
      this.uncertainEvent = null;
      this._lastTransient = null;  // when a one-off detection last gave way to bare cloth
      this.version = 0;
    }

    /** isOccluded tests the tracking mask, independently of ball recognition. */
    update(detections, now, isClothAt, isOccluded = () => false) {
      let moved = false, changed = false, event = null;
      const freeDets = new Set(detections.map((_, i) => i));
      const freeTracks = new Set(this.tracks.keys());
      const doubtful = (t, x, y, reason) => {
        this.uncertainEvent = { reason, x, y, t: now, trackId: t.id };
      };
      // A partially covered outline is not a new ball centre. Bare cloth at the OLD
      // position overrides this veto, including a white struck beside a bridge hand.
      // A detection seen once that then gives way to bare cloth may be a rolling ball, or a
      // one-off false circle (compression noise, a cue tip). A rolling ball does it again at
      // the next detection; noise is sporadic. So it takes two within transientWindow.
      const transient = (x, y) => {
        const again = this._lastTransient !== null && now - this._lastTransient <= this.transientWindow;
        this._lastTransient = now;
        if (again) { moved = true; event = { reason: 'transient-cleared', x, y, t: now }; }
        else this.uncertainEvent = { reason: 'transient-once', x, y, t: now, trackId: null };
      };
      const holdCovered = (t, x, y, r, d) => {
        if (!t.confirmed || t.uncertain || !isOccluded(x, y) || d >= 3 * Math.max(r, t.r) ||
            isClothAt(t.pos[0], t.pos[1], t.r)) return false;
        t.visible = false;
        t.suspect = false;
        doubtful(t, x, y, 'covered-position-held');
        return true;
      };
      const observe = (t, x, y, r, colour, d) => {
        if (!t.confirmed && isOccluded(x, y)) t.uncertain = true;
        if (t.uncertain) {
          t.clearHits = !isOccluded(x, y) ? (d <= this.moveTol * r ? t.clearHits + 1 : 1) : 0;
          // Something that stays put for stillHits detections running is a ball even inside the
          // mask: a pack of touching reds is one big non-cloth blob, and until its balls are
          // established (and so cut out of the mask) it looks like a player. A hand passing
          // over the table doesn't hold still that long.
          t.stillHits = d <= this.moveTol * r ? t.stillHits + 1 : 0;
          if (t.clearHits >= 3 || t.stillHits >= this.stillHitsNeeded) { t.uncertain = false; changed = true; }
          else doubtful(t, x, y, 'uncertain-detection');
        }
        if (this._seen(t, r, colour, now)) changed = true;
      };

      // Greedy nearest-first matching. A detection right on top of a track is the same ball even if
      // its colour label flickered (a warm-lit white read as brown for a frame, say).
      let pairs = [];
      for (const [tid, t] of this.tracks) {
        detections.forEach(([x, y, r, colour], di) => {
          const d = Math.hypot(x - t.pos[0], y - t.pos[1]);
          const sameSpot = d < this.moveTol * Math.max(r, t.r);
          if (d < this.matchRadius * Math.max(r, t.r) && (compatible(t.colour, colour) || sameSpot)) pairs.push([d, tid, di]);
        });
      }
      pairs.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
      for (const [d, tid, di] of pairs) {
        if (!freeTracks.has(tid) || !freeDets.has(di)) continue;
        const t = this.tracks.get(tid);
        const [x, y, r, colour] = detections[di];
        if (holdCovered(t, x, y, r, d)) {
          freeTracks.delete(tid); freeDets.delete(di);
          continue;
        }
        const cleared = d > this.moveTol * r && !t.uncertain && isClothAt(t.pos[0], t.pos[1], t.r);
        // A real move shows up in two detections running (a struck ball keeps going); a one-off
        // jump is a detection glitch
        if (d > this.moveTol * r && (t.suspect || cleared)) {
          const wasConfirmed = t.confirmed;
          if (this._move(t, x, y) || (cleared && wasConfirmed)) { moved = true; event = { reason: 'track-moved', x, y, t: now }; }
          else if (cleared) transient(x, y);
          changed = true;
        } else if (d > this.moveTol * r) {
          t.suspect = true;
        } else {
          t.suspect = false;
          // Accumulate accepted still observations instead of retaining an EMA noise floor.
          // ... but never so stiff that a ball nudged by less than moveTol takes minutes to follow
          const gain = Math.max(1 / ++t.positionSamples, this.minGain);
          t.pos = [t.pos[0] + gain * (x - t.pos[0]), t.pos[1] + gain * (y - t.pos[1])];
          if (Math.hypot(t.pos[0] - t.shown[0], t.pos[1] - t.shown[1]) > Math.max(0.1, 0.03 * r)) { t.shown = t.pos.slice(); changed = true; }
        }
        observe(t, x, y, r, colour, d);
        freeTracks.delete(tid);
        freeDets.delete(di);
      }

      // Second pass: a ball that vanished from its spot while a new one appeared close by has simply
      // rolled there (too far for the first pass, e.g. the last slow roll before stopping). Without
      // this the old spot would be kept as a "covered" ball: a phantom next to the real one.
      pairs = [];
      for (const tid of freeTracks) {
        const t = this.tracks.get(tid);
        for (const di of freeDets) {
          const [x, y, r, colour] = detections[di];
          const d = Math.hypot(x - t.pos[0], y - t.pos[1]);
          if (d < 3 * Math.max(r, t.r) && compatible(t.colour, colour)) pairs.push([d, tid, di]);
        }
      }
      pairs.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
      for (const [d, tid, di] of pairs) {
        if (!freeTracks.has(tid) || !freeDets.has(di)) continue;
        const t = this.tracks.get(tid);
        const [x, y, r, colour] = detections[di];
        if (holdCovered(t, x, y, r, d)) {
          freeTracks.delete(tid); freeDets.delete(di);
          continue;
        }
        const cleared = !t.uncertain && isClothAt(t.pos[0], t.pos[1], t.r);
        const wasConfirmed = t.confirmed;
        if (this._move(t, x, y) || (cleared && wasConfirmed)) { moved = true; event = { reason: 'track-moved', x, y, t: now }; }
        else if (cleared) transient(x, y);
        observe(t, x, y, r, colour, d);
        changed = true;
        freeTracks.delete(tid);
        freeDets.delete(di);
      }

      // Not seen this time: gone if the cloth shows through, otherwise covered
      for (const tid of freeTracks) {
        const t = this.tracks.get(tid);
        let bare = !t.uncertain && isClothAt(t.pos[0], t.pos[1], t.r);
        // The green ball is cloth-coloured, so "bare cloth here" proves nothing about it, and
        // it is the ball most easily missed for a frame. It is only gone after several misses.
        if (bare && t.confirmed && t.colour === 'green' && ++t.misses < this.greenMissesNeeded) bare = false;
        if (t.uncertain || !t.confirmed || bare) {
          if (!t.uncertain && bare && t.confirmed) {
            moved = true;
            event = { reason: 'track-removed', x: t.pos[0], y: t.pos[1], t: now };
          } else if (!t.uncertain && bare) transient(...t.pos);
          else doubtful(t, ...t.pos, 'uncertain-removed');
          this.tracks.delete(tid);
          changed = true;
        } else {
          t.visible = false;
        }
      }

      for (const di of freeDets) {
        const [x, y, r, colour] = detections[di];
        const t = new Track(this.nextId, [x, y], r, colour, now, isOccluded(x, y));
        this.tracks.set(this.nextId, t);
        if (t.uncertain) doubtful(t, x, y, 'uncertain-appeared');
        this.nextId++;
        changed = true;
      }

      // Confirmation alone says nothing about movement. A one-frame ball whose old
      // position becomes bare cloth is positive evidence instead (transient-cleared).

      if (moved || this.lastMotion === null) this.lastMotion = now;
      if (event) this.motionEvent = event;
      if (changed) this.version++;
    }

    /** Evidence of movement found outside update() (the analyzer watching the cue ball). */
    noteMotion(now, reason, x, y) {
      this.lastMotion = now;
      this.motionEvent = { reason, x, y, t: now };
    }

    /** Moves a track to a new spot; returns true if that counts as a ball moving. */
    _move(t, x, y) {
      t.pos = [x, y];
      t.positionSamples = 1;
      t.shown = [x, y];
      t.suspect = false;
      return t.confirmed && !t.uncertain;
    }

    /** Records a sighting; returns true if the track had been hidden (so the drawing changes). */
    _seen(t, r, colour, now) {
      t.r = r;
      t.vote(colour);
      t.hits++;
      t.lastSeen = now;
      t.misses = 0;
      const wasHidden = !t.visible;
      t.visible = true;
      return wasHidden;
    }

    settled(now) { return this.lastMotion !== null && now - this.lastMotion >= this.settleTime && this.tracks.size > 0; }

    balls() { return [...this.tracks.values()].filter(t => t.confirmed && !t.uncertain); }

    cueBall() {
      // A cue can first appear beside a bridge hand after switching cameras. It may
      // anchor a plan while tentative, but is still excluded from the blocker list.
      const whites = [...this.tracks.values()].filter(t => t.confirmed && t.colour === 'white' && (!t.uncertain || t.visible));
      if (!whites.length) return null;
      // Prefer an established white over any tentative bright patch beside the player.
      const key = t => [t.uncertain ? 0 : 1, t.visible ? 1 : 0, t.recentCount('white')];
      return whites.reduce((a, b) => { const ka = key(a), kb = key(b); return (kb[0] - ka[0] || kb[1] - ka[1] || kb[2] - ka[2]) > 0 ? b : a; });
    }

    nearest(pos, maxRadii = 2.0) {
      let best = null;
      for (const t of this.balls()) {
        const d = Math.hypot(pos[0] - t.pos[0], pos[1] - t.pos[1]);
        if (d < maxRadii * t.r && (!best || d < best[0])) best = [d, t];
      }
      return best ? best[1] : null;
    }
  }

  S.BallTracker = BallTracker;
})(typeof self !== 'undefined' ? self : globalThis);
