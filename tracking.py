"""
Keeps track of balls across frames of a live stream.

- Balls keep a stable id and a colour decided by majority vote over recent frames; a
  detection only continues a track of a compatible colour (a white is never a red).
- A ball that vanishes is only forgotten when the cloth shows through where it was
  (potted or moved); if something covers it (a player leaning over), its last
  position is kept.
- "Settled" means no ball has moved for settle_time seconds; lines are only drawn then.
"""
from collections import Counter, deque
import numpy as np

# Colours that one ball can plausibly flicker between from frame to frame
COLOUR_FAMILY = {"red": "reddish", "pink": "reddish", "brown": "reddish"}

def compatible(a, b):
    """Can a track labelled a be the same ball as a detection labelled b?"""
    if a == "unknown" or b == "unknown":
        return True
    return COLOUR_FAMILY.get(a, a) == COLOUR_FAMILY.get(b, b)

class Track:
    def __init__(self, track_id, pos, r, colour, now, uncertain=False):
        self.id = track_id
        self.pos = np.array(pos, dtype=float)
        self.position_samples = 1
        self.shown = self.pos.copy()  # position the last shot plan was computed from
        self.suspect = False          # last detection was a medium jump: move if it happens again
        self.uncertain = uncertain
        self.clear_hits = 0 if uncertain else 1
        self.still_hits = 0  # detections running at the same spot while uncertain
        self.r = r
        self.votes = Counter({colour: 1})
        self.recent = deque([colour], maxlen=15)  # latest labels; the colour follows these
        self.hits = 1
        self.misses = 0
        self.last_seen = now
        self.visible = True

    @property
    def colour(self):
        # Majority of the recent labels, ignoring "unknown" unless that's all we have
        for colour, _ in Counter(self.recent).most_common():
            if colour != "unknown":
                return colour
        return "unknown"

    @property
    def confirmed(self):
        return self.hits >= 2

class BallTracker:
    def __init__(self, move_tol=0.6, settle_time=0.6, match_radius=1.5):
        # Movement (in ball radii) between detections that counts as "moving". Smaller shifts are
        # detection noise on a still ball: they're smoothed out instead of making the lines jump.
        self.move_tol = move_tol
        self.settle_time = settle_time    # seconds without movement before balls count as settled
        self.match_radius = match_radius  # max jump (in ball radii) to treat a detection as the same ball
        self.min_gain = 1 / 60
        self.green_misses_needed = 3
        self.still_hits_needed = 8   # about 1.6 s at the usual detection interval
        self.transient_window = 0.5  # seconds; a little over two detection intervals
        self.reset()

    def reset(self):
        self.tracks = {}
        self.next_id = 0
        self.last_motion = None
        self.motion_event = None
        self.uncertain_event = None
        self._last_transient = None  # when a one-off detection last gave way to bare cloth
        self.version = 0  # bumps whenever ball positions change, for caching shot plans

    def update(self, detections, now, is_cloth_at, is_occluded=lambda x, y: False):
        """
        detections: list of (x, y, r, colour).
        is_cloth_at(x, y, r): True if bare cloth is visible at that spot.
        """
        moved = False
        changed = False
        event = None

        def doubtful(t, x, y, reason):
            self.uncertain_event = {"reason": reason, "x": x, "y": y, "t": now, "trackId": t.id}

        # A detection seen once that then gives way to bare cloth may be a rolling ball, or a
        # one-off false circle (compression noise, a cue tip). A rolling ball does it again at
        # the next detection; noise is sporadic. So it takes two within transient_window.
        def transient(x, y):
            nonlocal moved, event
            again = self._last_transient is not None and now - self._last_transient <= self.transient_window
            self._last_transient = now
            if again:
                moved = True
                event = {"reason": "transient-cleared", "x": x, "y": y, "t": now}
            else:
                self.uncertain_event = {"reason": "transient-once", "x": x, "y": y, "t": now, "trackId": None}

        def hold_covered(t, x, y, r, d):
            if (not t.confirmed or t.uncertain or not is_occluded(x, y)
                    or d >= 3 * max(r, t.r) or is_cloth_at(*t.pos, t.r)):
                return False
            t.visible = False
            t.suspect = False
            doubtful(t, x, y, "covered-position-held")
            return True

        def observe(t, x, y, r, colour, d):
            nonlocal changed
            if not t.confirmed and is_occluded(x, y):
                t.uncertain = True
            if t.uncertain:
                t.clear_hits = (t.clear_hits + 1 if d <= self.move_tol * r else 1) if not is_occluded(x, y) else 0
                # Something that stays put for still_hits_needed detections running is a ball even
                # inside the mask: a pack of touching reds is one big non-cloth blob, and until its
                # balls are established (and so cut out of the mask) it looks like a player. A hand
                # passing over the table doesn't hold still that long.
                t.still_hits = t.still_hits + 1 if d <= self.move_tol * r else 0
                if t.clear_hits >= 3 or t.still_hits >= self.still_hits_needed:
                    t.uncertain = False
                    changed = True
                else:
                    doubtful(t, x, y, "uncertain-detection")
            changed |= self._seen(t, r, colour, now)

        unmatched_dets = set(range(len(detections)))
        unmatched_tracks = set(self.tracks)

        # Greedy nearest-first matching. A detection right on top of a track is the same ball even
        # if its colour label flickered (a warm-lit white read as brown for a frame, say).
        pairs = []
        for tid, t in self.tracks.items():
            for di, (x, y, r, colour) in enumerate(detections):
                d = np.hypot(x - t.pos[0], y - t.pos[1])
                same_spot = d < self.move_tol * max(r, t.r)
                if d < self.match_radius * max(r, t.r) and (compatible(t.colour, colour) or same_spot):
                    pairs.append((d, tid, di))
        for d, tid, di in sorted(pairs):
            if tid not in unmatched_tracks or di not in unmatched_dets:
                continue
            t = self.tracks[tid]
            x, y, r, colour = detections[di]
            if hold_covered(t, x, y, r, d):
                unmatched_tracks.discard(tid)
                unmatched_dets.discard(di)
                continue
            cleared = d > self.move_tol * r and not t.uncertain and is_cloth_at(*t.pos, t.r)
            # A real move shows up in two detections running (a struck ball keeps going); a one-off
            # jump is a detection glitch
            if d > self.move_tol * r and (t.suspect or cleared):
                was_confirmed = t.confirmed
                if self._move(t, x, y) or (cleared and was_confirmed):
                    moved = True
                    event = {"reason": "track-moved", "x": x, "y": y, "t": now}
                elif cleared:
                    transient(x, y)
                changed = True
            elif d > self.move_tol * r:
                t.suspect = True
            else:
                t.suspect = False
                t.position_samples += 1
                gain = max(1 / t.position_samples, self.min_gain)
                t.pos += gain * (np.array([x, y]) - t.pos)
                if np.hypot(*(t.pos - t.shown)) > max(0.1, 0.03 * r):
                    t.shown = t.pos.copy()
                    changed = True
            observe(t, x, y, r, colour, d)
            unmatched_tracks.discard(tid)
            unmatched_dets.discard(di)

        # Second pass: a ball that vanished from its spot while a new one appeared close by has
        # simply rolled there (too far for the first pass, e.g. the last slow roll before stopping).
        # Without this the old spot would be kept as a "covered" ball: a phantom next to the real one.
        pairs = []
        for tid in unmatched_tracks:
            t = self.tracks[tid]
            for di in unmatched_dets:
                x, y, r, colour = detections[di]
                d = np.hypot(x - t.pos[0], y - t.pos[1])
                if d < 3 * max(r, t.r) and compatible(t.colour, colour):
                    pairs.append((d, tid, di))
        for d, tid, di in sorted(pairs):
            if tid not in unmatched_tracks or di not in unmatched_dets:
                continue
            t = self.tracks[tid]
            x, y, r, colour = detections[di]
            if hold_covered(t, x, y, r, d):
                unmatched_tracks.discard(tid)
                unmatched_dets.discard(di)
                continue
            cleared = not t.uncertain and is_cloth_at(*t.pos, t.r)
            was_confirmed = t.confirmed
            if self._move(t, x, y) or (cleared and was_confirmed):
                moved = True
                event = {"reason": "track-moved", "x": x, "y": y, "t": now}
            elif cleared:
                transient(x, y)
            observe(t, x, y, r, colour, d)
            changed = True
            unmatched_tracks.discard(tid)
            unmatched_dets.discard(di)

        # Missing tentative tracks cannot become covered ghosts.
        for tid in list(unmatched_tracks):
            t = self.tracks[tid]
            bare = not t.uncertain and is_cloth_at(*t.pos, t.r)
            if bare and t.confirmed and t.colour == "green":
                t.misses += 1
                if t.misses < self.green_misses_needed:
                    bare = False
            if t.uncertain or not t.confirmed or bare:
                if not t.uncertain and bare and t.confirmed:
                    moved = True
                    event = {"reason": "track-removed", "x": t.pos[0], "y": t.pos[1], "t": now}
                elif not t.uncertain and bare:
                    transient(*t.pos)
                else:
                    doubtful(t, *t.pos, "uncertain-removed")
                del self.tracks[tid]
                changed = True
            else:
                t.visible = False

        for di in unmatched_dets:
            x, y, r, colour = detections[di]
            t = Track(self.next_id, (x, y), r, colour, now, is_occluded(x, y))
            self.tracks[self.next_id] = t
            if t.uncertain:
                doubtful(t, x, y, "uncertain-appeared")
            self.next_id += 1
            changed = True

        if moved or self.last_motion is None:
            self.last_motion = now
        if event:
            self.motion_event = event
        if changed:
            self.version += 1

    def note_motion(self, now, reason, x, y):
        """Evidence of movement found outside update() (the analyzer watching the cue ball)."""
        self.last_motion = now
        self.motion_event = {"reason": reason, "x": x, "y": y, "t": now}

    @staticmethod
    def _move(t, x, y):
        """Moves a track to a new spot; returns True if that counts as a ball moving."""
        t.pos = np.array([x, y], dtype=float)
        t.position_samples = 1
        t.shown = t.pos.copy()
        t.suspect = False
        return t.confirmed and not t.uncertain

    @staticmethod
    def _seen(t, r, colour, now):
        """Records a sighting; returns True if the track had been hidden (so the drawing changes)."""
        t.r = r
        t.votes[colour] += 1
        t.recent.append(colour)
        t.hits += 1
        t.last_seen = now
        t.misses = 0
        was_hidden = not t.visible
        t.visible = True
        return was_hidden

    def settled(self, now):
        return self.last_motion is not None and now - self.last_motion >= self.settle_time and bool(self.tracks)

    def balls(self):
        """Confirmed balls (including covered ones at their last known spot)."""
        return [t for t in self.tracks.values() if t.confirmed and not t.uncertain]

    def cue_ball(self):
        whites = [t for t in self.tracks.values() if t.confirmed and t.colour == "white"
                  and (not t.uncertain or t.visible)]
        if not whites:
            return None
        # Prefer the one actually in view, then the one most consistently seen as white lately
        return max(whites, key=lambda t: (not t.uncertain, t.visible, t.recent.count("white")))

    def nearest(self, pos, max_radii=2.0):
        best = None
        for t in self.balls():
            d = np.hypot(pos[0] - t.pos[0], pos[1] - t.pos[1])
            if d < max_radii * t.r and (best is None or d < best[0]):
                best = (d, t)
        return None if best is None else best[1]
