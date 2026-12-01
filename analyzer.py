"""
Per-frame pipeline for a live stream, independent of the GUI so it can be tested
by feeding it frames directly. All coordinates are in captured-frame pixels.

States:
  locking     no full-table view learned yet (waiting for one to hold steady)
  other_view  camera is on a player, a close-up, or part of the table: draw nothing
  moving      balls are rolling (or just appeared): draw nothing until they settle
  settled     balls are still: plan and draw the selected shot
"""
import numpy as np
from vision import SnookerVision, TableLock
from geometry import SnookerGeometry
from tracking import BallTracker

class SnookerAnalyzer:
    def __init__(self, detect_interval=0.2):
        self.detect_interval = detect_interval  # seconds between full ball detections
        self.vision = SnookerVision()
        self.geometry = SnookerGeometry()
        self.lock = TableLock()
        self.tracker = BallTracker()
        self.reset()

    def reset(self):
        """Forget the table and all balls (window moved/resized, new stream...)."""
        self.lock.reset()
        self.tracker.reset()
        self.geometry.M = None
        self.geometry.M_inv = None
        self.clear_target()
        self.state = "locking"
        self.plan = None
        self.no_pocket = False
        self._last_detect = None
        self._frame_shape = None
        self._view = None
        self._noses = {}       # view -> playing-area corners found in the picture (None: not found)
        self._carry_target = None  # (top-down position, colour) to re-find after a camera switch
        self._cue_seen = None      # (id, position) of the cue ball on the previous frame

    def clear_target(self):
        self._pocket_pref = None   # pocket chosen for the current target, kept while it stays sensible
        self.target_id = None
        self._target_start = None
        self.plan = None
        self._plan_key = None
        self.no_pocket = False

    # --- user actions -------------------------------------------------------

    def calibrate_manual(self, corners):
        """corners: TL, TR, BR, BL in frame pixels."""
        if self._frame_shape is None:
            return
        self.lock.lock_manual(corners, self._frame_shape)
        self.geometry.calibrate(self.lock.corners)
        self._view = id(self.lock.views[self.lock.active])
        self.tracker.reset()
        self.clear_target()

    def toggle_orientation(self):
        self.geometry.portrait = not self.geometry.portrait
        self._calibrate()
        self._plan_key = None

    def _calibrate(self, frame=None):
        """Maps the table for the current view: from the cushion noses found in the picture when
        this is the main broadcast view and they could be found (once per view, from its first
        frame), else from the green outline with the usual cushion width assumed."""
        outline = self.lock.corners
        self.geometry.calibrate(outline)
        key = self._view
        if frame is not None and key is not None and self.geometry.portrait and key not in self._noses:
            self._noses[key] = self.vision.find_noses(frame, outline, self.geometry.ball_radius_px)
        noses = self._noses.get(key) if self.geometry.portrait else None
        if noses is not None:
            self.geometry.calibrate(outline, noses)

    def select_target(self, point):
        """Selects the ball nearest to a click. Returns the track or None."""
        track = self.tracker.nearest(point)
        cue = self.tracker.cue_ball()
        if track is None or (cue is not None and track.id == cue.id):
            return None
        self.target_id = track.id
        self._target_start = track.pos.copy()
        self._plan_key = None
        self._pocket_pref = None
        if self.state == "settled":
            self._update_plan()
        return track

    # --- per-frame ----------------------------------------------------------

    @property
    def target(self):
        return self.tracker.tracks.get(self.target_id) if self.target_id is not None else None

    @property
    def cue_ball(self):
        return self.tracker.cue_ball()

    def process(self, frame, now, full=None):
        if self._frame_shape is not None and frame.shape != self._frame_shape:
            self.reset()
        self._frame_shape = frame.shape

        is_table, approx = self.vision.detect_main_view(frame)
        is_main = self.lock.observe(is_table, approx, self.vision.table_mask, self.geometry.portrait,
                                    self.vision.green_small, *frame.shape[:2])
        if is_main:
            view = id(self.lock.views[self.lock.active])
            if view != self._view:
                self._switch_view(view, frame)

        if not is_main:
            self.state = "other_view" if self.lock.locked else "locking"
            self.plan = None
            self._plan_key = None
            return

        # Detect inside the locked table area, so a player leaning over doesn't reshape it
        self.vision.table_mask = self.lock.mask
        if self._last_detect is None or now - self._last_detect >= self.detect_interval:
            self._last_detect = now
            self._detect(frame, now, full)

        # After a camera switch, re-find the selected ball by table position and colour
        if self._carry_target is not None and self.tracker.balls():
            self._refind_target()

        # The selected ball was potted or knocked away: drop the selection
        target = self.target
        if self.target_id is not None and (
                target is None or np.linalg.norm(target.pos - self._target_start) > target.r):
            self.clear_target()
            target = None

        # The ball the lines start from has jumped: that is movement even while its track is
        # still tentative (a cue ball first seen beside the bridge hand, then struck).
        cue_now = self.cue_ball
        if (cue_now is not None and self._cue_seen is not None and self._cue_seen[0] == cue_now.id
                and np.hypot(*(np.asarray(cue_now.pos) - self._cue_seen[1])) > cue_now.r):
            self.tracker.note_motion(now, "cue-jumped", cue_now.pos[0], cue_now.pos[1])
        self._cue_seen = (cue_now.id, np.array(cue_now.pos, dtype=float)) if cue_now is not None else None

        if not self.tracker.settled(now):
            self.state = "moving"
            self.plan = None
            self._plan_key = None
            return
        self.state = "settled"

        self._update_plan(frame)

    def _update_plan(self, frame=None):
        """frame: this frame's picture, to see whether the object ball is against a cushion. Without
        it (a click between frames) the plan is drawn now and redone on the next frame."""
        target, cue = self.target, self.cue_ball
        if target is None or cue is None:
            self.plan = None
            return
        key = (self.tracker.version, self.target_id, cue.id, self.geometry.portrait)
        if key != self._plan_key:
            touching = (frame is not None and
                        self.vision.touches_cushion(frame, target.pos, target.r, self.geometry.playing_area()))
            self._plan_key = key if frame is not None else None
            others = [t.pos for t in self.tracker.balls()]
            self.plan = self.geometry.plan_shot(cue.pos, target.pos, others, prefer=self._pocket_pref,
                                                touching=touching)
            self.no_pocket = self.plan is None
            if self.plan is not None:
                self._pocket_pref = self.plan["pocket_index"]

    def _switch_view(self, view, frame=None):
        """A different camera angle: ball positions on screen all change."""
        target = self.target
        if target is not None and self.geometry.M is not None:
            self._carry_target = (self.geometry.to_top_down(target.pos), target.colour)
        self._view = view
        self._calibrate(frame)
        self.tracker.reset()
        self.target_id = None
        self._target_start = None
        self._plan_key = None
        self._last_detect = None
        self._cue_seen = None

    def _refind_target(self):
        pos, colour = self._carry_target
        self._carry_target = None
        best = None
        for t in self.tracker.balls():
            if t.colour != colour:
                continue
            d = np.linalg.norm(self.geometry.to_top_down(t.pos) - pos)
            if d < 2 * self.geometry.ball_radius and (best is None or d < best[0]):
                best = (d, t)
        if best is not None:
            self.target_id = best[1].id
            self._target_start = best[1].pos.copy()

    def _detect(self, frame, now, full=None):
        geo = self.geometry
        area = geo.playing_area()
        occluded = self.vision.tracking_occluder_mask(frame, area, geo.ball_radius_px, self.tracker.tracks.values())
        detections = self.vision.find_balls(frame, area, geo.ball_radius_px,
                                            exclude=geo.at_pocket_mouth)
        native = frame if full is None else full
        sx, sy = native.shape[1] / frame.shape[1], native.shape[0] / frame.shape[0]
        if sx > 1:
            refined = []
            for i, ball in enumerate(detections):
                x, y, r, colour = ball
                isolated = not any(i != j and np.hypot(other[0] - x, other[1] - y) < 1.25 * (other[2] + r)
                                   for j, other in enumerate(detections))
                if isolated and not occluded(x, y):
                    centre = self.vision.refine_ball_centre(native, (x + 0.5) * sx - 0.5,
                                                            (y + 0.5) * sy - 0.5, geo.ball_radius_px(x, y) * sx)
                    if centre is not None:
                        x = (x + (centre[0] + 0.5) / sx - 0.5) / 2
                        y = (y + (centre[1] + 0.5) / sy - 0.5) / 2
                refined.append((x, y, r, colour))
            detections = refined
        self.tracker.update(detections, now,
                            lambda x, y, r: self.vision.is_cloth_at(frame, x, y, r), occluded)

    @property
    def lastMotion(self):
        return self.tracker.motion_event

    @property
    def lastUncertain(self):
        return self.tracker.uncertain_event
