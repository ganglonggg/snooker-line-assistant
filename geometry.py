import cv2
import numpy as np


class _Aim(tuple):
    """pocket_aim result: (aim, end, margin_mm), plus gate0/gate1 attributes."""


def _point_seg_dist(p, a, b):
    ab = b - a
    l2 = float(np.dot(ab, ab))
    t = 0.0 if l2 == 0 else min(1.0, max(0.0, float(np.dot(p - a, ab)) / l2))
    return float(np.linalg.norm(p - (a + ab * t)))


def _seg_dist(p1, q1, p2, q2):
    """Shortest distance between segments p1-q1 and p2-q2 (0 if they cross)."""
    p1, q1, p2, q2 = (np.asarray(v, dtype=float) for v in (p1, q1, p2, q2))
    r, s = q1 - p1, q2 - p2
    cross = lambda u, v: float(u[0] * v[1] - u[1] * v[0])
    den = cross(r, s)
    if abs(den) > 1e-12:
        t = cross(p2 - p1, s) / den
        u = cross(p2 - p1, r) / den
        if 0 <= t <= 1 and 0 <= u <= 1:
            return 0.0
    return min(_point_seg_dist(p1, p2, q2), _point_seg_dist(q1, p2, q2),
               _point_seg_dist(p2, p1, q1), _point_seg_dist(q2, p1, q1))

class SnookerGeometry:
    """
    Maps between the broadcast picture and a flat, top-down table in real millimetres (x scale).
    All shot geometry is done top-down and only the results are mapped back to the picture.

    Calibration, measured against colours sitting on their spots in real frames:
    - The four corners found in the picture are the outer edge of the green cushion cloth. That
      edge is up at about ball-centre height, so the mapping is the plane ball centres move in:
      a ball's visible centre maps straight to its table position (mean error ~12 mm; treating
      it as the cloth plane and dropping to the contact point was 75 mm out).
    - That outer edge is RAIL mm outside the cushion nose (the edge of the playing area).
    """
    def __init__(self):
        # Standard snooker playing area (between cushion noses) in mm
        self.TABLE_WIDTH = 3569
        self.TABLE_HEIGHT = 1778
        # Cushion nose to the outer edge of the green found in the picture, when the corners mapped
        # are that outline; 0 when they are the playing area's own corners (see calibrate)
        self.RAIL_OUTLINE = 35
        self.RAIL = self.RAIL_OUTLINE
        self.CUSHION = self.RAIL  # distance from the mapped rectangle's edge to the playing area

        self.scale = 0.4
        self.portrait = True
        self._update_dst()

        self.M = None
        self.M_inv = None

    def _update_dst(self):
        # The main broadcast camera looks down the length of the table, so in camera
        # order TL->TR is a SHORT side (portrait). Overhead shots are usually landscape.
        long_side = int((self.TABLE_WIDTH + 2 * self.RAIL) * self.scale)
        short_side = int((self.TABLE_HEIGHT + 2 * self.RAIL) * self.scale)
        if self.portrait:
            self.target_w, self.target_h = short_side, long_side
        else:
            self.target_w, self.target_h = long_side, short_side
        self.dst_pts = np.array([
            [0, 0],
            [self.target_w, 0],
            [self.target_w, self.target_h],
            [0, self.target_h]
        ], dtype=np.float32)
        w, h = self.target_w, self.target_h
        # Pocket reference points: the corners of the playing area (where the two cushion nose
        # lines meet) and the middle of each long-side nose line. See pocket_aim for the opening.
        m = self.CUSHION * self.scale
        if self.portrait:
            middles = [[m, h / 2], [w - m, h / 2]]
        else:
            middles = [[w / 2, m], [w / 2, h - m]]
        self.pockets = [np.array(p, dtype=np.float32) for p in
                        [[m, m], [w - m, m], [w - m, h - m], [m, h - m]] + middles]

    # Pocket openings (mm). A corner pocket's jaws leave the nose lines CORNER_JAW from the corner,
    # an opening of CORNER_JAW * sqrt(2) = 89 mm across; a middle pocket is MIDDLE_OPENING wide.
    CORNER_JAW = 63.0
    MIDDLE_OPENING = 105.0
    MIN_POCKET_MARGIN = 4.0   # mm of spare opening needed either side of the ball's path
    # How far towards the outer end of the stretch that goes in to aim a ball run along a cushion
    # (0 = always the middle, 1 = the very edge, just clearing the far jaw)
    OUTER_BIAS = 0.7

    def calibrate(self, outline, noses=None):
        """
        Maps the table from the camera view. outline: the green outline's corners (the outer edge of
        the cushions), whose playing area is RAIL_OUTLINE mm further in on every side. noses: the
        playing area's own corners where they could be found in the picture (vision.find_noses);
        those are used when given, with nothing assumed about the cushions' width.
        """
        self.RAIL = 0 if noses is not None else self.RAIL_OUTLINE
        self.CUSHION = self.RAIL
        self._update_dst()
        self.update_homography(noses if noses is not None else outline)

    def set_orientation(self, portrait, src_pts=None):
        """Switches between portrait (main broadcast view) and landscape (overhead view)."""
        self.portrait = portrait
        self._update_dst()
        if src_pts is not None:
            self.update_homography(src_pts)

    @property
    def ball_radius(self):
        # Standard snooker ball diameter is 52.5mm (top-down units)
        return 52.5 / 2 * self.scale

    def playing_area(self):
        """Camera-view polygon of the playing area (inside the cushion noses)."""
        m = self.CUSHION * self.scale
        w, h = self.target_w, self.target_h
        return [self.to_camera_view(p) for p in [(m, m), (w - m, m), (w - m, h - m), (m, h - m)]]

    def ray_to_cushion(self, start, direction):
        """
        End point of a ball rolling from start along direction until it touches a cushion
        (its centre stays one radius inside the playing area). Top-down coordinates.
        """
        m = self.CUSHION * self.scale + self.ball_radius
        lo = np.array([m, m])
        hi = np.array([self.target_w - m, self.target_h - m])
        t_max = np.inf
        for axis in (0, 1):
            if direction[axis] > 0:
                t_max = min(t_max, (hi[axis] - start[axis]) / direction[axis])
            elif direction[axis] < 0:
                t_max = min(t_max, (lo[axis] - start[axis]) / direction[axis])
        if not np.isfinite(t_max):
            return start
        return start + direction * max(t_max, 0)

    def at_pocket_mouth(self, x, y):
        """
        True if a camera-view point sits right on a pocket mouth. No resting ball can be centred
        there, but the cream pocket leather of some venues looks just like a ball, so such
        detections are discarded. A ball against both cushions in a corner is ~1.41 radii from
        the corner mouth, and one against a cushion is 1 radius from a middle mouth.
        """
        p = self.to_top_down((x, y))
        for i, ref in enumerate(self.pockets):
            # Anywhere from the nose reference point out to the hole
            seg = self.pocket_hole(i) - ref
            t = np.clip(np.dot(p - ref, seg) / max(float(np.dot(seg, seg)), 1e-9), 0, 1)
            limit = (1.3 if i < 4 else 0.9) * self.ball_radius   # pockets 0-3 are the corners
            if np.linalg.norm(p - (ref + t * seg)) < limit:
                return True
        return False

    def ball_to_top_down(self, point):
        """Table position of a ball from its visible centre (the mapping is the ball-centre plane)."""
        return self.to_top_down((point[0], point[1]))

    def ball_to_camera(self, td):
        """Picture position of a ball centre at a table position."""
        return self.to_camera_view(td)

    def ball_radius_px(self, x, y):
        """Expected on-screen ball radius at a camera-view position."""
        c = self.to_top_down((x, y))
        a = self.to_camera_view(c - [self.ball_radius, 0])
        b = self.to_camera_view(c + [self.ball_radius, 0])
        return float(np.linalg.norm(a - b) / 2)

    def blockers(self, start, end, balls):
        """
        Balls (top-down centres) that a ball rolling from start to end would hit.
        A moving ball sweeps a corridor one ball wide, so it touches any ball whose
        centre comes within one diameter of its path.

        Only balls in front of the start count (t > 0). A ball touching the start from
        behind, or sitting just off to the side behind the direction of travel, is not
        in the way — projection used to be clamped into [0, 1], so a ball a shade under
        one diameter behind the object ball was called a blocker. A ball overlapping the
        end point still counts (the ghost-ball position is occupied).
        """
        start = np.asarray(start, dtype=float)
        end = np.asarray(end, dtype=float)
        seg = end - start
        seg_len2 = float(np.dot(seg, seg))
        hits = []
        limit = 2 * self.ball_radius
        for i, b in enumerate(balls):
            b = np.asarray(b, dtype=float)
            if seg_len2 < 1e-12:
                continue
            t = float(np.dot(b - start, seg) / seg_len2)
            if t <= 1e-6:
                continue
            closest = end if t >= 1 else start + seg * t
            if np.linalg.norm(closest - b) < limit:
                hits.append(i)
        return hits

    def pocket_jaws(self, index):
        """Top-down positions of the two jaw points of a pocket: the ends of its opening."""
        ref = np.asarray(self.pockets[index], dtype=float)
        w, h = float(self.target_w), float(self.target_h)
        if index < 4:
            a = self.CORNER_JAW * self.scale
            ux = np.array([1.0 if ref[0] < w / 2 else -1.0, 0.0])   # along the cushions, into the table
            uy = np.array([0.0, 1.0 if ref[1] < h / 2 else -1.0])
            return ref + a * ux, ref + a * uy
        half = self.MIDDLE_OPENING / 2 * self.scale
        along = np.array([0.0, 1.0]) if self.portrait else np.array([1.0, 0.0])
        return ref - half * along, ref + half * along

    HOLE_DEPTH = 45.0   # mm from the nose lines out to the middle of the hole

    def pocket_hole(self, index):
        """Top-down middle of the hole itself, out past the jaws: where a potted ball ends up."""
        ref = np.asarray(self.pockets[index], dtype=float)
        j1, j2 = self.pocket_jaws(index)
        outward = ref - np.array([self.target_w / 2, self.target_h / 2])
        if index < 4:
            outward = np.sign(outward)
        else:
            outward = np.array([np.sign(outward[0]), 0.0]) if self.portrait else np.array([0.0, np.sign(outward[1])])
        return ref + outward / np.linalg.norm(outward) * (self.HOLE_DEPTH * self.scale)

    def pocket_gate(self, index):
        """Mouth segment a ball centre may cross: at least a radius in from both jaws. None if narrower than the ball."""
        j1, j2 = (np.asarray(j, dtype=float) for j in self.pocket_jaws(index))
        gap = j2 - j1
        glen = float(np.linalg.norm(gap))
        R = self.ball_radius
        if glen <= 2 * R:
            return None
        u = gap / glen
        return j1 + u * R, j2 - u * R

    def pocket_cushions(self, index):
        """Cushion noses either side of a pocket, as segments from each jaw away from the opening.
        Only these exist: across the mouth itself there is no cushion to hit."""
        ref = np.asarray(self.pockets[index], dtype=float)
        L = float(self.target_w + self.target_h)
        out = []
        for j in self.pocket_jaws(index):
            j = np.asarray(j, dtype=float)
            d = j - ref
            out.append((j, j + d * (L / np.linalg.norm(d))))
        return out

    def _path_enters(self, index, target, G):
        """True if a centre running from target through mouth point G (and on a diameter past the
        mouth, by which point it is dropping) stays a radius clear of both cushions and their jaw ends."""
        target = np.asarray(target, dtype=float)
        G = np.asarray(G, dtype=float)
        d = G - target
        n = float(np.linalg.norm(d))
        if n < 1e-9:
            return False
        end = G + d * (2 * self.ball_radius / n)
        return all(_seg_dist(target, end, a, b) >= self.ball_radius - 1e-6 for a, b in self.pocket_cushions(index))

    def _lateral_room(self, target, aim, g0, g1):
        """Half-width (top-down units) of the mouth segment about aim, across the path from target."""
        target = np.asarray(target, dtype=float)
        aim = np.asarray(aim, dtype=float)
        d = aim - target
        nlen = float(np.linalg.norm(d))
        if nlen < 1e-9 or g0 is None or g1 is None:
            return -self.ball_radius
        n = np.array([-d[1], d[0]]) / nlen
        w0 = abs(float(np.dot(np.asarray(g0, dtype=float) - aim, n)))
        w1 = abs(float(np.dot(np.asarray(g1, dtype=float) - aim, n)))
        return min(w0, w1)

    def pocket_aim(self, index, target, touching=False):
        """
        Where to send a ball at `target` (top-down) to pot it in pocket `index`.

        A ball has a width, so a pocket is not a point to aim at: the ball's centre can cross the
        mouth anywhere along a stretch that keeps it a radius clear of the cushions and jaws (see
        _path_enters). Which part of that stretch to aim at depends on the angle, as any player
        knows: straight in, the middle; coming in at an angle, towards the outer side, the jaw away
        from the cushion the ball runs along, because touching the near jaw or cushion knocks the
        ball out. The shift grows with the angle, OUTER_BIAS of the way to the outer end at 45
        degrees. A ball touching a cushion is the exception: it simply rolls parallel to it.

        Returns (aim, end, margin_mm) with .gate0/.gate1 attributes: the stretch of the mouth that
        goes in from here (None, with negative margin, when none does); margin_mm is its half-width,
        how much room there is. None if the ball is on the aim point.
        """
        gate = self.pocket_gate(index)
        if gate is None:
            return None
        g0, g1 = gate
        span = g1 - g0
        N = 80
        target = np.asarray(target, dtype=float)
        lo = hi = -1
        for i in range(N + 1):
            if not self._path_enters(index, target, g0 + span * (i / N)):
                continue
            if lo < 0:
                lo = i
            hi = i
        if lo < 0:
            aim, margin, fg0, fg1 = (g0 + g1) / 2, -1.0, None, None
        else:
            fg0 = g0 + span * (lo / N)
            fg1 = g0 + span * (hi / N)
            centre = (fg0 + fg1) / 2
            margin = self._lateral_room(target, centre, fg0, fg1) / self.scale
            aim = self._outer_aim(index, target, centre, fg0, fg1, touching)
        d = aim - target
        dist = float(np.linalg.norm(d))
        if dist < 1e-6:
            return None
        d = d / dist
        # Draw on to the point of the path nearest the middle of the hole the ball drops into
        hole = self.pocket_hole(index)
        end = aim + d * max(float(np.dot(hole - aim, d)), 0.0)
        out = _Aim((aim, end, float(margin)))
        out.gate0, out.gate1 = fg0, fg1
        return out

    def pocket_axis(self, index):
        """Direction straight into pocket `index` (top-down unit vector, pointing out of the table)."""
        ref = np.asarray(self.pockets[index], dtype=float)
        sx, sy = np.sign(ref[0] - self.target_w / 2), np.sign(ref[1] - self.target_h / 2)
        out = np.array([sx, sy]) if index < 4 else (np.array([sx, 0.0]) if self.portrait else np.array([0.0, sy]))
        return out / np.linalg.norm(out)

    def _outer_aim(self, index, target, centre, fg0, fg1, touching=False):
        """The aim within the stretch fg0-fg1 that goes in: its middle for a straight-in ball, moved
        towards the outer end (on the far side of the pocket's axis from the ball) as the angle of
        approach grows, OUTER_BIAS of the way there at 45 degrees and beyond. A ball touching a
        cushion rolls parallel to it instead (see _frozen_line)."""
        along = self._frozen_line(index, target, fg0, fg1) if touching else None
        if along is not None:
            return along
        axis = self.pocket_axis(index)
        d = centre - target
        n = float(np.linalg.norm(d))
        if n < 1e-9:
            return centre
        angle = float(np.arccos(np.clip(np.dot(d, axis) / n, -1, 1)))
        f = min(angle / (np.pi / 4), 1.0) * self.OUTER_BIAS
        cross = lambda u, v: float(u[0] * v[1] - u[1] * v[0])
        side = cross(axis, target - centre)
        outer = fg0 if np.sign(cross(axis, fg0 - centre)) == -np.sign(side) else fg1
        return centre + (outer - centre) * f

    def _frozen_line(self, index, target, fg0, fg1):
        """For a ball touching a cushion (the picture shows no cloth between them, see
        vision.touches_cushion): it rolls along that cushion, so its line is the one through the ball
        parallel to the nearer of this pocket's cushions, where that crosses the stretch that goes in.
        None if that line misses the stretch."""
        target = np.asarray(target, dtype=float)
        cross = lambda u, v: float(u[0] * v[1] - u[1] * v[0])
        near = None
        for a, b in self.pocket_cushions(index):
            u = (b - a) / np.linalg.norm(b - a)
            off = abs(cross(u, target - a))
            if float(np.dot(target - a, u)) > 0 and (near is None or off < near[0]):
                near = (off, u)
        # Only the cushion the ball is actually against: within a ball's width of it
        if near is None or near[0] > 2 * self.ball_radius:
            return None
        u = near[1]
        g = fg1 - fg0
        den = cross(u, g)
        if abs(den) < 1e-9:
            return None
        t = cross(u, target - fg0) / den
        # The stretch is sampled, so a ball just touching can land a hair outside it
        if -0.05 <= t <= 1.05:
            return fg0 + g * min(1.0, max(0.0, t))
        return None

    def _pick_path(self, cue, target, index, aim, gate0, gate1, balls, base_margin):
        """Centre line, or another line in the feasible interval if the centre is blocked.
        The replacement maximises the smaller of room-to-the-edge and room-past-the-nearest-ball."""
        cue = np.asarray(cue, dtype=float)
        target = np.asarray(target, dtype=float)
        primary = np.asarray(aim, dtype=float)
        balls = [np.asarray(b, dtype=float) for b in balls]
        limit = 2 * self.ball_radius

        def evaluate(aim_pt):
            res = self.calculate_trajectories(cue, target, aim_pt)
            if res is None:
                return None
            ghost = res["impact_point"]
            aim_hits = self.blockers(cue, ghost, balls)
            pot_hits = self.blockers(target, aim_pt, balls)
            shot, pot = target - cue, aim_pt - target
            d1, d2 = float(np.linalg.norm(shot)), float(np.linalg.norm(pot))
            if d1 == 0 or d2 == 0:
                return None
            cut = float(np.degrees(np.arccos(np.clip(np.dot(shot, pot) / (d1 * d2), -1, 1))))
            edge = self._lateral_room(target, aim_pt, gate0, gate1) / self.scale
            # The centre line keeps the interval half-width; a line shifted to dodge a ball only
            # keeps the room left to the nearer edge.
            margin = base_margin if np.linalg.norm(aim_pt - primary) < 1e-4 else edge
            slack = np.inf
            for a, b in ((cue, ghost), (target, aim_pt)):
                seg = b - a
                len2 = float(np.dot(seg, seg))
                if len2 < 1e-12:
                    continue
                for ball in balls:
                    t = float(np.dot(ball - a, seg) / len2)
                    if t <= 1e-6:
                        continue
                    closest = b if t >= 1 else a + seg * t
                    slack = min(slack, (float(np.linalg.norm(closest - ball)) - limit) / self.scale)
            direction = pot / d2
            hole = self.pocket_hole(index)
            end = aim_pt + direction * max(float(np.dot(hole - aim_pt, direction)), 0.0)
            blocked = bool(aim_hits or pot_hits)
            difficulty = (d1 + self.ball_radius) * d2 / (np.cos(np.radians(cut)) * max(margin, 0.25))
            return {"aim": aim_pt, "end": end, "res": res, "aim_hits": aim_hits, "pot_hits": pot_hits,
                    "cut": cut, "margin": float(margin), "blocked": blocked, "difficulty": float(difficulty),
                    "score": float(min(margin, slack))}

        centre = evaluate(np.asarray(aim, dtype=float))
        if centre is None or not centre["blocked"] or gate0 is None:
            return centre
        best = None
        span = np.asarray(gate1, dtype=float) - np.asarray(gate0, dtype=float)
        for i in range(25):
            ev = evaluate(np.asarray(gate0, dtype=float) + span * (i / 24))
            if ev is None or ev["blocked"]:
                continue
            if best is None or ev["score"] > best["score"]:
                best = ev
        return best or centre

    def corridor(self, start, end):
        """Camera-view polygon of the one-ball-wide strip swept from start to end."""
        d = end - start
        n = np.linalg.norm(d)
        if n == 0:
            return None
        side = np.array([-d[1], d[0]]) / n * self.ball_radius
        return [self.to_camera_view(p) for p in [start + side, end + side, end - side, start - side]]

    def pocket_difficulty(self, cue, target, index, max_cut_deg=75, touching=False):
        """
        How hard it is to pot target (top-down) into pocket `index` from cue, or None if it can't go.
        Aiming error grows with both distances and with the cut (1 / cos(cut)), and matters more
        the less spare opening the pocket shows from the ball's angle (see pocket_aim).
        Returns (difficulty, cut_deg, aim_point, end_point, margin_mm).
        """
        aimed = self.pocket_aim(index, target, touching)
        if aimed is None:
            return None
        aim, end, margin = aimed
        gate0, gate1 = aimed.gate0, aimed.gate1
        if margin < self.MIN_POCKET_MARGIN:
            return None
        shot, pot = target - cue, aim - target
        d1, d2 = np.linalg.norm(shot), np.linalg.norm(pot)
        if d1 == 0 or d2 == 0:
            return None
        cut = float(np.degrees(np.arccos(np.clip(np.dot(shot, pot) / (d1 * d2), -1, 1))))
        if cut > max_cut_deg:
            return None
        difficulty = (d1 + self.ball_radius) * d2 / (np.cos(np.radians(cut)) * margin)
        return float(difficulty), cut, aim, end, margin, gate0, gate1

    def plan_shot(self, cue_cam, target_cam, balls_cam, prefer=None, max_cut_deg=75, touching=False):
        """
        Chooses a pocket and checks both ball paths for obstructions.
        Inputs and outputs are CAMERA-view coordinates; balls_cam may include the
        cue and object ball (they are excluded automatically).
        Picks the easiest pot whose paths are clear (see pocket_difficulty); if every candidate
        is blocked, returns the easiest with blocked=True and the blocking balls.
        prefer: the pocket index chosen last time; kept unless another is clearly easier, so the
        drawing doesn't flip between two similar pockets from frame to frame.
        touching: the object ball is against a cushion in the picture (vision.touches_cushion), so
        it rolls along it.
        Returns None if no pocket can be reached.
        """
        td_cue = self.ball_to_top_down(cue_cam)
        td_target = self.ball_to_top_down(target_cam)
        others = []
        for b in balls_cam:
            td = self.ball_to_top_down(b[:2])
            # Skip the cue ball and the object ball themselves (and any double detection of them).
            # Checked on screen too: along the table's length the picture is so foreshortened that a
            # few pixels of detection noise is more than a ball's width on the table.
            near_td = min(np.linalg.norm(td - td_cue), np.linalg.norm(td - td_target)) <= self.ball_radius * 1.5
            near_px = any(np.hypot(*(np.asarray(b[:2]) - np.asarray(c))) <= 1.5 * self.ball_radius_px(*c)
                          for c in (cue_cam, target_cam))
            if not (near_td or near_px):
                others.append((td, b[:2]))
        others_td = [o[0] for o in others]

        plans = []
        for index in range(len(self.pockets)):
            rated = self.pocket_difficulty(td_cue, td_target, index, max_cut_deg, touching)
            if rated is None:
                continue
            difficulty, cut, aim, end, margin, gate0, gate1 = rated
            if gate0 is None:
                continue
            # Pocket leather is not a ball. Same test vision uses; a detection that still
            # lands on the leather must not block the pot.
            live = [i for i, (_, cam) in enumerate(others) if not self.at_pocket_mouth(cam[0], cam[1])]
            live_td = [others_td[i] for i in live]
            chosen = self._pick_path(td_cue, td_target, index, aim, gate0, gate1, live_td, margin)
            if chosen is None:
                continue
            aim, end, margin = chosen["aim"], chosen["end"], chosen["margin"]
            cut, difficulty = chosen["cut"], chosen["difficulty"]
            res = chosen["res"]
            ghost = res["impact_point"]
            aim_hits = [live[k] for k in chosen["aim_hits"]]
            pot_hits = [live[k] for k in chosen["pot_hits"]]
            hit_ids = sorted(set(aim_hits) | set(pot_hits))
            end_cam = self.to_camera_view(end)
            plans.append({
                "pocket_index": index,
                "difficulty": difficulty,
                "cut_deg": cut,
                "margin_mm": margin,
                "pocket": end_cam,
                "aim_point": self.to_camera_view(aim),
                "jaws": tuple(self.to_camera_view(j) for j in self.pocket_jaws(index)),
                "aim": (cue_cam, self.to_camera_view(ghost)),
                "pot": (target_cam, end_cam),
                "cue_path": (self.to_camera_view(res["cue_path"][0]), self.to_camera_view(res["cue_path"][1])),
                "aim_corridor": self.corridor(td_cue, ghost),
                "pot_corridor": self.corridor(td_target, aim),
                "blockers": [others[i][1] for i in hit_ids],
                "blocked": bool(hit_ids),
                "aim_blocked": bool(aim_hits),
                "pot_blocked": bool(pot_hits),
            })
        if not plans:
            return None
        plans.sort(key=lambda p: (p["blocked"], p["difficulty"]))
        best = plans[0]
        for p in plans:
            if p["pocket_index"] == prefer and p["blocked"] == best["blocked"] \
                    and p["difficulty"] <= 1.3 * best["difficulty"]:
                return p
        return best

    def update_homography(self, src_pts):
        """
        Updates the homography matrix based on 4 source points (corners of the table).
        src_pts should be a list/array of 4 [x, y] coordinates in order:
        Top-Left, Top-Right, Bottom-Right, Bottom-Left.
        """
        if len(src_pts) != 4:
            return False
            
        src_pts = np.array(src_pts, dtype=np.float32)
        self.M = cv2.getPerspectiveTransform(src_pts, self.dst_pts)
        self.M_inv = cv2.getPerspectiveTransform(self.dst_pts, src_pts)
        return True

    def to_top_down(self, point):
        """Converts a point from camera view to top-down view."""
        if self.M is None: return None
        pt = np.array([[[point[0], point[1]]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.M)
        return transformed[0][0]

    def to_camera_view(self, point):
        """Converts a point from top-down view to camera view."""
        if self.M_inv is None: return None
        pt = np.array([[[point[0], point[1]]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.M_inv)
        return transformed[0][0]

    def calculate_trajectories(self, cue_pos, target_pos, pocket_pos):
        """
        Calculates the aiming line, pot line, and post-collision cue ball trajectory.
        All inputs and outputs are in TOP-DOWN coordinates.
        """
        # 1. Pot line: from target ball to pocket
        pot_vec = pocket_pos - target_pos
        pot_dist = np.linalg.norm(pot_vec)
        if pot_dist == 0: return None
        pot_unit = pot_vec / pot_dist
        
        # 2. Impact point for cue ball
        # The cue ball must be at a distance of 2*ball_radius from the target ball's center
        # along the line connecting the pocket and the target ball.
        # Standard snooker ball diameter is 52.5mm.
        ball_radius = 52.5 / 2 * self.scale
        impact_pos = target_pos - pot_unit * (ball_radius * 2)
        
        # 3. Aiming line: from cue ball current pos to impact point
        aim_vec = impact_pos - cue_pos
        
        # 4. Separation angle (90 degree rule for stun shot)
        # Post-collision cue ball travels along the tangent line
        collision_vec = target_pos - impact_pos # Direction of target ball after hit
        collision_unit = collision_vec / np.linalg.norm(collision_vec)
        
        # Normal vector to collision direction
        # (Assuming the cue ball was moving towards the impact point)
        # The separation angle is 90 degrees if it's a stun shot (no roll).
        # Tangent direction: perpendicular to the collision_unit
        tangent_vec = np.array([-collision_unit[1], collision_unit[0]])
        
        # Determine which side of the tangent to go (away from the hit)
        # We check the dot product with the cue ball's incoming direction
        incoming_vec = impact_pos - cue_pos
        if np.dot(tangent_vec, incoming_vec) < 0:
            tangent_vec = -tangent_vec
            
        return {
            "pot_line": (target_pos, pocket_pos),
            "aim_line": (cue_pos, impact_pos),
            "impact_point": impact_pos,
            "cue_path": (impact_pos, self.ray_to_cushion(impact_pos, tangent_vec))
        }
