"""
Offline tests for live-stream behaviour, built from the saved screenshots (no screen capture).

1. Simulated stream: camera cuts, a player covering balls, a ball rolling away, a pot.
2. Robustness: ball detection and colour labels on smaller / darker / brighter / blurrier copies.

Usage: python test_stream.py
"""
import json
import os
import cv2
import numpy as np
from analyzer import SnookerAnalyzer
from vision import SnookerVision, TableLock
from geometry import SnookerGeometry
from tracking import BallTracker

HERE = os.path.dirname(os.path.abspath(__file__))
S = 1.12  # scale of the main-view screenshot labels (read off a 2000px-wide preview of a 2242px image)

def _load_ground_truth():
    """Ball positions and colours shared with the browser extension's tests."""
    with open(os.path.join(HERE, "test_data", "ground_truth.json"), encoding="utf-8") as f:
        data = json.load(f)
    return {img["image"]: (img["portrait"], [(b["colour"], b["x"], b["y"]) for b in img["balls"]], 1.0)
            for img in data["images"]}

GROUND_TRUTH = _load_ground_truth()

failures = []

def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)

def remove_ball(img, x, y, r):
    """Paints cloth over a ball and its shadow, as if it had been potted."""
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(mask, (int(x), int(y + r * 0.3)), int(r * 1.7), 255, -1)
    return cv2.inpaint(img, mask, 7, cv2.INPAINT_TELEA)

def move_ball(img, x, y, r, nx, ny):
    k = int(r * 1.3)
    patch = img[int(y) - k:int(y) + k, int(x) - k:int(x) + k].copy()
    out = remove_ball(img, x, y, r)
    disc = np.zeros(patch.shape[:2], np.uint8)
    cv2.circle(disc, (k, k), int(r * 1.05), 255, -1)
    region = out[int(ny) - k:int(ny) + k, int(nx) - k:int(nx) + k]
    region[disc > 0] = patch[disc > 0]
    return out

class Stream:
    """Feeds frames to the analyzer at 20 fps of simulated time."""
    def __init__(self):
        self.a = SnookerAnalyzer()
        self.t = 0.0

    def play(self, frame, seconds):
        for _ in range(int(seconds * 20)):
            self.a.process(frame, self.t)
            self.t += 0.05
        return self.a

def stream_test():
    print("Simulated stream (main view: 梯形桌面截屏.png)")
    main = cv2.imread(os.path.join(HERE, "梯形桌面截屏.png"))
    h, w = main.shape[:2]
    blue = (1091 * S, 458 * S)
    # Camera on a player / part of the table: crop and enlarge a corner of the table
    closeup = cv2.resize(main[int(h * 0.55):, int(w * 0.35):int(w * 0.8)], (w, h))
    # Overhead shot from another camera
    overhead = cv2.resize(cv2.imread(os.path.join(HERE, "斯诺克.png")), (w, h))
    # Non-table frame (stream page while loading)
    page = cv2.resize(cv2.imread(os.path.join(HERE, "huya.png")), (w, h))

    s = Stream()
    a = s.play(main, 0.2)
    check("not drawing before the table is learned", a.state == "locking", a.state)
    a = s.play(main, 1.5)
    check("table learned and balls settled", a.state == "settled", a.state)
    check("19 balls tracked", len(a.tracker.balls()) == 19, f"{len(a.tracker.balls())}")
    cue = a.cue_ball
    check("cue ball found", cue is not None and np.hypot(*(cue.pos - (1113 * S, 889 * S))) < 15)

    t = a.select_target((blue[0] - 10, blue[1] + 8))
    check("click selects the blue", t is not None and t.colour == "blue", t.colour if t else None)
    a = s.play(main, 0.1)
    check("blue shot is blocked", a.plan is not None and a.plan["blocked"],
          f"{len(a.plan['blockers'])} blockers" if a.plan else "no plan")

    for name, frame in (("player close-up / part of table", closeup), ("overhead camera", overhead),
                        ("non-table frame", page)):
        a = s.play(frame, 0.6)
        check(f"cut to {name}: lines hidden", a.state == "other_view" and a.plan is None, a.state)
    a = s.play(main, 0.1)
    check("cut back: main view recognised immediately", a.state == "settled", a.state)
    check("cut back: blue still selected and plan shown",
          a.target is not None and a.target.colour == "blue" and a.plan is not None)

    # Moving player, hand and cue crossing the red cluster.
    b = SnookerAnalyzer()
    tb = 0.0
    for i in range(20):
        b.process(main, tb)
        tb += 0.1
    b.select_target(blue)
    check("selection immediately produces a plan", b.plan is not None)
    states, counts, plans = [], [], []
    def player(f, x):
        cv2.rectangle(f, (x, 760), (x + 380, 1100), (38, 32, 35), -1)
        cv2.ellipse(f, (x - 25, 850), (70, 32), 15, 0, 360, (105, 135, 190), -1)
        cv2.line(f, (x - 250, 750), (x + 60, 870), (164, 200, 220), 7)
        return f
    for i in range(36):
        progress = (i + 1) / 12 if i < 12 else 1 if i < 22 else max(0, 1 - (i - 21) / 14)
        x = int(np.floor(w - progress * 900 + 0.5))
        b.process(player(main.copy(), x), tb)
        tb += 0.1
        states.append(b.state); counts.append(len(b.tracker.balls())); plans.append(b.plan is not None)
    for i in range(10):
        b.process(main, tb); tb += 0.1
    check("moving player: always settled", all(v == "settled" for v in states), str(states))
    check("moving player: plan always present", all(plans), f"{sum(plans)}/{len(plans)}")
    check("moving player: balls retained", all(n == 19 for n in counts), str(counts))
    check("moving player: no ghost balls afterwards", len(b.tracker.balls()) == 19, str(len(b.tracker.balls())))
    moving_states = []
    for i in range(1, 6):
        f = player(move_ball(main, *blue, 18.5, blue[0] + i * 40, blue[1] - i * 25), w - 900)
        for j in range(2):
            b.process(f, tb); tb += 0.1; moving_states.append(b.state)
    check("ball rolls while player is present: lines hidden", "moving" in moving_states and b.plan is None, str(moving_states))
    stopped_at = tb
    while tb - stopped_at <= 1.0 and b.state != "settled":
        b.process(f, tb); tb += 0.1
    check("ball settles within 1.0 s of stopping", b.state == "settled" and tb - stopped_at <= 1.00001, f"{tb - stopped_at:.1f} s")

    # A player leans over and covers part of the red cluster
    covered = main.copy()
    cv2.rectangle(covered, (int(1060 * S), int(700 * S)), (int(1320 * S), int(830 * S)), (30, 30, 30), -1)
    a = s.play(covered, 1.0)
    check("player covering reds: still settled", a.state == "settled", a.state)
    check("covered reds remembered", len(a.tracker.balls()) == 19, f"{len(a.tracker.balls())}")
    check("covered reds still block the shot", a.plan is not None and a.plan["blocked"])
    a = s.play(main, 0.5)

    # The blue rolls away in steps
    r = a.target.r
    moved = main
    states = []
    for i in range(1, 6):
        frame = move_ball(main, blue[0], blue[1], r, blue[0] + 40 * i, blue[1] - 25 * i)
        a = s.play(frame, 0.2)
        states.append(a.state)
        moved = frame
    check("while the blue rolls: lines hidden", "moving" in states and a.plan is None, ",".join(states))
    check("blue moved away: selection cleared", a.target is None)
    a = s.play(moved, 1.0)
    check("balls settle again", a.state == "settled", a.state)

    # The cue ball comes to rest touching a red, then rolls away: the cue ball marker must
    # follow the white, not stay on the red it was touching
    s2 = Stream()
    cue0 = np.array([1113 * S, 889 * S])
    red = np.array([1227 * S, 972 * S])
    rr = 18.5
    touching = red + (cue0 - red) / np.linalg.norm(cue0 - red) * 2 * rr
    a2 = s2.play(move_ball(main, cue0[0], cue0[1], rr, touching[0], touching[1]), 2.0)
    c = a2.cue_ball
    check("cue ball resting against a red: found", c is not None and np.linalg.norm(c.pos - touching) < 12,
          None if c is None else f"at {c.pos.round()}")
    for i in (1, 2, 3):
        p = touching + (cue0 - touching) * i / 4
        a2 = s2.play(move_ball(main, cue0[0], cue0[1], rr, p[0], p[1]), 0.2)
    a2 = s2.play(main, 1.5)
    c = a2.cue_ball
    check("cue ball rolls away from the red: marker follows the white",
          c is not None and np.linalg.norm(c.pos - cue0) < 12, None if c is None else f"at {c.pos.round()}")
    near_red = [t for t in a2.tracker.balls() if np.linalg.norm(t.pos - red) < 12]
    check("the red it touched is still a red", len(near_red) == 1 and near_red[0].colour == "red",
          ",".join(t.colour for t in near_red))

    # Pot the pink: it should be forgotten
    pink = (549 * S, 898 * S)
    potted = remove_ball(moved, pink[0], pink[1], r * 1.1)
    a = s.play(potted, 1.0)
    colours = [t.colour for t in a.tracker.balls()]
    check("potted pink forgotten", "pink" not in colours and len(colours) == 18, f"{len(colours)} balls")

def occlusion_test():
    print("Occlusion evidence (real-image simulations)")
    main = cv2.imread(os.path.join(HERE, "梯形桌面截屏.png"))
    blue = (1091 * S, 458 * S)
    def warm():
        a = SnookerAnalyzer()
        for i in range(12): a.process(main, i * 0.25)
        a.select_target(blue)
        return a
    a = warm()
    cx, cy = a.cue_ball.pos
    r = a.cue_ball.r
    def pt(x, y): return (int(np.floor(x + 0.5)), int(np.floor(y + 0.5)))
    def bridge(f):
        cv2.rectangle(f, pt(cx + 65, cy + 35), pt(cx + 260, cy + 150), (38, 32, 35), -1)
        cv2.ellipse(f, pt(cx, cy + 60), (90, 34), 0, 0, 360, (105, 135, 190), -1)
        cv2.line(f, pt(cx + 180, cy + 85), pt(cx + 24, cy + 3), (164, 200, 220), 7)
        return f
    ready = bridge(main.copy())
    for i in range(4): a.process(ready, 3 + i * 0.25)
    check("bridge hand and cue beside still white: settled with plan", a.state == "settled" and a.plan is not None)
    cold = SnookerAnalyzer()
    for i in range(12): cold.process(ready, i * 0.25)
    check("view learned with bridge hand: cue still found", cold.cue_ball is not None and np.hypot(*(cold.cue_ball.pos - (cx, cy))) < r)
    # The same cold start, but the white is struck while its track is still tentative.
    cold2 = SnookerAnalyzer()
    for i in range(11): cold2.process(ready, i * 0.25)
    tentative = cold2.cue_ball is not None and cold2.cue_ball.uncertain and cold2.state == "settled"
    cold_states = []
    for i in range(1, 5):
        cold2.process(bridge(move_ball(main, cx, cy, r, cx - i * 40, cy)), 2.75 + i * 0.25)
        cold_states.append(cold2.state)
    check("tentative white struck beside bridge hand: judged moving", tentative and all(v == "moving" for v in cold_states[1:]), f"tentative={tentative} {cold_states}")
    states, lines = [], []
    for i in range(1, 6):
        f = bridge(move_ball(main, cx, cy, r, cx - i * 40, cy))
        if i == 1:
            mask = a.vision.tracking_occluder_mask(f, a.geometry.playing_area(), a.geometry.ball_radius_px, a.tracker.tracks.values())
            check("struck white fixture: old position is occluded-near but bare cloth", mask(cx, cy) and a.vision.is_cloth_at(f, cx, cy, r))
        a.process(f, 4 + i * 0.25); states.append(a.state); lines.append(a.plan is not None)
    check("white struck beside bridge hand: moving at every sampled roll, lines hidden", all(v == "moving" for v in states) and not any(lines), str(states))
    check("white struck beside bridge hand: motion diagnostics retained", a.tracker.motion_event is not None and all(k in a.tracker.motion_event for k in ("reason", "x", "y", "t")))
    b = warm(); target = b.target; tid = target.id; origin = target.pos.copy()
    def cover(f):
        cv2.rectangle(f, pt(origin[0] - 70, origin[1] - 55), pt(origin[0] + 170, origin[1] + 70), (38, 32, 35), -1)
        return f
    hidden = cover(main.copy())
    for i in range(4): b.process(hidden, 3 + i * 0.25)
    check("target covered before shot: selection and plan retained", b.target_id == tid and b.plan is not None and b.state == "settled" and not b.target.visible)
    gone = remove_ball(main, *origin, target.r)
    hidden_gone = cover(gone.copy())
    for i in range(4): b.process(hidden_gone, 4 + i * 0.25)
    check("target moved under opaque cover: no unsupported motion claim", b.state == "settled" and b.target_id == tid)
    b.process(gone, 5)
    check("cover leaves missing target: immediately moving, selection and lines cleared", b.state == "moving" and b.target is None and b.plan is None)
    for i in range(1, 6): b.process(gone, 5 + i * 0.25)
    check("cover leaves missing target: no ghost at old position", tid not in b.tracker.tracks and len(b.tracker.balls()) == 18 and not any(np.hypot(*(t.pos - origin)) < target.r for t in b.tracker.balls()))


def tracking_occlusion_test():
    print("Tracking evidence (controlled detections)")
    tr = BallTracker(); ball = (100, 100, 10, "blue")
    no = lambda *args: False
    yes = lambda *args: True
    for i in range(6): tr.update([ball], i * 0.2, no)
    established, last_motion = tr.balls()[0], tr.last_motion
    for i, dx in enumerate((8, 8, 22, 22, 3, 4)):
        tr.update([(100 + dx, 100, 10, "blue")], 2 + i * 0.2, no, yes)
    check("covered first/second-pass shifts and small drift: position held, hidden, no motion", established.pos[0] == 100 and not established.visible and tr.last_motion == last_motion)
    tr.update([(122, 100, 10, "blue")], 4, yes, yes)
    check("old position bare inside occlusion mask: movement still counts", established.pos[0] == 122 and tr.last_motion == 4)
    tr.update([(145, 100, 10, "blue")], 5, no, lambda x, y: x < 140)
    check("destination outside occlusion: second-pass movement still counts", established.pos[0] == 145 and tr.last_motion == 5)
    u = BallTracker()
    for i in range(5): u.update([(100 + i * 20, 100, 10, "pink")], i * 0.25, no, yes)
    check("tentative skin track: appearance and movement do not count or block", u.last_motion == 0 and len(u.balls()) == 0 and any(t.uncertain for t in u.tracks.values()))
    u.update([], 2, no, yes)
    check("tentative skin disappears under cover: removed without motion or ghost", len(u.tracks) == 0 and u.last_motion == 0)
    for i in range(3): u.update([(200, 100, 10, "white")], 3 + i * 0.25, no, yes)
    check("tentative white can be found without becoming a blocker", u.cue_ball() is not None and len(u.balls()) == 0)
    for i in range(2): u.update([(200, 100, 10, "white")], 4 + i * 0.25, no)
    check("tentative track needs three consecutive stable clear sightings", len(u.balls()) == 0)
    u.update([(200, 100, 10, "white")], 4.5, no)
    check("stable clear track promoted without a motion event", len(u.balls()) == 1 and u.last_motion == 0)
    transient = BallTracker()
    transient.update([ball], 0, no); transient.update([ball], 1, no)
    transient.update([ball, (300, 100, 10, "red")], 2, no)
    transient.update([ball], 2.25, lambda x, y, r: x == 300)
    check("single one-off detection on open cloth (noise): no motion", transient.last_motion == 0 and transient.uncertain_event["reason"] == "transient-once")
    transient.update([ball, (340, 100, 10, "red")], 2.5, no)
    transient.update([ball], 2.75, lambda x, y, r: x == 340)
    check("one-off detections twice running (a rolling ball): positive motion evidence", transient.last_motion == 2.75 and transient.motion_event["reason"] == "transient-cleared" and not transient.settled(2.75))
    sporadic = BallTracker()
    sporadic.update([ball], 0, no); sporadic.update([ball], 1, no)
    for t0 in (2, 4, 6):
        sporadic.update([ball, (300, 100, 10, "red")], t0, no)
        sporadic.update([ball], t0 + 0.25, lambda x, y, r: x == 300)
    check("sporadic one-off detections seconds apart: never motion", sporadic.last_motion == 0)
    pack = BallTracker()
    pack_dets = [(100, 100, 10, "red"), (120, 100, 10, "red"), (110, 117, 10, "red")]
    for i in range(8): pack.update(pack_dets, i * 0.2, no, yes)
    check("touching balls inside the mask, still for a while: not yet balls", len(pack.balls()) == 0)
    pack.update(pack_dets, 1.6, no, yes)
    check("touching balls inside the mask, still long enough: established without motion", len(pack.balls()) == 3 and pack.last_motion == 0)
    appearing = BallTracker()
    appearing.update([ball], 0, no); appearing.update([ball], 1, no)
    appearing.update([ball, (300, 100, 10, "red")], 2, no)
    appearing.update([ball, (300, 100, 10, "red")], 2.25, no)
    check("new clear ball confirmation alone does not restart settling", len(appearing.balls()) == 2 and appearing.last_motion == 0 and appearing.settled(2.25))
    appearing.update([ball, (300, 100, 10, "red"), (500, 100, 10, "pink")], 3, no)
    appearing.update([ball, (300, 100, 10, "red")], 3.25, no, lambda x, y: x > 400)
    appearing.update([ball, (300, 100, 10, "red")], 4, lambda x, y, r: x > 400)
    check("one-off patch then covered: later cloth is not delayed rolling evidence", len(appearing.tracks) == 2 and appearing.last_motion == 0)

def robustness_test():
    print("Robustness: detection + colour labels on degraded copies")
    variants = {
        "original": lambda im: im,
        "half size": lambda im: cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
        "darker (x0.6)": lambda im: cv2.convertScaleAbs(im, alpha=0.6),
        "brighter (x1.3)": lambda im: cv2.convertScaleAbs(im, alpha=1.3),
        "blurry": lambda im: cv2.GaussianBlur(im, (7, 7), 2.5),
    }
    for image, (portrait, gt, scale) in GROUND_TRUTH.items():
        base = cv2.imread(os.path.join(HERE, image))
        for vname, fn in variants.items():
            im = fn(base)
            k = im.shape[1] / base.shape[1]
            v, g, lock = SnookerVision(), SnookerGeometry(), TableLock()
            g.set_orientation(portrait)
            ok, approx = v.detect_main_view(im)
            if not ok or approx is None or len(approx) != 4:
                check(f"{image} {vname}: table found", False)
                continue
            g.update_homography(lock.sort_corners(approx))
            found_balls = v.find_balls(im, g.playing_area(), g.ball_radius_px)
            balls = [b[:3] for b in found_balls]
            labels = [b[3] for b in found_balls]
            found = right = 0
            wrong = []
            for colour, x, y in gt:
                x, y = x * scale * k, y * scale * k
                if not balls:
                    break
                i = min(range(len(balls)), key=lambda i: np.hypot(balls[i][0] - x, balls[i][1] - y))
                if np.hypot(balls[i][0] - x, balls[i][1] - y) < 12 * k + 4:
                    found += 1
                    if labels[i] == colour:
                        right += 1
                    else:
                        wrong.append(f"{colour}->{labels[i]}")
            extra = len(balls) - found
            check(f"{image} {vname}: {found}/{len(gt)} found, {right}/{len(gt)} colours right, {extra} extra",
                  found == len(gt) and right == len(gt) and extra == 0, ", ".join(wrong))

def pale_pink_test():
    """A pale, glossy pink (strong lighting) must not be taken for the cue ball."""
    print("Pale pink vs cue ball (test_data/直播实测_主视角_球员遮挡.png)")
    base = cv2.imread(os.path.join(HERE, "test_data", "直播实测_主视角_球员遮挡.png"))
    pink, cue = (519, 356), (683, 549)
    for wash in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
        im = base.copy()
        disc = np.zeros(im.shape[:2], np.uint8)
        cv2.circle(disc, pink, 8, 255, -1)
        im[disc > 0] = (im[disc > 0] * (1 - wash) + 255 * wash).astype(np.uint8)
        v, g = SnookerVision(), SnookerGeometry()
        ok, approx = v.detect_main_view(im)
        g.update_homography(TableLock.sort_corners(approx))
        found = v.find_balls(im, g.playing_area(), g.ball_radius_px)
        at = lambda p: [b[3] for b in found if np.hypot(b[0] - p[0], b[1] - p[1]) < 8]
        check(f"pink washed {int(wash * 100)}% towards white: still pink, cue ball still white",
              at(pink) == ["pink"] and at(cue) == ["white"], f"pink -> {at(pink)}, cue -> {at(cue)}")

def pocket_leather_test():
    """Cream pocket leather at a pocket mouth must not become a ball (it was taken for the cue ball)."""
    print("Pocket leather (test_data/直播实测_主视角_球员遮挡.png)")
    base = cv2.imread(os.path.join(HERE, "test_data", "直播实测_主视角_球员遮挡.png"))
    for name, bgr in (("cream", (200, 225, 235)), ("off-white", (215, 225, 230))):
        im = base.copy()
        cv2.circle(im, (316, 305), 8, bgr, -1)  # in the top-left pocket, where the leather is
        s = Stream()
        a = s.play(im, 2.0)
        colours = {t.colour: t.pos for t in a.tracker.balls()}
        near_pocket = [t.colour for t in a.tracker.balls() if np.hypot(*(t.pos - (316, 305))) < 10]
        cue = a.cue_ball
        check(f"{name} leather at a pocket: not a ball, cue ball and pink unaffected",
              not near_pocket and cue is not None and np.hypot(*(cue.pos - (683, 549))) < 8
              and "pink" in colours and np.hypot(*(colours["pink"] - (519, 356))) < 8,
              f"at pocket: {near_pocket}, cue: {None if cue is None else cue.pos.round()}")

SPOTS_MM = {"yellow": (889 - 292, 737), "brown": (889, 737), "green": (889 + 292, 737),
            "blue": (889, 1784.5), "pink": (889, 2676.75), "black": (889, 3245)}

def green_wall_test():
    """A green sponsor wall behind the table, about as big as the cloth itself."""
    print("Green wall behind the table (test_data/直播实测_绿色背景墙.png)")
    img = cv2.imread(os.path.join(HERE, "test_data", "直播实测_绿色背景墙.png"))

    def on_table(q):
        return q is not None and all(250 < y < 780 and 280 < x < 1260 for x, y in np.asarray(q).reshape(-1, 2))

    v = SnookerVision()
    ok, quad = v.detect_main_view(img)
    check("table found, not the wall", ok and on_table(quad))
    # The same wall with the commentator box and the logo lettering greened over: clearly the biggest green area
    bigger = img.copy()
    cv2.rectangle(bigger, (0, 20), (img.shape[1] - 1, 270), (60, 170, 40), -1)
    ok, quad = v.detect_main_view(bigger)
    check("wall bigger than the table: table still found", ok and on_table(quad))
    a = SnookerAnalyzer()
    states = []
    for i in range(30):
        a.process(bigger if i % 2 else img, i * 0.1)
        states.append(a.state)
    first = states.index("settled") if "settled" in states else -1
    check("wall and table trading places as the biggest green area: view stays locked",
          first > 0 and all(v == "settled" for v in states[first:]), "".join(v[0] for v in states))
    check("balls found on that table", len(a.tracker.balls()) >= 10 and a.cue_ball is not None, str(len(a.tracker.balls())))


def background_test():
    print("Background changes around a learned view")
    base = cv2.imread(os.path.join(HERE, "test_data", "直播实测_主视角_球员遮挡.png"))
    warm = SnookerAnalyzer()
    for i in range(20):
        warm.process(base, i * 0.1)
    tl, tr, br, bl = warm.lock.corners
    w, h = tr[0] - tl[0], bl[1] - tl[1]
    def rectangle(frame, x0, y0, x1, y1, colour):
        cv2.rectangle(frame, tuple(int(np.floor(v + 0.5)) for v in (x0, y0)),
                      tuple(int(np.floor(v + 0.5)) for v in (x1, y1)), colour, -1)
    def near(f, u):
        x = bl[0] + u * (br[0] - bl[0] - 0.3 * w)
        rectangle(f, x, bl[1] - 0.22 * h, x + 0.3 * w, f.shape[0] - 1, (34, 28, 28))
    def far(f, u):
        x = tl[0] + u * w
        rectangle(f, x, tl[1] - 0.5 * h, x + 0.15 * w, tl[1] - 0.01 * h, (60, 170, 40))
    def right(f, u):
        y, x = tr[1] + u * 0.6 * h, tr[0] + (br[0] - tr[0]) * u
        rectangle(f, x - 0.10 * w, y, x + 0.25 * w, y + 0.35 * h, (34, 28, 28))
    for name, paint in (("person at near cushion", near), ("green behind far cushion", far),
                        ("person along right rail", right)):
        a, t = SnookerAnalyzer(), 0.0
        for i in range(20):
            a.process(base, t); t += 0.1
        a.select_target(next(b for b in a.tracker.balls() if b.colour == "blue").pos)
        states, lines = [], []
        for i in range(30):
            frame = base.copy(); paint(frame, i / 29); a.process(frame, t); t += 0.1
            states.append(a.state); lines.append(a.plan is not None)
        check(f"{name}: lines never drop", all(v == "settled" for v in states) and all(lines),
              "".join(v[0] for v in states))
    a, t = SnookerAnalyzer(), 0.0
    for i in range(20):
        a.process(base, t); t += 0.1
    height, width = base.shape[:2]
    x, y = int(np.floor(width * 0.19 + 0.5)), int(np.floor(height * 0.19 + 0.5))
    rw, rh = int(np.floor(width * 0.62 + 0.5)), int(np.floor(height * 0.62 + 0.5))
    close = cv2.resize(base[y:y + rh, x:x + rw], (width, height))
    a.process(close, t); t += 0.1
    check("close-up of the same table: lines hidden", a.state == "other_view", a.state)
    a.process(base, t)
    check("back from the close-up: view recognised at once", a.state not in ("other_view", "locking"), a.state)
    g = BallTracker(); gb = (100, 100, 10, "green"); rb = (200, 100, 10, "red")
    for i in range(4):
        g.update([gb, rb], i * 0.2, lambda x, y, r: True)
    g.update([rb], 1.0, lambda x, y, r: True)
    check("green missed once: kept, no motion", len(g.balls()) == 2 and g.last_motion == 0)
    g.update([gb, rb], 1.2, lambda x, y, r: True)
    g.update([rb], 1.4, lambda x, y, r: True); g.update([rb], 1.6, lambda x, y, r: True)
    check("green missed twice: kept", len(g.balls()) == 2 and g.last_motion == 0)
    g.update([rb], 1.8, lambda x, y, r: True)
    check("green missed three times: gone, motion", len(g.balls()) == 1 and g.last_motion == 1.8)
    g.update([], 2.0, lambda x, y, r: True)
    check("other ball missed once: gone, motion", len(g.balls()) == 0 and g.last_motion == 2.0)


def convergence_test():
    print("Temporal convergence")
    tr = BallTracker(); version = -1; planned = None
    for i in range(100):
        tr.update([(100, 100 + (1.2 if i < 6 else 0), 10, "white")], i * 0.2, lambda x, y, r: False)
        if tr.settled(i * 0.2) and tr.version != version:
            planned = tr.balls()[0].pos.copy(); version = tr.version
    estimate, plan_error = tr.balls()[0].pos[1] - 100, planned[1] - 100
    check("estimate and cached plan converge", abs(plan_error) < 0.3 and abs(estimate) < 0.1,
          f"estimate {estimate:.4f}, plan {plan_error:.4f} px")
    tr.update([(105, 105, 10, "white")], 21, lambda x, y, r: True)
    tr.update([(110, 110, 10, "white")], 21.2, lambda x, y, r: True)
    check("motion resets samples and settling", not tr.settled(21.2) and tr.balls()[0].position_samples == 1)
    seed, total = 7, 0.0
    def rand():
        nonlocal seed
        seed = (seed * 1664525 + 1013904223) & 0xffffffff
        return seed / 4294967296
    for run in range(100):
        tr = BallTracker()
        for i in range(100):
            tr.update([(100 + 2 * rand() - 1, 100 + 2 * rand() - 1, 10, "white")],
                      i * 0.2, lambda x, y, r: False)
        total += np.sum((tr.balls()[0].pos - 100) ** 2)
    rms = np.sqrt(total / 200)
    check("stationary noise RMS below 0.08 px", rms < 0.08, f"{rms:.4f} px")


def cream_cue_test():
    """A cream cue ball on a broadcast with a strong green cast: much more saturated than a neutral white."""
    print("Cream cue ball with a green cast (test_data/直播实测_偏黄白球.png)")
    img = cv2.imread(os.path.join(HERE, "test_data", "直播实测_偏黄白球.png"))
    v = SnookerVision()

    def label(x, y, r):
        return v.classify_balls(img, [(x, y, r)], 59)[0]

    tries = [label(360 + dx, 548 + dy, r) for dx, dy in ((0, 0), (2, 0), (-2, 0), (0, 2), (0, -2), (0, 3)) for r in (8, 9, 10)]
    check("cream cue ball: white wherever the detected centre lands", all(t == "white" for t in tries), ",".join(sorted(set(tries))))
    check("yellow ball on the same picture: still yellow", label(522, 268, 7) == "yellow", label(522, 268, 7))
    check("red ball on the same picture: still reddish", label(369, 344, 7) in ("red", "reddish"), label(369, 344, 7))


def calibration_test():
    """Balls sitting on their spots must map to the spots' known table positions."""
    print("Calibration against the spots")
    cases = {"梯形桌面截屏.png": {"yellow": (1037, 233), "brown": (1224, 233), "green": (1412, 233), "blue": (1222, 513)},
             # by spot occupied, whatever the ball's colour
             "test_data/直播实测_主视角_球员遮挡.png": {"brown": (519, 356), "green": (586, 356), "blue": (521, 434),
                                                 "pink": (519, 512), "black": (520, 569)}}
    for name, on_spots in cases.items():
        im = cv2.imread(os.path.join(HERE, name))
        v, g = SnookerVision(), SnookerGeometry()
        ok, quad = v.detect_main_view(im)
        g.update_homography(TableLock.sort_corners(quad))
        found = v.find_balls(im, g.playing_area(), g.ball_radius_px)
        errs = []
        for spot, approx in on_spots.items():
            b = min(found, key=lambda f: np.hypot(f[0] - approx[0], f[1] - approx[1]))
            mm = g.ball_to_top_down(b[:2]) / g.scale - g.RAIL
            errs.append(float(np.hypot(*(mm - SPOTS_MM[spot]))))
        check(f"{name}: balls on spots map within half a ball of the spots",
              np.mean(errs) < 20 and max(errs) < 35, f"mean {np.mean(errs):.0f} mm, worst {max(errs):.0f} mm")

def pocket_aim_test():
    """A pocket is an opening between two jaws: aim through its middle, end in the hole."""
    print("Pocket aiming")
    g = SnookerGeometry()
    g.update_homography(g.dst_pts)
    P = lambda *xy: np.array(xy, dtype=float)
    m, R = g.CUSHION * g.scale, g.ball_radius
    for i in range(6):
        j1, j2 = g.pocket_jaws(i)
        t = np.asarray(g.pockets[i], float) - g.pocket_axis(i) * 600 * g.scale     # straight in
        aim, end, margin = g.pocket_aim(i, t)[:3]
        check(f"pocket {i}: straight in, aim at the middle of the opening, line ends further out in the hole",
              np.linalg.norm(aim - (j1 + j2) / 2) < 0.2 * g.scale and np.linalg.norm(end - t) > np.linalg.norm(aim - t) + 5)
    ref = np.asarray(g.pockets[0], float)
    t = P(m + R, ref[1] + 900 * g.scale)
    a = g.pocket_aim(0, t, touching=True)
    check("ball touching a cushion: rolls parallel to it",
          abs(a[0][0] - t[0]) / g.scale < 0.5 and g._path_enters(0, t, a[0]), f"{(a[0][0] - t[0]) / g.scale:.1f} mm sideways")
    h = P(m + R + 8 * g.scale, ref[1] + 900 * g.scale)
    b = g.pocket_aim(0, h)
    off_mid = (b[0][0] - (ref[0] + 31.5 * g.scale)) / g.scale
    check("ball just off a cushion: aim at the outer side, still clear of the cushion",
          off_mid > 2 and g._path_enters(0, h, b[0]), f"aim {off_mid:.1f} mm off the middle, away from the cushion")
    shift = lambda q: float(np.linalg.norm(q[0] - ref - 31.5 * g.scale)) / g.scale
    a2 = g.pocket_aim(0, ref + P(300, 800) * g.scale)
    a3 = g.pocket_aim(0, ref + P(150, 800) * g.scale)
    check("the steeper the angle, the further out the aim", shift(a3) > shift(a2) > 0.5, f"{shift(a2):.1f} mm < {shift(a3):.1f} mm")
    straight = g.pocket_aim(0, P(300, 300))[2]
    along = g.pocket_aim(0, P(m + R + 1, 600))[2]
    check("corner pocket: more room from the diagonal than from along the cushion, both possible",
          straight > along > g.MIN_POCKET_MARGIN, f"{straight:.0f} mm vs {along:.0f} mm each side")
    square = g.pocket_aim(4, P(300, g.target_h / 2))[2]
    angled = g.pocket_aim(4, P(300, g.target_h / 2 - 250))[2]
    steep = g.pocket_aim(4, P(m + 40, 300))[2]
    check("middle pocket: opening narrows with the angle and closes when too steep",
          square > angled > 0 > steep, f"{square:.0f} / {angled:.0f} / {steep:.0f} mm")
    plan = g.plan_shot(P(400, 900), P(300, 400), [])
    aim, end, _ = g.pocket_aim(plan["pocket_index"], P(300, 400))[:3]
    d1, d2 = aim - P(300, 400), end - aim
    check("drawn pot line is one straight line through the aim point to the hole",
          np.linalg.norm(plan["pocket"] - end) < 0.5 and abs(d1[0] * d2[1] - d1[1] * d2[0]) < 1e-6 * np.linalg.norm(d1))

def shot_regression_test():
    """The four crops don't show the whole table, so a homography from detect_main_view is the picture
    border. These are the marked balls (white ring = cue, yellow ring = object ball) on the calibrated
    table in the arrangement each picture shows."""
    print("Cushion balls, blockers behind the object ball, narrow corner")
    g = SnookerGeometry()
    g.update_homography(g.dst_pts)
    P = lambda *xy: np.array(xy, dtype=float)
    m, R, s = g.CUSHION * g.scale, g.ball_radius, g.scale

    # Both crops have the object ball on the left cushion (nose at x = m). The pot line must clear
    # the cushions and jaws, and leave that cushion rather than run into it: the effective pocket
    # centre for a cushion ball is the middle of the lines that go in, which drifts off the rail.
    def cushion_check(name, pocket, target, cue):
        plan = g.plan_shot(cue, target, [cue, target])
        aimed = g.pocket_aim(pocket, target)
        off = lambda p: (p[0] - m) / s
        ok = (plan is not None and not plan["blocked"] and plan["pocket_index"] == pocket
              and g._path_enters(pocket, target, aimed[0]) and off(aimed[0]) >= off(target) - 0.5
              and aimed[2] >= g.MIN_POCKET_MARGIN)
        check(f"{name}: pot line clears the cushion, never runs into it, margin either side", ok,
              "no plan" if plan is None else
              f"pocket {plan['pocket_index']} off-rail {off(target):.1f} -> {off(aimed[0]):.1f} mm margin {aimed[2]:.1f} cut {plan['cut_deg']:.1f}")

    cushion_check("贴库球_左上角袋", 0, P(m + R, 280), P(m + 80 * s, 500))
    jaw = g.pocket_jaws(3)[1]
    cushion_check("贴库球_左下角袋", 3, P(m + R, jaw[1] - 200 * s), P(m + 90 * s, jaw[1] - 420 * s))

    target, cue = P(m + R + 30 * s, 220), P(m + 80 * s, 500)
    aimed = g.pocket_aim(0, target)
    d = aimed[0] - target
    u = d / np.linalg.norm(d)
    n = np.array([-u[1], u[0]])
    ang = np.radians(100)
    beside = target + (np.cos(ang) * u + np.sin(ang) * n) * 1.95 * R
    plan = g.plan_shot(cue, target, [cue, target, beside])
    ahead = target + u * (60 * s)
    blocked = g.plan_shot(cue, target, [cue, target, ahead])
    check("误判_贴球_无阻挡: ball behind the pot is not a blocker",
          plan is not None and not plan["blocked"] and plan["pocket_index"] == 0,
          "no plan" if plan is None else f"blocked {plan['blocked']} pocket {plan['pocket_index']}")
    check("a ball genuinely in front of the object ball still blocks",
          blocked is not None and blocked["blocked"] and blocked["pocket_index"] == 0,
          "no plan" if blocked is None else f"blocked {blocked['blocked']}")

    target, cue = P(g.target_w - 200, g.target_h - 250), P(g.target_w - 400, g.target_h - 500)
    aimed = g.pocket_aim(2, target)
    d = aimed[0] - target
    u = d / np.linalg.norm(d)
    n = np.array([-u[1], u[0]])
    clip = aimed[0] - u * (3 * R) + n * (48 * s)
    plan = g.plan_shot(cue, target, [cue, target, clip])
    ref, hole = g.pockets[2], g.pocket_hole(2)
    skin = ref + (hole - ref) * 0.3
    clean = g.plan_shot(cue, target, [cue, target, skin])
    check("误判_贴库角袋_勉强能进: a line inside the window is not blocked",
          plan is not None and not plan["blocked"] and plan["pocket_index"] == 2 and 0 < plan["margin_mm"] < aimed[2],
          "no plan" if plan is None else f"blocked {plan['blocked']} pocket {plan['pocket_index']} margin {plan['margin_mm']:.2f} cut {plan['cut_deg']:.1f}")
    check("pocket leather on the mouth is not a blocker",
          clean is not None and not clean["blocked"] and g.at_pocket_mouth(skin[0], skin[1]),
          "no plan" if clean is None else f"blocked {clean['blocked']}")


def nose_test():
    """The playing area's corners found in real broadcast frames (checked by eye against the
    cushions' feet and the middle pockets' jaws), from several venues and cameras. A player
    covering a corner: not found, and the outline with the usual cushion width is used instead."""
    print("Cushion noses in real broadcast frames")
    expected = {'test_data/全台_2.png': [(423, 144), (1075, 150), (1358, 940), (137, 928)], 'test_data/全台_3.png': [(345, 125), (1189, 127), (1335, 736), (208, 733)], 'test_data/全台_4.png': [(565, 167), (1421, 170), (1797, 1205), (186, 1195)], 'test_data/全台_丁俊晖_贴库绿球.png': [(430, 208), (1580, 210), (1772, 1066), (234, 1060)], 'test_data/全台_1.png': None}
    for name, want in expected.items():
        im = cv2.imread(os.path.join(HERE, name))
        vis, g = SnookerVision(), SnookerGeometry()
        ok, approx = vis.detect_main_view(im)
        outline = TableLock.sort_corners(approx)
        g.calibrate(outline)
        got = vis.find_noses(im, outline, g.ball_radius_px)
        if want is None:
            check(f"{name}: corner covered, noses not used", got is None)
            continue
        err = None if got is None else max(float(np.hypot(*(np.asarray(p) - np.asarray(w)))) for p, w in zip(got, want))
        check(f"{name}: playing-area corners within 3 px", err is not None and err <= 3,
              "not found" if err is None else f"{err:.1f} px")
    im = cv2.imread(os.path.join(HERE, "test_data/全台_4.png"))
    a, t = SnookerAnalyzer(), 0.0
    for _ in range(40):
        a.process(im, t)
        t += 0.05
    check("analyzer calibrates from the cushion noses in the main view",
          a.geometry.RAIL == 0 and a.state == "settled", f"state {a.state} rail {a.geometry.RAIL}")


def split_ball_test():
    """全台_黑球重复识别: the black ball's lit top and shaded bottom were found as two balls."""
    print("One ball found twice")
    im = cv2.imread(os.path.join(HERE, "test_data", "全台_黑球重复识别.png"))
    a = SnookerAnalyzer()
    for i in range(60):
        a.process(im, i * 0.05)
    balls = a.tracker.balls()
    near = [b for b in balls if np.hypot(b.pos[0] - 783, b.pos[1] - 627) < 20]
    twice = [(p.colour, q.colour) for i, p in enumerate(balls) for q in balls[i + 1:]
             if np.hypot(p.pos[0] - q.pos[0], p.pos[1] - q.pos[1]) < SnookerVision.DUPLICATE_GAP * max(p.r, q.r)]
    check("全台_黑球重复识别: no ball counted twice", not twice, ", ".join(b.colour for b in balls))
    # Circle detection alone misses the far brown (and, in Python's OpenCV build, the blue);
    # _recover_blobs finds them
    check("全台_黑球重复识别: 8 balls on the table, 8 found",
          sorted(b.colour for b in balls) == sorted(["red", "white", "yellow", "pink", "black", "brown", "green", "blue"]),
          ", ".join(b.colour for b in balls))
    check("the black ball is one ball", len(near) == 1 and near[0].colour == "black", ", ".join(b.colour for b in near))
    kept = SnookerVision.drop_duplicates([(100, 100, 9, "red"), (111, 100, 9, "red"), (300, 100, 9, "unknown"), (300, 110, 8, "black")])
    check("touching reds stay two, even foreshortened; a split ball keeps its colour", len(kept) == 3 and kept[2][3] == "black",
          ", ".join(b[3] for b in kept))


def stray_nose_test():
    """库边重叠_红球左底袋_去线: a cushion line found despite stray samples pulling a plain fit off."""
    print("Cushion lines with stray samples")
    im = cv2.imread(os.path.join(HERE, "test_data", "库边重叠_红球左底袋_去线.png"))
    vis, g = SnookerVision(), SnookerGeometry()
    ok, approx = vis.detect_main_view(im)
    outline = TableLock.sort_corners(approx)
    g.calibrate(outline)
    noses = vis.find_noses(im, outline, g.ball_radius_px)
    check("库边重叠: all four cushion lines found", noses is not None)
    if noses is not None:
        g.calibrate(outline, noses)
        red = np.array(g.to_top_down((468, 850)))
        aim = np.array(g.pocket_aim(3, red)[0])
        clear = min(red[0], aim[0]) - g.ball_radius
        check("red near the left cushion: its path into the corner stays off the cushion",
              clear > 0 and g._path_enters(3, red, aim), "closest %.1f mm" % (clear / g.scale))
    # 库边重叠_蓝球右底袋: the near cushion's line can't be found (its top is brighter than the bed
    # on the left, darker on the right); that side is estimated and the other three still used.
    im = cv2.imread(os.path.join(HERE, "test_data", "库边重叠_蓝球右底袋.png"))
    g = SnookerGeometry()
    ok, approx = vis.detect_main_view(im)
    outline = TableLock.sort_corners(approx)
    g.calibrate(outline)
    noses = vis.find_noses(im, outline, g.ball_radius_px)
    check("库边重叠_蓝球: one side estimated, the other three found", noses is not None)
    if noses is not None:
        g.calibrate(outline, noses)
        blue = np.array(g.to_top_down((1330, 590)))
        aim = np.array(g.pocket_aim(2, blue)[0])
        clear = g.target_w - max(blue[0], aim[0]) - g.ball_radius
        check("blue near the right cushion: its path into the corner stays off the cushion",
              clear > 0 and g._path_enters(2, blue, aim), "closest %.1f mm" % (clear / g.scale))


def touch_test():
    """Whether a ball is against a cushion, judged from the picture: no cloth between them."""
    print("Balls against a cushion, from the picture")
    frames = {}

    def setup(name):
        if name not in frames:
            im = cv2.imread(os.path.join(HERE, name))
            vis, g = SnookerVision(), SnookerGeometry()
            ok, approx = vis.detect_main_view(im)
            outline = TableLock.sort_corners(approx)
            g.calibrate(outline)
            g.calibrate(outline, vis.find_noses(im, outline, g.ball_radius_px))
            frames[name] = (im, vis, g, vis.find_balls(im, g.playing_area(), g.ball_radius_px))
        return frames[name]

    nearest = lambda balls, pt: min(balls, key=lambda b: np.hypot(b[0] - pt[0], b[1] - pt[1]))
    for name, pt, want, label in [('test_data/全台_丁俊晖_贴库绿球.png', (402, 425), True, '绿球'), ('test_data/全台_丁俊晖_贴库绿球.png', (458, 405), False, '咖啡球'), ('test_data/全台_2.png', (666, 917), True, '红球贴底库'), ('test_data/全台_2.png', (310, 582), False, '蓝球靠边库'), ('test_data/全台_4.png', (1143, 176), True, '白球贴顶库'), ('梯形桌面截屏.png', (1376, 1090), False, '红球靠底库')]:
        im, vis, g, balls = setup(name)
        b = nearest(balls, pt)
        got = vis.touches_cushion(im, b[:2], b[2], g.playing_area())
        check(f"{name} {label}: {'touching' if want else 'gap seen'}", got == want, f"touching {got}")
    # The green ball touches the left cushion: its pot line runs parallel to it. The brown one,
    # off the cushion, angles in.
    im, vis, g, balls = setup("test_data/全台_丁俊晖_贴库绿球.png")
    cue = vis.detect_cue_ball(im)[:2]
    for pt, label, parallel in (((402, 425), "绿球", True), ((458, 405), "咖啡球", False)):
        b = nearest(balls, pt)
        touching = vis.touches_cushion(im, b[:2], b[2], g.playing_area())
        plan = g.plan_shot(cue, b[:2], [q[:2] for q in balls], touching=touching)
        t, a = g.ball_to_top_down(b[:2]), g.to_top_down(plan["aim_point"])
        drift = abs(a[0] - t[0]) / g.scale
        check(f"{label}: pot line {'parallel to the cushion' if parallel else 'angled off it'}",
              plan["pocket_index"] == 0 and not plan["blocked"] and (drift < 1 if parallel else drift > 2),
              f"sideways {drift:.1f} mm")

def pocket_opening_test():
    """The hole each pot line ends in must be where the picture shows a pocket (an independent check)."""
    print("Pocket holes vs the picture")
    for name, portrait, covered in (
            ("梯形桌面截屏.png", True, ()),
            ("test_data/直播实测_主视角_球员遮挡.png", True, (2, 5))):
        im = cv2.imread(os.path.join(HERE, name))
        vis = SnookerVision()
        ok, quad = vis.detect_main_view(im)
        g = SnookerGeometry()
        g.set_orientation(portrait)
        g.update_homography(TableLock.sort_corners(quad))
        refs = [g.to_camera_view(p) for p in g.pockets]
        openings = vis.pocket_openings(im, refs, g.ball_radius_px)
        for i, opening in enumerate(openings):
            if i in covered:
                check(f"{name} pocket {i} covered by the player: not detected", opening is None)
                continue
            hole = g.to_camera_view(g.pocket_hole(i))
            off = None if opening is None else float(np.linalg.norm(opening - hole) / g.ball_radius_px(*refs[i]))
            check(f"{name} pocket {i}: hole within 2.5 ball radii of the dark opening seen",
                  off is not None and off < 2.5, "not found" if off is None else f"{off:.1f} radii")

def pocket_choice_test():
    """Pocket choice by difficulty (distance, cut, middle-pocket entry), kept steady between frames."""
    print("Pocket choice (top-down coordinates)")
    g = SnookerGeometry()
    g.update_homography(g.dst_pts)  # camera == top-down, so positions below are on the flat table
    P = lambda *xy: np.array(xy, dtype=float)
    # Corner pocket needs a thinner cut but is 4x further away than the middle pocket
    plan = g.plan_shot(P(300, 1000), P(200, 800), [])
    check("close middle pocket beats a far corner with a thinner cut", plan["pocket_index"] == 4,
          f"pocket {plan['pocket_index']}, cut {plan['cut_deg']:.0f}")
    # Ball running along the side cushion past the middle pocket: far too steep to drop there
    plan = g.plan_shot(P(70, 150), P(60, 400), [])
    check("steep angle into a middle pocket is not offered", plan is None or plan["pocket_index"] != 4,
          "none" if plan is None else f"pocket {plan['pocket_index']}")
    # Two corner pockets of similar difficulty: the one chosen last time is kept
    cue, target = P(355, 900), P(355, 500)
    first = g.plan_shot(cue, target, [])
    other = 1 - first["pocket_index"]
    again = g.plan_shot(cue, target, [], prefer=other)
    check("near-equal pockets: the previous choice is kept", again["pocket_index"] == other,
          f"first {first['pocket_index']}, kept {again['pocket_index']}")

def jitter_test():
    """Detection noise on still balls must not flicker the drawing or count as movement."""
    print("Jitter on still balls")
    rng = np.random.default_rng(0)
    balls = [(200, 300, "red"), (260, 340, "red"), (400, 500, "blue"), (520, 610, "black"),
             (330, 700, "white"), (600, 250, "pink")]
    tr = BallTracker()
    t, moving_after_settle, versions = 0.0, 0, []
    for i in range(50):  # 10 s of detections every 0.2 s, each off by up to 0.3 radius per axis
        r = 10.0
        dets = [(x + rng.uniform(-0.3, 0.3) * r, y + rng.uniform(-0.3, 0.3) * r, r, c) for x, y, c in balls]
        if i % 7 == 3:  # now and then one detection is off by 0.8 radius for a single frame
            x, y, rr, c = dets[i % len(dets)]
            dets[i % len(dets)] = (x + 0.8 * r, y, rr, c)
        tr.update(dets, t, lambda x, y, rr: False)
        if t > 1.5 and not tr.settled(t):
            moving_after_settle += 1
        versions.append(tr.version)
        t += 0.2
    check("jittering still balls never count as moving", moving_after_settle == 0, f"{moving_after_settle} moving updates")
    check("jitter doesn't replan every update", versions[-1] - versions[10] < 20, f"{versions[-1] - versions[10]} replans in 8 s")

def duplicate_test():
    """One ball must never turn into two (a phantom right next to the cue ball blocked its own path)."""
    print("Duplicate balls")
    never_cloth = lambda x, y, r: False  # the old spot is never bare: worst case for phantoms
    tr = BallTracker()
    for i, c in enumerate(["white"] * 3 + ["brown", "white", "white", "brown", "brown", "white"]):
        tr.update([(683, 549, 8, c), (520, 569, 7, "black")], i * 0.2, never_cloth)
    check("colour label flickering on one ball: still one ball", len(tr.balls()) == 2,
          ", ".join(t.colour for t in tr.balls()))
    tr, x = BallTracker(), 683.0
    for i in range(12):
        if 4 <= i < 8:
            x += 14  # rolls ~1.75 radii between detections, then stops
        tr.update([(x, 549, 8, "white"), (520, 569, 7, "black")], i * 0.2, never_cloth)
    check("ball rolling to a stop leaves no phantom behind", len(tr.balls()) == 2,
          ", ".join(f"{t.colour}@{int(t.pos[0])}" for t in tr.balls()))
    s = Stream()
    a = s.play(cv2.imread(os.path.join(HERE, "test_data", "直播实测_主视角_球员遮挡.png")), 2.0)
    g = a.geometry
    cue, black = np.array([683.0, 549.0]), np.array([520.0, 569.0])
    plan = g.plan_shot(cue, black, [cue, cue + (4, 5), black])
    check("a double detection of the cue ball doesn't block its own path", not plan["blocked"])

def cue_centre_test():
    """The cue ball's centre is the whole ball's, not just its brightly lit top."""
    print("Cue ball centre")
    for image, portrait, truth in (("梯形桌面截屏.png", True, (1246.6, 995.7)),
                                   ("test_data/直播实测_主视角_球员遮挡.png", True, (683.0, 549.0))):
        im = cv2.imread(os.path.join(HERE, image))
        v, g = SnookerVision(), SnookerGeometry()
        g.set_orientation(portrait)
        ok, approx = v.detect_main_view(im)
        g.update_homography(TableLock.sort_corners(approx))
        whites = [b for b in v.find_balls(im, g.playing_area(), g.ball_radius_px) if b[3] == "white"]
        err = None if not whites else float(np.hypot(whites[0][0] - truth[0], whites[0][1] - truth[1]))
        check(f"{image}: cue ball centre within 2 px", err is not None and err < 2.0,
              "not found" if err is None else f"{err:.1f} px off")

if __name__ == "__main__":
    cue_centre_test()
    duplicate_test()
    calibration_test()
    green_wall_test()
    cream_cue_test()
    background_test()
    convergence_test()
    pocket_aim_test()
    shot_regression_test()
    nose_test()
    touch_test()
    split_ball_test()
    stray_nose_test()
    pocket_opening_test()
    pocket_choice_test()
    jitter_test()
    pocket_leather_test()
    stream_test()
    occlusion_test()
    tracking_occlusion_test()
    robustness_test()
    pale_pink_test()
    print(f"\n{'All passed' if not failures else f'{len(failures)} failed'}")
