"""Four applications of uncertainty-aware pose estimation, all on the same model output.

Every mode turns the joints, their calibrated reliability P(accurate) and their spread into a
decision. It shows the decision of a naive system that ignores uncertainty next to it.

    robot   human-robot collaboration: GO / SLOW / STOP near a robot workspace
    coach   home rehabilitation: joint angles with error bars, repetition counter
    care    elderly care: posture (standing / sitting / bending / lying), fall alert
    ergo    workplace ergonomics: posture risk score in the spirit of RULA

None of these is a validated medical or safety product: the pose model is trained on COCO
(everyday photos). They show how a calibrated uncertainty changes the decision.
"""
import collections

import cv2
import numpy as np

NAMES = ['nose', 'L eye', 'R eye', 'L ear', 'R ear', 'L shoulder', 'R shoulder', 'L elbow',
         'R elbow', 'L wrist', 'R wrist', 'L hip', 'R hip', 'L knee', 'R knee', 'L ankle',
         'R ankle']
WRISTS = (9, 10)
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, YELLOW, ORANGE, RED, GREY, CYAN, WHITE, BLUE = (
    (80, 200, 80), (0, 210, 255), (0, 140, 255), (60, 60, 230), (150, 150, 150), (255, 220, 0),
    (255, 255, 255), (230, 150, 60))
DISC = 1.0      # disc radius = DISC x spread: contains the true joint for 90% of labelled COCO joints
RELIABLE = 0.5  # a joint is trusted when P(accurate) >= 0.5

# The spread is calibrated so that a disc of radius 1.0 x spread holds the true joint 90% of the
# time. For an isotropic 2-D Gaussian that radius is 2.146 sigma, so sigma = spread / 2.146.
# Fixed noise (same every frame) keeps the error bars steady instead of flickering.
_EPS = np.random.default_rng(0).standard_normal((256, 17, 2)).astype(np.float32)
UP, DOWN = np.array([0, -1], np.float32), np.array([0, 1], np.float32)


def text(img, s, org, scale=0.5, col=WHITE, th=1):
    cv2.putText(img, s, (int(org[0]), int(org[1])), FONT, scale, col, th, cv2.LINE_AA)


def label(img, s, org, col, scale=0.55):
    """Text on a filled box, for labels drawn over the video."""
    (tw, th), _ = cv2.getTextSize(s, FONT, scale, 1)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x - 3, y - th - 5), (x + tw + 3, y + 4), (30, 30, 30), -1)
    cv2.rectangle(img, (x - 3, y - th - 5), (x + tw + 3, y + 4), col, 1)
    text(img, s, (x, y), scale, col)


def rel_colour(p):
    return GREEN if p >= 0.8 else YELLOW if p >= 0.5 else RED if p >= 0.25 else GREY


# ---------------------------------------------------------------- measurements with error bars
def samples(kp, spread):
    """256 plausible poses drawn from the predicted per-joint uncertainty: (256, 17, 2)."""
    return kp[None] + _EPS * (spread[None, :, None] / 2.146)


def pt(P, j):
    """A joint, or the mean of several joints, for every sample: (..., 2)."""
    return P[..., j, :] if isinstance(j, int) else P[..., list(j), :].mean(-2)


def angle3(P, a, b, c):
    """Angle at joint b between b->a and b->c, in degrees."""
    v1, v2 = pt(P, a) - pt(P, b), pt(P, c) - pt(P, b)
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def direction(P, a, b, ref):
    """Angle between the segment a->b and a fixed image direction (UP / DOWN), in degrees."""
    v = pt(P, b) - pt(P, a)
    cos = (v @ ref) / (np.linalg.norm(v, axis=-1) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def between(P, a, b, c, d):
    """Angle between the segments a->b and c->d, in degrees."""
    v1, v2 = pt(P, b) - pt(P, a), pt(P, d) - pt(P, c)
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def flat(*js):
    out = []
    for j in js:
        out += [j] if isinstance(j, int) else list(j)
    return out


def measure(person, fn, joints, max_pm=15.0):
    """Measure fn on the predicted pose, with a 90% interval from the joint uncertainty.

    ok is True only if every joint used is reliable and the interval is within +-max_pm.
    """
    kp, spr, rel = person['kp'], person['spread'], person['rel']
    raw = float(fn(kp[None])[0])
    vals = fn(samples(kp, spr))
    lo, hi = np.percentile(vals, [5, 95])
    pm = float(hi - lo) / 2
    worst = min(joints, key=lambda j: rel[j])
    ok = rel[worst] >= RELIABLE and pm <= max_pm
    why = '' if ok else (f"can't see {NAMES[worst]}" if rel[worst] < RELIABLE
                         else f'too uncertain (+-{pm:.0f} deg)')
    return dict(raw=raw, pm=pm, vals=vals, ok=ok, why=why, worst=worst,
                worst_rel=float(rel[worst]))


def person(out, p):
    return {k: out[k][p] for k in ('kp', 'rel', 'spread', 'box')}


def hint_for(m):
    """What to tell a person whose measurement cannot be trusted."""
    joint = m['worst']
    if m['worst_rel'] >= RELIABLE:  # visible but too uncertain: the body is too small in the image
        return 'move closer to the camera'
    if joint >= 11:
        return 'step back so your legs are in view'
    if joint >= 5:
        return 'step back or turn so the whole arm is in view'
    return 'face the camera'


# ---------------------------------------------------------------- mode interface
class Mode:
    key = name = title = ''
    keys_help = ''
    disagree = False  # True when the naive system decides differently: highlighted in the panel

    def update(self, out, frame_shape, t):
        """Return (state, colour, reason, naive_text)."""
        raise NotImplementedError

    def draw_scene(self, vis, out):
        pass

    def draw_body(self, pan, y, out):
        return y

    def key_press(self, k):
        return False


# ---------------------------------------------------------------- 1. robot
class RobotMode(Mode):
    key, name, title = '1', 'robot', 'Human-robot collaboration'
    keys_help = 'z move workspace'
    COL = {'GO': (60, 170, 60), 'SLOW': (0, 170, 255), 'STOP': (40, 40, 220)}

    def __init__(self, zone='right'):
        self.zone = zone
        self.rect = None

    def key_press(self, k):
        if k == ord('z'):
            self.zone = 'left' if self.zone == 'right' else 'right'
            return True
        return False

    def update(self, out, frame_shape, t):
        h, w = frame_shape[:2]
        self.rect = (int(w * 0.70), int(h * 0.15), w - 8, int(h * 0.85)) if self.zone == 'right' \
            else (8, int(h * 0.15), int(w * 0.30), int(h * 0.85))
        self.disagree = False
        if out is None:
            return 'GO', self.COL['GO'], 'workspace clear', 'GO'
        state, naive, why = robot_state(out, self.rect, near_px=0.15 * w)
        self.disagree = state != naive
        return state, self.COL[state], why, naive

    def draw_scene(self, vis, out):
        rect = self.rect
        ov = vis.copy()
        cv2.rectangle(ov, rect[:2], rect[2:], (40, 40, 200), -1)
        vis[:] = cv2.addWeighted(ov, 0.18, vis, 0.82, 0)
        cv2.rectangle(vis, rect[:2], rect[2:], (40, 40, 220), 2)
        cv2.rectangle(vis, rect[:2], (rect[0] + 190, rect[1] + 30), (40, 40, 220), -1)
        text(vis, 'ROBOT WORKSPACE', (rect[0] + 8, rect[1] + 21), 0.55, WHITE, 2)

    def draw_body(self, pan, y, out):
        return reliability_bars(pan, y, out)


def dist_to_rect(p, rect):
    x0, y0, x1, y1 = rect
    dx = max(x0 - p[0], 0, p[0] - x1)
    dy = max(y0 - p[1], 0, p[1] - y1)
    return float(np.hypot(dx, dy))


def robot_state(out, rect, near_px):
    """Uncertainty-aware decision, the naive decision, and the reason."""
    state, naive, why = 'GO', 'GO', 'workspace clear'
    rank = {'GO': 0, 'SLOW': 1, 'STOP': 2}
    for p in range(len(out['kp'])):
        kp, rel, spr = out['kp'][p], out['rel'][p], out['spread'][p]
        person_near = min(dist_to_rect(kp[j], rect) for j in range(17) if rel[j] >= RELIABLE) \
            if (rel >= RELIABLE).any() else 1e9
        for j in WRISTS:
            d = dist_to_rect(kp[j], rect)
            if d == 0 and rank[naive] < 2:
                naive = 'STOP'
            r = DISC * spr[j]
            if rel[j] >= RELIABLE and d == 0:
                s, w = 'STOP', f'{NAMES[j]} inside workspace'
            elif rel[j] >= 0.25 and d <= r:
                s, w = 'SLOW', f'{NAMES[j]} uncertain, may reach workspace'
            elif rel[j] < 0.25 and person_near < near_px:
                s, w = 'SLOW', f'{NAMES[j]} not visible near robot'
            else:
                continue
            if rank[s] > rank[state]:
                state, why = s, w
    if rank[naive] > rank[state]:  # uncertainty may only add caution, never remove it
        state, why = naive, 'wrist position inside workspace'
    return state, naive, why


def reliability_bars(pan, y, out, joints=range(17), title=True):
    if out is None or not len(out['kp']):
        return y
    rel, sel = out['rel'][0], set(out['sel'][0].tolist()) if out['refine'] else set()
    if title:
        text(pan, f'person 1 of {len(out["kp"])}: joint reliability P(accurate)', (14, y), 0.45)
        y += 8
    for j in joints:
        y += 17
        r = float(rel[j])
        text(pan, NAMES[j], (14, y), 0.42, CYAN if j in sel else WHITE)
        x0 = 112
        cv2.rectangle(pan, (x0, y - 10), (x0 + 170, y), (60, 60, 60), -1)
        cv2.rectangle(pan, (x0, y - 10), (x0 + int(170 * r), y), rel_colour(r), -1)
        text(pan, f'{r * 100:3.0f}%', (x0 + 176, y), 0.42)
        if j in sel:
            i = out['sel'][0].tolist().index(j)
            d = np.linalg.norm(out['kp'][0, j] - out['coarse'][0, j])
            text(pan, f'{d:3.1f}px' if out['kept'][0, i] > 0.5 else 'kept', (x0 + 222, y), 0.4, CYAN)
    return y + 20


# ---------------------------------------------------------------- 2. rehabilitation coach
EXERCISES = [
    dict(name='Arm raise', what='shoulder', sides=[(5, 7), (6, 8)], kind='dir', pick=max,
         high=True, enter=80, exit=30, lo=0, hi=180,
         cue_go='raise your arm to shoulder height', cue_back='good, now lower it slowly'),
    dict(name='Elbow curl', what='elbow', sides=[(5, 7, 9), (6, 8, 10)], kind='angle', pick=min,
         high=False, enter=60, exit=140, lo=30, hi=180,
         cue_go='bend your elbow fully', cue_back='good, now straighten your arm'),
    dict(name='Squat', what='knee', sides=[(11, 13, 15), (12, 14, 16)], kind='angle', pick=min,
         high=False, enter=110, exit=160, lo=60, hi=180,
         cue_go='bend your knees', cue_back='good, now stand up straight'),
]


class Reps:
    """Repetition counter with hysteresis: rest -> target -> rest is one repetition."""

    def __init__(self, ex):
        self.ex, self.n, self.at = ex, 0, False

    def update(self, v):
        ex = self.ex
        reached = v >= ex['enter'] if ex['high'] else v <= ex['enter']
        back = v <= ex['exit'] if ex['high'] else v >= ex['exit']
        if not self.at and reached:
            self.at = True
        elif self.at and back:
            self.at = False
            self.n += 1
            return True
        return False


class CoachMode(Mode):
    key, name, title = '2', 'coach', 'Home rehabilitation coach'
    keys_help = 'e next exercise | c reset'

    def __init__(self, exercise=0):
        self.ex_i = exercise
        self.reset()

    def reset(self):
        ex = EXERCISES[self.ex_i]
        self.ours, self.naive = Reps(ex), Reps(ex)
        self.best = None
        self.frames = self.unmeasured = 0
        self.last_rep_t = -1e9
        self.m = None

    def key_press(self, k):
        if k == ord('e'):
            self.ex_i = (self.ex_i + 1) % len(EXERCISES)
            self.reset()
            return True
        if k == ord('c'):
            self.reset()
            return True
        return False

    def measure_sides(self, per):
        ex = EXERCISES[self.ex_i]
        ms = []
        for s in ex['sides']:
            if ex['kind'] == 'dir':
                m = measure(per, lambda P, s=s: direction(P, s[0], s[1], DOWN), list(s), max_pm=20)
                m['at'] = s[0]
            else:
                m = measure(per, lambda P, s=s: angle3(P, s[0], s[1], s[2]), list(s), max_pm=20)
                m['at'] = s[1]
            ms.append(m)
        good = [m for m in ms if m['ok']]
        best_raw = ex['pick'](ms, key=lambda m: m['raw'])  # naive: ignores reliability
        if good:
            return ex['pick'](good, key=lambda m: m['raw']), best_raw
        return max(ms, key=lambda m: m['worst_rel']), best_raw

    def update(self, out, frame_shape, t):
        ex = EXERCISES[self.ex_i]
        self.disagree = False
        if out is None:
            self.m = None
            return 'NO PERSON', GREY, 'stand in front of the camera', '-'
        m, naive_m = self.measure_sides(person(out, 0))
        self.m = m
        self.frames += 1
        self.naive.update(naive_m['raw'])
        self.disagree = self.naive.n != self.ours.n or not m['ok']
        if not m['ok']:
            self.unmeasured += 1
            return ("CAN'T MEASURE", ORANGE, f"{m['why']}: {hint_for(m)}",
                    f"{naive_m['raw']:.0f} deg, reps {self.naive.n}")
        if self.ours.update(m['raw']):
            self.last_rep_t = t
        v = m['raw']
        if self.best is None or (v > self.best[0] if ex['high'] else v < self.best[0]):
            self.best = (v, m['pm'])
        if t - self.last_rep_t < 1.2:
            return f'REP {self.ours.n}!', (60, 170, 60), 'well done', f'reps {self.naive.n}'
        cue = ex['cue_back'] if self.ours.at else ex['cue_go']
        return 'MEASURING', BLUE, cue, f"{naive_m['raw']:.0f} deg, reps {self.naive.n}"

    def draw_scene(self, vis, out):
        m = self.m
        if out is None or m is None:
            return
        c = out['kp'][0, m['at']]
        s = f"{m['raw']:.0f} deg +-{m['pm']:.0f}" if m['ok'] else f"? ({m['why']})"
        label(vis, s, (c[0] + 14, c[1] - 14), GREEN if m['ok'] else ORANGE, 0.7)

    def draw_body(self, pan, y, out):
        ex = EXERCISES[self.ex_i]
        text(pan, f'Exercise: {ex["name"]}   (e = next)', (14, y), 0.55, WHITE, 1)
        y += 30
        m = self.m
        if m is not None and m['ok']:
            text(pan, f'{ex["what"]} angle  {m["raw"]:.0f} deg  +-{m["pm"]:.0f}', (14, y), 0.7, GREEN, 2)
        elif m is not None:
            text(pan, f'{ex["what"]} angle  --  ({m["why"]})', (14, y), 0.55, ORANGE, 1)
        y += 14
        x0, x1 = 14, 366  # angle scale with the target zone
        cv2.rectangle(pan, (x0, y), (x1, y + 14), (60, 60, 60), -1)

        def X(v):
            return int(x0 + (x1 - x0) * (np.clip(v, ex['lo'], ex['hi']) - ex['lo']) / (ex['hi'] - ex['lo']))
        tz = (X(ex['enter']), x1) if ex['high'] else (x0, X(ex['enter']))
        cv2.rectangle(pan, (tz[0], y), (tz[1], y + 14), (50, 110, 50), -1)
        if m is not None and m['ok']:
            a, b = X(m['raw'] - m['pm']), X(m['raw'] + m['pm'])
            cv2.rectangle(pan, (a, y + 3), (max(b, a + 2), y + 11), GREEN, -1)
            cv2.line(pan, (X(m['raw']), y - 3), (X(m['raw']), y + 17), WHITE, 2)
        text(pan, f'{ex["lo"]}', (x0, y + 30), 0.38, GREY)
        text(pan, f'target {"above" if ex["high"] else "below"} {ex["enter"]} deg', (x0 + 110, y + 30), 0.38, GREY)
        text(pan, f'{ex["hi"]}', (x1 - 24, y + 30), 0.38, GREY)
        y += 62
        text(pan, f'Repetitions:  {self.ours.n}', (14, y), 0.85, WHITE, 2)
        y += 26
        text(pan, f'naive counter (ignores reliability): {self.naive.n}', (14, y), 0.45,
             YELLOW if self.naive.n != self.ours.n else GREY)
        y += 26
        if self.best:
            text(pan, f'best range of motion: {self.best[0]:.0f} deg +-{self.best[1]:.0f}', (14, y), 0.5)
        else:
            text(pan, 'best range of motion: --', (14, y), 0.5, GREY)
        y += 22
        pct = 100 * self.unmeasured / max(self.frames, 1)
        text(pan, f'frames not measured (joint hidden): {pct:.0f}%', (14, y), 0.45, GREY)
        y += 28
        for s in ('An angle is shown and counted only when all its joints',
                  'are reliable and its 90% interval is within +-20 deg.',
                  'A physiotherapist gets numbers they can trust.'):
            text(pan, s, (14, y), 0.4, GREY)
            y += 16
        y += 8
        joints = sorted({j for s in ex['sides'] for j in s})
        return reliability_bars(pan, y, out, joints, title=False)


# ---------------------------------------------------------------- 3. elderly care
POSTURE_COL = {'standing': GREEN, 'sitting': BLUE, 'upright': (120, 200, 120),
               'bending': YELLOW, 'lying': RED, 'unknown': GREY}


def classify_posture(per):
    """Posture from the torso angle (with its uncertainty) and the thighs.

    Returns (posture, confidence, reason)."""
    rel = per['rel']
    sh = [j for j in (5, 6) if rel[j] >= RELIABLE]
    hp = [j for j in (11, 12) if rel[j] >= RELIABLE]
    if not sh or not hp:
        miss = 'shoulders' if not sh else 'hips'
        return 'unknown', 0.0, f'{miss} hidden'
    vals = direction(samples(per['kp'], per['spread']), hp, sh, UP)
    p_lying, p_up = float((vals > 60).mean()), float((vals < 35).mean())
    if p_lying >= 0.8:
        return 'lying', p_lying, f'torso {np.median(vals):.0f} deg from vertical'
    if p_up < 0.8:
        p_bend = float(((vals >= 35) & (vals <= 60)).mean())
        if p_bend >= 0.8:
            return 'bending', p_bend, f'torso {np.median(vals):.0f} deg from vertical'
        return 'unknown', max(p_lying, p_up, p_bend), 'posture ambiguous'
    thighs = []
    for hip, knee in ((11, 13), (12, 14)):
        if rel[hip] >= RELIABLE and rel[knee] >= RELIABLE:
            thighs.append(float(np.median(direction(samples(per['kp'], per['spread']), hip, knee, DOWN))))
    if not thighs:
        return 'upright', p_up, 'legs hidden: sitting or standing?'
    th = max(thighs)
    if th > 55:
        return 'sitting', p_up, f'thigh {th:.0f} deg from vertical'
    if th < 30:
        return 'standing', p_up, f'thigh {th:.0f} deg from vertical'
    return 'upright', p_up, 'between sitting and standing'


class CareMode(Mode):
    key, name, title = '3', 'care', 'Elderly care monitor'
    keys_help = 'c clear alert'
    WINDOW = 60.0  # seconds of history shown in the timeline

    def __init__(self):
        self.reset()

    def reset(self):
        self.hist = collections.deque()   # (t, posture) of the person in view
        self.recent = collections.deque(maxlen=8)
        self.naive_recent = collections.deque(maxlen=8)
        self.alert_t = None
        self.unknown_since = self.lying_since = None
        self.upright_since = None
        self.time_in = collections.Counter()
        self.last_t = None
        self.cur = self.reason = None
        self.conf = 0.0

    def key_press(self, k):
        if k == ord('c'):
            self.reset()
            return True
        return False

    def update(self, out, frame_shape, t):
        dt = 0.0 if self.last_t is None else min(t - self.last_t, 1.0)
        self.last_t = t
        self.disagree = False
        if out is None:
            self.cur = None
            self.recent.clear()
            self.naive_recent.clear()
            if self.alert_t is not None:
                return 'FALL DETECTED', (40, 40, 220), 'person no longer visible: call staff', 'no person'
            return 'NO ONE IN VIEW', GREY, 'monitoring', 'no person'
        per = person(out, 0)
        post, conf, why = classify_posture(per)
        self.recent.append(post)
        cur = collections.Counter(self.recent).most_common(1)[0][0]  # majority of the last ~0.3 s
        self.cur, self.conf, self.reason = cur, conf, why
        self.hist.append((t, cur))
        while self.hist and self.hist[0][0] < t - self.WINDOW:
            self.hist.popleft()
        if cur != 'unknown':
            self.time_in[cur] += dt
        bw, bh = per['box'][2] - per['box'][0], per['box'][3] - per['box'][1]
        self.naive_recent.append(bw > bh)  # classic baseline: a box wider than tall = fallen
        naive_fallen = len(self.naive_recent) >= 4 and all(list(self.naive_recent)[-4:])
        naive = 'ALARM (box wider than tall)' if naive_fallen else 'OK'
        ours_alarm = self.alert_t is not None or cur == 'lying'
        self.disagree = naive_fallen != ours_alarm or (cur == 'unknown' and not naive_fallen)

        if cur == 'lying':
            if self.lying_since is None:
                self.lying_since = t
            # a fall: standing or sitting turns into lying within 1.2 s. Lying down on purpose
            # (via bending, more slowly) does not trigger it.
            before = [p for (tt, p) in self.hist if t - 1.2 <= tt < t]
            if self.alert_t is None and any(p in ('standing', 'sitting', 'upright') for p in before):
                self.alert_t = t
        else:
            self.lying_since = None
        if cur in ('standing', 'sitting', 'upright'):
            if self.upright_since is None:
                self.upright_since = t
            if self.alert_t is not None and t - self.upright_since > 3.0:
                self.alert_t = None  # the person got up again
        else:
            self.upright_since = None
        if cur != 'unknown':
            self.unknown_since = None
        elif self.unknown_since is None:
            self.unknown_since = t

        if self.alert_t is not None:
            return 'FALL DETECTED', (40, 40, 220), 'upright -> lying in about 1 s: call staff', naive
        if cur == 'lying':
            secs = t - self.lying_since
            if secs > 10:
                return 'CHECK', ORANGE, f'lying for {secs:.0f} s: is this expected (bed)?', naive
            return 'LYING', YELLOW, f'no fall seen; check if longer than 10 s ({secs:.0f} s)', naive
        if self.unknown_since is not None and t - self.unknown_since > 1.5:
            w = 'possible fall, ' if naive_fallen else ''
            return 'PLEASE CHECK', ORANGE, f'{w}person partly hidden ({why})', naive
        if cur == 'unknown':
            return 'UNCLEAR', (110, 110, 110), f'{why}; asks for a check after 1.5 s', naive
        return 'OK', (60, 170, 60), f'{cur}: {why}', naive

    def draw_scene(self, vis, out):
        if out is not None and self.cur:
            b = out['box'][0]
            label(vis, f'{self.cur.upper()}', (b[0] + 4, max(b[1] - 8, 20)), POSTURE_COL[self.cur], 0.7)
        if self.alert_t is not None:
            h, w = vis.shape[:2]
            cv2.rectangle(vis, (0, 0), (w, 54), (40, 40, 220), -1)
            text(vis, 'FALL DETECTED - call staff', (16, 38), 1.0, WHITE, 2)

    def draw_body(self, pan, y, out):
        if self.cur:
            text(pan, f'posture: {self.cur}', (14, y), 0.8, POSTURE_COL[self.cur], 2)
            y += 22
            text(pan, f'{self.reason}', (14, y), 0.45, GREY)
            if self.cur != 'unknown':
                text(pan, f'confidence {self.conf * 100:.0f}%', (260, y), 0.45, GREY)
        y += 28
        text(pan, f'last {self.WINDOW:.0f} s', (14, y), 0.42)
        y += 8
        x0, x1 = 14, 366
        cv2.rectangle(pan, (x0, y), (x1, y + 22), (55, 55, 55), -1)
        if self.hist:
            tn = self.hist[-1][0]
            for tt, p in self.hist:
                x = int(x1 - (tn - tt) / self.WINDOW * (x1 - x0))
                cv2.line(pan, (x, y), (x, y + 22), POSTURE_COL[p], 2)
        y += 40
        for p in ('standing', 'sitting', 'upright', 'bending', 'lying', 'unknown'):
            cv2.rectangle(pan, (14, y - 10), (26, y), POSTURE_COL[p], -1)
            secs = self.time_in.get(p, 0.0)
            text(pan, f'{p:9s}' + (f'{secs:6.0f} s' if p != 'unknown' else ''), (34, y), 0.42)
            y += 18
        y += 10
        for s in ('A hidden body is reported as "please check", not as',
                  '"OK" and not as a fall: fewer false alarms, no silent',
                  'misses. The naive monitor only looks at the box shape.'):
            text(pan, s, (14, y), 0.4, GREY)
            y += 16
        y += 8
        return reliability_bars(pan, y, out, (5, 6, 11, 12, 13, 14), title=False)


# ---------------------------------------------------------------- 4. ergonomics
def score_arm(a):    # upper-arm elevation from hanging down
    return 1 + np.digitize(a, [20, 45, 90])


def score_trunk(a):  # trunk inclination from vertical
    return 1 + np.digitize(a, [10, 20, 60])


def score_neck(a):   # neck relative to the trunk
    return 1 + np.digitize(a, [10, 20])


LEVEL_COL = {'LOW': (60, 170, 60), 'MEDIUM': (0, 170, 255), 'HIGH': (40, 40, 220)}
SCORE_COL = {1: GREEN, 2: YELLOW, 3: ORANGE, 4: RED}


def level(total):
    return 'LOW' if total <= 4 else 'MEDIUM' if total <= 6 else 'HIGH'


class ErgoMode(Mode):
    key, name, title = '4', 'ergo', 'Workplace ergonomics'
    keys_help = 'c reset timer'

    def __init__(self):
        self.reset()

    def reset(self):
        self.time_at = collections.Counter()
        self.last_t = None
        self.parts = {}

    def key_press(self, k):
        if k == ord('c'):
            self.reset()
            return True
        return False

    def components(self, per):
        rel = per['rel']
        sh = [j for j in (5, 6) if rel[j] >= RELIABLE] or [5, 6]
        hp = [j for j in (11, 12) if rel[j] >= RELIABLE] or [11, 12]
        ears = [j for j in (3, 4) if rel[j] >= RELIABLE] or [3, 4]
        parts = {}
        for nm, (a, b) in (('L upper arm', (5, 7)), ('R upper arm', (6, 8))):
            m = measure(per, lambda P, a=a, b=b: direction(P, a, b, DOWN), [a, b], max_pm=20)
            m['score'], m['fn'], m['at'] = score_arm, (lambda P, a=a, b=b: direction(P, a, b, DOWN)), b
            parts[nm] = m
        m = measure(per, lambda P: direction(P, hp, sh, UP), flat(sh, hp), max_pm=20)
        m['score'], m['at'] = score_trunk, hp[0]
        parts['trunk'] = m
        if parts['trunk']['ok']:  # neck relative to the trunk when the hips are visible
            def fn(P):
                return between(P, hp, sh, sh, ears)
        else:
            def fn(P):
                return direction(P, sh, ears, UP)
        m = measure(per, fn, flat(sh, ears), max_pm=20)
        m['score'], m['at'] = score_neck, ears[0]
        parts['neck'] = m
        return parts

    def update(self, out, frame_shape, t):
        dt = 0.0 if self.last_t is None else min(t - self.last_t, 1.0)
        self.last_t = t
        if out is None:
            self.parts = {}
            return 'NO WORKER', GREY, 'no one in view', '-'
        per = person(out, 0)
        parts = self.components(per)
        self.parts = parts
        arm_raw = max(score_arm(parts[k]['raw']) for k in ('L upper arm', 'R upper arm'))
        naive_total = int(arm_raw + score_trunk(parts['trunk']['raw']) + score_neck(parts['neck']['raw']))
        naive = f'{level(naive_total)} (score {naive_total})'
        self.disagree = True  # reset below when both agree
        # uncertainty-aware: score every plausible pose; unassessed parts count as their minimum
        tot = np.zeros(len(_EPS))
        arms = [parts[k] for k in ('L upper arm', 'R upper arm') if parts[k]['ok']]
        tot += np.max([score_arm(m['vals']) for m in arms], 0) if arms else 1
        for k, f in (('trunk', score_trunk), ('neck', score_neck)):
            tot += f(parts[k]['vals']) if parts[k]['ok'] else 1
        missing = [k for k, m in parts.items() if not m['ok']]
        if len(arms) == 1:
            missing = [k for k in missing if 'arm' not in k]
        if len(missing) >= 3:
            return 'CANNOT ASSESS', GREY, 'too little of the body is visible', naive
        lv = [level(v) for v in tot]
        c = collections.Counter(lv)
        best, n = c.most_common(1)[0]
        lo, hi = level(np.percentile(tot, 5)), level(np.percentile(tot, 95))
        self.time_at[best] += dt
        if missing:
            low = level(np.percentile(tot, 5))  # unassessed parts counted at their minimum
            if low == 'LOW':
                return ('INCOMPLETE', (90, 90, 90),
                        f'not assessed: {", ".join(missing)}; the rest scores LOW', naive)
            return f'AT LEAST {low}', LEVEL_COL[low], f'not assessed: {", ".join(missing)}', naive
        if lo != hi:
            return f'{lo}-{hi}', LEVEL_COL[hi], f'uncertain: {100 * n / len(lv):.0f}% {best}', naive
        self.disagree = best != level(naive_total)
        return f'RISK {best}', LEVEL_COL[best], f'score {np.median(tot):.0f} of 11', naive

    def draw_scene(self, vis, out):
        if out is None:
            return
        kp = out['kp'][0]
        for nm, m in self.parts.items():
            c = kp[m['at']]
            if m['ok']:
                s = int(m['score'](m['raw']))
                label(vis, f'{nm} {m["raw"]:.0f}', (c[0] + 10, c[1] + 4), SCORE_COL[s], 0.45)
            else:
                label(vis, f'{nm} ?', (c[0] + 10, c[1] + 4), GREY, 0.45)

    def draw_body(self, pan, y, out):
        text(pan, 'posture risk (simplified, in the spirit of RULA)', (14, y), 0.45)
        y += 24
        for nm in ('L upper arm', 'R upper arm', 'trunk', 'neck'):
            m = self.parts.get(nm)
            if m is None:
                continue
            if m['ok']:
                s = int(m['score'](m['raw']))
                text(pan, f'{nm:12s}{m["raw"]:5.0f} deg +-{m["pm"]:2.0f}', (14, y), 0.48)
                cv2.rectangle(pan, (262, y - 12), (262 + 22 * s, y + 2), SCORE_COL[s], -1)
                text(pan, f'{s}', (350, y), 0.48)
            else:
                text(pan, f'{nm:12s}  not assessed ({m["why"]})', (14, y), 0.42, GREY)
            y += 22
        y += 10
        tot = sum(self.time_at.values())
        if tot > 0:
            text(pan, 'time at each risk level', (14, y), 0.45)
            y += 10
            x = 14
            for lv in ('LOW', 'MEDIUM', 'HIGH'):
                w = int(352 * self.time_at[lv] / tot)
                cv2.rectangle(pan, (x, y), (x + w, y + 18), LEVEL_COL[lv], -1)
                x += w
            y += 36
            text(pan, '   '.join(f'{lv.lower()} {100 * self.time_at[lv] / tot:.0f}%'
                               for lv in ('LOW', 'MEDIUM', 'HIGH')), (14, y), 0.42)
            y += 24
        for s in ('Each score is computed on 256 plausible poses drawn from',
                  'the joint uncertainty. A hidden body part gives "at least',
                  '..." instead of a falsely reassuring LOW. Not a certified',
                  'RULA assessment; best viewed from the side.'):
            text(pan, s, (14, y), 0.4, GREY)
            y += 16
        return y


MODES = [RobotMode, CoachMode, CareMode, ErgoMode]
