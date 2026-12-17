"""2D cut-out cartoon characters and props, animated per frame.

Style follows the reference video: big round white heads with dot eyes,
stick limbs, small patterned bodies. Characters are drawn in screen space
on top of the background, so they stay sharp in close-ups and look the same
in every shot.

Storyboard keys (see README):

    "characters": {"hero": {"shirt": "#e07a28", "hat": "topknot", ...}}
    scene "cast":  [{"id": "hero", "x": 0.32, "y": 0.84, "h": 0.24,
                     "face": "right", "action": "wrap", "mouth": "smile"}]
    shot "act":    {"hero": {"action": "talk", "mouth": "talk"}}
    scene/shot "props": [{"type": "thread_ball", "x": 0.55, "y": 0.81, "r": 0.06}]
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable

from PIL import Image, ImageDraw

INK = (24, 20, 18)
SKIN = (246, 240, 228)
SUPERSAMPLE = 2


def _rgb(value: Any, default: tuple[int, int, int]) -> tuple[int, int, int]:
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        return tuple(int(v) for v in value[:3])  # type: ignore[return-value]
    text = str(value).lstrip("#")
    if len(text) != 6:
        return default
    return tuple(int(text[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))  # type: ignore[return-value]


def _dir(angle_deg: float, facing: int) -> tuple[float, float]:
    """Unit vector for a limb angle: 0 = straight down, 90 = forward, 180 = up."""
    radians = math.radians(angle_deg)
    return math.sin(radians) * facing, math.cos(radians)


# --------------------------------------------------------------------- poses


@dataclass
class Pose:
    lean: float = 0.0          # torso lean forward, degrees
    tilt: float = 0.0          # extra head tilt forward, degrees
    crouch: float = 0.0        # 0..1, lowers the hips
    bob: float = 0.0           # vertical offset in body heights (+ = up)
    dx: float = 0.0            # horizontal offset in body heights (+ = forward)
    rot: float = 0.0           # whole-body rotation, degrees
    far_arm: tuple[float, float] = (8.0, 4.0)
    near_arm: tuple[float, float] = (-8.0, -4.0)
    far_leg: tuple[float, float] = (4.0, 2.0)
    near_leg: tuple[float, float] = (-4.0, -2.0)
    hold: str | None = None    # item in the near hand
    sit: bool = False


def _wave(t: float, hz: float, phase: float = 0.0) -> float:
    return math.sin(2.0 * math.pi * hz * t + phase)


def pose_idle(t: float, seed: float) -> Pose:
    s = _wave(t, 0.7, seed)
    return Pose(bob=0.006 * s, tilt=2.0 * _wave(t, 0.45, seed), far_arm=(10 + 3 * s, 6), near_arm=(-10 - 3 * s, -6))


def pose_talk(t: float, seed: float) -> Pose:
    gesture = 0.5 + 0.5 * _wave(t, 1.1, seed)
    return Pose(
        bob=0.008 * _wave(t, 1.6, seed),
        tilt=5.0 * _wave(t, 1.3, seed),
        far_arm=(12, 8),
        near_arm=(35 + 45 * gesture, 70 + 50 * gesture),
    )


def pose_walk(t: float, seed: float, hz: float = 1.7, amp: float = 28.0) -> Pose:
    s = _wave(t, hz, seed)
    return Pose(
        bob=0.018 * abs(_wave(t, hz, seed)),
        lean=4.0,
        far_leg=(amp * s, amp * s - 18 * max(0.0, -s)),
        near_leg=(-amp * s, -amp * s - 18 * max(0.0, s)),
        far_arm=(-amp * 0.8 * s, -amp * 0.8 * s + 15),
        near_arm=(amp * 0.8 * s, amp * 0.8 * s + 15),
    )


def pose_sneak(t: float, seed: float) -> Pose:
    s = _wave(t, 1.0, seed)
    return Pose(
        lean=22.0,
        crouch=0.35,
        bob=0.006 * abs(s),
        tilt=-6.0,
        far_leg=(35 + 16 * s, -10 + 10 * s),
        near_leg=(35 - 16 * s, -10 - 10 * s),
        far_arm=(55, 95),
        near_arm=(70 + 8 * s, 115),
    )


def pose_push(t: float, seed: float) -> Pose:
    pose = pose_walk(t, seed, hz=1.2, amp=22.0)
    pose.lean = 22.0
    pose.far_arm = (78, 92)
    pose.near_arm = (84, 96)
    return pose


def pose_pull(t: float, seed: float) -> Pose:
    tug = _wave(t, 2.4, seed)
    return Pose(
        lean=-18.0 - 5.0 * tug,
        crouch=0.25,
        dx=-0.012 * tug,
        tilt=-8.0,
        far_leg=(28, 10),
        near_leg=(-22, -8),
        far_arm=(75 + 6 * tug, 85),
        near_arm=(70 + 6 * tug, 82),
    )


def pose_wrap(t: float, seed: float) -> Pose:
    a = 2.0 * math.pi * 1.4 * t + seed
    return Pose(
        lean=10.0,
        bob=0.005 * math.sin(a),
        tilt=-6.0,
        far_arm=(60 + 25 * math.sin(a), 100 + 30 * math.cos(a)),
        near_arm=(60 + 25 * math.sin(a + math.pi), 100 + 30 * math.cos(a + math.pi)),
    )


def pose_point(t: float, seed: float) -> Pose:
    jab = max(0.0, _wave(t, 1.8, seed))
    return Pose(
        lean=6.0 + 4.0 * jab,
        tilt=4.0 * jab,
        bob=0.006 * jab,
        far_arm=(12, 6),
        near_arm=(88 + 6 * jab, 92 + 6 * jab),
    )


def pose_dismiss(t: float, seed: float) -> Pose:
    swing = _wave(t, 2.2, seed)
    return Pose(
        lean=-4.0,
        tilt=-6.0 + 4.0 * swing,
        far_arm=(20, 60),
        near_arm=(80 + 40 * swing, 120 + 50 * swing),
    )


def pose_cheer(t: float, seed: float) -> Pose:
    hop = abs(_wave(t, 1.9, seed))
    wave = 15.0 * _wave(t, 3.0, seed)
    return Pose(
        bob=0.045 * hop,
        # a V above the shoulders so the arms clear the big head
        far_arm=(-118 + wave * 0.5, -148 + wave),
        near_arm=(118 - wave * 0.5, 148 - wave),
        far_leg=(10, 0),
        near_leg=(-10, 0),
    )


def pose_shocked(t: float, seed: float) -> Pose:
    jolt = math.exp(-t * 6.0)
    tremble = 2.5 * _wave(t, 11.0, seed)
    return Pose(
        bob=0.06 * jolt,
        lean=-8.0,
        tilt=-10.0 + tremble,
        far_arm=(140 + tremble, 165),
        near_arm=(130 - tremble, 160),
        far_leg=(16, 10),
        near_leg=(-16, -10),
    )


def pose_sip(t: float, seed: float) -> Pose:
    cycle = (t * 0.45 + seed * 0.1) % 1.0
    raise_amount = math.sin(math.pi * min(1.0, cycle / 0.6)) if cycle < 0.6 else 0.0
    return Pose(
        bob=0.004 * _wave(t, 0.6, seed),
        tilt=-12.0 * raise_amount,
        far_arm=(10, 6),
        near_arm=(40 + 70 * raise_amount, 120 + 50 * raise_amount),
        hold="cup",
    )


def pose_sit_sip(t: float, seed: float) -> Pose:
    pose = pose_sip(t, seed)
    pose.sit = True
    pose.far_leg = (92, 20)
    pose.near_leg = (86, 14)
    return pose


def pose_hold(t: float, seed: float) -> Pose:
    s = _wave(t, 0.7, seed)
    return Pose(bob=0.006 * s, tilt=3.0 * s, far_arm=(60, 100), near_arm=(65, 105))


def pose_blasted(t: float, seed: float) -> Pose:
    flail = _wave(t, 4.0, seed)
    return Pose(
        bob=1.6 * t - 1.1 * t * t,
        dx=-0.9 * t,
        rot=-260.0 * t,
        far_arm=(150 + 30 * flail, 170),
        near_arm=(120 - 30 * flail, 90),
        far_leg=(40 + 25 * flail, 10),
        near_leg=(-30 - 25 * flail, -20),
    )


def pose_run(t: float, seed: float) -> Pose:
    pose = pose_walk(t, seed, hz=2.6, amp=42.0)
    pose.lean = 14.0
    pose.bob = 0.035 * abs(_wave(t, 2.6, seed))
    s = _wave(t, 2.6, seed)
    pose.far_arm = (-50 * s + 10, -50 * s + 70)
    pose.near_arm = (50 * s + 10, 50 * s + 70)
    return pose


def pose_jump(t: float, seed: float) -> Pose:
    cycle = (t * 0.8 + seed * 0.1) % 1.0
    if cycle < 0.45:  # running in
        pose = pose_run(t, seed)
        return pose
    air = (cycle - 0.45) / 0.55
    height = math.sin(math.pi * air)
    return Pose(
        bob=0.30 * height,
        lean=10.0,
        tilt=-8.0,
        far_leg=(60, -20),
        near_leg=(-30, -60),
        far_arm=(150, 160),
        near_arm=(140, 170),
    )


def pose_look_down(t: float, seed: float) -> Pose:
    s = _wave(t, 0.5, seed)
    return Pose(
        lean=12.0,
        tilt=18.0 + 3.0 * s,
        bob=0.004 * s,
        far_arm=(45, 80 + 10 * s),
        near_arm=(50, 85 - 10 * s),
    )


def pose_offer(t: float, seed: float) -> Pose:
    s = _wave(t, 0.8, seed)
    return Pose(
        lean=6.0,
        tilt=4.0 * s,
        bob=0.005 * s,
        far_arm=(20, 30),
        near_arm=(70 + 5 * s, 80 + 5 * s),
        hold="snack",
    )


def pose_wave(t: float, seed: float) -> Pose:
    swing = _wave(t, 2.0, seed)
    return Pose(
        bob=0.006 * swing,
        tilt=4.0 * swing,
        far_arm=(10, 6),
        near_arm=(118 + 6 * swing, 150 + 22 * swing),
    )


def pose_scold(t: float, seed: float) -> Pose:
    wag = _wave(t, 2.4, seed)
    return Pose(
        lean=-4.0,
        tilt=6.0 * wag,
        far_arm=(30, -40),           # hand on hip
        near_arm=(115, 160 + 12 * wag),  # wagging finger
    )


def pose_think(t: float, seed: float) -> Pose:
    s = _wave(t, 0.5, seed)
    return Pose(tilt=-6.0 + 3.0 * s, bob=0.004 * s, far_arm=(30, 95), near_arm=(25 + 3 * s, 165))


def pose_facepalm(t: float, seed: float) -> Pose:
    shake = _wave(t, 1.6, seed)
    return Pose(tilt=10.0 + 4.0 * shake, lean=6.0, far_arm=(70, 175), near_arm=(65, 172))


def pose_shrug(t: float, seed: float) -> Pose:
    up = 0.5 + 0.5 * _wave(t, 0.9, seed)
    return Pose(tilt=6.0 * up, bob=0.008 * up, far_arm=(55 + 10 * up, 150), near_arm=(55 + 10 * up, 150))


def pose_present(t: float, seed: float) -> Pose:
    s = _wave(t, 0.9, seed)
    return Pose(lean=-3.0, tilt=-4.0, bob=0.005 * s, far_arm=(15, 40), near_arm=(110 + 6 * s, 125 + 6 * s))


def pose_read(t: float, seed: float) -> Pose:
    s = _wave(t, 0.6, seed)
    return Pose(lean=4.0, tilt=16.0 + 2.0 * s, far_arm=(40, 110), near_arm=(45, 115), hold="clipboard")


def pose_phone(t: float, seed: float) -> Pose:
    s = _wave(t, 0.7, seed)
    return Pose(tilt=12.0 + 2.0 * s, far_arm=(10, 6), near_arm=(35, 150 + 4 * s), hold="phone")


def _seated(pose: Pose) -> Pose:
    pose.sit = True
    pose.far_leg = (92, 20)
    pose.near_leg = (86, 14)
    return pose


def pose_sit(t: float, seed: float) -> Pose:
    return _seated(pose_idle(t, seed))


def pose_sit_think(t: float, seed: float) -> Pose:
    return _seated(pose_think(t, seed))


def pose_sit_write(t: float, seed: float) -> Pose:
    scribble = _wave(t, 3.0, seed)
    pose = Pose(lean=14.0, tilt=18.0, far_arm=(60, 85), near_arm=(62 + 4 * scribble, 92 + 6 * scribble), hold="pencil")
    return _seated(pose)


def pose_sit_stress(t: float, seed: float) -> Pose:
    return _seated(pose_facepalm(t, seed))


def pose_sit_read(t: float, seed: float) -> Pose:
    return _seated(pose_read(t, seed))


ACTIONS: dict[str, Callable[[float, float], Pose]] = {
    "think": pose_think,
    "facepalm": pose_facepalm,
    "stress": pose_facepalm,
    "shrug": pose_shrug,
    "present": pose_present,
    "read": pose_read,
    "phone": pose_phone,
    "sit": pose_sit,
    "sit_think": pose_sit_think,
    "sit_write": pose_sit_write,
    "sit_stress": pose_sit_stress,
    "sit_read": pose_sit_read,
    "run": pose_run,
    "jump": pose_jump,
    "look_down": pose_look_down,
    "offer": pose_offer,
    "wave": pose_wave,
    "scold": pose_scold,
    "idle": pose_idle,
    "talk": pose_talk,
    "walk": pose_walk,
    "sneak": pose_sneak,
    "push": pose_push,
    "pull": pose_pull,
    "wrap": pose_wrap,
    "point": pose_point,
    "dismiss": pose_dismiss,
    "cheer": pose_cheer,
    "shocked": pose_shocked,
    "sip": pose_sip,
    "sit_sip": pose_sit_sip,
    "hold": pose_hold,
    "blasted": pose_blasted,
}


# ----------------------------------------------------------------- character


@dataclass
class CharacterStyle:
    shirt: tuple[int, int, int] = (224, 122, 40)
    pattern: tuple[int, int, int] = (120, 52, 28)
    longyi: tuple[int, int, int] | None = (70, 96, 70)
    hat: str = "topknot"
    hat_color: tuple[int, int, int] = (30, 26, 24)
    moustache: bool = False
    width: float = 1.0
    hold: str | None = None
    skin: tuple[int, int, int] = SKIN
    bag: tuple[int, int, int] | None = None
    body: str = "clothed"  # "stick" = plain stickman: line torso, no shirt or longyi

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CharacterStyle":
        style = cls()
        style.shirt = _rgb(data.get("shirt"), style.shirt)
        style.pattern = _rgb(data.get("pattern"), _mix(style.shirt, INK, 0.45))
        style.longyi = None if data.get("longyi") is False else _rgb(data.get("longyi"), style.longyi or (70, 96, 70))
        style.hat = str(data.get("hat", style.hat))
        style.hat_color = _rgb(data.get("hat_color"), style.hat_color)
        style.moustache = bool(data.get("moustache", False))
        style.width = float(data.get("width", 1.0))
        style.hold = data.get("hold")
        style.skin = _rgb(data.get("skin"), SKIN)
        style.bag = _rgb(data.get("bag"), (60, 90, 160)) if data.get("bag") else None
        style.body = str(data.get("body", "clothed"))
        if style.body == "stick":
            style.longyi = None
        return style


@dataclass
class Placed:
    """Screen-space positions a character exposes to props (hands, head)."""

    hand: tuple[float, float] = (0.0, 0.0)
    far_hand: tuple[float, float] = (0.0, 0.0)
    head: tuple[float, float] = (0.0, 0.0)
    extras: dict[str, Any] = field(default_factory=dict)


def _blink(t: float, seed: float) -> bool:
    period = 2.6 + (seed % 1.0) * 1.6
    return ((t + seed * 0.37) % period) < 0.11


def _mouth_state(mouth: str, t: float, seed: float) -> str:
    if mouth == "talk":
        rng = random.Random(int(t * 9.0) * 7919 + int(seed * 100))
        return rng.choice(("open", "open", "flat", "o", "grin"))
    if mouth == "shout_talk":
        return "shout" if int(t * 8.0 + seed) % 2 == 0 else "open"
    return mouth


class CharacterPainter:
    """Draw one character into a supersampled RGBA canvas."""

    def __init__(self, style: CharacterStyle) -> None:
        self.style = style

    def paint(
        self,
        target: Image.Image,
        feet: tuple[float, float],
        height: float,
        pose: Pose,
        facing: int,
        mouth: str,
        expression: str,
        t: float,
        seed: float,
    ) -> Placed:
        """Composite the character onto ``target`` with its feet at ``feet`` (screen px)."""
        ss = SUPERSAMPLE
        H = height * ss
        # Tight canvas around the figure (hats/spears reach ~1.45 H up, arms
        # ~0.7 H sideways); rotating poses need a square canvas.
        if abs(pose.rot) > 0.01:
            canvas_w = canvas_h = int(H * 3.2)
            origin = (canvas_w / 2.0, canvas_h / 2.0 + H * 0.45)
        else:
            canvas_w = int(H * 1.6)
            canvas_h = int(H * 1.72)
            origin = (canvas_w / 2.0, H * 1.55)
        canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        placed_local = self._draw(draw, origin, H, pose, facing, mouth, expression, t, seed)

        pivot = (origin[0], origin[1] - H * 0.45)
        small = canvas.reduce(ss)
        if abs(pose.rot) > 0.01:
            small = small.rotate(pose.rot * facing, resample=Image.Resampling.BILINEAR, center=(pivot[0] / ss, pivot[1] / ss))
        offset_x = feet[0] + pose.dx * height * facing - origin[0] / ss
        offset_y = feet[1] - pose.bob * height - origin[1] / ss
        target.alpha_composite(small, (int(round(offset_x)), int(round(offset_y))))

        def to_screen(point: tuple[float, float]) -> tuple[float, float]:
            x, y = point
            if abs(pose.rot) > 0.01:
                angle = -math.radians(pose.rot * facing)
                px, py = x - pivot[0], y - pivot[1]
                x = pivot[0] + px * math.cos(angle) - py * math.sin(angle)
                y = pivot[1] + px * math.sin(angle) + py * math.cos(angle)
            return x / ss + offset_x, y / ss + offset_y

        return Placed(
            hand=to_screen(placed_local.hand),
            far_hand=to_screen(placed_local.far_hand),
            head=to_screen(placed_local.head),
        )

    # ---------------------------------------------------------------- body

    def _limb(self, draw: ImageDraw.ImageDraw, start, a1, a2, l1, l2, width, facing):
        d1 = _dir(a1, facing)
        mid = (start[0] + d1[0] * l1, start[1] + d1[1] * l1)
        d2 = _dir(a2, facing)
        end = (mid[0] + d2[0] * l2, mid[1] + d2[1] * l2)
        draw.line([start, mid, end], fill=INK, width=int(width), joint="curve")
        r = width / 2.0
        for point in (start, mid):
            draw.ellipse((point[0] - r, point[1] - r, point[0] + r, point[1] + r), fill=INK)
        return mid, end

    def _draw(self, draw, origin, H, pose: Pose, facing, mouth, expression, t, seed) -> Placed:
        st = self.style
        line = max(2.0, H * 0.026)
        outline = max(2, int(H * 0.012))
        fx, fy = origin
        hip_height = H * (0.30 - 0.10 * pose.crouch)
        if pose.sit:
            hip_height = H * (0.17 if st.body == "stick" else 0.12)  # stickmen sit on a chair
        hip = (fx, fy - hip_height)
        torso_len = H * 0.27
        torso_dir = _dir(180.0 - pose.lean, facing)
        neck = (hip[0] + torso_dir[0] * torso_len, hip[1] + torso_dir[1] * torso_len)
        stick = st.body == "stick"
        shoulder_frac = 0.74 if stick else 0.86
        shoulder = (hip[0] + torso_dir[0] * torso_len * shoulder_frac, hip[1] + torso_dir[1] * torso_len * shoulder_frac)
        perp = (-torso_dir[1], torso_dir[0])
        half_hip = H * 0.085 * st.width
        half_shoulder = H * 0.105 * st.width

        def along(frac: float, half: float) -> list[tuple[float, float]]:
            cx = hip[0] + (neck[0] - hip[0]) * frac
            cy = hip[1] + (neck[1] - hip[1]) * frac
            return [(cx - perp[0] * half, cy - perp[1] * half), (cx + perp[0] * half, cy + perp[1] * half)]

        leg_len = H * 0.16
        arm_len = H * 0.145
        # legs and far arm behind the body
        def foot_at(foot):
            draw.ellipse((foot[0] - line * 1.1, foot[1] - line * 0.6, foot[0] + line * 1.4, foot[1] + line * 0.6), fill=INK)

        far_leg, near_leg = pose.far_leg, pose.near_leg
        hip_far = (hip[0] - perp[0] * half_hip * 0.3, hip[1])
        hip_near = (hip[0] + perp[0] * half_hip * 0.3, hip[1])
        if stick:
            # one hip point and a relaxed stance, like a hand-drawn stickman
            hip_far = hip_near = hip
            if not pose.sit:
                far_leg = (far_leg[0] - 9.0, far_leg[1] - 9.0)
                near_leg = (near_leg[0] + 9.0, near_leg[1] + 9.0)
        _, far_foot = self._limb(draw, hip_far, *far_leg, leg_len, leg_len, line, facing)
        foot_at(far_foot)
        far_arm, near_arm = pose.far_arm, pose.near_arm
        if stick:  # hanging arms a little away from the body
            if abs(far_arm[0]) < 30 and abs(far_arm[1]) < 30:
                far_arm = (far_arm[0] - 16.0, far_arm[1] - 10.0)
            if abs(near_arm[0]) < 30 and abs(near_arm[1]) < 30:
                near_arm = (near_arm[0] + 16.0, near_arm[1] + 10.0)
        _, far_hand = self._limb(draw, shoulder, *far_arm, arm_len, arm_len * 0.95, line, facing)
        r_hand = line * 0.75
        draw.ellipse((far_hand[0] - r_hand, far_hand[1] - r_hand, far_hand[0] + r_hand, far_hand[1] + r_hand), fill=INK)
        _, near_foot = self._limb(draw, hip_near, *near_leg, leg_len, leg_len, line, facing)
        foot_at(near_foot)

        # longyi (wrap skirt) and shirt
        if st.longyi is not None:
            skirt_bottom = 0.45 if not pose.sit else 0.2
            cx = hip[0] - torso_dir[0] * leg_len * skirt_bottom * 0.4
            cy = hip[1] + leg_len * skirt_bottom * 2.0
            skirt = along(0.0, half_hip * 1.05)
            draw.polygon(
                [skirt[0], skirt[1], (cx + perp[0] * half_hip * 1.25, cy + perp[1] * half_hip * 1.25),
                 (cx - perp[0] * half_hip * 1.25, cy - perp[1] * half_hip * 1.25)],
                fill=st.longyi, outline=INK, width=outline,
            )
            for k in range(1, 4):
                a = along(0.0, half_hip * 1.05)
                frac = k / 4.0
                left = (a[0][0] + (cx - perp[0] * half_hip * 1.25 - a[0][0]) * frac, a[0][1] + (cy - perp[1] * half_hip * 1.25 - a[0][1]) * frac)
                right = (a[1][0] + (cx + perp[0] * half_hip * 1.25 - a[1][0]) * frac, a[1][1] + (cy + perp[1] * half_hip * 1.25 - a[1][1]) * frac)
                draw.line([left, right], fill=_mix(st.longyi, INK, 0.35), width=max(1, outline))
        if st.bag is not None:
            bx = (hip[0] + neck[0]) / 2.0 - facing * half_shoulder * 1.15
            by = (hip[1] + neck[1]) / 2.0 - H * 0.02
            bw, bh = H * 0.11, H * 0.15
            draw.rounded_rectangle((bx - bw / 2, by - bh / 2, bx + bw / 2, by + bh / 2), radius=bw * 0.25,
                                   fill=st.bag, outline=INK, width=outline)
            draw.line([(bx - bw * 0.3, by - bh * 0.1), (bx + bw * 0.3, by - bh * 0.1)], fill=_mix(st.bag, INK, 0.4), width=outline)
        if st.body == "stick":
            draw.line([hip, neck], fill=INK, width=int(line * 1.15))
            draw.ellipse((hip[0] - line * 0.58, hip[1] - line * 0.58, hip[0] + line * 0.58, hip[1] + line * 0.58), fill=INK)
        else:
            body = along(0.0, half_hip) + along(1.0, half_shoulder)[::-1]
            draw.polygon(body, fill=st.shirt, outline=INK, width=outline)
        for start_frac in ((0.18, 0.42, 0.66) if st.body != "stick" else ()):
            band = along(start_frac, half_hip + (half_shoulder - half_hip) * start_frac) + along(
                start_frac + 0.08, half_hip + (half_shoulder - half_hip) * (start_frac + 0.08)
            )[::-1]
            draw.polygon(band, fill=st.pattern)

        # head
        head_r = H * 0.17
        head_dir = _dir(180.0 - pose.lean - pose.tilt, facing)
        head = (neck[0] + head_dir[0] * head_r * 0.92, neck[1] + head_dir[1] * head_r * 0.92)
        self._draw_head(draw, head, head_r, facing, mouth, expression, t, seed, outline, pose)

        # near arm in front
        _, hand = self._limb(draw, shoulder, *near_arm, arm_len, arm_len * 0.95, line, facing)
        draw.ellipse((hand[0] - r_hand, hand[1] - r_hand, hand[0] + r_hand, hand[1] + r_hand), fill=INK)
        hold = pose.hold or st.hold
        if hold == "snack":
            sw, sh = H * 0.07, H * 0.09
            draw.polygon([(hand[0] - sw / 2, hand[1] - sh), (hand[0] + sw / 2, hand[1] - sh),
                          (hand[0] + sw * 0.6, hand[1]), (hand[0] - sw * 0.6, hand[1])],
                         fill=(236, 92, 70), outline=INK, width=outline)
            draw.ellipse((hand[0] - sw * 0.2, hand[1] - sh * 0.65, hand[0] + sw * 0.2, hand[1] - sh * 0.35), fill=(255, 220, 90))
        elif hold == "cup":
            self._draw_cup(draw, hand, H, t, outline)
        elif hold == "clipboard":
            cw, ch = H * 0.16, H * 0.21
            bx, by = hand[0] + facing * cw * 0.25, hand[1] - ch * 0.55
            draw.polygon([(bx - cw / 2, by - ch / 2), (bx + cw / 2, by - ch / 2 - facing * H * 0.01),
                          (bx + cw / 2, by + ch / 2 - facing * H * 0.01), (bx - cw / 2, by + ch / 2)],
                         fill=(255, 255, 255), outline=INK, width=outline)
            for k in range(4):
                yy = by - ch * 0.3 + k * ch * 0.2
                draw.line([(bx - cw * 0.32, yy), (bx + cw * 0.32, yy)], fill=INK, width=max(1, outline // 2))
            draw.ellipse((hand[0] - r_hand, hand[1] - r_hand, hand[0] + r_hand, hand[1] + r_hand), fill=INK)
        elif hold == "phone":
            pw, ph = H * 0.05, H * 0.09
            draw.rounded_rectangle((hand[0] - pw / 2, hand[1] - ph, hand[0] + pw / 2, hand[1]), radius=pw * 0.2,
                                   fill=(40, 40, 46), outline=INK, width=outline)
            draw.rectangle((hand[0] - pw * 0.35, hand[1] - ph * 0.88, hand[0] + pw * 0.35, hand[1] - ph * 0.15), fill=(150, 200, 250))
        elif hold == "pencil":
            draw.line([(hand[0] - facing * H * 0.01, hand[1] + H * 0.02), (hand[0] + facing * H * 0.03, hand[1] - H * 0.06)],
                      fill=(240, 180, 40), width=max(2, int(line * 0.6)))
        elif hold == "book":
            bw, bh = H * 0.14, H * 0.10
            draw.polygon([(hand[0] - bw / 2, hand[1] - bh), (hand[0], hand[1] - bh * 0.85), (hand[0] + bw / 2, hand[1] - bh),
                          (hand[0] + bw / 2, hand[1]), (hand[0], hand[1] + bh * 0.12), (hand[0] - bw / 2, hand[1])],
                         fill=(255, 255, 255), outline=INK, width=outline)
            draw.line([(hand[0], hand[1] - bh * 0.85), (hand[0], hand[1] + bh * 0.12)], fill=INK, width=outline)
        elif hold == "money":
            mw, mh = H * 0.12, H * 0.06
            draw.rectangle((hand[0] - mw / 2, hand[1] - mh, hand[0] + mw / 2, hand[1]), fill=(120, 196, 110), outline=INK, width=outline)
            draw.ellipse((hand[0] - mh * 0.3, hand[1] - mh * 0.8, hand[0] + mh * 0.3, hand[1] - mh * 0.2), outline=INK, width=max(1, outline // 2))
        elif hold == "spear":
            top = (hand[0] + facing * H * 0.02, hand[1] - H * 0.75)
            bottom = (hand[0] - facing * H * 0.01, hand[1] + H * 0.25)
            draw.line([bottom, top], fill=(92, 64, 40), width=int(line * 0.8))
            draw.polygon(
                [(top[0], top[1] - H * 0.08), (top[0] - H * 0.025, top[1] + H * 0.01), (top[0] + H * 0.025, top[1] + H * 0.01)],
                fill=(200, 204, 210), outline=INK, width=outline,
            )
        return Placed(hand=hand, far_hand=far_hand, head=head)

    def _draw_cup(self, draw, hand, H, t, outline):
        w = H * 0.05
        h = H * 0.06
        x, y = hand[0], hand[1] - h * 0.5
        draw.rectangle((x - w / 2, y - h / 2, x + w / 2, y + h / 2), fill=(240, 236, 226), outline=INK, width=outline)
        draw.rectangle((x - w / 2, y - h / 2, x + w / 2, y - h / 4), fill=(110, 66, 36))
        for k in range(3):
            phase = t * 1.3 + k * 0.33
            rise = phase % 1.0
            sx = x - w * 0.3 + k * w * 0.3 + math.sin(phase * 6.0) * w * 0.15
            sy = y - h / 2 - rise * H * 0.12
            alpha = int(170 * (1.0 - rise))
            r = H * 0.010 * (1 + rise)
            draw.ellipse((sx - r, sy - r, sx + r, sy + r), fill=(255, 255, 255, alpha))

    # ---------------------------------------------------------------- head

    def _draw_head(self, draw, center, r, facing, mouth, expression, t, seed, outline, pose):
        st = self.style
        cx, cy = center
        hat = st.hat
        if hat == "cap":
            brim = r * 1.25
            draw.ellipse((cx - brim, cy - r * 0.95, cx + brim, cy - r * 0.55), fill=st.hat_color, outline=INK, width=outline)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=st.skin, outline=INK, width=outline + 1)
        look = facing * r * 0.16
        # hats and hair over the top of the head
        if hat == "bun":
            br = r * 0.32
            bx, by = cx - facing * r * 0.75, cy - r * 0.55
            draw.ellipse((bx - br, by - br, bx + br, by + br), fill=st.hat_color, outline=INK, width=outline)
        if hat == "long":
            draw.rounded_rectangle((cx - r * 1.08, cy - r * 0.6, cx + r * 1.08, cy + r * 0.85), radius=r * 0.4,
                                   fill=st.hat_color, outline=INK, width=outline)
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=st.skin, outline=INK, width=outline + 1)
        if hat in {"topknot", "hair", "bun", "long"}:
            draw.chord((cx - r, cy - r, cx + r, cy + r), 200, 340, fill=st.hat_color, outline=INK, width=outline)
            if hat == "topknot":
                kr = r * 0.22
                kx, ky = cx - facing * r * 0.15, cy - r * 1.05
                draw.ellipse((kx - kr, ky - kr, kx + kr, ky + kr), fill=st.hat_color, outline=INK, width=outline)
        elif hat == "cap":
            draw.chord((cx - r * 0.9, cy - r * 1.35, cx + r * 0.9, cy - r * 0.25), 180, 360, fill=st.hat_color, outline=INK, width=outline)
        elif hat == "helmet":
            draw.chord((cx - r * 1.04, cy - r * 1.06, cx + r * 1.04, cy + r * 0.2), 180, 360, fill=st.hat_color, outline=INK, width=outline)
            draw.rectangle((cx - r * 1.0, cy - r * 0.52, cx + r * 1.0, cy - r * 0.40), fill=_mix(st.hat_color, (200, 200, 200), 0.3), outline=INK, width=outline)
            draw.polygon([(cx, cy - r * 1.45), (cx - r * 0.1, cy - r * 1.0), (cx + r * 0.1, cy - r * 1.0)], fill=_mix(st.hat_color, (220, 220, 220), 0.4), outline=INK)
        elif hat == "cone":
            draw.polygon([(cx - r * 0.95, cy - r * 0.45), (cx + r * 0.95, cy - r * 0.45), (cx + facing * r * 0.1, cy - r * 2.2)], fill=st.hat_color, outline=INK, width=outline)
        elif hat == "crown":
            draw.chord((cx - r * 1.05, cy - r * 1.1, cx + r * 1.05, cy + r * 0.2), 180, 360, fill=st.hat_color, outline=INK, width=outline)
            gold = (236, 190, 60)
            draw.rectangle((cx - r * 1.0, cy - r * 0.56, cx + r * 1.0, cy - r * 0.42), fill=gold, outline=INK, width=outline)
            draw.polygon([(cx - r * 0.3, cy - r * 1.05), (cx, cy - r * 1.7), (cx + r * 0.3, cy - r * 1.05)], fill=gold, outline=INK, width=outline)
            plume = (220, 40, 40)
            draw.ellipse((cx - facing * r * 0.05 - r * 0.18, cy - r * 2.0, cx - facing * r * 0.05 + r * 0.18, cy - r * 1.55), fill=plume, outline=INK, width=outline)

        # brows by expression
        eye_y = cy - r * 0.02
        eye_dx = r * 0.36
        brow_y = cy - r * 0.32
        brow_len = r * 0.26
        tilt = {"angry": 0.55, "annoyed": 0.4, "worried": -0.45, "shocked": -0.6, "smug": 0.15, "greedy": 0.3}.get(expression, 0.0)
        raise_y = -r * 0.10 if expression in {"shocked", "worried"} else 0.0
        bw = max(2, int(outline * 1.4))
        for side in (-1, 1):
            ex = cx + side * eye_dx + look
            inner = side * -1
            y_in = brow_y + raise_y + r * 0.12 * tilt
            y_out = brow_y + raise_y - r * 0.12 * tilt
            if expression == "smug" and side == facing:
                y_in -= r * 0.10
                y_out -= r * 0.12
            draw.line([(ex + inner * brow_len / 2, y_in), (ex - inner * brow_len / 2, y_out)], fill=INK, width=bw)
        # eyes
        er = r * (0.11 if expression == "shocked" else 0.075)
        if _blink(t, seed) and expression != "shocked":
            for side in (-1, 1):
                ex = cx + side * eye_dx + look
                draw.line([(ex - er * 1.3, eye_y), (ex + er * 1.3, eye_y)], fill=INK, width=bw)
        else:
            for side in (-1, 1):
                ex = cx + side * eye_dx + look
                if expression in {"smug", "sneaky"}:
                    draw.chord((ex - er * 1.4, eye_y - er * 1.2, ex + er * 1.4, eye_y + er * 1.2), 0, 180, fill=INK)
                else:
                    draw.ellipse((ex - er, eye_y - er, ex + er, eye_y + er), fill=INK)
        if expression == "greedy":
            for side in (-1, 1):
                ex = cx + side * eye_dx + look
                draw.ellipse((ex - er * 0.45, eye_y - er * 0.45, ex + er * 0.45, eye_y + er * 0.45), fill=(255, 210, 60))
        # moustache
        mx, my = cx + look, cy + r * 0.30
        if st.moustache:
            draw.chord((mx - r * 0.45, my - r * 0.18, mx, my + r * 0.12), 180, 360, fill=INK)
            draw.chord((mx, my - r * 0.18, mx + r * 0.45, my + r * 0.12), 180, 360, fill=INK)
        # mouth
        state = _mouth_state(mouth, t, seed)
        mw = r * 0.30
        my = cy + r * 0.48
        if state == "smile":
            draw.arc((mx - mw, my - mw * 0.8, mx + mw, my + mw * 0.5), 20, 160, fill=INK, width=bw)
        elif state == "smirk":
            draw.arc((mx - mw * 0.6 + facing * mw * 0.3, my - mw * 0.7, mx + mw * 0.6 + facing * mw * 0.3, my + mw * 0.3), 10, 120, fill=INK, width=bw)
        elif state == "grin":
            draw.chord((mx - mw, my - mw * 0.5, mx + mw, my + mw * 0.7), 0, 180, fill=(250, 250, 250), outline=INK, width=bw)
        elif state == "frown":
            draw.arc((mx - mw * 0.8, my - mw * 0.1, mx + mw * 0.8, my + mw * 0.9), 200, 340, fill=INK, width=bw)
        elif state == "open":
            draw.ellipse((mx - mw * 0.55, my - mw * 0.35, mx + mw * 0.55, my + mw * 0.5), fill=(120, 30, 30), outline=INK, width=bw)
        elif state == "shout":
            draw.ellipse((mx - mw * 0.8, my - mw * 0.5, mx + mw * 0.8, my + mw * 0.9), fill=(120, 30, 30), outline=INK, width=bw)
            draw.chord((mx - mw * 0.6, my - mw * 0.48, mx + mw * 0.6, my), 180, 360, fill=(250, 250, 250))
        elif state == "o":
            draw.ellipse((mx - mw * 0.25, my - mw * 0.25, mx + mw * 0.25, my + mw * 0.35), fill=(120, 30, 30), outline=INK, width=bw)
        else:  # flat
            draw.line([(mx - mw * 0.5, my), (mx + mw * 0.5, my)], fill=INK, width=bw)


# --------------------------------------------------------------------- props


def draw_prop(
    layer: Image.Image,
    prop: dict[str, Any],
    to_screen: Callable[[float, float], tuple[float, float]],
    unit: float,
    t: float,
    shot_t: float,
    anchors: dict[str, Placed],
    scene_t: float | None = None,
) -> None:
    """Draw one animated prop. ``unit`` = screen px per world-height unit."""
    kind = str(prop.get("type", ""))
    move = prop.get("move", [0.0, 0.0])
    move_t = shot_t if scene_t is None else scene_t
    x = float(prop.get("x", 0.5)) + float(move[0]) * move_t
    y = float(prop.get("y", 0.8)) + float(move[1]) * move_t
    sx, sy = to_screen(x, y)
    draw = ImageDraw.Draw(layer)
    outline = max(2, int(unit * 0.003))

    if kind in ("icon", "thought"):
        from src import whiteboard

        size = float(prop.get("size", 0.055)) * unit
        source = anchors.get(str(prop.get("from", "")))
        seed_val = int(prop.get("seed", sum(map(ord, str(prop.get("icon", "")))) + 7))
        delay = float(prop.get("delay", 0.15))
        clock = shot_t
        if "_at" in prop and scene_t is not None:  # appears when its word is spoken (once per scene)
            clock, delay = scene_t, float(prop["_at"])
        if kind == "thought":
            if source is None:
                return
            side = int(prop.get("side", 1))
            whiteboard.draw_thought(layer, source.head, prop.get("icon"), size * 1.25, t, clock - delay + 0.1, side, seed_val)
            return
        if source is not None:
            off = prop.get("offset", [0.07, -0.08])
            sx, sy = source.head[0] + float(off[0]) * unit, source.head[1] + float(off[1]) * unit
        whiteboard.draw_icon(layer, str(prop.get("icon", "star")), (sx, sy), size, t, clock, delay, seed_val)
        return

    if kind == "thread_link":
        source = anchors.get(str(prop.get("from", "")))
        if source is None:
            return
        tx, ty = to_screen(float(prop.get("x", 0.5)), float(prop.get("y", 0.8)))
        target = prop.get("to")
        if target and target in anchors:
            tx, ty = anchors[target].hand
        sag = unit * 0.02 * (1.0 + 0.3 * math.sin(t * 5.0))
        mid = ((source.hand[0] + tx) / 2.0, (source.hand[1] + ty) / 2.0 + sag)
        points = [source.hand]
        for k in range(1, 12):
            f = k / 12.0
            bx = (1 - f) ** 2 * source.hand[0] + 2 * (1 - f) * f * mid[0] + f * f * tx
            by = (1 - f) ** 2 * source.hand[1] + 2 * (1 - f) * f * mid[1] + f * f * ty
            points.append((bx, by))
        draw.line(points, fill=(255, 210, 40), width=max(2, int(unit * 0.005)), joint="curve")
        return

    if kind == "thread_ball":
        r = float(prop.get("r", 0.06)) * unit
        spin = float(prop.get("spin", 0.0)) * shot_t * 360.0
        if prop.get("roll"):
            spin += -math.degrees(float(move[0]) * move_t * unit / max(1.0, r))
        size = int(r * 2.4 * SUPERSAMPLE)
        ball = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        bd = ImageDraw.Draw(ball)
        c = size / 2.0
        R = r * SUPERSAMPLE
        iron = (52, 54, 60)
        bd.ellipse((c - R, c - R, c + R, c + R), fill=iron, outline=INK, width=outline * SUPERSAMPLE)
        bd.ellipse((c - R * 0.6, c - R * 0.6, c - R * 0.1, c - R * 0.1), fill=(110, 112, 120))
        cover = float(prop.get("thread", 0.7))
        thread = (255, 206, 40)
        thread_dark = (196, 140, 20)
        rng = random.Random(int(prop.get("seed", 5)))
        strands = int(4 + cover * 14)
        width = max(2, int(R * 0.055))
        for k in range(strands):
            # a great circle on the sphere, drawn only on the visible half
            ax, ay = rng.uniform(0, math.tau), rng.uniform(0.2, 1.4)
            ux, uy, uz = math.cos(ax), math.sin(ax), 0.0
            vx, vy, vz = -math.sin(ax) * math.cos(ay), math.cos(ax) * math.cos(ay), math.sin(ay)
            points: list[tuple[float, float]] = []
            for step in range(49):
                a = step / 48.0 * math.tau
                px = ux * math.cos(a) + vx * math.sin(a)
                py = uy * math.cos(a) + vy * math.sin(a)
                pz = uz * math.cos(a) + vz * math.sin(a)
                if pz >= -0.05:
                    points.append((c + px * R * 0.97, c + py * R * 0.97))
                elif len(points) > 1:
                    bd.line(points, fill=thread_dark if k % 3 == 0 else thread, width=width, joint="curve")
                    points = []
                else:
                    points = []
            if len(points) > 1:
                bd.line(points, fill=thread_dark if k % 3 == 0 else thread, width=width, joint="curve")
        bd.ellipse((c - R, c - R, c + R, c + R), outline=INK, width=outline * SUPERSAMPLE)
        ball = ball.rotate(spin, resample=Image.Resampling.BICUBIC).reduce(SUPERSAMPLE)
        draw.ellipse((sx - r * 0.9, sy - r * 0.12, sx + r * 0.9, sy + r * 0.12), fill=(0, 0, 0, 80))
        layer.alpha_composite(ball, (int(sx - ball.width / 2), int(sy - r - ball.height / 2)))
        return

    if kind == "coins":
        rng = random.Random(int(prop.get("seed", 7)))
        count = int(prop.get("count", 14))
        spread = float(prop.get("spread", 0.08)) * unit
        for k in range(count):
            cx = sx + rng.uniform(-spread, spread)
            cy = sy - rng.uniform(0, spread * 0.4) - k * unit * 0.002
            cr = unit * rng.uniform(0.010, 0.014)
            draw.ellipse((cx - cr, cy - cr * 0.55, cx + cr, cy + cr * 0.55), fill=(244, 196, 48), outline=(150, 100, 20), width=max(1, outline // 2))
        for k in range(4):
            phase = (t * 1.5 + k * 0.27) % 1.0
            if phase < 0.25:
                gx = sx + math.sin(k * 2.1) * spread * 0.8
                gy = sy - spread * 0.3 - math.cos(k * 1.3) * spread * 0.2
                g = unit * 0.012 * math.sin(phase / 0.25 * math.pi)
                draw.line([(gx - g, gy), (gx + g, gy)], fill=(255, 255, 220), width=max(1, outline))
                draw.line([(gx, gy - g), (gx, gy + g)], fill=(255, 255, 220), width=max(1, outline))
        return

    if kind == "keg":
        w = float(prop.get("w", 0.10)) * unit
        h = float(prop.get("h", 0.14)) * unit
        draw.rounded_rectangle((sx - w / 2, sy - h, sx + w / 2, sy), radius=w * 0.2, fill=(130, 84, 44), outline=INK, width=outline)
        for f in (0.2, 0.8):
            draw.line([(sx - w / 2, sy - h * f), (sx + w / 2, sy - h * f)], fill=(60, 60, 66), width=max(2, int(outline * 1.5)))
        fuse_len = float(prop.get("fuse", 1.0))
        fx, fy = sx + w * 0.15, sy - h
        tip = (fx + w * 0.25 * fuse_len, fy - h * 0.35 * fuse_len)
        draw.line([(fx, fy), tip], fill=(60, 50, 40), width=max(2, outline))
        rng = random.Random(int(t * 30))
        for _ in range(10):
            ang = rng.uniform(0, math.tau)
            dist = rng.uniform(0.2, 1.0) * unit * 0.04
            px, py = tip[0] + math.cos(ang) * dist, tip[1] + math.sin(ang) * dist
            sr = unit * 0.004
            draw.ellipse((px - sr, py - sr, px + sr, py + sr), fill=(255, rng.randint(180, 240), 80))
        glow = unit * 0.02 * (1.0 + 0.3 * math.sin(t * 20.0))
        draw.ellipse((tip[0] - glow, tip[1] - glow, tip[0] + glow, tip[1] + glow), fill=(255, 230, 140, 200))
        return

    if kind == "puddle":
        w = float(prop.get("w", 0.12)) * unit
        h = w * 0.22
        draw.ellipse((sx - w / 2, sy - h / 2, sx + w / 2, sy + h / 2), fill=(90, 120, 150, 200), outline=(60, 80, 100, 220), width=max(1, outline))
        draw.ellipse((sx - w * 0.3, sy - h * 0.3, sx - w * 0.05, sy - h * 0.1), fill=(200, 220, 240, 140))
        rng = random.Random(int(prop.get("seed", 9)))
        for k in range(4):
            phase = (t * 0.9 + rng.random()) % 1.0
            rx = sx + rng.uniform(-0.35, 0.35) * w
            ry = sy + rng.uniform(-0.25, 0.25) * h
            rr = w * 0.12 * phase
            draw.ellipse((rx - rr, ry - rr * 0.3, rx + rr, ry + rr * 0.3), outline=(220, 235, 250, int(200 * (1 - phase))), width=max(1, outline))
        return

    if kind == "campfire":
        size = float(prop.get("size", 0.06)) * unit
        for k in range(3):
            flick = 0.85 + 0.25 * math.sin(t * (9.0 + k * 3.1) + k)
            fw = size * (0.55 - k * 0.12)
            fh = size * (1.3 - k * 0.25) * flick
            color = [(255, 120, 30), (255, 180, 50), (255, 236, 150)][k]
            draw.polygon([(sx - fw, sy), (sx + fw, sy), (sx + math.sin(t * 7.0 + k) * fw * 0.3, sy - fh)], fill=color)
        draw.line([(sx - size * 0.7, sy + size * 0.05), (sx + size * 0.7, sy - size * 0.12)], fill=(70, 44, 26), width=max(3, int(size * 0.12)))
        draw.line([(sx - size * 0.7, sy - size * 0.12), (sx + size * 0.7, sy + size * 0.05)], fill=(70, 44, 26), width=max(3, int(size * 0.12)))
        rng = random.Random(int(prop.get("seed", 3)))
        for k in range(8):
            rise = (t * 0.6 + rng.random()) % 1.0
            ex = sx + rng.uniform(-size, size) * 0.6 + math.sin(t * 3 + k) * size * 0.2
            ey = sy - size - rise * size * 3.0
            er = max(1.5, unit * 0.003)
            draw.ellipse((ex - er, ey - er, ex + er, ey + er), fill=(255, 200, 100, int(220 * (1 - rise))))
        return

    if kind == "explosion":
        grow = min(1.0, shot_t / float(prop.get("grow", 0.6)))
        size = float(prop.get("size", 0.35)) * unit * (0.3 + 0.7 * math.sqrt(grow))
        rng = random.Random(int(prop.get("seed", 11)))
        for k in range(14):
            ang = k / 14.0 * math.tau + rng.uniform(-0.2, 0.2)
            dist = size * rng.uniform(0.25, 0.6)
            br = size * rng.uniform(0.35, 0.55) * (1.0 + 0.06 * math.sin(t * 13 + k))
            bx, by = sx + math.cos(ang) * dist, sy - size * 0.6 + math.sin(ang) * dist * 0.8
            color = _mix((255, 110, 30), (255, 230, 120), rng.random())
            draw.ellipse((bx - br, by - br, bx + br, by + br), fill=color)
        core = size * 0.45
        draw.ellipse((sx - core, sy - size * 0.6 - core, sx + core, sy - size * 0.6 + core), fill=(255, 250, 220))
        for k in range(18):
            ang = rng.uniform(0, math.tau)
            dist = size * (0.6 + 1.4 * grow) * rng.uniform(0.6, 1.0)
            dx, dy = math.cos(ang) * dist, math.sin(ang) * dist - size * 0.6
            draw.rectangle((sx + dx - unit * 0.006, sy + dy - unit * 0.004, sx + dx + unit * 0.006, sy + dy + unit * 0.004), fill=(60, 40, 30))
        return


def render_cast(
    frame: Image.Image,
    styles: dict[str, dict[str, Any]],
    cast: list[dict[str, Any]],
    props: list[dict[str, Any]],
    to_screen: Callable[[float, float], tuple[float, float]],
    unit: float,
    t: float,
    shot_t: float,
    scene_t: float | None = None,
) -> Image.Image:
    """Draw props and characters (back to front by feet y) onto ``frame``."""
    layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    anchors: dict[str, Placed] = {}
    back_props = [p for p in props if p.get("layer") == "back"]
    # props tied to a character (thread links, thought bubbles, icons with "from") need its anchors first
    late = [p for p in props if p.get("type") in ("thread_link", "thought") or (p.get("type") == "icon" and p.get("from"))]
    front_props = [p for p in props if p.get("layer") != "back" and p not in late]
    links = late
    for prop in back_props:
        draw_prop(layer, prop, to_screen, unit, t, shot_t, anchors, scene_t)

    items: list[tuple[float, str, dict[str, Any]]] = []
    for member in cast:
        if member.get("hidden"):
            continue
        items.append((float(member.get("y", 0.8)), "char", member))
    for prop in front_props:
        items.append((float(prop.get("y", 0.8)) + float(prop.get("z", 0.0)), "prop", prop))
    items.sort(key=lambda item: item[0])

    for _, kind, data in items:
        if kind == "prop":
            draw_prop(layer, data, to_screen, unit, t, shot_t, anchors, scene_t)
            continue
        style_data = dict(styles.get(str(data.get("style", data.get("id", ""))), {}) or {})
        style_data.update(data.get("style_override", {}) or {})
        painter = CharacterPainter(CharacterStyle.from_dict(style_data))
        action = str(data.get("action", "idle"))
        seed = float(sum(ord(ch) for ch in str(data.get("id", "x")))) * 0.137
        delay = float(data.get("delay", 0.0))
        local = max(0.0, shot_t - delay) if action in {"shocked", "blasted"} else t + seed
        pose = ACTIONS.get(action, pose_idle)(local, seed)
        move = data.get("move", [0.0, 0.0])
        move_t = shot_t if scene_t is None else scene_t
        x = float(data.get("x", 0.5)) + float(move[0]) * move_t
        y = float(data.get("y", 0.8)) + float(move[1]) * move_t
        feet = to_screen(x, y)
        facing = -1 if str(data.get("face", "right")) == "left" else 1
        height = float(data.get("h", 0.22)) * unit
        if height < 4:
            continue
        anchors[str(data.get("id", ""))] = painter.paint(
            layer, feet, height, pose, facing,
            str(data.get("mouth", "smile")), str(data.get("expression", "neutral")), t + seed, seed,
        )
    for link in links:
        draw_prop(layer, link, to_screen, unit, t, shot_t, anchors, scene_t)
    out = frame.convert("RGBA")
    out.alpha_composite(layer)
    return out.convert("RGB")
