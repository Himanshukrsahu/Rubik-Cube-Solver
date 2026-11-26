"""A small software-rendered 3D cube for Tkinter (no extra libraries needed).

* Drag with the mouse to rotate the cube freely in any direction (full 360 degrees).
* Scroll to zoom.
* `animate_move()` turns a layer smoothly, so you can watch every solution step.

The drawing code works like this: every cubie (small cube) has 6 black faces and
the colored stickers sit on top of them. Each frame we rotate all corners with the
current view, throw away faces that point away from the camera, sort the rest from
far to near (painter's algorithm) and draw them as polygons on a Canvas.

`build_scene()` is pure math (no Tk window needed), so it is easy to unit test.
"""
from __future__ import annotations

import math
import time
import tkinter as tk
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from cube_state import CENTER_INDICES, FACES, GEOMETRY, SOLVED, apply_move, parse_move

Vec = Tuple[float, float, float]
Mat = Tuple[Vec, Vec, Vec]

STICKER_HEX: Dict[str, str] = {
    "U": "#F7F7F7",  # white
    "D": "#FFD500",  # yellow
    "R": "#C41E3A",  # red
    "L": "#FF6A13",  # orange
    "F": "#00A650",  # green
    "B": "#0051BA",  # blue
    ".": "#B9B9B9",  # empty (not painted yet)
}
LIGHT_FACES = {"U", "D", "L", "."}
ACCENT = "#2D6BE4"
BODY = "#161616"

NORMALS: Dict[str, Vec] = {
    "U": (0, 1, 0), "D": (0, -1, 0), "R": (1, 0, 0),
    "L": (-1, 0, 0), "F": (0, 0, 1), "B": (0, 0, -1),
}
DIRS: List[Vec] = list(NORMALS.values())
CUBIE_POSITIONS = [
    (x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)
]
CORNER_SIGNS = ((-1, -1), (1, -1), (1, 1), (-1, 1))


# ------------------------------------------------------------------ vector math
def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def mat_vec(m: Mat, v: Sequence[float]) -> Vec:
    return (dot(m[0], v), dot(m[1], v), dot(m[2], v))


def mat_mul(a: Mat, b: Mat) -> Mat:
    cols = [(b[0][j], b[1][j], b[2][j]) for j in range(3)]
    return tuple(tuple(dot(a[i], cols[j]) for j in range(3)) for i in range(3))  # type: ignore


def rot_x(a: float) -> Mat:
    c, s = math.cos(a), math.sin(a)
    return ((1, 0, 0), (0, c, -s), (0, s, c))


def rot_y(a: float) -> Mat:
    c, s = math.cos(a), math.sin(a)
    return ((c, 0, s), (0, 1, 0), (-s, 0, c))


def rot_axis(axis: Sequence[float], angle: float) -> Mat:
    """Rotation by `angle` radians around a unit `axis` (right-hand rule)."""
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    t = 1 - c
    return ((t * x * x + c, t * x * y - s * z, t * x * z + s * y),
            (t * x * y + s * z, t * y * y + c, t * y * z - s * x),
            (t * x * z - s * y, t * y * z + s * x, t * z * z + c))


def _normalize(v: Sequence[float]) -> Vec:
    n = math.sqrt(dot(v, v)) or 1.0
    return (v[0] / n, v[1] / n, v[2] / n)


def orthonormalize(m: Mat) -> Mat:
    """Clean up tiny rounding errors so the view stays a pure rotation."""
    r0 = _normalize(m[0])
    r1 = _normalize(tuple(m[1][i] - dot(m[1], r0) * r0[i] for i in range(3)))
    r2 = cross(r0, r1)
    return (r0, r1, r2)


def mat_to_quat(m: Mat) -> Tuple[float, float, float, float]:
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1) * 2
        return (0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
    if m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1 + m[0][0] - m[1][1] - m[2][2]) * 2
        return ((m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s)
    if m[1][1] > m[2][2]:
        s = math.sqrt(1 + m[1][1] - m[0][0] - m[2][2]) * 2
        return ((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s)
    s = math.sqrt(1 + m[2][2] - m[0][0] - m[1][1]) * 2
    return ((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s)


def quat_to_mat(q: Tuple[float, float, float, float]) -> Mat:
    w, x, y, z = q
    return ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)))


def slerp(q0, q1, t: float):
    """Smoothly blend between two rotations (t from 0 to 1)."""
    d = sum(a * b for a, b in zip(q0, q1))
    if d < 0:
        q1 = tuple(-c for c in q1)
        d = -d
    if d > 0.9995:
        q = tuple(a + t * (b - a) for a, b in zip(q0, q1))
    else:
        theta = math.acos(d)
        s0 = math.sin((1 - t) * theta) / math.sin(theta)
        s1 = math.sin(t * theta) / math.sin(theta)
        q = tuple(s0 * a + s1 * b for a, b in zip(q0, q1))
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    return tuple(c / n for c in q)


DEFAULT_FOCAL = 860.0
DEFAULT_VIEW: Mat = mat_mul(rot_x(0.5), rot_y(-0.6))  # sees Up, Front and Right


def view_facing(face: str) -> Mat:
    """A view that looks at `face` (with a slight tilt so it still looks 3D)."""
    zw = NORMALS[face]
    yw = {"U": (0, 0, -1), "D": (0, 0, 1)}.get(face, (0, 1, 0))
    xw = cross(yw, zw)
    straight: Mat = (xw, yw, zw)
    return orthonormalize(mat_mul(rot_x(0.4), mat_mul(rot_y(-0.45), straight)))


def _tangents(normal: Vec) -> Tuple[Vec, Vec]:
    if normal[0]:
        return (0, 1, 0), (0, 0, 1)
    if normal[1]:
        return (1, 0, 0), (0, 0, 1)
    return (1, 0, 0), (0, 1, 0)


# ------------------------------------------------------------------ scene building
class Poly(NamedTuple):
    z: float
    pts: List[float]       # x1, y1, x2, y2, ...
    fill: str
    outline: str
    width: float
    sticker: int           # sticker index, or -1 for a black cubie face


class Scene(NamedTuple):
    polys: List[Poly]
    labels: List[Tuple[float, float, str, str]]          # x, y, text, color  (face letters)
    highlight: Optional[Tuple[List[float], float, float, str]]  # outline pts, arrow x, y, arrow text
    hidden_face: Optional[str]                           # next face exists but points away


def _project(v: Vec, camera: float, focal: float, cx: float, cy: float) -> Tuple[float, float]:
    k = focal / (camera - v[2])
    return cx + v[0] * k, cy - v[1] * k


def build_scene(state: str, view: Mat, anim: Optional[Tuple[str, float]] = None,
                next_move: Optional[str] = None, camera: float = 11.0, focal: float = 860.0,
                cx: float = 0.0, cy: float = 0.0, show_labels: bool = True) -> Scene:
    """Compute everything to draw. `anim` = (face letter, rotation angle in radians)."""
    layer_axis: Optional[Vec] = None
    layer_view: Optional[Mat] = None
    if anim is not None:
        layer_axis = NORMALS[anim[0]]
        layer_view = mat_mul(view, rot_axis(layer_axis, anim[1]))

    def matrix_for(pos: Vec) -> Mat:
        if layer_axis is not None and dot(pos, layer_axis) == 1:
            return layer_view  # type: ignore
        return view

    polys: List[Poly] = []
    labels: List[Tuple[float, float, str, str]] = []

    def face_quad(m: Mat, center: Vec, normal: Vec, half: float):
        """Return (projected points, view-space center z) or None if facing away."""
        cv = mat_vec(m, center)
        nv = mat_vec(m, normal)
        if nv[0] * -cv[0] + nv[1] * -cv[1] + nv[2] * (camera - cv[2]) <= 0:
            return None
        t1, t2 = _tangents(normal)
        pts: List[float] = []
        for s1, s2 in CORNER_SIGNS:
            v = (center[0] + half * (s1 * t1[0] + s2 * t2[0]),
                 center[1] + half * (s1 * t1[1] + s2 * t2[1]),
                 center[2] + half * (s1 * t1[2] + s2 * t2[2]))
            pts.extend(_project(mat_vec(m, v), camera, focal, cx, cy))
        return pts, cv

    # black cubie bodies
    for pos in CUBIE_POSITIONS:
        m = matrix_for(pos)
        for d in DIRS:
            center = (pos[0] + 0.5 * d[0], pos[1] + 0.5 * d[1], pos[2] + 0.5 * d[2])
            quad = face_quad(m, center, d, 0.5)
            if quad:
                polys.append(Poly(quad[1][2], quad[0], BODY, "#000000", 1, -1))

    # colored stickers (slightly in front of the body, and drawn after it)
    for idx, (pos, normal) in enumerate(GEOMETRY):
        m = matrix_for(pos)
        center = (pos[0] + 0.506 * normal[0], pos[1] + 0.506 * normal[1], pos[2] + 0.506 * normal[2])
        quad = face_quad(m, center, normal, 0.44)
        if quad:
            ch = state[idx]
            polys.append(Poly(quad[1][2] + 0.02, quad[0], STICKER_HEX.get(ch, "#cccccc"), "#1c1c1c", 1, idx))
            if show_labels and idx in CENTER_INDICES:
                x, y = _project(quad[1], camera, focal, cx, cy)
                labels.append((x, y, FACES[idx // 9], "#111111" if ch in LIGHT_FACES else "#FFFFFF"))

    polys.sort(key=lambda p: p.z)

    highlight = None
    hidden = None
    if next_move and anim is None:
        face, turns = parse_move(next_move)
        n = NORMALS[face]
        center = (1.53 * n[0], 1.53 * n[1], 1.53 * n[2])
        quad = face_quad(view, center, n, 1.5)
        if quad:
            x, y = _project(quad[1], camera, focal, cx, cy)
            highlight = (quad[0], x, y, {1: "\u21bb", 3: "\u21ba", 2: "\u21bb2"}[turns])
        else:
            hidden = face
    return Scene(polys, labels, highlight, hidden)


# ------------------------------------------------------------------ the widget
class Cube3D(tk.Canvas):
    """Rotatable, animated 3D cube."""

    def __init__(self, master: tk.Misc, bg: str, width: int = 506, height: int = 450) -> None:
        super().__init__(master, width=width, height=height, bg=bg, highlightthickness=0, cursor="fleur")
        self.w, self.h = width, height
        self.state = SOLVED
        self.view: Mat = DEFAULT_VIEW
        self.focal = DEFAULT_FOCAL
        self.camera = 11.0
        self.next_move: Optional[str] = None
        self._anim: Optional[dict] = None
        self._view_anim: Optional[dict] = None
        self._job: Optional[str] = None
        self._last = (0, 0)
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<MouseWheel>", self._wheel)                      # Windows / macOS
        self.bind("<Button-4>", lambda e: self._zoom(1.08))         # Linux scroll up
        self.bind("<Button-5>", lambda e: self._zoom(1 / 1.08))     # Linux scroll down
        self.render()

    # ---- public API ------------------------------------------------------
    @property
    def is_animating(self) -> bool:
        return self._anim is not None

    def set_state(self, state: str) -> None:
        self._anim = None
        self.state = state
        self.render()

    def set_next_move(self, move: Optional[str]) -> None:
        self.next_move = move
        self.render()

    def animate_move(self, before_state: str, move: str, duration_ms: int,
                     on_done: Optional[Callable[[], None]] = None) -> None:
        """Turn the layer smoothly. When done the cube shows the state after the move."""
        self.finish_animation()
        face, turns = parse_move(move)
        total = {1: -math.pi / 2, 2: -math.pi, 3: math.pi / 2}[turns]
        self.state = before_state
        self.next_move = None
        self._anim = dict(face=face, total=total, start=time.perf_counter(),
                          dur=max(0.01, duration_ms / 1000.0),
                          after=apply_move(before_state, move), on_done=on_done)
        self._ensure_loop()

    def finish_animation(self) -> None:
        """Jump to the end of a running animation."""
        anim = self._anim
        if anim is None:
            return
        self._anim = None
        self.state = anim["after"]
        self.render()
        if anim["on_done"]:
            anim["on_done"]()

    def cancel_animation(self) -> None:
        self._anim = None

    def reset_view(self) -> None:
        """Back to the standard view (green front, white top) and normal zoom."""
        self.focal = DEFAULT_FOCAL
        self._glide_to(DEFAULT_VIEW)

    def look_at_face(self, face: str) -> None:
        self._glide_to(view_facing(face))

    # ---- mouse -------------------------------------------------------------
    def _press(self, event: tk.Event) -> None:
        self._last = (event.x, event.y)
        self._view_anim = None

    def _drag(self, event: tk.Event) -> None:
        dx, dy = event.x - self._last[0], event.y - self._last[1]
        self._last = (event.x, event.y)
        k = 0.011
        # rotate around the SCREEN axes, so it always follows the mouse (works upside down too)
        self.view = orthonormalize(mat_mul(rot_x(dy * k), mat_mul(rot_y(dx * k), self.view)))
        self.render()

    def _wheel(self, event: tk.Event) -> None:
        self._zoom(1.08 if event.delta > 0 else 1 / 1.08)

    def _zoom(self, factor: float) -> None:
        self.focal = min(1700.0, max(450.0, self.focal * factor))
        self.render()

    # ---- animation loop ------------------------------------------------------
    def _glide_to(self, target: Mat) -> None:
        self._view_anim = dict(q0=mat_to_quat(self.view), q1=mat_to_quat(target), target=target,
                               start=time.perf_counter(), dur=0.45)
        self._ensure_loop()

    def _ensure_loop(self) -> None:
        if self._job is None:
            self._job = self.after(15, self._loop)

    def _loop(self) -> None:
        self._job = None
        now = time.perf_counter()
        if self._view_anim:
            v = self._view_anim
            t = min(1.0, (now - v["start"]) / v["dur"])
            s = t * t * (3 - 2 * t)
            self.view = v["target"] if t >= 1 else orthonormalize(quat_to_mat(slerp(v["q0"], v["q1"], s)))
            if t >= 1:
                self._view_anim = None
        if self._anim and (now - self._anim["start"]) >= self._anim["dur"]:
            self.finish_animation()
        else:
            self.render()
        if self._anim or self._view_anim:
            self._ensure_loop()

    # ---- drawing ---------------------------------------------------------------
    def _current_angle(self) -> Optional[Tuple[str, float]]:
        if not self._anim:
            return None
        a = self._anim
        t = min(1.0, (time.perf_counter() - a["start"]) / a["dur"])
        return a["face"], a["total"] * (t * t * (3 - 2 * t))   # smooth start and stop

    def render(self) -> None:
        self.delete("all")
        scene = build_scene(self.state, self.view, self._current_angle(), self.next_move,
                            self.camera, self.focal, self.w / 2, self.h / 2 + 4)
        for p in scene.polys:
            self.create_polygon(p.pts, fill=p.fill, outline=p.outline, width=p.width, joinstyle="round")
        for x, y, text, color in scene.labels:
            self.create_text(x, y, text=text, fill=color, font=("Helvetica", 15, "bold"))
        if scene.highlight:
            pts, ax, ay, arrow = scene.highlight
            self.create_polygon(pts, fill="", outline=ACCENT, width=5, joinstyle="round")
            self.create_text(ax, ay, text=arrow, fill=ACCENT, font=("Helvetica", 34, "bold"))
        if scene.hidden_face:
            self.create_text(self.w / 2, 6, anchor="n", width=self.w - 24, justify="center",
                             fill=ACCENT, font=("Helvetica", 10, "bold"),
                             text=f"The face to turn ({scene.hidden_face}) is on the far side. "
                                  f"Drag the cube, or press \"Show that face\".")
        self.create_text(8, self.h - 8, anchor="sw", fill="#777777", font=("Helvetica", 9),
                         text="Drag to rotate  \u2022  scroll to zoom")
