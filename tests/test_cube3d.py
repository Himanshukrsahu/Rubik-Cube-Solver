"""Tests for the 3D engine (pure math, no window needed)."""
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cube3d import (  # noqa: E402
    DEFAULT_VIEW, build_scene, cross, dot, mat_mul, mat_to_quat, orthonormalize, quat_to_mat,
    rot_axis, rot_x, rot_y, slerp, view_facing,
)
from cube_state import FACES, MOVE_NAMES, SOLVED, apply_move, random_scramble  # noqa: E402


def visible_faces(scene):
    return {FACES[p.sticker // 9] for p in scene.polys if p.sticker >= 0}


def sticker_shapes(scene):
    """(color, centroid) of every visible sticker, independent of vertex order."""
    out = []
    for p in scene.polys:
        if p.sticker >= 0:
            xs, ys = p.pts[0::2], p.pts[1::2]
            out.append((p.fill, round(sum(xs) / 4, 1), round(sum(ys) / 4, 1)))
    return sorted(out)


class TestMath(unittest.TestCase):
    def test_default_view_is_a_proper_rotation(self):
        r = DEFAULT_VIEW
        for row in r:
            self.assertAlmostEqual(dot(row, row), 1.0)
        self.assertAlmostEqual(dot(r[0], r[1]), 0.0)
        self.assertAlmostEqual(dot(r[0], cross(r[1], r[2])), 1.0)

    def test_full_360_rotation_returns_to_start(self):
        view = DEFAULT_VIEW
        for _ in range(180):
            view = orthonormalize(mat_mul(rot_y(2 * math.pi / 180), view))
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(view[i][j], DEFAULT_VIEW[i][j], places=6)

    def test_full_360_rotation_around_horizontal_axis(self):
        view = DEFAULT_VIEW
        for _ in range(180):
            view = orthonormalize(mat_mul(rot_x(2 * math.pi / 180), view))
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(view[i][j], DEFAULT_VIEW[i][j], places=6)

    def test_quaternion_round_trip_and_slerp_ends(self):
        q0, q1 = mat_to_quat(DEFAULT_VIEW), mat_to_quat(view_facing("B"))
        back = quat_to_mat(q0)
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(back[i][j], DEFAULT_VIEW[i][j], places=6)
        end = quat_to_mat(slerp(q0, q1, 1.0))
        target = view_facing("B")
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(end[i][j], target[i][j], places=6)

    def test_rot_axis_quarter_turn(self):
        m = rot_axis((0, 1, 0), math.pi / 2)
        x, y, z = (sum(m[i][j] * v for j, v in enumerate((1, 0, 0))) for i in range(3))
        self.assertAlmostEqual(x, 0.0)
        self.assertAlmostEqual(z, -1.0)


class TestScene(unittest.TestCase):
    def test_default_view_shows_up_front_right(self):
        scene = build_scene(SOLVED, DEFAULT_VIEW)
        self.assertEqual(visible_faces(scene), {"U", "F", "R"})
        self.assertEqual(sum(1 for p in scene.polys if p.sticker >= 0), 27)

    def test_flipped_view_shows_the_opposite_faces(self):
        scene = build_scene(SOLVED, mat_mul(rot_x(math.pi), DEFAULT_VIEW))
        self.assertEqual(visible_faces(scene), {"D", "B", "L"})

    def test_every_face_can_be_brought_to_the_front(self):
        for face in FACES:
            with self.subTest(face=face):
                scene = build_scene(SOLVED, view_facing(face))
                self.assertIn(face, visible_faces(scene))

    def test_end_of_every_animation_matches_the_real_move(self):
        before = random_scramble(12, random.Random(1))[1]
        angles = {"": -math.pi / 2, "'": math.pi / 2, "2": -math.pi}
        for move in MOVE_NAMES:
            with self.subTest(move=move):
                angle = angles[move[1:]]
                animated = sticker_shapes(build_scene(before, DEFAULT_VIEW, (move[0], angle)))
                expected = sticker_shapes(build_scene(apply_move(before, move), DEFAULT_VIEW))
                self.assertEqual(len(animated), len(expected))
                for a, b in zip(animated, expected):
                    self.assertEqual(a[0], b[0])
                    self.assertAlmostEqual(a[1], b[1], delta=0.25)
                    self.assertAlmostEqual(a[2], b[2], delta=0.25)

    def test_next_face_highlight_and_hidden_hint(self):
        self.assertIsNotNone(build_scene(SOLVED, DEFAULT_VIEW, next_move="R'").highlight)
        scene = build_scene(SOLVED, DEFAULT_VIEW, next_move="B")
        self.assertIsNone(scene.highlight)
        self.assertEqual(scene.hidden_face, "B")


if __name__ == "__main__":
    unittest.main()
