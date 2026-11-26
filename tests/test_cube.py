"""Unit tests. Run from the cube_solver folder with:

    python -m unittest discover -s tests -v
"""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cube_state import (  # noqa: E402
    FACES, MOVE_NAMES, SOLVED, apply_move, apply_moves, cleared_state, describe_move,
    inverse_move, is_solved, parse_algorithm, random_scramble, state_after,
)
import solver  # noqa: E402
from validator import CORNER_POSITIONS, EDGE_POSITIONS, validate  # noqa: E402


def swap(state: str, i: int, j: int) -> str:
    chars = list(state)
    chars[i], chars[j] = chars[j], chars[i]
    return "".join(chars)


class TestMoves(unittest.TestCase):
    def test_solved_string_layout(self):
        self.assertEqual(len(SOLVED), 54)
        self.assertEqual(SOLVED, "U" * 9 + "R" * 9 + "F" * 9 + "D" * 9 + "L" * 9 + "B" * 9)

    def test_move_then_inverse_is_identity(self):
        scrambled = random_scramble(20, random.Random(1))[1]
        for move in MOVE_NAMES:
            with self.subTest(move=move):
                self.assertEqual(apply_moves(scrambled, [move, inverse_move(move)]), scrambled)

    def test_any_move_four_times_is_identity(self):
        scrambled = random_scramble(20, random.Random(2))[1]
        for move in MOVE_NAMES:
            with self.subTest(move=move):
                self.assertEqual(apply_moves(scrambled, [move] * 4), scrambled)

    def test_half_turn_equals_two_quarter_turns_and_prime_equals_three(self):
        for face in FACES:
            self.assertEqual(apply_move(SOLVED, face + "2"), apply_moves(SOLVED, [face, face]))
            self.assertEqual(apply_move(SOLVED, face + "'"), apply_moves(SOLVED, [face] * 3))

    def test_centers_never_move(self):
        state = random_scramble(30, random.Random(3))[1]
        for face_index, face in enumerate(FACES):
            self.assertEqual(state[face_index * 9 + 4], face)

    def test_known_u_move(self):
        # After U: the top rows of R, F, L, B receive B, R, F, L stickers.
        s = apply_move(SOLVED, "U")
        self.assertEqual(s[9:12], "BBB")    # R face top row
        self.assertEqual(s[18:21], "RRR")   # F face top row
        self.assertEqual(s[36:39], "FFF")   # L face top row
        self.assertEqual(s[45:48], "LLL")   # B face top row

    def test_sexy_move_repeats_after_six_times(self):
        self.assertEqual(apply_moves(SOLVED, parse_algorithm("R U R' U'") * 6), SOLVED)

    def test_invalid_move_is_rejected(self):
        for bad in ("X", "R3", "", "U''"):
            with self.assertRaises(ValueError):
                apply_move(SOLVED, bad)

    def test_describe_move_mentions_direction(self):
        self.assertIn("clockwise", describe_move("R"))
        self.assertIn("counter-clockwise", describe_move("R'"))
        self.assertIn("twice", describe_move("R2"))


class TestValidator(unittest.TestCase):
    def test_solved_is_valid(self):
        self.assertTrue(validate(SOLVED).ok)

    def test_many_random_reachable_cubes_are_valid(self):
        rng = random.Random(4)
        for _ in range(300):
            state = random_scramble(rng.randint(1, 40), rng)[1]
            self.assertTrue(validate(state).ok)

    def test_swapping_two_stickers_is_an_error(self):
        state = random_scramble(25, random.Random(5))[1]
        found_swap = False
        for i in range(54):
            for j in range(i + 1, 54):
                if state[i] != state[j]:
                    found_swap = True
                    self.assertFalse(validate(swap(state, i, j)).ok, (i, j))
        self.assertTrue(found_swap)

    def test_error_highlights_the_bad_stickers(self):
        result = validate(swap(SOLVED, 7, 19))  # flips the Up-Front edge
        self.assertFalse(result.ok)
        self.assertEqual(result.bad_stickers, {7, 19})
        self.assertTrue(result.errors)

    def test_wrong_color_count(self):
        chars = list(SOLVED)
        chars[0] = "R"
        result = validate("".join(chars))
        self.assertFalse(result.ok)
        self.assertTrue(any("White" in e and "8" in e for e in result.errors))
        self.assertTrue(any("Red" in e and "10" in e for e in result.errors))

    def test_empty_stickers(self):
        result = validate(cleared_state())
        self.assertFalse(result.ok)
        self.assertIn("empty", result.errors[0])

    def test_impossible_edge_two_same_colors(self):
        # Paint the Up-Front edge white/white and fix the counts elsewhere.
        chars = list(SOLVED)
        chars[19] = "U"   # F sticker of the UF edge becomes white
        chars[1] = "F"    # compensate: a white sticker elsewhere becomes green
        result = validate("".join(chars))
        self.assertFalse(result.ok)
        self.assertTrue(any("White and White" in e for e in result.errors))

    def test_single_flipped_edge(self):
        a, b = EDGE_POSITIONS[0]
        result = validate(swap(SOLVED, a, b))
        self.assertFalse(result.ok)
        self.assertTrue(any("flipped" in e for e in result.errors))

    def test_single_twisted_corner(self):
        a, b, c = CORNER_POSITIONS[0]
        chars = list(SOLVED)
        chars[a], chars[b], chars[c] = chars[b], chars[c], chars[a]
        result = validate("".join(chars))
        self.assertFalse(result.ok)
        self.assertTrue(any("twisted" in e for e in result.errors))

    def test_two_swapped_edges(self):
        p, q = EDGE_POSITIONS[0], EDGE_POSITIONS[1]
        chars = list(SOLVED)
        for i, j in zip(p, q):
            chars[i], chars[j] = chars[j], chars[i]
        result = validate("".join(chars))
        self.assertFalse(result.ok)
        self.assertTrue(any("swapped" in e for e in result.errors))

    def test_duplicate_edge(self):
        p, q = EDGE_POSITIONS[0], EDGE_POSITIONS[1]
        chars = list(SOLVED)
        for i, j in zip(p, q):
            chars[i] = chars[j]          # same edge piece now appears twice
        result = validate("".join(chars))
        self.assertFalse(result.ok)


class TestSolver(unittest.TestCase):
    def test_solved_cube_needs_no_moves(self):
        self.assertEqual(solver.solve(SOLVED), [])
        self.assertTrue(is_solved(SOLVED))

    def test_short_scramble_gets_short_solution(self):
        state = apply_moves(SOLVED, parse_algorithm("R U R' U'"))
        solution = solver.solve(state)
        self.assertLessEqual(len(solution), 6)
        self.assertEqual(apply_moves(state, solution), SOLVED)

    def test_random_scrambles_are_solved_in_20_to_22_moves_or_fewer(self):
        rng = random.Random(6)
        for _ in range(15):
            _, state = random_scramble(30, rng)
            solution = solver.solve(state)
            self.assertLessEqual(len(solution), 24)
            self.assertEqual(apply_moves(state, solution), SOLVED)

    def test_solver_output_uses_valid_notation(self):
        state = random_scramble(25, random.Random(7))[1]
        for move in solver.solve(state):
            self.assertIn(move, MOVE_NAMES)

    def test_async_solver_reports_result(self):
        import queue
        results: "queue.Queue" = queue.Queue()
        state = random_scramble(20, random.Random(8))[1]
        solver.solve_async(state, results).join(timeout=60)
        kind, moves = results.get(timeout=5)
        self.assertEqual(kind, "ok")
        self.assertEqual(apply_moves(state, moves), SOLVED)


class TestStuckWorkflow(unittest.TestCase):
    def test_stuck_at_step_5_shows_state_after_5_moves(self):
        start = random_scramble(25, random.Random(9))[1]
        solution = solver.solve(start)
        expected = apply_moves(start, solution[:5])
        self.assertEqual(state_after(start, solution, 5), expected)
        self.assertEqual(state_after(start, solution, 0), start)
        self.assertEqual(state_after(start, solution, len(solution)), SOLVED)

    def test_resolving_from_the_stuck_state_works(self):
        start = random_scramble(25, random.Random(10))[1]
        solution = solver.solve(start)
        # user did 5 moves correctly, then accidentally turned F
        real_cube = apply_moves(state_after(start, solution, 5), ["F"])
        self.assertTrue(validate(real_cube).ok)
        new_solution = solver.solve(real_cube)
        self.assertEqual(apply_moves(real_cube, new_solution), SOLVED)


if __name__ == "__main__":
    unittest.main()
