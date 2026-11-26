"""Cube state and move logic (pure Python, no GUI code).

The whole cube is stored as ONE 54-character "facelet string" in the order the
kociemba library expects:

    U1..U9, R1..R9, F1..F9, D1..D9, L1..L9, B1..B9

Each character is the letter of the face whose CENTER has that sticker's color
(U, R, F, D, L or B). A solved cube is therefore "UUUUUUUUURRRRRRRRRFFFFFFFFF...".

Moves are calculated with simple 3D geometry: every sticker has a position and
a direction it faces, and a face turn rotates the stickers of that layer by 90
degrees. This avoids hand-typing big permutation tables (a classic source of
bugs).
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

Vec = Tuple[int, int, int]

FACES = "URFDLB"  # order of the faces inside the facelet string
SOLVED = "".join(face * 9 for face in FACES)
CENTER_INDICES = tuple(i * 9 + 4 for i in range(6))  # 4, 13, 22, 31, 40, 49
MOVE_NAMES: List[str] = [f + s for f in FACES for s in ("", "'", "2")]

FACE_NAMES = {"U": "Up", "R": "Right", "F": "Front", "D": "Down", "L": "Left", "B": "Back"}
# Fixed center colors (hold the cube with green facing you and white on top).
FACE_COLOR_NAMES = {"U": "White", "R": "Red", "F": "Green", "D": "Yellow", "L": "Orange", "B": "Blue"}

# Outward direction of every face. Axes: x = right, y = up, z = toward you (front).
_NORMALS: Dict[str, Vec] = {
    "U": (0, 1, 0), "D": (0, -1, 0),
    "R": (1, 0, 0), "L": (-1, 0, 0),
    "F": (0, 0, 1), "B": (0, 0, -1),
}


def _sticker_geometry(face: str, row: int, col: int) -> Tuple[Vec, Vec]:
    """3D position of the cubie and facing direction of one sticker.

    row/col follow the standard unfolded-net reading order of each face:
    U is seen from above (Back at the top), D from below (Front at the top),
    the four side faces from outside with Up at the top.
    """
    if face == "U":
        pos = (col - 1, 1, row - 1)
    elif face == "D":
        pos = (col - 1, -1, 1 - row)
    elif face == "F":
        pos = (col - 1, 1 - row, 1)
    elif face == "B":
        pos = (1 - col, 1 - row, -1)
    elif face == "R":
        pos = (1, 1 - row, 1 - col)
    else:  # "L"
        pos = (-1, 1 - row, col - 1)
    return pos, _NORMALS[face]


def _build_geometry() -> List[Tuple[Vec, Vec]]:
    return [
        _sticker_geometry(face, r, c)
        for face in FACES
        for r in range(3)
        for c in range(3)
    ]


GEOMETRY: List[Tuple[Vec, Vec]] = _build_geometry()
_INDEX_OF: Dict[Tuple[Vec, Vec], int] = {g: i for i, g in enumerate(GEOMETRY)}


def _dot(a: Vec, b: Vec) -> int:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec, b: Vec) -> Vec:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _rotate_clockwise(v: Vec, axis: Vec) -> Vec:
    """Rotate v by 90 degrees clockwise as seen when looking at the face
    whose outward direction is `axis`."""
    d = _dot(axis, v)
    c = _cross(axis, v)
    return (axis[0] * d - c[0], axis[1] * d - c[1], axis[2] * d - c[2])


def _build_quarter_turns() -> Dict[str, List[int]]:
    """For every face, a list `perm` with: new_state[i] = old_state[perm[i]]."""
    perms: Dict[str, List[int]] = {}
    for face in FACES:
        axis = _NORMALS[face]
        perm = list(range(54))
        for idx, (pos, normal) in enumerate(GEOMETRY):
            if _dot(pos, axis) == 1:  # sticker belongs to the turning layer
                new_pos = _rotate_clockwise(pos, axis)
                new_normal = _rotate_clockwise(normal, axis)
                perm[_INDEX_OF[(new_pos, new_normal)]] = idx
        perms[face] = perm
    return perms


_QUARTER_TURN = _build_quarter_turns()


def parse_move(move: str) -> Tuple[str, int]:
    """Split a move like "R'" into (face, number_of_clockwise_quarter_turns)."""
    move = move.strip()
    if not move or move[0] not in FACES or len(move) > 2:
        raise ValueError(f"Invalid move: {move!r}")
    if len(move) == 1:
        return move[0], 1
    if move[1] == "'":
        return move[0], 3
    if move[1] == "2":
        return move[0], 2
    raise ValueError(f"Invalid move: {move!r}")


def apply_move(state: str, move: str) -> str:
    """Return the new facelet string after performing one move (all 18 supported)."""
    face, turns = parse_move(move)
    perm = _QUARTER_TURN[face]
    for _ in range(turns):
        state = "".join(state[i] for i in perm)
    return state


def apply_moves(state: str, moves: Sequence[str]) -> str:
    """Apply a list of moves one after the other."""
    for move in moves:
        state = apply_move(state, move)
    return state


def state_after(start_state: str, moves: Sequence[str], completed: int) -> str:
    """Where the real cube is after `completed` moves of a solution were made.

    This is the state the editor shows when the user presses "I'm stuck".
    """
    return apply_moves(start_state, moves[:completed])


def parse_algorithm(text: str) -> List[str]:
    """Turn "R U R' U'" into ["R", "U", "R'", "U'"] (validating every move)."""
    moves = text.split()
    for m in moves:
        parse_move(m)
    return moves


def inverse_move(move: str) -> str:
    face, turns = parse_move(move)
    return face + {1: "'", 2: "2", 3: ""}[turns]


def is_solved(state: str) -> bool:
    return state == SOLVED


def cleared_state() -> str:
    """Only the 6 fixed centers are painted; every other sticker is empty ('.')."""
    chars = ["."] * 54
    for i, face in enumerate(FACES):
        chars[i * 9 + 4] = face
    return "".join(chars)


def random_scramble(length: int = 25, rng: Optional[random.Random] = None) -> Tuple[List[str], str]:
    """Return (moves, state) of a random scramble applied to a solved cube."""
    rng = rng or random.Random()
    moves: List[str] = []
    last_face = ""
    while len(moves) < length:
        move = rng.choice(MOVE_NAMES)
        if move[0] == last_face:  # avoid pointless "R R'" pairs
            continue
        last_face = move[0]
        moves.append(move)
    return moves, apply_moves(SOLVED, moves)


def describe_move(move: str) -> str:
    """Plain-English explanation of a move."""
    face, turns = parse_move(move)
    names = {"U": "top (Up)", "D": "bottom (Down)", "R": "right", "L": "left",
             "F": "front (facing you)", "B": "back"}
    name = names[face]
    if turns == 1:
        return f"{move} = turn the {name} face clockwise (as if you're looking straight at it)."
    if turns == 3:
        return f"{move} = turn the {name} face counter-clockwise (the opposite way)."
    return f"{move} = turn the {name} face twice (a half turn, either direction)."
