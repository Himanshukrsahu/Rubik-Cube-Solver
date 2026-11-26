"""Checks whether a facelet string describes a cube that can really exist.

Order of checks (we stop at the first group that fails, so messages stay clear):
  1. every color is used exactly 9 times (and the centers are right)
  2. every edge / corner shows a combination that exists on a real cube
  3. no piece appears twice
  4. parity rules: edge flips, corner twists, swapped pieces
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import permutations
from typing import Dict, List, Set, Tuple

from cube_state import (
    CENTER_INDICES, FACE_COLOR_NAMES, FACE_NAMES, FACES, GEOMETRY, SOLVED, _cross, _dot,
)


@dataclass
class ValidationResult:
    ok: bool
    errors: List[str] = field(default_factory=list)
    bad_stickers: Set[int] = field(default_factory=set)


# ---------------------------------------------------------------- piece tables
def _build_pieces() -> Tuple[List[List[int]], List[List[int]]]:
    """Group sticker indices by cubie. Returns (edges, corners).

    Each entry lists the sticker indices of one piece position, in a canonical
    order: the Up/Down sticker first (for edges without one: the Front/Back
    sticker); for corners the other two follow in a fixed rotational direction.
    """
    by_cubie: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
    for idx, (pos, _normal) in enumerate(GEOMETRY):
        by_cubie[pos].append(idx)

    edges: List[List[int]] = []
    corners: List[List[int]] = []
    for pos, idxs in sorted(by_cubie.items()):
        if len(idxs) == 2:
            idxs.sort(key=lambda i: 0 if GEOMETRY[i][1][1] != 0 else (1 if GEOMETRY[i][1][2] != 0 else 2))
            edges.append(idxs)
        elif len(idxs) == 3:
            first = next(i for i in idxs if GEOMETRY[i][1][1] != 0)
            others = [i for i in idxs if i != first]
            a, b = others
            # keep the order (first, a, b) only if it is right-handed
            if _dot(_cross(GEOMETRY[first][1], GEOMETRY[a][1]), GEOMETRY[b][1]) < 0:
                a, b = b, a
            corners.append([first, a, b])
    return edges, corners


EDGE_POSITIONS, CORNER_POSITIONS = _build_pieces()
_SOLVED_EDGES = [tuple(SOLVED[i] for i in pos) for pos in EDGE_POSITIONS]
_SOLVED_CORNERS = [tuple(SOLVED[i] for i in pos) for pos in CORNER_POSITIONS]


def _color(letter: str) -> str:
    return FACE_COLOR_NAMES.get(letter, "empty")


def _where(sticker_indices: List[int]) -> str:
    """'Up and Front' / 'Up, Front and Right' for a piece position."""
    names = [FACE_NAMES[FACES[i // 9]] for i in sticker_indices]
    return ", ".join(names[:-1]) + " and " + names[-1]


def _join(items: List[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _permutation_parity(perm: List[int]) -> int:
    """0 for an even permutation, 1 for an odd one."""
    seen = [False] * len(perm)
    parity = 0
    for start in range(len(perm)):
        if seen[start]:
            continue
        length, j = 0, start
        while not seen[j]:
            seen[j] = True
            j = perm[j]
            length += 1
        parity ^= (length - 1) & 1
    return parity


# ---------------------------------------------------------------- main check
def validate(state: str) -> ValidationResult:
    """Return a ValidationResult with friendly, specific error messages."""
    errors: List[str] = []
    bad: Set[int] = set()

    if len(state) != 54:
        return ValidationResult(False, ["The cube must have exactly 54 stickers."], bad)

    # 1. Centers and color counts -------------------------------------------
    for face, idx in zip(FACES, CENTER_INDICES):
        if state[idx] != face:
            errors.append(f"The {FACE_NAMES[face]} center must be {FACE_COLOR_NAMES[face]}.")
            bad.add(idx)
    empty = state.count(".")
    if empty:
        # Nothing else is worth reporting until every sticker has a color.
        errors.append(f"{empty} sticker{'s are' if empty != 1 else ' is'} still empty (gray). Paint every sticker.")
        return ValidationResult(False, errors, bad)
    for face in FACES:
        n = state.count(face)
        if n != 9:
            errors.append(
                f"{FACE_COLOR_NAMES[face]} is used {n} time{'s' if n != 1 else ''}; "
                f"it must be used exactly 9 times."
            )
    if errors:
        return ValidationResult(False, errors, bad)

    # 2. Does every edge / corner exist on a real cube? ----------------------
    edge_piece: List[int] = []   # which real edge piece sits at each position
    edge_flip: List[int] = []
    for pos in EDGE_POSITIONS:
        seen = tuple(state[i] for i in pos)
        found = None
        for p, solved in enumerate(_SOLVED_EDGES):
            if seen == solved:
                found = (p, 0)
            elif seen == solved[::-1]:
                found = (p, 1)
        if found is None:
            a, b = (_color(c) for c in seen)
            hint = (" An edge never shows the same color on both sides."
                    if seen[0] == seen[1] else "")
            errors.append(
                f"The edge between {_where(pos)} shows {a} and {b}, which can't happen "
                f"on a real cube.{hint} Check those two stickers."
            )
            bad.update(pos)
            edge_piece.append(-1)
            edge_flip.append(0)
        else:
            edge_piece.append(found[0])
            edge_flip.append(found[1])

    corner_piece: List[int] = []
    corner_twist: List[int] = []
    for pos in CORNER_POSITIONS:
        seen = tuple(state[i] for i in pos)
        found = None
        for p, solved in enumerate(_SOLVED_CORNERS):
            for r in range(3):
                if tuple(solved[(i + r) % 3] for i in range(3)) == seen:
                    found = (p, (3 - r) % 3)
        names = ", ".join(_color(c) for c in seen)
        if found is None:
            if len(set(seen)) == 3 and not any(
                    {a, b} == {"U", "D"} or {a, b} == {"L", "R"} or {a, b} == {"F", "B"}
                    for a in seen for b in seen if a != b):
                why = ("These three colors do meet at a corner, but in the wrong order "
                       "(a mirror image). Two of these stickers are probably swapped.")
            else:
                why = "Those colors never meet at a single corner."
            errors.append(
                f"The corner between {_where(pos)} shows {names}, which can't exist on a "
                f"real cube. {why}"
            )
            bad.update(pos)
            corner_piece.append(-1)
            corner_twist.append(0)
        else:
            corner_piece.append(found[0])
            corner_twist.append(found[1])

    if errors:
        return ValidationResult(False, errors, bad)

    # 3. Duplicate pieces -----------------------------------------------------
    for pieces, positions, solved, kind in (
        (edge_piece, EDGE_POSITIONS, _SOLVED_EDGES, "edge"),
        (corner_piece, CORNER_POSITIONS, _SOLVED_CORNERS, "corner"),
    ):
        spots: Dict[int, List[int]] = defaultdict(list)
        for position, piece in enumerate(pieces):
            spots[piece].append(position)
        for piece, where in spots.items():
            if len(where) > 1:
                colors = _join([_color(c) for c in solved[piece]])
                places = " and ".join(f"({_where(positions[w])})" for w in where)
                errors.append(
                    f"The {colors} {kind} appears {len(where)} times: {places}. "
                    f"A cube has only one of each piece, so another {kind} must be missing."
                )
                for w in where:
                    bad.update(positions[w])
    if errors:
        return ValidationResult(False, errors, bad)

    # 4. Parity rules -----------------------------------------------------------
    if sum(edge_flip) % 2:
        errors.append(
            "One edge looks flipped (its two stickers are swapped with each other). "
            "This is impossible unless the cube was taken apart. "
            "The highlighted edges are the candidates; check which one is wrong."
        )
        for pos, flip in zip(EDGE_POSITIONS, edge_flip):
            if flip:
                bad.update(pos)
    if sum(corner_twist) % 3:
        errors.append(
            "One corner looks twisted in place (turned clockwise or counter-clockwise "
            "without moving). This is impossible unless the cube was taken apart. "
            "The highlighted corners are the candidates; check which one is wrong."
        )
        for pos, twist in zip(CORNER_POSITIONS, corner_twist):
            if twist:
                bad.update(pos)
    if not errors and _permutation_parity(edge_piece) != _permutation_parity(corner_piece):
        errors.append(
            "Two pieces look swapped (just two edges, or just two corners, in each "
            "other's place). This is impossible on a real cube. Re-check your stickers "
            "for a pair you may have mixed up."
        )
    return ValidationResult(not errors, errors, bad)
