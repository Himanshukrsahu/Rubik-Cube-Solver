"""Tkinter user interface: the color editor and the solution viewer.

All cube logic lives in cube_state / validator / solver. This file only draws
things and reacts to clicks.
"""
from __future__ import annotations

import queue
import tkinter as tk
from tkinter import ttk
from typing import Callable, Dict, List, Optional, Set

import solver
from cube3d import Cube3D, STICKER_HEX
from cube_state import (
    CENTER_INDICES, FACE_COLOR_NAMES, FACES, SOLVED, apply_move, apply_moves, cleared_state,
    describe_move, inverse_move, parse_move, random_scramble, state_after,
)
from validator import validate

# ----------------------------------------------------------------- look & feel
LETTER = {"U": "W", "D": "Y", "R": "R", "L": "O", "F": "G", "B": "B"}
LIGHT_FACES = {"U", "D", "L", "."}          # dark text on these, white text on the rest
PALETTE_ORDER = ["U", "D", "R", "L", "F", "B"]  # keys 1-6 pick these colors
ACCENT = "#2D6BE4"
BAD = "#E02020"


# ---------------------------------------------------------------- cube drawing
class CubeNet(tk.Canvas):
    """The unfolded cube:

            [U]
        [L] [F] [R] [B]
            [D]

    Used both as the editable color picker and as the read-only preview.
    """

    S = 38          # sticker size in pixels
    FACE_GAP = 10
    LABEL_H = 18
    MARGIN = 10
    FACE_CELL = {"U": (1, 0), "L": (0, 1), "F": (1, 1), "R": (2, 1), "B": (3, 1), "D": (1, 2)}

    def __init__(self, master: tk.Misc, bg: str, editable: bool = False) -> None:
        S, M = self.S, self.MARGIN
        width = 2 * M + 12 * S + 3 * self.FACE_GAP
        height = 2 * M + 3 * (3 * S + self.LABEL_H) + 2 * self.FACE_GAP
        super().__init__(master, width=width, height=height, bg=bg, highlightthickness=0)
        self.editable = editable
        self.state = SOLVED
        self.bad: Set[int] = set()
        self.show_letters = False
        self.paint_color = "U"
        self.on_paint_start: Optional[Callable[[], None]] = None
        self.on_paint: Optional[Callable[[int], None]] = None
        self.on_paint_end: Optional[Callable[[], None]] = None
        self._rects: List[tuple] = []
        self._sticker_ids: List[int] = []
        self._text_ids: List[int] = []
        self._face_outline: Dict[str, int] = {}
        self._face_center: Dict[str, tuple] = {}
        self._turn_text = -1
        self._build()
        if editable:
            self.bind("<Button-1>", self._press)
            self.bind("<B1-Motion>", self._drag)
            self.bind("<ButtonRelease-1>", self._release)
            self.configure(cursor="hand2")

    # -- construction --------------------------------------------------------
    def _build(self) -> None:
        S, M = self.S, self.MARGIN
        for fi, face in enumerate(FACES):
            fx, fy = self.FACE_CELL[face]
            x0 = M + fx * (3 * S + self.FACE_GAP)
            y0 = M + fy * (3 * S + self.LABEL_H + self.FACE_GAP) + self.LABEL_H
            self.create_text(x0 + 1.5 * S, y0 - self.LABEL_H / 2,
                             text=f"{face} - {FACE_COLOR_NAMES[face]}", font=("Helvetica", 9, "bold"),
                             fill="#555555")
            self._face_center[face] = (x0 + 1.5 * S, y0 + 1.5 * S)
            for r in range(3):
                for c in range(3):
                    ax, ay = x0 + c * S, y0 + r * S
                    self._rects.append((ax, ay, ax + S, ay + S))
                    self._sticker_ids.append(
                        self.create_rectangle(ax + 1, ay + 1, ax + S - 1, ay + S - 1,
                                              fill="#cccccc", outline="#2a2a2a", width=1.5))
                    self._text_ids.append(
                        self.create_text(ax + S / 2, ay + S / 2, text="", font=("Helvetica", 12, "bold")))
            self._face_outline[face] = self.create_rectangle(
                x0 - 2, y0 - 2, x0 + 3 * S + 2, y0 + 3 * S + 2, outline=ACCENT, width=4, state="hidden")
        self._turn_text = self.create_text(0, 0, text="", font=("Helvetica", 26, "bold"), state="hidden")
        self.render()

    # -- public API ------------------------------------------------------------
    def set_state(self, state: str) -> None:
        self.state = state
        self.render()

    def set_bad(self, bad: Set[int]) -> None:
        self.bad = set(bad)
        self.render()

    def set_show_letters(self, show: bool) -> None:
        self.show_letters = show
        self.render()

    def set_turn(self, move: Optional[str]) -> None:
        """Outline the face about to be turned and draw an arrow on it."""
        for item in self._face_outline.values():
            self.itemconfigure(item, state="hidden")
        self.itemconfigure(self._turn_text, state="hidden")
        if move is None:
            return
        face, turns = parse_move(move)
        self.itemconfigure(self._face_outline[face], state="normal")
        self.tag_raise(self._face_outline[face])
        arrow = {1: "\u21bb", 3: "\u21ba", 2: "\u21bb2"}[turns]
        cx, cy = self._face_center[face]
        center_color = self.state[FACES.index(face) * 9 + 4]
        self.coords(self._turn_text, cx, cy)
        self.itemconfigure(self._turn_text, text=arrow, state="normal",
                           fill="#111111" if center_color in LIGHT_FACES else "#FFFFFF")
        self.tag_raise(self._turn_text)

    def render(self) -> None:
        for i, ch in enumerate(self.state):
            is_bad = i in self.bad
            self.itemconfigure(self._sticker_ids[i], fill=STICKER_HEX.get(ch, "#cccccc"),
                               outline=BAD if is_bad else "#2a2a2a", width=4 if is_bad else 1.5)
            text = LETTER.get(ch, "") if self.show_letters else ""
            if self.editable and i in CENTER_INDICES and not text:
                text = "\u25cf"  # dot marks the locked centers
            self.itemconfigure(self._text_ids[i], text=text,
                               fill="#111111" if ch in LIGHT_FACES else "#FFFFFF")
            if is_bad:
                self.tag_raise(self._sticker_ids[i])

    # -- mouse painting ------------------------------------------------------------
    def _index_at(self, x: float, y: float) -> Optional[int]:
        for i, (x0, y0, x1, y1) in enumerate(self._rects):
            if x0 <= x < x1 and y0 <= y < y1:
                return i
        return None

    def _press(self, event: tk.Event) -> None:
        if self.on_paint_start:
            self.on_paint_start()
        self._drag(event)

    def _drag(self, event: tk.Event) -> None:
        idx = self._index_at(event.x, event.y)
        if idx is not None and self.on_paint:
            self.on_paint(idx)

    def _release(self, _event: tk.Event) -> None:
        if self.on_paint_end:
            self.on_paint_end()


# ---------------------------------------------------------------------- the app
class CubeSolverApp:
    """Two screens: the color editor and the step-by-step solution viewer."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("Rubik's Cube Solver")
        root.minsize(930, 640)
        self.bg = ttk.Style().lookup("TFrame", "background") or root.cget("bg")
        style = ttk.Style()
        style.configure("Big.TButton", font=("Helvetica", 12, "bold"), padding=6)

        # ---- cube data
        self.state: str = cleared_state()     # what the editor currently shows
        self.start_state: str = SOLVED        # state the current solution starts from
        self.solution: List[str] = []
        self.done = 0                         # moves already completed on the real cube
        self.undo: List[str] = []
        self.redo: List[str] = []
        self.history: List[str] = []
        self.resolve_mode = False             # editor opened through "I'm stuck"
        self.stuck_info = ""
        self.paint_letter = "U"
        self._stroke_start = self.state

        # ---- solving / playing flags
        self.mode = "editor"
        self.solving = False
        self.playing = False
        self.results: "queue.Queue" = queue.Queue()
        self._play_job: Optional[str] = None

        self.show_letters_var = tk.BooleanVar(value=False)

        self._build_editor()
        self._build_solution()
        self._bind_keys()
        self.show_editor()
        solver.warm_up()

    # ====================================================================
    # building the screens
    # ====================================================================
    def _build_editor(self) -> None:
        self.editor_frame = ttk.Frame(self.root, padding=10)

        left = ttk.Frame(self.editor_frame)
        left.pack(side="left", anchor="n")
        bar = ttk.Frame(left)
        bar.pack(anchor="w", pady=(0, 4))
        self.editor_view_var = tk.StringVar(value="flat")
        ttk.Radiobutton(bar, text="Paint colors (flat)", value="flat", variable=self.editor_view_var,
                        command=self._editor_view_changed, takefocus=False).pack(side="left")
        ttk.Radiobutton(bar, text="Check in 3D (drag to rotate)", value="3d", variable=self.editor_view_var,
                        command=self._editor_view_changed, takefocus=False).pack(side="left", padx=10)
        holder = ttk.Frame(left)
        holder.pack()
        self.editor_net = CubeNet(holder, self.bg, editable=True)
        self.editor_net.pack()
        self.editor_3d = Cube3D(holder, self.bg)   # shown only in "Check in 3D" mode
        self.editor_net.on_paint_start = self._paint_start
        self.editor_net.on_paint = self._paint
        self.editor_net.on_paint_end = self._paint_end
        ttk.Label(
            left, justify="left", wraplength=500,
            text="Hold the cube with GREEN facing you and WHITE on top.\n"
                 "Pick a color (or press 1-6), then click or drag over stickers to paint them.\n"
                 "The dotted center stickers are fixed: they define each face."
        ).pack(anchor="w", pady=(8, 0))

        right = ttk.Frame(self.editor_frame, padding=(14, 0, 0, 0))
        right.pack(side="right", fill="y")

        ttk.Label(right, text="Enter your cube's colors", font=("Helvetica", 15, "bold")).pack(anchor="w")
        self.banner = tk.Label(right, text="", justify="left", wraplength=330, bg="#FFF4CC",
                               fg="#5A4500", padx=8, pady=6, anchor="w")
        # (banner is packed only in re-solve mode)

        # palette
        pal_box = ttk.LabelFrame(right, text="Paint color", padding=6)
        pal_box.pack(fill="x", pady=(10, 0))
        self.swatches: Dict[str, tk.Label] = {}
        for i, letter in enumerate(PALETTE_ORDER):
            cell = ttk.Frame(pal_box)
            cell.grid(row=0, column=i, padx=3)
            sw = tk.Label(cell, width=4, height=2, bg=STICKER_HEX[letter], bd=2, relief="raised",
                          cursor="hand2")
            sw.pack()
            sw.bind("<Button-1>", lambda _e, l=letter: self.select_color(l))
            ttk.Label(cell, text=f"{i + 1}", font=("Helvetica", 9)).pack()
            self.swatches[letter] = sw
        ttk.Checkbutton(pal_box, text="Show color letters (W Y R O G B)", variable=self.show_letters_var,
                        command=self._toggle_letters, takefocus=False).grid(
            row=1, column=0, columnspan=6, sticky="w", pady=(6, 0))

        # counters
        cnt_box = ttk.LabelFrame(right, text="Stickers used (need 9 of each)", padding=6)
        cnt_box.pack(fill="x", pady=(10, 0))
        self.counters: Dict[str, tk.Label] = {}
        for i, letter in enumerate(PALETTE_ORDER):
            lbl = tk.Label(cnt_box, text="", font=("Helvetica", 11), anchor="w", width=13)
            lbl.grid(row=i // 2, column=i % 2, sticky="w", padx=2)
            self.counters[letter] = lbl

        # buttons
        btns = ttk.Frame(right)
        btns.pack(fill="x", pady=(10, 0))
        for i, (text, cmd) in enumerate([
            ("Clear", self.clear_cube), ("Fill solved", self.fill_solved),
            ("Random scramble", self.random_cube), ("Undo", self.undo_action), ("Redo", self.redo_action),
        ]):
            ttk.Button(btns, text=text, command=cmd, takefocus=False).grid(
                row=i // 3, column=i % 3, padx=2, pady=2, sticky="ew")
        for c in range(3):
            btns.columnconfigure(c, weight=1)

        self.solve_btn = ttk.Button(right, text="Solve", style="Big.TButton", command=self.on_solve,
                                    takefocus=False)
        self.solve_btn.pack(fill="x", pady=(12, 0))
        self.cancel_btn = ttk.Button(right, text="Cancel (back to my solution)", command=self.cancel_resolve,
                                     takefocus=False)
        # (cancel button is packed only in re-solve mode)

        self.status = tk.Text(right, width=44, height=9, wrap="word", relief="flat", bg=self.bg,
                              state="disabled", font=("Helvetica", 10))
        self.status.tag_configure("error", foreground="#B00020")
        self.status.tag_configure("info", foreground="#333333")
        self.status.tag_configure("good", foreground="#1B7F3B", font=("Helvetica", 11, "bold"))
        self.status.pack(fill="x", pady=(10, 0))
        self.right_editor = right

    def _build_solution(self) -> None:
        self.solution_frame = ttk.Frame(self.root, padding=10)

        left = ttk.Frame(self.solution_frame)
        left.pack(side="left", anchor="n")
        bar = ttk.Frame(left)
        bar.pack(anchor="w", pady=(0, 4))
        self.sol_view_var = tk.StringVar(value="3d")
        ttk.Radiobutton(bar, text="3D cube", value="3d", variable=self.sol_view_var,
                        command=self._apply_solution_view, takefocus=False).pack(side="left")
        ttk.Radiobutton(bar, text="Flat net", value="flat", variable=self.sol_view_var,
                        command=self._apply_solution_view, takefocus=False).pack(side="left", padx=(6, 14))
        ttk.Button(bar, text="Reset view", command=lambda: self.view3d.reset_view(),
                   takefocus=False).pack(side="left", padx=2)
        ttk.Button(bar, text="Show that face", command=self.show_next_face,
                   takefocus=False).pack(side="left", padx=2)
        holder = ttk.Frame(left)
        holder.pack()
        self.view3d = Cube3D(holder, self.bg)
        self.solution_net = CubeNet(holder, self.bg, editable=False)
        self.view3d.pack()
        ttk.Label(
            left, justify="left", wraplength=500,
            text="Drag the cube with the mouse to rotate it any way you like (scroll to zoom).\n"
                 "The blue outline marks the face to turn next and the arrow shows the direction.\n"
                 "Watch the turn, make it on your real cube, then press Next."
        ).pack(anchor="w", pady=(8, 0))

        right = ttk.Frame(self.solution_frame, padding=(14, 0, 0, 0))
        right.pack(side="right", fill="both", expand=True)

        self.step_label = ttk.Label(right, text="", font=("Helvetica", 14, "bold"))
        self.step_label.pack(anchor="w")
        self.big_move = tk.Label(right, text="", font=("Helvetica", 44, "bold"), fg=ACCENT, anchor="w")
        self.big_move.pack(anchor="w")
        self.move_desc = ttk.Label(right, text="", wraplength=360, justify="left")
        self.move_desc.pack(anchor="w", pady=(0, 8))

        ctrl = ttk.Frame(right)
        ctrl.pack(fill="x")
        self.back_btn = ttk.Button(ctrl, text="< Back", command=self.step_back, takefocus=False)
        self.back_btn.pack(side="left")
        self.play_btn = ttk.Button(ctrl, text="Play", command=self.toggle_play, takefocus=False)
        self.play_btn.pack(side="left", padx=4)
        self.next_btn = ttk.Button(ctrl, text="Next >", command=self.step_next, takefocus=False)
        self.next_btn.pack(side="left")
        ttk.Label(ctrl, text="  Speed").pack(side="left")
        self.speed = tk.Scale(ctrl, from_=1, to=10, orient="horizontal", length=110, showvalue=False,
                              takefocus=False)
        self.speed.set(4)
        self.speed.pack(side="left")

        chip_box = ttk.LabelFrame(right, text="Solution (click a move to jump to it)", padding=6)
        chip_box.pack(fill="x", pady=(10, 0))
        self.chip_frame = ttk.Frame(chip_box)
        self.chip_frame.pack(anchor="w")
        self.chips: List[tk.Label] = []

        row = ttk.Frame(right)
        row.pack(fill="x", pady=(12, 0))
        self.stuck_btn = ttk.Button(row, text="I'm stuck", style="Big.TButton", command=self.go_stuck,
                                    takefocus=False)
        self.stuck_btn.pack(side="left")
        ttk.Button(row, text="How to read moves", command=self.show_help, takefocus=False).pack(
            side="left", padx=6)
        ttk.Button(row, text="New cube", command=self.new_cube, takefocus=False).pack(side="left")
        ttk.Label(right, wraplength=380, justify="left", foreground="#555555",
                  text="Lost or made a mistake? Press \"I'm stuck\", fix the colors that differ "
                       "from your real cube, and get a fresh solution.").pack(anchor="w", pady=(6, 0))

        hist_box = ttk.LabelFrame(right, text="History", padding=6)
        hist_box.pack(fill="x", pady=(10, 0))
        self.history_list = tk.Listbox(hist_box, height=4, activestyle="none", exportselection=False,
                                       relief="flat", bg=self.bg)
        self.history_list.pack(fill="x")

    def _bind_keys(self) -> None:
        r = self.root
        r.bind("<Left>", lambda _e: self.step_back() if self.mode == "solution" else None)
        r.bind("<Right>", lambda _e: self.step_next() if self.mode == "solution" else None)
        r.bind("<space>", self._space)
        for i, letter in enumerate(PALETTE_ORDER):
            r.bind(str(i + 1), lambda _e, l=letter: self.select_color(l) if self.mode == "editor" else None)
        for seq, fn in (("<Control-z>", self.undo_action), ("<Control-y>", self.redo_action),
                        ("<Command-z>", self.undo_action), ("<Command-y>", self.redo_action)):
            try:
                r.bind(seq, lambda _e, f=fn: f() if self.mode == "editor" else None)
            except tk.TclError:
                pass  # "Command" key only exists on macOS

    # ====================================================================
    # switching screens
    # ====================================================================
    def show_editor(self) -> None:
        self.solution_frame.pack_forget()
        self.editor_frame.pack(fill="both", expand=True)
        self.mode = "editor"
        self.select_color(self.paint_letter)
        self.refresh_editor()

    def show_solution(self) -> None:
        self.editor_frame.pack_forget()
        self.solution_frame.pack(fill="both", expand=True)
        self.mode = "solution"
        self._build_chips()
        self.refresh_solution()

    # ====================================================================
    # editor behaviour
    # ====================================================================
    def select_color(self, letter: str) -> None:
        self.paint_letter = letter
        self.editor_net.paint_color = letter
        for l, sw in self.swatches.items():
            sw.configure(relief="sunken" if l == letter else "raised", bd=4 if l == letter else 2)

    def _toggle_letters(self) -> None:
        show = self.show_letters_var.get()
        self.editor_net.set_show_letters(show)
        self.solution_net.set_show_letters(show)

    def _editor_view_changed(self) -> None:
        if self.editor_view_var.get() == "3d":
            self.editor_net.pack_forget()
            self.editor_3d.set_state(self.state)
            self.editor_3d.pack()
        else:
            self.editor_3d.pack_forget()
            self.editor_net.pack()

    def refresh_editor(self) -> None:
        self.editor_net.set_state(self.state)
        if self.editor_view_var.get() == "3d":
            self.editor_3d.set_state(self.state)
        for letter, lbl in self.counters.items():
            n = self.state.count(letter)
            ok = n == 9
            lbl.configure(text=f"{FACE_COLOR_NAMES[letter]}: {n}/9",
                          fg="#1B7F3B" if ok else "#C00000",
                          font=("Helvetica", 11, "normal" if ok else "bold"))

    def _set_status(self, lines: List[str], tag: str = "info") -> None:
        self.status.configure(state="normal")
        self.status.delete("1.0", "end")
        for i, line in enumerate(lines):
            self.status.insert("end", line + ("\n" if i < len(lines) - 1 else ""), tag)
        self.status.configure(state="disabled")

    # -- painting (one undo step per mouse stroke) -----------------------------
    def _paint_start(self) -> None:
        if self.solving:
            return
        self._stroke_start = self.state
        self.editor_net.bad = set()

    def _paint(self, idx: int) -> None:
        if self.solving or idx in CENTER_INDICES or self.state[idx] == self.paint_letter:
            return
        self.state = self.state[:idx] + self.paint_letter + self.state[idx + 1:]
        self.refresh_editor()

    def _paint_end(self) -> None:
        if self.state != self._stroke_start:
            self._remember(self._stroke_start)
            self._set_status([])

    def _remember(self, previous: str) -> None:
        self.undo.append(previous)
        self.undo = self.undo[-300:]
        self.redo.clear()

    def _replace_state(self, new_state: str) -> None:
        if self.solving or new_state == self.state:
            return
        self._remember(self.state)
        self.state = new_state
        self.editor_net.bad = set()
        self._set_status([])
        self.refresh_editor()

    def clear_cube(self) -> None:
        self._replace_state(cleared_state())

    def fill_solved(self) -> None:
        self._replace_state(SOLVED)

    def random_cube(self) -> None:
        self._replace_state(random_scramble(25)[1])

    def undo_action(self) -> None:
        if self.undo and not self.solving:
            self.redo.append(self.state)
            self.state = self.undo.pop()
            self.editor_net.bad = set()
            self.refresh_editor()

    def redo_action(self) -> None:
        if self.redo and not self.solving:
            self.undo.append(self.state)
            self.state = self.redo.pop()
            self.editor_net.bad = set()
            self.refresh_editor()

    # -- solving ------------------------------------------------------------------
    def on_solve(self) -> None:
        if self.solving:
            return
        result = validate(self.state)
        if not result.ok:
            self.editor_view_var.set("flat")
            self._editor_view_changed()
            self.editor_net.set_bad(result.bad_stickers)
            self._set_status(["Please fix these problems first:"] + [f"\u2022 {e}" for e in result.errors], "error")
            return
        self.editor_net.set_bad(set())
        if self.state == SOLVED:
            self._set_status(["Already solved! Nothing to do. \U0001F389"], "good")
            return
        self.solving = True
        self.solve_btn.configure(state="disabled")
        self._set_status(["Solving...",
                          "(The very first solve can take a few seconds while the solver prepares its tables.)"])
        solver.solve_async(self.state, self.results)
        self.root.after(80, self._poll_solver)

    def _poll_solver(self) -> None:
        try:
            kind, payload = self.results.get_nowait()
        except queue.Empty:
            self.root.after(80, self._poll_solver)
            return
        self.solving = False
        self.solve_btn.configure(state="normal")
        if kind == "error":
            self._set_status([payload], "error")
            return
        moves: List[str] = payload
        n = len(self.history) + 1
        text = f"Attempt {n}: {len(moves)} moves"
        if self.stuck_info:
            text += f"  ({self.stuck_info})"
        self.history.append(text)
        self.history_list.insert("end", text)
        self.history_list.see("end")
        self.solution = moves
        self.start_state = self.state
        self.done = 0
        self._leave_resolve_mode()
        self._set_status([])
        self.show_solution()

    # ====================================================================
    # solution viewer behaviour
    # ====================================================================
    def expected_state(self) -> str:
        """Where the real cube should be now: start state + the moves done so far."""
        return state_after(self.start_state, self.solution, self.done)

    def _build_chips(self) -> None:
        for w in self.chip_frame.winfo_children():
            w.destroy()
        self.chips = []
        for i, move in enumerate(self.solution):
            lbl = tk.Label(self.chip_frame, text=move, width=3, relief="raised", bd=1,
                           font=("Courier", 12, "bold"), cursor="hand2")
            lbl.grid(row=i // 9, column=i % 9, padx=2, pady=2)
            lbl.bind("<Button-1>", lambda _e, k=i: self.jump_to(k))
            self.chips.append(lbl)

    def _next_move(self) -> Optional[str]:
        return self.solution[self.done] if self.done < len(self.solution) else None

    def _update_labels(self) -> None:
        """Texts, buttons and move chips (everything except the cube pictures)."""
        n = len(self.solution)
        if self.done < n:
            move = self.solution[self.done]
            self.step_label.configure(text=f"Next move: {self.done + 1} of {n}")
            self.big_move.configure(text=move)
            self.move_desc.configure(text=describe_move(move))
        else:
            self.step_label.configure(text=f"All {n} moves done!")
            self.big_move.configure(text="Done")
            self.move_desc.configure(
                text="Your cube should now be solved. If yours doesn't match the picture, "
                     "press \"I'm stuck\" and enter what you see.")
        self.back_btn.configure(state="normal" if self.done > 0 else "disabled")
        self.next_btn.configure(state="normal" if self.done < n else "disabled")
        for i, lbl in enumerate(self.chips):
            if i < self.done:
                lbl.configure(bg="#CDE8D3", fg="#555555", relief="sunken")
            elif i == self.done:
                lbl.configure(bg=ACCENT, fg="#FFFFFF", relief="raised")
            else:
                lbl.configure(bg="#EFEFEF", fg="#111111", relief="raised")

    def refresh_solution(self) -> None:
        """Update everything at once, without animation (opening the screen, jumping)."""
        self.view3d.cancel_animation()
        self._update_labels()
        expected = self.expected_state()
        self.view3d.set_state(expected)
        self.view3d.set_next_move(self._next_move())
        self.solution_net.set_state(expected)
        self.solution_net.set_turn(self._next_move())

    def _apply_solution_view(self) -> None:
        if self.sol_view_var.get() == "3d":
            self.solution_net.pack_forget()
            self.view3d.pack()
        else:
            self.view3d.pack_forget()
            self.solution_net.pack()

    def show_next_face(self) -> None:
        """Turn the 3D view so the face that must be turned next is in front."""
        move = self._next_move()
        if move and self.sol_view_var.get() == "3d":
            self.view3d.look_at_face(move[0])

    def _anim_done(self) -> None:
        self.view3d.set_next_move(self._next_move())

    def _animate_step(self, move: str, before: str) -> None:
        """Show one move: the layer turns smoothly in 3D (or the flat net just updates)."""
        after = self.expected_state()
        self.solution_net.set_state(after)
        self.solution_net.set_turn(self._next_move())
        if self.sol_view_var.get() == "3d":
            self.view3d.animate_move(before, move, self._move_ms(move), self._anim_done)
        else:
            self.view3d.set_state(after)
            self.view3d.set_next_move(self._next_move())

    def step_next(self) -> None:
        if self.done >= len(self.solution):
            return
        self.view3d.finish_animation()      # pressing fast? finish the running turn first
        move = self.solution[self.done]
        before = self.expected_state()
        self.done += 1
        self._update_labels()
        self._animate_step(move, before)

    def step_back(self) -> None:
        if self.done <= 0:
            return
        self.view3d.finish_animation()
        move = inverse_move(self.solution[self.done - 1])   # undo = play the reverse move
        before = self.expected_state()
        self.done -= 1
        self._update_labels()
        self._animate_step(move, before)

    def jump_to(self, k: int) -> None:
        self.stop_play()
        self.done = k
        self.refresh_solution()

    def _space(self, _event: tk.Event) -> None:
        if self.mode == "solution":
            self.toggle_play()

    def toggle_play(self) -> None:
        if self.playing:
            self.stop_play()
            return
        if self.done >= len(self.solution):
            self.done = 0
            self.refresh_solution()
        self.playing = True
        self.play_btn.configure(text="Pause")
        self._schedule_tick()

    def stop_play(self) -> None:
        self.playing = False
        if self._play_job is not None:
            self.root.after_cancel(self._play_job)
            self._play_job = None
        self.play_btn.configure(text="Play")

    def _base_ms(self) -> int:
        return int(1300 / max(1, self.speed.get()))  # speed 1 = slow (1.3 s), 10 = fast (0.13 s)

    def _move_ms(self, move: str) -> int:
        return int(self._base_ms() * (1.5 if move.endswith("2") else 1.0))

    def _delay(self) -> int:
        """Time between two auto-play steps: the turn itself plus a short pause."""
        return int(self._base_ms() * 1.6 + 220)

    def _schedule_tick(self) -> None:
        self._play_job = self.root.after(self._delay(), self._tick)

    def _tick(self) -> None:
        self._play_job = None
        if not self.playing:
            return
        self.step_next()
        if self.done >= len(self.solution):
            self.stop_play()
        else:
            self._schedule_tick()

    # -- "I'm stuck" ------------------------------------------------------------------
    def go_stuck(self) -> None:
        """Reopen the editor, pre-filled with where the app expects the cube to be."""
        self.stop_play()
        self.view3d.cancel_animation()
        self.state = self.expected_state()
        self.editor_view_var.set("flat")
        self._editor_view_changed()
        self.undo.clear()
        self.redo.clear()
        self.resolve_mode = True
        self.stuck_info = f"stuck after {self.done} moves"
        if self.done == 0:
            where = "at the very start, before any move of the solution"
        else:
            where = f"right after the first {self.done} move{'s' if self.done != 1 else ''} of the solution"
        self.banner.configure(
            text=f"This is where the app thinks your cube is ({where}).\n"
                 "Change any stickers that don't match your real cube, then press Re-solve.")
        self.banner.pack(fill="x", pady=(8, 0), after=self.right_editor.winfo_children()[0])
        self.solve_btn.configure(text="Re-solve")
        self.cancel_btn.pack(fill="x", pady=(6, 0), after=self.solve_btn)
        self._set_status([])
        self.show_editor()

    def _leave_resolve_mode(self) -> None:
        """Hide the yellow banner / cancel button and restore the normal Solve button."""
        self.resolve_mode = False
        self.stuck_info = ""
        self.banner.pack_forget()
        self.cancel_btn.pack_forget()
        self.solve_btn.configure(text="Solve")

    def cancel_resolve(self) -> None:
        self._leave_resolve_mode()
        self._set_status([])
        self.show_solution()

    def new_cube(self) -> None:
        self.stop_play()
        self.state = cleared_state()
        self.undo.clear()
        self.redo.clear()
        self.history.clear()
        self.history_list.delete(0, "end")
        self.solution = []
        self.done = 0
        self._leave_resolve_mode()
        self._set_status([])
        self.show_editor()

    # -- help window ------------------------------------------------------------------
    def show_help(self) -> None:
        win = tk.Toplevel(self.root)
        win.title("How to read the moves")
        win.resizable(False, False)
        pad = ttk.Frame(win, padding=12)
        pad.pack()
        text = (
            "Each letter is a face of the cube:\n"
            "  U = Up (top)     D = Down (bottom)\n"
            "  F = Front (facing you)     B = Back\n"
            "  R = Right     L = Left\n\n"
            "Hold the cube with GREEN facing you and WHITE on top, and keep it that way.\n\n"
            "A letter on its own means: turn that face a quarter turn CLOCKWISE,\n"
            "as if you were looking straight at that face.\n"
            "   R   -> turn the right face clockwise\n"
            "   R'  -> the apostrophe means counter-clockwise\n"
            "   R2  -> turn it twice (half turn)\n\n"
            "In the 3D view you can drag the cube to look at any side.\n\n"
            "Example: the moves  R  U'  F2  mean\n"
            "   1. right face clockwise\n"
            "   2. top face counter-clockwise\n"
            "   3. front face a half turn"
        )
        ttk.Label(pad, text=text, justify="left", font=("Courier", 11)).pack(anchor="w")
        ttk.Button(pad, text="Close", command=win.destroy).pack(pady=(10, 0))
