"""Start the Rubik's Cube solver:  python main.py"""
import tkinter as tk

from gui import CubeSolverApp


def main() -> None:
    root = tk.Tk()
    CubeSolverApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
