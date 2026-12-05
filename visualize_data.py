"""Interactive visualiser for the osu! training capture.

Run from the project root:
    python -m train.visualize_data

Controls: Space play/pause; Left/Right one frame; Up/Down speed;
Home/End first/last; G jump; Esc/Q quit.
"""

from __future__ import annotations

import ctypes
import tkinter as tk
from tkinter import simpledialog

from data_train.data_reader import DataReader

OSU_WIDTH, OSU_HEIGHT = 512, 384
SCALE, PAD, PANEL_WIDTH = 1.55, 24, 345


class DataVisualiser:
    def __init__(self) -> None:
        self.reader = DataReader()
        self.frame, self.playing, self.frames_per_tick = 0, False, 1
        self.after_id = None
        self.root = tk.Tk()
        self.root.title("osu! training data visualiser")
        self.root.resizable(False, False)
        width = int(OSU_WIDTH * SCALE) + PAD * 3 + PANEL_WIDTH
        height = int(OSU_HEIGHT * SCALE) + PAD * 2
        self.canvas = tk.Canvas(
            self.root, width=width, height=height, bg="#151922", highlightthickness=0
        )
        self.canvas.pack()
        self.root.bind("<space>", self.toggle_play)
        self.root.bind("<Left>", lambda _: self.step(-1))
        self.root.bind("<Right>", lambda _: self.step(1))
        self.root.bind("<Home>", lambda _: self.set_frame(0))
        self.root.bind("<End>", lambda _: self.set_frame(self.reader.struct_num - 1))
        self.root.bind("<Up>", lambda _: self.change_speed(1))
        self.root.bind("<Down>", lambda _: self.change_speed(-1))
        self.root.bind("g", self.jump)
        self.root.bind("G", self.jump)
        self.root.bind("q", lambda _: self.close())
        self.root.bind("<Escape>", lambda _: self.close())
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.draw()

    @staticmethod
    def pos(x: float, y: float) -> tuple[float, float]:
        # Captured coordinates are normalised from [-1, 1] around the
        # playfield centre; convert them back to osu! 512 x 384 space.
        return PAD + (x + 1.0) * OSU_WIDTH * SCALE / 2, PAD + (
            y + 1.0
        ) * OSU_HEIGHT * SCALE / 2

    def set_frame(self, frame: int) -> None:
        self.frame = max(0, min(frame, self.reader.struct_num - 1))
        self.draw()

    def step(self, delta: int) -> None:
        self.playing = False
        self.set_frame(self.frame + delta)

    def toggle_play(self, _: tk.Event | None = None) -> None:
        self.playing = not self.playing
        if self.playing:
            self.animate()
        self.draw()

    def change_speed(self, delta: int) -> None:
        self.frames_per_tick = max(1, min(60, self.frames_per_tick + delta))
        self.draw()

    def jump(self, _: tk.Event) -> None:
        frame = simpledialog.askinteger(
            "Jump to frame",
            f"Frame (0 to {self.reader.struct_num - 1}):",
            parent=self.root,
        )
        if frame is not None:
            self.set_frame(frame)

    def animate(self) -> None:
        if not self.playing:
            return
        if self.frame >= self.reader.struct_num - 1:
            self.playing = False
        else:
            self.frame += self.frames_per_tick
            self.draw()
            self.after_id = self.root.after(16, self.animate)

    def draw_object(self, obj, index: int) -> None:
        x, y = self.pos(obj.x, obj.y)
        time_text = f"{obj.time_to_hit * 1000:.0f} ms"
        if obj.is_spinner:
            self.canvas.create_rectangle(
                PAD,
                PAD,
                PAD + OSU_WIDTH * SCALE,
                PAD + OSU_HEIGHT * SCALE,
                outline="#b06cff",
                width=3,
            )
            self.canvas.create_text(
                x,
                y,
                text=f"SPINNER\n{time_text}",
                fill="#d7bcff",
                font=("Consolas", 10, "bold"),
            )
        elif obj.is_slider:
            # Object dx/dy are distances from the cursor, not a curve endpoint.
            # The active slider ball below supplies the current path position.
            self.canvas.create_oval(
                x - 14,
                y - 14,
                x + 14,
                y + 14,
                fill="#ffb45b",
                outline="#fff0c9",
                width=2,
            )
            self.canvas.create_text(
                x, y, text=f"S{index}", fill="#34220d", font=("Consolas", 10, "bold")
            )
            self.canvas.create_text(
                x, y - 25, text=time_text, fill="#ffd49c", font=("Consolas", 8)
            )
        elif obj.is_circle:
            self.canvas.create_oval(
                x - 22,
                y - 22,
                x + 22,
                y + 22,
                fill="#4c9eff",
                outline="#d6ecff",
                width=2,
            )
            self.canvas.create_text(
                x, y, text=str(index), fill="white", font=("Consolas", 10, "bold")
            )
            self.canvas.create_text(
                x, y - 34, text=time_text, fill="#a9d7ff", font=("Consolas", 8)
            )

    def draw(self) -> None:
        self.reader.bind_frame(self.frame)
        obs, objects, events = (
            self.reader.obs,
            self.reader.data,
            self.reader.reward_event,
        )
        assert obs is not None and objects is not None and events is not None
        self.canvas.delete("all")
        left, top = PAD, PAD
        right, bottom = (
            left + OSU_WIDTH * SCALE,
            top + OSU_WIDTH * 0 + OSU_HEIGHT * SCALE,
        )
        self.canvas.create_rectangle(
            left, top, right, bottom, fill="#202839", outline="#7c8ca9", width=2
        )
        self.canvas.create_line(
            (left + right) / 2, top, (left + right) / 2, bottom, fill="#34415a"
        )
        self.canvas.create_line(
            left, (top + bottom) / 2, right, (top + bottom) / 2, fill="#34415a"
        )
        for index, obj in enumerate(objects, 1):
            self.draw_object(obj, index)

        if obs.slider.progress >= 0:
            ball_x, ball_y = self.pos(obs.slider.x, obs.slider.y)
            radius = 12
            self.canvas.create_oval(
                ball_x - radius,
                ball_y - radius,
                ball_x + radius,
                ball_y + radius,
                fill="#72e06a",
                outline="white",
                width=2,
            )
            self.canvas.create_text(
                ball_x,
                ball_y - 23,
                text=f"BALL {obs.slider.progress:.0%}",
                fill="#b7ffb1",
                font=("Consolas", 8, "bold"),
            )

        cursor_x, cursor_y = self.pos(obs.cursor.x, obs.cursor.y)
        self.canvas.create_oval(
            cursor_x - 9,
            cursor_y - 9,
            cursor_x + 9,
            cursor_y + 9,
            fill="#ff4f86",
            outline="white",
            width=2,
        )
        self.canvas.create_line(
            cursor_x - 16, cursor_y, cursor_x + 16, cursor_y, fill="white"
        )
        self.canvas.create_line(
            cursor_x, cursor_y - 16, cursor_x, cursor_y + 16, fill="white"
        )

        assert self.reader.shmem is not None
        hit = ctypes.c_byte.from_buffer(
            self.reader.shmem, self.reader.hitbutton_start_offset
        ).value
        buttons = ("none", "K2", "K1", "K1 + K2")
        event_lines = [
            f"event {e.event_id}: type={e.object_type}, result={e.result_type}"
            for e in events
            if e.event_id != 0
        ]
        lines = [
            "OSU! TRAINING DATA",
            "",
            f"frame: {self.frame:,} / {self.reader.struct_num - 1:,}",
            f"capture frame_id: {obs.frame_id}",
            f"time: {obs.current_time:.3f} s",
            f"playing state: {obs.playing_state}",
            "",
            f"cursor: ({obs.cursor.x:.2f}, {obs.cursor.y:.2f})",
            f"velocity: ({obs.cursor.vx:.2f}, {obs.cursor.vy:.2f})",
            f"buttons: {buttons[hit] if 0 <= hit < 4 else hit}",
            "",
            f"slider progress: {obs.slider.progress:.3f}",
            f"spinner progress: {obs.spinner.progress:.3f}",
            "",
            "events:",
            *(event_lines or ["  (none)"]),
            "",
            "Space: play/pause",
            "Left/Right: one frame",
            "Up/Down: speed",
            "G: jump",
            "Home/End: bounds",
            f"speed: {self.frames_per_tick} frame(s)/tick",
        ]
        self.canvas.create_text(
            right + PAD,
            top,
            anchor="nw",
            text="\n".join(lines),
            fill="#e5edf9",
            font=("Consolas", 10),
            width=PANEL_WIDTH,
        )

    def close(self) -> None:
        self.playing = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
        self.reader.close()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    DataVisualiser().run()
