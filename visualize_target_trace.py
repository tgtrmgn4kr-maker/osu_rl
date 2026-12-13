"""Browse frames saved by analyse.record_target_trace."""

from __future__ import annotations

import argparse
import ctypes
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from container.state_container import PlayingState
from memory.player_struct import OsuObjectData, RewardEvent, SharedObservation
from memory.target_tracker import ObjectType
from target_trace_format import HEADER, RECORD_SIZE, read_header, read_record_at

TRACE_PATH = Path(__file__).resolve().parent / "analyse" / "target_trace.bin"
OBJECT_ARRAY = OsuObjectData * 10
REWARD_ARRAY = RewardEvent * 10
FIELD_LEFT, FIELD_TOP = 24, 24
FIELD_WIDTH, FIELD_HEIGHT = 700, 525
CANVAS_WIDTH, CANVAS_HEIGHT = 1120, 575


class TargetTraceVisualiser:
    def __init__(self, path: Path) -> None:
        self.path = path
        with path.open("rb") as trace_file:
            read_header(trace_file)
            data_size = path.stat().st_size - HEADER.size
            if data_size < 0 or data_size % RECORD_SIZE:
                raise ValueError("Trace file ends with an incomplete frame record.")
            self.frame_count = data_size // RECORD_SIZE
            if self.frame_count == 0:
                raise ValueError(f"No frame records found in {path}.")
        self.trace_file = path.open("rb")
        read_header(self.trace_file)

        self.frame = 0
        self.playing = False
        self.after_id: str | None = None

        self.root = tk.Tk()
        self.root.title("osu! target trace visualiser")
        self.root.resizable(False, False)
        self.canvas = tk.Canvas(
            self.root,
            width=CANVAS_WIDTH,
            height=CANVAS_HEIGHT,
            bg="#151922",
            highlightthickness=0,
        )
        self.canvas.pack()

        controls = ttk.Frame(self.root, padding=(12, 4))
        controls.pack(fill="x")
        ttk.Button(controls, text="Previous", command=lambda: self.step(-1)).pack(
            side="left"
        )
        self.play_button = ttk.Button(
            controls, text="Play", command=self.toggle_play
        )
        self.play_button.pack(side="left", padx=6)
        ttk.Button(controls, text="Next", command=lambda: self.step(1)).pack(
            side="left"
        )
        self.scale = tk.Scale(
            controls,
            from_=0,
            to=self.frame_count - 1,
            orient="horizontal",
            showvalue=True,
            length=850,
            command=self.set_frame,
        )
        self.scale.pack(side="left", padx=12)

        self.root.bind("<Left>", lambda _: self.step(-1))
        self.root.bind("<Right>", lambda _: self.step(1))
        self.root.bind("<Home>", lambda _: self.set_frame(0))
        self.root.bind("<End>", lambda _: self.set_frame(self.frame_count - 1))
        self.root.bind("<space>", lambda _: self.toggle_play())
        self.root.bind("<Escape>", lambda _: self.close())
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.draw()

    def pos(self, x: float, y: float) -> tuple[float, float]:
        return (
            FIELD_LEFT + (x + 1.0) * FIELD_WIDTH / 2,
            FIELD_TOP + (y + 1.0) * FIELD_HEIGHT / 2,
        )

    def set_frame(self, frame: int | str) -> None:
        self.frame = max(0, min(int(frame), self.frame_count - 1))
        if int(float(self.scale.get())) != self.frame:
            self.scale.set(self.frame)
        self.draw()

    def step(self, delta: int) -> None:
        self.playing = False
        self.play_button.configure(text="Play")
        self.set_frame(self.frame + delta)

    def toggle_play(self) -> None:
        self.playing = not self.playing
        self.play_button.configure(text="Pause" if self.playing else "Play")
        if self.playing:
            self.animate()

    def animate(self) -> None:
        if not self.playing:
            return
        if self.frame >= self.frame_count - 1:
            self.playing = False
            self.play_button.configure(text="Play")
            return
        self.set_frame(self.frame + 1)
        self.after_id = self.root.after(30, self.animate)

    def draw_object(self, obj: OsuObjectData, index: int, focus_id: int) -> None:
        x, y = self.pos(obj.X, obj.Y)
        is_focus = obj.ObjectID == focus_id
        color = "#ff5577" if is_focus else "#ffb45b" if obj.IsSlider else "#4c9eff"
        radius = 23 if obj.IsCircle else 16
        if obj.IsSpinner:
            self.canvas.create_rectangle(
                FIELD_LEFT,
                FIELD_TOP,
                FIELD_LEFT + FIELD_WIDTH,
                FIELD_TOP + FIELD_HEIGHT,
                outline="#b06cff",
                width=2,
            )
            label = f"SPINNER {obj.ObjectID}"
        else:
            self.canvas.create_oval(
                x - radius,
                y - radius,
                x + radius,
                y + radius,
                fill=color,
                outline="white" if is_focus else "#d6ecff",
                width=3 if is_focus else 1,
            )
            label = str(index)
        self.canvas.create_text(
            x, y, text=label, fill="white", font=("Consolas", 9, "bold")
        )
        self.canvas.create_text(
            x,
            y - radius - 12,
            text=f"{obj.TimeToHit * 1000:.0f} ms",
            fill="#d7e5f7",
            font=("Consolas", 8),
        )

    def draw(self) -> None:
        record = read_record_at(self.trace_file, self.frame)
        player_data = record.player_data
        obs = SharedObservation.from_buffer_copy(player_data)
        objects_offset = ctypes.sizeof(SharedObservation)
        objects = OBJECT_ARRAY.from_buffer_copy(player_data, objects_offset)
        rewards_offset = objects_offset + ctypes.sizeof(OsuObjectData) * 10
        rewards = REWARD_ARRAY.from_buffer_copy(player_data, rewards_offset)

        self.canvas.delete("all")
        left, top = FIELD_LEFT, FIELD_TOP
        right, bottom = left + FIELD_WIDTH, top + FIELD_HEIGHT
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
            if obj.IsCircle or obj.IsSlider or obj.IsSpinner:
                self.draw_object(obj, index, record.target_object_id)

        slider = obs.SliderRuntimeData
        if slider.Progress >= 0:
            ball_x, ball_y = self.pos(slider.X, slider.Y)
            self.canvas.create_oval(
                ball_x - 12,
                ball_y - 12,
                ball_x + 12,
                ball_y + 12,
                fill="#72e06a",
                outline="white",
                width=2,
            )
            self.canvas.create_text(
                ball_x,
                ball_y - 22,
                text=f"BALL {slider.Progress:.0%}",
                fill="#b7ffb1",
                font=("Consolas", 8, "bold"),
            )

        cursor = obs.CursorRuntimeData
        cursor_x, cursor_y = self.pos(cursor.X, cursor.Y)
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

        target_type = ObjectType._value2member_map_.get(record.target_type)
        try:
            playing_state = PlayingState(obs.PlayingState).name
        except ValueError:
            playing_state = f"Unknown ({obs.PlayingState})"
        event_lines = [
            f"  id={event.ObjectID} type={event.ObjectType} result={event.ResultType}"
            for event in rewards
            if event.EventID != 0
        ]
        lines = [
            f"episode: {record.episode}",
            f"sample: {self.frame:,} / {self.frame_count - 1:,}",
            f"source frame: {record.frame_id}",
            f"time: {obs.CurrentTime:.3f} s   state: {playing_state}",
            "",
            f"focused target: {record.target_object_id}",
            f"target type: {target_type.name if target_type else 'NONE'}",
            f"last_distance: {record.last_distance:.3f}",
            "",
            f"cursor: ({cursor.X:.3f}, {cursor.Y:.3f})",
            f"cursor velocity: ({cursor.VelocityX:.3f}, {cursor.VelocityY:.3f})",
            "",
            f"slider position: ({slider.X:.3f}, {slider.Y:.3f})",
            f"slider distance: {slider.ScalarDistance:.3f}",
            f"slider progress: {slider.Progress:.3f}",
            "",
            f"spinner progress: {obs.SpinnerRuntimeData.Progress:.3f}",
            "",
            "reward events:",
            *(event_lines or ["  (none)"]),
            "",
            "Left/Right: frame   Space: play/pause   Esc: quit",
        ]
        self.canvas.create_text(
            right + 26,
            top,
            anchor="nw",
            text="\n".join(lines),
            fill="#e5edf9",
            font=("Consolas", 10),
            width=CANVAS_WIDTH - right - 45,
        )

    def close(self) -> None:
        self.playing = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
        self.trace_file.close()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        default=TRACE_PATH,
        help=f"trace file (default: {TRACE_PATH})",
    )
    args = parser.parse_args()
    TargetTraceVisualiser(args.file).run()


if __name__ == "__main__":
    main()
