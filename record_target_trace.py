"""Passively record osu! observations and target-tracker state.

Run from the project root with:
    python record_target_trace.py

Start this while osu! and its shared-memory bridge are running. Press Ctrl+C
to finish; captured frames are saved to analyse/target_trace.bin.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

from container.state_container import PlayingState
from OsuEnv import Osu_Env
from target_trace_format import PLAYER_DATA_SIZE, RECORD_METADATA, write_header

OUTPUT_PATH = Path(__file__).resolve().parent / "analyse" / "target_trace.bin"
POLL_INTERVAL = 0.002


def main() -> None:
    env = Osu_Env()
    frame_count = 0
    episode = 0

    try:
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT_PATH.open("wb") as trace_file:
            write_header(trace_file)
            print(f"Recording to {OUTPUT_PATH}. Press Ctrl+C to stop.")

            while True:
                # env.reset()
                episode += 1
                print(f"Waiting for episode {episode} to start...")
                recording_episode = False
                last_saved_frame_id: int | None = None

                while True:
                    env.reader.read()
                    reader = env.reader
                    frame_id = reader.last_frame_id

                    if reader.obs is None:
                        raise RuntimeError("Reader has no current observation.")

                    if True: # reader.obs.PlayingState != PlayingState.NOTPLAYING:
                        recording_episode = True
                        if frame_id is not None and frame_id != last_saved_frame_id:
                            if reader.data is None or reader.rewards is None:
                                raise RuntimeError(
                                    "Reader has no current player-data frame."
                                )
                            target = reader.target_tracker.focusing_target_id
                            target_object_id = (
                                target.object_id if target is not None else -1
                            )
                            target_type = (
                                int(target.object_type) if target is not None else -1
                            )
                            last_distance = reader.target_tracker.last_distance
                            if last_distance is None:
                                last_distance = math.nan

                            player_data = (
                                bytes(reader.obs)
                                + bytes(reader.data)
                                + bytes(reader.rewards)
                            )
                            if len(player_data) != PLAYER_DATA_SIZE:
                                raise RuntimeError(
                                    "Unexpected player-data size while recording."
                                )
                            trace_file.write(
                                RECORD_METADATA.pack(
                                    frame_id,
                                    episode,
                                    target_object_id,
                                    target_type,
                                    last_distance,
                                )
                            )
                            trace_file.write(player_data)
                            frame_count += 1
                            last_saved_frame_id = frame_id

                    if recording_episode and env.reset_handler.done:
                        print(
                            f"Episode {episode} ended; "
                            f"{frame_count:,} frames saved."
                        )
                        break

                    time.sleep(POLL_INTERVAL)
    except KeyboardInterrupt:
        print(f"\nStopped. Saved {frame_count:,} frames to {OUTPUT_PATH}.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
