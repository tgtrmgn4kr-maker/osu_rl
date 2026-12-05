import ctypes
import mmap
import os
from typing import Any

import numpy as np

if __name__ != "__main__":
    from .data_struct import (
        FrameObservation,
        OsuObjectData,
        RewardEvent,
        file_path,
        reward_dict,
        struct_size,
    )

else:
    from data_struct import (
        FrameObservation,
        OsuObjectData,
        RewardEvent,
        file_path,
        reward_dict,
        struct_size,
    )


class InvalidFileException(Exception):
    def __init__(self, *args: object) -> None:
        super().__init__(*args)


MAPPING: tuple[list[float], ...] = (
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
)


class DataReader:
    def __init__(self):

        self.file_descriptor = None
        self.shmem = None

        try:
            # 開啟檔案與建立映射
            self.file_descriptor = os.open(file_path, os.O_RDONLY)
            self.file_size = os.path.getsize(file_path)
            self.shmem = mmap.mmap(
                self.file_descriptor, self.file_size, access=mmap.ACCESS_COPY
            )
            self.struct_num = self.file_size // struct_size
        except FileNotFoundError:
            print(f"錯誤：找不到檔案 {file_path}")
            raise

        # 定義陣列型別
        self.data_array = OsuObjectData * 10
        self.reward_array = RewardEvent * 10

        self.obs = None
        self.data = None
        self.reward_event = None

        # 綁定初始 frame
        self.bind_frame()

    def bind_frame(self, frame: int = 0) -> None:
        frame = max(0, frame)
        self.obs_offset = frame * struct_size
        self.data_start_offset = self.obs_offset + ctypes.sizeof(FrameObservation)
        self.reward_start_offset = (
            self.data_start_offset + ctypes.sizeof(OsuObjectData) * 10
        )
        self.hitbutton_start_offset = (
            self.reward_start_offset + ctypes.sizeof(RewardEvent) * 10
        )

        if self.hitbutton_start_offset + ctypes.sizeof(ctypes.c_byte) > self.file_size:
            self.obs = None
            self.data = None
            self.reward_event = None
            return

        assert self.shmem is not None

        self.obs = FrameObservation.from_buffer(self.shmem, self.obs_offset)
        self.data = self.data_array.from_buffer(self.shmem, self.data_start_offset)
        self.reward_event = self.reward_array.from_buffer(
            self.shmem, self.reward_start_offset
        )

    def get_flattened_data(
        self, frame: int = 0
    ) -> np.ndarray[Any, np.dtype[np.float32]]:
        """Flatten the current frame data into a numpy array."""
        self.bind_frame(frame)

        if frame == 0 and (
            self.obs is None or self.data is None or self.reward_event is None
        ):
            raise InvalidFileException("There is no valid data.")

        if self.obs is None or self.data is None or self.reward_event is None:
            self.get_flattened_data()

        assert self.obs is not None
        assert self.data is not None
        assert self.reward_event is not None
        assert self.shmem is not None

        # 17
        flattened = [
            float(self.obs.frame_id),
            float(self.obs.cursor.x),
            float(self.obs.cursor.y),
            float(self.obs.cursor.vx),
            float(self.obs.cursor.vy),
            float(self.obs.slider.x),
            float(self.obs.slider.y),
            float(self.obs.slider.dx),
            float(self.obs.slider.dy),
            float(self.obs.slider.dist),
            float(self.obs.slider.velocity),
            float(self.obs.slider.progress),
            float(self.obs.slider.dirx),
            float(self.obs.slider.diry),
            float(self.obs.spinner.spm),
            float(self.obs.spinner.required_spm),
            float(self.obs.spinner.progress),
            float(self.obs.spinner.remaining),
        ]

        # 90
        for obj in self.data:
            flattened.extend(
                [
                    float(obj.is_circle),
                    float(obj.is_slider),
                    float(obj.is_spinner),
                    float(obj.x),
                    float(obj.y),
                    float(obj.dx),
                    float(obj.dy),
                    float(obj.dist),
                    float(obj.time_to_hit),
                ]
            )

        for event in self.reward_event:
            flattened.extend(
                [
                    float(event.event_id),
                    float(event.object_type),
                    float(event.result_type),
                    float(event.time_offset),
                    float(event.failed),
                    float(reward_dict.get(event.result_type, 0.0)),
                ]
            )

        hit_button = ctypes.c_byte.from_buffer(
            self.shmem, self.hitbutton_start_offset
        ).value

        # The two buttons
        flattened.extend(MAPPING[hit_button])

        arr = np.asarray(flattened, dtype=np.float32)
        arr[np.isinf(arr)] = 0.0
        arr[np.isnan(arr)] = 0.0
        return arr

    def close(self):
        # 依照正確順序關閉資源
        self.obs = None
        self.data = None
        self.reward_event = None
        if self.shmem:
            self.shmem.close()
        if self.file_descriptor:
            os.close(self.file_descriptor)


if __name__ == "__main__":
    data_reader = DataReader()
    print(data_reader.get_flattened_data(0))
