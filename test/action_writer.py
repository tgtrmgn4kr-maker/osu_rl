import ctypes
import mmap

import torch


class Action(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("CursorX", ctypes.c_float),
        ("CursorY", ctypes.c_float),
        ("K1", ctypes.c_byte),
        ("K2", ctypes.c_byte),
    ]


struct_size = ctypes.sizeof(Action)


class OsuWriter:
    def __init__(self) -> None:
        self.shmem = mmap.mmap(
            -1, struct_size, tagname="osu_action", access=mmap.ACCESS_WRITE
        )
        self.action = Action()

    def write(self,action: torch.Tensor) -> None:

        arr = action.detach().cpu().numpy()
        self.action.CursorX = arr[0]
        self.action.CursorY = arr[1]
        self.action.K1 = 1 if arr[2] == 1.0 else 0
        self.action.K2 = 1 if arr[3] == 1.0 else 0

        if self.shmem is not None:
            self.shmem[:] = bytes(self.action)

    def close(self):
        if self.shmem is not None:
            self.shmem.close()
            self.shmem = None
