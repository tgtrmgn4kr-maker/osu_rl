import ctypes
import mmap


class test(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
    ("A", ctypes.c_int),
    ("B", ctypes.c_long),
    ("C", ctypes.c_float),
    ]

shmem = mmap.mmap(-1, ctypes.sizeof(test), "test", mmap.ACCESS_WRITE)

test1 = test()

test1.A = 1
test1.B = 2<<10
test1.C = 0.5

shmem[:] = bytes(test1)

print("Write successfully.")

input()