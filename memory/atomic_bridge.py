import ctypes
from ctypes import _Pointer


class AtomicBridge:
    def __init__(self) -> None:
        self._dll = ctypes.CDLL(
            "D:\\Programming\\projects\\Cpp\\AtomicBridge\\x64\\Debug\\AtomicBridge.dll",
            use_last_error=True,
        )
        self._dll.AtomicCompareExchange.argtypes = [
            ctypes.POINTER(ctypes.c_long),
            ctypes.c_long,
            ctypes.c_long,
        ]
        self._dll.AtomicExchange.restype = ctypes.c_long
        self._dll.AtomicExchange.argtypes = [
            ctypes.POINTER(ctypes.c_long),
            ctypes.c_long,
        ]
        self._dll.AtomicCompareExchange.restype = ctypes.c_long

    def compare_exchange(self, address: _Pointer, exchange:int, comparand:int):
        return self._dll.AtomicCompareExchange(address, exchange, comparand)

    def exchange(self, address: _Pointer, value: int):
        return self._dll.AtomicExchange(address, value)

atomic = AtomicBridge()
