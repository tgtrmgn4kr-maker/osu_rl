import ctypes
import mmap
import os
import time
from ctypes import wintypes

# ==========================================
# 1. Windows API 常數與函式定義
# ==========================================
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

INFINITE = 0xFFFFFFFF
WAIT_OBJECT_0 = 0x00000000
WAIT_ABANDONED = 0x00000080  # 前一個持有鎖的行程異常崩潰時會收到此狀態
WAIT_TIMEOUT = 0x00000102

kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
kernel32.CreateMutexW.restype = wintypes.HANDLE

kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
kernel32.WaitForSingleObject.restype = wintypes.DWORD

kernel32.ReleaseMutex.argtypes = [wintypes.HANDLE]
kernel32.ReleaseMutex.restype = wintypes.BOOL

kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL


# ==========================================
# 2. 封裝 Windows Named Mutex
# ==========================================
class WinNamedMutex:
    def __init__(self, name: str):
        # 加上 "Local\\" 前綴確保在當前使用者 Session 內跨行程可見
        self.name = f"Local\\{name}"
        self.handle = kernel32.CreateMutexW(None, False, self.name)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())

    def acquire(self, timeout_ms: int = INFINITE) -> bool:
        res = kernel32.WaitForSingleObject(self.handle, timeout_ms)
        if res == WAIT_OBJECT_0:
            return True
        elif res == WAIT_ABANDONED:
            # 警告：前一個行程未正常釋放鎖就崩潰了，但當前行程已成功取得鎖
            # 在此處應檢查共用記憶體的資料完整性
            print("[警告] 偵測到 WAIT_ABANDONED，前一個行程可能異常終止。")
            return True
        elif res == WAIT_TIMEOUT:
            return False
        else:
            raise ctypes.WinError(ctypes.get_last_error())

    def release(self):
        if not kernel32.ReleaseMutex(self.handle):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if self.handle:
            kernel32.CloseHandle(self.handle)
            self.handle = None

    # 支援 with 語法糖
    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()


# ==========================================
# 3. 測試跨行程 MMAP 讀寫
# ==========================================
def main():
    SHM_NAME = "MySharedMemoryDemo"
    MUTEX_NAME = "MySharedMemoryMutex"
    SHM_SIZE = 1024  # 1 KB

    mutex = WinNamedMutex(MUTEX_NAME)
    # Windows 下，tagname 相同即指向同一塊系統分頁檔支援的共用記憶體
    shm = mmap.mmap(-1, SHM_SIZE, tagname=SHM_NAME, access=mmap.ACCESS_WRITE)

    pid = os.getpid()
    print(f"[PID {pid}] 已連線至共用記憶體，準備開始寫入...")

    try:
        for i in range(5):
            # 使用 with 區塊確保即使發生例外也會釋放 Mutex
            with mutex:
                # 1. 讀取目前數值 (前 4 bytes 存一個整數)
                shm.seek(0)
                raw_bytes = shm.read(4)
                current_val = int.from_bytes(raw_bytes, byteorder="little")

                # 2. 模擬耗時處理 (若無 Mutex，這裡一定會發生 Race Condition)
                new_val = current_val + 1
                time.sleep(0.5)

                # 3. 寫回新數值
                shm.seek(0)
                shm.write(new_val.to_bytes(4, byteorder="little"))
                shm.flush()

                print(f"[PID {pid}] 讀取: {current_val} -> 寫入: {new_val}")

            # 稍微讓出 CPU 給另一個行程搶鎖
            time.sleep(0.1)

    finally:
        shm.close()
        mutex.close()
        print(f"[PID {pid}] 資源已釋放，結束執行。")


if __name__ == "__main__":
    main()
