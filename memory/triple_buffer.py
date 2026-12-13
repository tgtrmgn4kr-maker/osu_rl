import ctypes
import mmap
import struct

from .atomic_bridge import atomic

FREE = 0
WRITING = 1
READY = 2
READING = 3

SLOT_COUNT = 3
HEADER_SIZE = 16


class TripleBuffer:
    def __init__(self, name: str, payload_size: int):

        self.payload_size = payload_size
        self.slot_size = (HEADER_SIZE + payload_size + 7) & ~7
        self.total_size = SLOT_COUNT * self.slot_size

        # Open Windows named shared memory
        self.mm = mmap.mmap(-1, self.total_size, tagname=name, access=mmap.ACCESS_WRITE)
        self.mv = memoryview(self.mm)

        # Get actual memory address
        self._buffer = ctypes.c_char.from_buffer(self.mm)
        self.base = ctypes.addressof(self._buffer)


    def slot_offset(self, index:int):
        return index * self.slot_size

    def state_ptr(self, index):
        address = self.base + self.slot_offset(index)
        return ctypes.cast(address, ctypes.POINTER(ctypes.c_long))

    def atomic_read(self, index):
        # CompareExchange(x, 0, 0) = atomic read
        return atomic.compare_exchange(self.state_ptr(index), 0, 0)

    # ---------------------------
    # Producer
    # ---------------------------

    def publish(self, payload: bytes, frame_id: int):

        if len(payload) != self.payload_size:
            raise ValueError("Invalid payload size")

        slot = -1

        # Acquire FREE slot
        for i in range(SLOT_COUNT):
            old = atomic.compare_exchange(self.state_ptr(i), WRITING, FREE)

            if old == FREE:
                slot = i
                break

        if slot == -1:
            return False

        offset = self.slot_offset(slot)

        try:
            # FrameID
            struct.pack_into("<q", self.mm, offset + 8, frame_id)

            # Payload
            self.mm[offset + HEADER_SIZE : offset + HEADER_SIZE + self.payload_size] = (
                payload
            )

            # Publish
            atomic.exchange(self.state_ptr(slot), READY)

            return True

        except:
            atomic.exchange(self.state_ptr(slot), FREE)
            raise

    # ---------------------------
    # Consumer
    # ---------------------------

    def read_latest(self):

        latest_slot = -1
        latest_frame = -1

        # Find newest READY slot
        for i in range(SLOT_COUNT):
            if self.atomic_read(i) != READY:
                continue

            offset = self.slot_offset(i)

            frame_id = struct.unpack_from("<q", self.mm, offset + 8)[0]

            if frame_id > latest_frame:
                latest_frame = frame_id
                latest_slot = i

        if latest_slot == -1:
            return -1, self.mv

        # Acquire reading ownership
        old = atomic.compare_exchange(self.state_ptr(latest_slot), READING, READY)

        if old != READY:
            return -1, self.mv

        offset = self.slot_offset(latest_slot)

        try:
            frame_id = struct.unpack_from("<q", self.mm, offset + 8)[0]

            start = offset + HEADER_SIZE
            end = start + self.payload_size

            payload = self.mv[start:end]

        finally:
            atomic.exchange(self.state_ptr(latest_slot), FREE)

        # Discard older pending frames
        for i in range(SLOT_COUNT):
            if i == latest_slot:
                continue

            if self.atomic_read(i) != READY:
                continue

            offset = self.slot_offset(i)

            old_id = struct.unpack_from("<q", self.mm, offset + 8)[0]

            if old_id <= frame_id:
                atomic.compare_exchange(self.state_ptr(i), FREE, READY)

        return frame_id, payload

    def close(self):
        self.mv.release()
        self._buffer = None
        self.mm.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
