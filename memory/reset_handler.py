import ctypes
import mmap
import time

from container.state_container import EpisodeEndReason, State


class RequestStruct(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        # When a new game is started, C# increment this variable by one
        ("episode_id", ctypes.c_int),

        ("state", ctypes.c_byte),
        ("end_reason", ctypes.c_byte),

        # Python increment this variable by one
        ("restart_request_id", ctypes.c_int),

        # After received of the increment the restart_request_id, C# increment this variable by one and restart the game
        ("restart_ack_id",ctypes.c_int),

        # To verify if the first episode has started after the shared memory is created
        ("null_space",ctypes.c_byte),
    ]


class ResetHandler:
    def __init__(self) -> None:
        try:
            self.shmem = mmap.mmap(
                -1,
                ctypes.sizeof(RequestStruct),
                tagname="osu_status",
                access=mmap.ACCESS_WRITE,
            )
        except FileNotFoundError:
            time.sleep(0.001)
            print("NotFound")
            raise

        self.current_state = RequestStruct.from_buffer(self.shmem)

    @property
    def null_space(self) -> int:
        assert self.current_state is not None
        return self.current_state.null_space

    @property
    def episode_id(self) -> int:
        assert self.current_state is not None
        return self.current_state.episode_id

    @property
    def done(self) -> bool:
        assert self.current_state is not None
        return (
            self.current_state.state == State.FAILED
            or self.current_state.state == State.PASSED
        ) and self.current_state.end_reason != EpisodeEndReason.NONE

    @property
    def first_episode_start(self) -> bool:
        assert self.current_state is not None
        #print(f"Current null_space: {self.current_state.null_space}")
        return self.current_state.null_space == 1

    @property
    def resetting(self) -> bool:
        assert self.current_state is not None
        return self.current_state.state == State.RESETTING

    @property
    def reset_completed(self) -> bool:
        assert self.current_state is not None
        return (
            self.current_state.episode_id
            == self.current_state.restart_ack_id
            == self.current_state.restart_request_id
        )

    def send_reset_request(self, is_break: bool) -> None:
        assert self.current_state is not None
        assert self.current_state.restart_request_id <= self.current_state.episode_id
        assert self.current_state.end_reason != EpisodeEndReason.NONE or not is_break
        assert (
            self.current_state.restart_request_id == self.current_state.restart_ack_id
        ), "Invalid Status"

        self.current_state.restart_request_id += 1

    def close(self) -> None:
        if hasattr(self, "current_state") and self.current_state is not None:
            del self.current_state
            self.current_state = None

        if hasattr(self, "shmem") and self.shmem is not None:
            if not self.shmem.closed:
                self.shmem.close()
            del self.shmem
