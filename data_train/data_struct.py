import ctypes


class CursorRuntimeData(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("vx", ctypes.c_double),
        ("vy", ctypes.c_double),
    ]


class SliderRuntimeData(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("dx", ctypes.c_float),
        ("dy", ctypes.c_float),
        ("dist", ctypes.c_float),
        ("velocity", ctypes.c_double),
        ("progress", ctypes.c_double),
        ("dirx", ctypes.c_float),
        ("diry", ctypes.c_float),
    ]


class SpinnerRuntimeData(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("spm", ctypes.c_double),
        ("required_spm", ctypes.c_double),
        ("progress", ctypes.c_double),
        ("remaining", ctypes.c_double),
    ]


class FrameObservation(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("playing_state", ctypes.c_byte),
        ("frame_id", ctypes.c_int64),
        ("current_time", ctypes.c_double),
        ("cursor", CursorRuntimeData),
        ("slider", SliderRuntimeData),
        ("spinner", SpinnerRuntimeData),
    ]


class OsuObjectData(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("is_circle", ctypes.c_byte),
        ("is_slider", ctypes.c_byte),
        ("is_spinner", ctypes.c_byte),
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("dx", ctypes.c_float),
        ("dy", ctypes.c_float),
        ("dist", ctypes.c_float),
        ("time_to_hit", ctypes.c_double),
    ]


class RewardEvent(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("event_id", ctypes.c_int64),
        ("object_type", ctypes.c_int32),
        ("result_type", ctypes.c_int32),
        ("time_offset", ctypes.c_double),
        ("failed", ctypes.c_byte),
    ]


# Size of one frame (590 + 15)
struct_size = (
    ctypes.sizeof(FrameObservation)
    + ctypes.sizeof(OsuObjectData) * 10
    + ctypes.sizeof(RewardEvent) * 10
    + ctypes.sizeof(ctypes.c_byte)  # HitButton
    + 15  # "End of a frame." 15 bytes
)

reward_dict = {
    0: 0,
    1: 1,  # Great
    2: 0.3,  # Good
    3: 0,  # Ok
    4: -0.5,  # Meh
    5: -2,  # Miss
    6: 0.05,  # LargeTickHit
    7: -0.05,  # LargeTickMiss
    8: 0.01,  # SmallBonus
    9: 0.05,  # LargeBonus
    10: 0.05,  # SliderTailHit
}

file_path = "D:\\Programming\\Data\\OsuTrainingData.bin"
