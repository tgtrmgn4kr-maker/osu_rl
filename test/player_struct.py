import ctypes


class CursorRuntimeData(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("X", ctypes.c_float),
        ("Y", ctypes.c_float),
        ("VelocityX", ctypes.c_double),
        ("VelocityY", ctypes.c_double),
    ]


class SliderRuntimeData(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("ObjectID", ctypes.c_longlong),
        ("X", ctypes.c_float),
        ("Y", ctypes.c_float),
        ("DistanceToCursorX", ctypes.c_float),
        ("DistanceToCursorY", ctypes.c_float),
        ("ScalarDistance", ctypes.c_float),
        ("Velocity", ctypes.c_double),
        ("Progress", ctypes.c_double),
        ("DirectionX", ctypes.c_float),
        ("DirectionY", ctypes.c_float),
    ]


class SpinnerRuntimeData(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("SpinsPerMinute", ctypes.c_double),
        ("RequiredSPM", ctypes.c_double),
        ("Progress", ctypes.c_double),
        ("RemainingTime", ctypes.c_double),
    ]


class SharedObservation(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("PlayingState", ctypes.c_byte),
        ("FrameID", ctypes.c_longlong),
        ("CurrentTime", ctypes.c_double),
        ("CursorRuntimeData", CursorRuntimeData),
        ("SliderRuntimeData", SliderRuntimeData),
        ("SpinnerRuntimeData", SpinnerRuntimeData),
    ]


class OsuObjectData(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("ObjectID", ctypes.c_longlong),
        ("IsCircle", ctypes.c_byte),
        ("IsSlider", ctypes.c_byte),
        ("IsSpinner", ctypes.c_byte),
        ("X", ctypes.c_float),
        ("Y", ctypes.c_float),
        ("DistanceToCursorX", ctypes.c_float),
        ("DistanceToCursorY", ctypes.c_float),
        ("ScalarDistance", ctypes.c_float),
        ("TimeToHit", ctypes.c_double),
    ]


class RewardEvent(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("EventID", ctypes.c_longlong),
        ("ObjectID", ctypes.c_longlong),
        ("ObjectType", ctypes.c_int),
        ("ResultType", ctypes.c_int),
        ("TimeOffset", ctypes.c_double),
        ("Failed", ctypes.c_bool),
    ]


struct_size = (
    ctypes.sizeof(SharedObservation)
    + ctypes.sizeof(OsuObjectData) * 10
    + ctypes.sizeof(RewardEvent) * 10
    + ctypes.sizeof(ctypes.c_byte)  # HitButton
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
