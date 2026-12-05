# sym:get_flattened_data
import numpy as np

from data_train.data_reader import DataReader

FIELD_NAMES = [
    "cursor.x",
    "cursor.y",
    "cursor.vx",
    "cursor.vy",
    "slider.x",
    "slider.y",
    "slider.dx",
    "slider.dy",
    "slider.dist",
    "slider.velocity",
    "slider.progress",
    "slider.dirx",
    "slider.diry",
    "spinner.spm",
    "spinner.required_spm",
    "spinner.progress",
    "spinner.remaining",
]

for i in range(10):
    FIELD_NAMES.extend(
        [
            f"obj[{i}].is_circle",
            f"obj[{i}].is_slider",
            f"obj[{i}].is_spinner",
            f"obj[{i}].x",
            f"obj[{i}].y",
            f"obj[{i}].dx",
            f"obj[{i}].dy",
            f"obj[{i}].dist",
            f"obj[{i}].time_to_hit",
        ]
    )

for i in range(10):
    FIELD_NAMES.extend(
        [
            f"reward[{i}].event_id",
            f"reward[{i}].object_type",
            f"reward[{i}].result_type",
            f"reward[{i}].time_offset",
            f"reward[{i}].failed",
            f"reward[{i}].reward",
        ]
    )

FIELD_NAMES.extend(["hitbutton.0", "hitbutton.1"])


def get_field_name(index: int) -> str:
    return FIELD_NAMES[index] if index < len(FIELD_NAMES) else f"index_{index}"


def main(max_frames: int = 200000):
    reader = DataReader()

    tth_h = -float("inf")
    tth_l = float("inf")

    vx_h = -float("inf")
    vx_l = float("inf")

    vy_h = -float("inf")
    vy_l = float("inf")

    try:
        for frame in range(max_frames):
            arr = reader.get_flattened_data(frame)
            if arr is None:
                print(f"frame {frame}: data is None")
                continue

            tth_h = max(tth_h, arr[21])
            tth_l = min(tth_l, arr[21])
            vx_h = max(vx_h, arr[2])
            vx_l = min(vx_l, arr[2])
            vy_h = max(vy_h, arr[3])
            vy_l = min(vy_l, arr[3])

            if not np.isfinite(arr).all():
                inf_mask = np.isinf(arr)
                if inf_mask.any():
                    indices = np.where(inf_mask)[0]
                    for idx in indices:
                        value = arr[idx]
                        name = get_field_name(idx)
                        print(f"frame {frame}: {name} = {value}")
                nan_mask = np.isnan(arr)
                if nan_mask.any():
                    indices = np.where(nan_mask)[0]
                    for idx in indices:
                        name = get_field_name(idx)
                        print(f"frame {frame}: {name} = nan")

        print(f"Time To Hit Max: {tth_h}")
        print(f"Time To Hit Min: {tth_l}")
        print(f"Velocity X Max: {vx_h}")
        print(f"Velocity X Min: {vx_l}")
        print(f"Velocity Y Max: {vy_h}")
        print(f"Velocity Y Min: {vy_l}")
        print()
    except EOFError:
        reader.close()

    finally:
        reader.close()


def print_all_elements_min_max(max_frames: int = 200000):
    """Iterate frames from DataReader and print per-element min/max with labels.

    Non-finite values (NaN/inf) are ignored; if an element has no finite
    observations the function reports that there are no finite values.
    """
    reader = DataReader()
    min_arr = None
    max_arr = None
    seen_finite = None

    try:
        for frame in range(max_frames):
            arr = reader.get_flattened_data(frame)
            if arr is None:
                continue

            arr = np.asarray(arr, dtype=float)
            finite_mask = np.isfinite(arr)

            if min_arr is None:
                n = arr.shape[0]
                min_arr = np.full(n, np.inf, dtype=float)
                max_arr = np.full(n, -np.inf, dtype=float)
                seen_finite = np.zeros(n, dtype=bool)

            # Update mins/maxs only where values are finite
            min_arr = np.where(finite_mask, np.minimum(min_arr, arr), min_arr)
            max_arr = np.where(finite_mask, np.maximum(max_arr, arr), max_arr)  # type: ignore
            seen_finite = seen_finite | finite_mask

        if min_arr is None:
            print("No frames with data found.")
            return

        assert seen_finite is not None
        assert max_arr is not None
        for idx in range(min_arr.shape[0]):
            name = get_field_name(idx)
            if not seen_finite[idx]:
                print(f"{name}: no finite values")
            else:
                print(f"{name}:\tmin={min_arr[idx]:.2f},\tmax={max_arr[idx]:.2f}")

    except EOFError:
        reader.close()
    finally:
        reader.close()


if __name__ == "__main__":
    print_all_elements_min_max()
