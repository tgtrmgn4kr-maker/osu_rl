import time

from memory.obs_reader import OsuReader

reader = OsuReader()

while True:
    try:
        r = reader.try_read()
        if r != 0:
            print(r)

        #print(f"X: {x:.4f}, Y: {y:.4f}, P: {p:.4f}, SR: {sx:.4f}, SY: {sy:.4f}")
        time.sleep(0.001)
    except KeyboardInterrupt:
        reader.close()
        break
