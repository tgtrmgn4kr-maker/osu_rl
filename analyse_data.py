import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import matplotlib.pyplot as plt
import numpy as np

from data_train.dataset import OsuDataset

data_num = len(dataset := OsuDataset())

x = np.array([i for i in range(data_num)], dtype=np.int64)
vx = np.zeros(data_num, dtype=np.float32)
vy = np.zeros(data_num, dtype=np.float32)

vx_calc = np.zeros(10, dtype=np.int64)
vy_calc = np.zeros(10, dtype=np.int64)


for i in range(data_num):
    obs, _ = dataset.get_5_frame_obs(i)
    vx[i] = obs[20]
    if abs(vx[i]) <= 0.1:
        vx_calc[0] += 1
    elif abs(vx[i]) <= 0.2:
        vx_calc[1] += 1
    elif abs(vx[i]) <= 0.3:
        vx_calc[2] += 1
    elif abs(vx[i]) <= 0.4:
        vx_calc[3] += 1
    elif abs(vx[i]) <= 0.5:
        vx_calc[4] += 1
    elif abs(vx[i]) <= 1.0:
        vx_calc[5] += 1
    elif abs(vx[i]) <= 1.5:
        vx_calc[6] += 1
    elif abs(vx[i]) <= 2.0:
        vx_calc[7] += 1
    elif abs(vx[i]) <= 2.5:
        vx_calc[8] += 1
    elif abs(vx[i]) <= 3.0:
        vx_calc[9] += 1

    vy[i] = obs[21]
    if abs(vy[i]) <= 0.1:
        vy_calc[0] += 1
    elif abs(vy[i]) <= 0.2:
        vy_calc[1] += 1
    elif abs(vy[i]) <= 0.3:
        vy_calc[2] += 1
    elif abs(vy[i]) <= 0.4:
        vy_calc[3] += 1
    elif abs(vy[i]) <= 0.5:
        vy_calc[4] += 1
    elif abs(vy[i]) <= 1.0:
        vy_calc[5] += 1
    elif abs(vy[i]) <= 1.5:
        vy_calc[6] += 1
    elif abs(vy[i]) <= 2.0:
        vy_calc[7] += 1
    elif abs(vy[i]) <= 2.5:
        vy_calc[8] += 1
    elif abs(vy[i]) <= 3.0:
        vy_calc[9] += 1

vx_calc = vx_calc / data_num * 100
vy_calc = vy_calc / data_num * 100

fig = plt.figure()  # 设置图形大小
ax1 = fig.add_subplot(1, 2, 1)
ax1.set_title("vx distribution")
ax1.set_xlabel("index")
ax1.set_ylabel("amount")
ax1.plot(x, vx)
ax2 = fig.add_subplot(1, 2, 2)
ax2.set_title("vy distribution")
ax2.set_xlabel("index")
ax2.set_ylabel("amount")
ax2.plot(x, vy)
plt.show()  # 显示图形


print(
    f"vx<0.1: {vx_calc[:0].sum():.2f}%\n"
    f"vx<0.2: {vx_calc[:1].sum():.2f}%\n"
    f"vx<0.3: {vx_calc[:2].sum():.2f}%\n"
    f"vx<0.4: {vx_calc[:3].sum():.2f}%\n"
    f"vx<0.5: {vx_calc[:4].sum():.2f}%\n"
    f"vx<1.0: {vx_calc[:5].sum():.2f}%\n"
    f"vx<1.5: {vx_calc[:6].sum():.2f}%\n"
    f"vx<2.0: {vx_calc[:7].sum():.2f}%\n"
    f"vx<2.5: {vx_calc[:8].sum():.2f}%\n"
    f"vx<3.0: {vx_calc[:9].sum():.2f}%\n"
)
print(
    f"vy<0.1: {vy_calc[:0].sum():.2f}%\n"
    f"vy<0.2: {vy_calc[:1].sum():.2f}%\n"
    f"vy<0.3: {vy_calc[:2].sum():.2f}%\n"
    f"vy<0.4: {vy_calc[:3].sum():.2f}%\n"
    f"vy<0.5: {vy_calc[:4].sum():.2f}%\n"
    f"vy<1.0: {vy_calc[:5].sum():.2f}%\n"
    f"vy<1.5: {vy_calc[:6].sum():.2f}%\n"
    f"vy<2.0: {vy_calc[:7].sum():.2f}%\n"
    f"vy<2.5: {vy_calc[:8].sum():.2f}%\n"
    f"vy<3.0: {vy_calc[:9].sum():.2f}%\n"
)
