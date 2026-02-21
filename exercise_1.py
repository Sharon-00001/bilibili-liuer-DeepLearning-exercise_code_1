import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

x_data = [1.0,2.0,3.0]
y_data = [5.0,8.0,11.0]

def forward(x, w, b):
    return w * x + b

def loss(x, y, w, b):
    y_pred = forward(x, w, b)
    return (y - y_pred) * (y - y_pred)

w_list = np.arange(0.0, 4.1, 0.1)
b_list = np.arange(0.0, 4.1, 0.1)
mse_list = []

mse_matrix = np.zeros( (len(w_list), len(b_list)) )

for i, w in enumerate(w_list):
    for j, b in enumerate(b_list):
        loss_sum = 0
        for x_val, y_val in zip(x_data, y_data):
            loss_val = loss(x_val, y_val, w, b)
            loss_sum += loss_val

        mse_matrix[i, j] = loss_sum / len(x_data)

W, B = np.meshgrid(w_list, b_list)
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(W, B, mse_matrix.T, cmap='viridis'
                       , alpha=0.9)


"""
 # 创建网格用于3D绘图
W, B = np.meshgrid(w_list, b_list)

# 绘制3D曲面图
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# 绘制曲面
surf = ax.plot_surface(W, B, mse_matrix.T, cmap='viridis'
, alpha=0.9)
"""

ax.set_xlabel('w')
ax.set_ylabel('b')
ax.set_zlabel('MSE Loss')
ax.set_title('Loss Surface (y = 3x + 2)')

fig.colorbar(surf, ax=ax, shrink=0.5, label='MSE')
plt.show()

"""
# 设置标签
ax.set_xlabel('w')
ax.set_ylabel('b')
ax.set_zlabel('MSE Loss')
ax.set_title('Loss Surface (y = 3x + 2)')

# 添加颜色条
fig.colorbar(surf, ax=ax, shrink=0.5, label='MSE')

plt.show()       
"""





