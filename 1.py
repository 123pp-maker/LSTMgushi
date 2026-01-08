import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# 设置绘图风格 (符合学术期刊规范)
sns.set_style("whitegrid")
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签，如无此字体可改为 'Arial'
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# ==========================================
# 1. 模拟数据生成 (为了演示，这里生成模拟的股价数据)
# ==========================================
np.random.seed(42)
days = 300
x = np.arange(days)

# 模拟真实股价 (带趋势的正弦波 + 噪声)
true_price = 3000 + 50 * np.sin(x / 20) + 2 * x + np.random.normal(0, 20, days)

# 模拟预测股价 (真实值 + 随机误差)
# 改进模型 (误差小)
pred_ours = true_price + np.random.normal(0, 15, days)
# 传统LSTM (误差大，且有滞后)
pred_lstm = np.roll(true_price, 2) + np.random.normal(0, 30, days)
pred_lstm[:2] = true_price[:2]  # 补齐滞后造成的缺口

# ==========================================
# 图 1: Loss 收敛曲线
# ==========================================
plt.figure(figsize=(8, 5))
epochs = np.arange(1, 101)
train_loss = 0.5 * np.exp(-epochs / 20) + 0.01 * np.random.rand(100)
val_loss = 0.55 * np.exp(-epochs / 20) + 0.02 + 0.01 * np.random.rand(100)

plt.plot(epochs, train_loss, label='Training Loss', color='blue', linewidth=1.5)
plt.plot(epochs, val_loss, label='Validation Loss', color='orange', linestyle='--', linewidth=1.5)
plt.title('图1: 训练集与验证集 Loss 收敛曲线', fontsize=12, y=-0.15)  # 标题放下面模拟图注
plt.xlabel('Epochs')
plt.ylabel('Loss (MSE)')
plt.legend()
plt.tight_layout()
plt.show()

# ==========================================
# 图 2: 整体预测对比
# ==========================================
plt.figure(figsize=(10, 5))
plt.plot(x, true_price, label='真实值 (Actual)', color='navy', linewidth=1.5, alpha=0.8)
plt.plot(x, pred_ours, label='预测值 (CNN-BiLSTM-AM)', color='red', linestyle='--', linewidth=1.2, alpha=0.9)

plt.title('图2: 测试集真实值与预测值对比', fontsize=12, y=-0.15)
plt.xlabel('Time (Days)')
plt.ylabel('Stock Price')
plt.legend()
plt.tight_layout()
plt.show()

# ==========================================
# 图 3: 局部放大 (体现鲁棒性)
# ==========================================
plt.figure(figsize=(8, 5))
zoom_start, zoom_end = 100, 150  # 选取中间一段波动
plt.plot(x[zoom_start:zoom_end], true_price[zoom_start:zoom_end],
         label='真实值', color='navy', marker='o', markersize=3)
plt.plot(x[zoom_start:zoom_end], pred_ours[zoom_start:zoom_end],
         label='本文模型', color='red', linestyle='--')
plt.plot(x[zoom_start:zoom_end], pred_lstm[zoom_start:zoom_end],
         label='传统LSTM', color='green', linestyle=':', alpha=0.7)

plt.title('图3: 剧烈波动区间的预测细节放大', fontsize=12, y=-0.15)
plt.xlabel('Time (Days)')
plt.ylabel('Price')
plt.legend()
plt.tight_layout()
plt.show()

# ==========================================
# 图 4: 误差指标对比 (柱状图)
# ==========================================
models = ['ARIMA', 'LSTM', 'CNN-LSTM', 'Ours']
rmse_vals = [0.0452, 0.0213, 0.0189, 0.0125]
mae_vals = [0.0381, 0.0156, 0.0132, 0.0094]

x_pos = np.arange(len(models))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar(x_pos - width / 2, rmse_vals, width, label='RMSE', color='#4c72b0')
plt.bar(x_pos + width / 2, mae_vals, width, label='MAE', color='#dd8452')

plt.xticks(x_pos, models)
plt.ylabel('Error Value')
plt.title('图4: 不同模型的预测误差对比', fontsize=12, y=-0.15)
plt.legend()

# 给柱子加数字标签
for i, v in enumerate(rmse_vals):
    plt.text(i - width / 2, v + 0.001, str(v), ha='center', fontsize=9)
for i, v in enumerate(mae_vals):
    plt.text(i + width / 2, v + 0.001, str(v), ha='center', fontsize=9)

plt.tight_layout()
plt.show()
