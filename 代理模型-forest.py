import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import matplotlib.pyplot as plt
import os
import glob
import gc

# 基础配置
base_dir = r'E:\d3plot_data\d3plot04\csv_output'
output_dir = r'E:\d3plot_data\d3plot04\model_output'  # 模型和图像输出目录
os.makedirs(output_dir, exist_ok=True)  # 创建输出目录

# 获取所有CSV文件列表
csv_files = glob.glob(os.path.join(base_dir, 'd3plot_d3plot_time_*.csv'))
print(f"Found {len(csv_files)} CSV files to process")

# 创建一个空的DataFrame用于存储所有数据
all_data = pd.DataFrame()

# 读取并合并所有CSV文件 - 只读取前15万行
for i, csv_file in enumerate(csv_files):
    print(f"\nProcessing file {i + 1}/{len(csv_files)}: {os.path.basename(csv_file)}")

    try:
        # 读取文件前15万行
        df = pd.read_csv(csv_file, nrows=150000)

        # 数据预处理
        print(f"Original data size: {len(df)}")
        df = df.dropna(subset=['x', 'y', 'z', 'sx', 'sy', 'sz'])
        print(f"Data size after dropping NaN: {len(df)}")

        if len(df) > 0:
            # 添加时间步信息
            time_step = int(os.path.basename(csv_file).split('_')[-1].split('.')[0])
            df['time_step'] = time_step

            # 添加到总数据
            all_data = pd.concat([all_data, df], ignore_index=True)
            print(f"Added {len(df)} rows to combined dataset")
        else:
            print("No valid data after preprocessing. Skipping this file.")

    except Exception as e:
        print(f"Error processing file {csv_file}: {str(e)}")

# 检查是否有有效数据
if len(all_data) == 0:
    print("No valid data collected from any file. Exiting.")
    exit()

print(f"\n{'=' * 50}")
print(f"Total combined dataset size: {len(all_data)} rows")
print(f"{'=' * 50}")

# 特征和目标变量
X = all_data[['x', 'y', 'z', 'sx', 'sy', 'sz']]
Y = all_data['sz']

# 划分数据集
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.3, random_state=42  # 增加测试集比例到30%
)
print(f"Training set size: {len(X_train)}")
print(f"Testing set size: {len(X_test)}")

# 释放内存
del all_data
gc.collect()

# 训练随机森林回归模型 - 增加正则化防止过拟合
print("\nTraining Random Forest model on combined dataset with regularization...")
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    # 增加正则化参数
    max_depth=15,  # 限制树的最大深度
    min_samples_split=10,  # 节点分裂所需的最小样本数
    min_samples_leaf=5,  # 叶节点所需的最小样本数
    max_features='sqrt',  # 分裂时考虑的特征数量
    max_samples=0.8,  # 每棵树使用的样本比例
    bootstrap=True,  # 使用bootstrap抽样
    oob_score=True  # 计算袋外分数
)

model.fit(X_train, Y_train)

# 输出袋外分数
print(f"OOB Score (out-of-bag estimate): {model.oob_score_:.6f}")

# 预测和评估
print("Making predictions and evaluating model...")
Y_pred = model.predict(X_test)

# 计算评估指标
r2 = r2_score(Y_test, Y_pred)
mae = mean_absolute_error(Y_test, Y_pred)
rmse = np.sqrt(mean_squared_error(Y_test, Y_pred))
mse = mean_squared_error(Y_test, Y_pred)

# 打印评估结果
print("\nModel Evaluation Results:")
print(f"R²: {r2:.6f}")
print(f"MAE: {mae:.6e}")
print(f"RMSE: {rmse:.6e}")
print(f"MSE: {mse:.6e}")

# 保存模型
model_file = os.path.join(output_dir, 'rf_model_combined_regularized.pkl')
joblib.dump(model, model_file)
print(f"\nModel saved to: {model_file}")

# 创建预测结果对比图
plt.figure(figsize=(10, 8))

# 散点图（使用部分数据点避免内存问题）
sample_size = min(10000, len(Y_test))
indices = np.random.choice(len(Y_test), sample_size, replace=False)
Y_test_sample = Y_test.iloc[indices]
Y_pred_sample = Y_pred[indices]

plt.scatter(Y_test_sample, Y_pred_sample, alpha=0.5, s=10)

# 添加参考线
max_val = max(np.max(Y_test_sample), np.max(Y_pred_sample))
min_val = min(np.min(Y_test_sample), np.min(Y_pred_sample))
plt.plot([min_val, max_val], [min_val, max_val], 'r--')

# 设置标签和标题
plt.xlabel('True Stress Value')
plt.ylabel('Predicted Stress Value')
plt.title('RandomForest Model Prediction (With Regularization)')

# 添加指标文本
metrics_text = (f'R² = {r2:.6f}\n'
                f'MAE = {mae:.6f}\n'
                f'RMSE = {rmse:.6f}')
plt.annotate(metrics_text, xy=(0.05, 0.85), xycoords='axes fraction',
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))

# 设置坐标轴范围
buffer = 0.1 * (max_val - min_val)
plt.xlim(min_val - buffer, max_val + buffer)
plt.ylim(min_val - buffer, max_val + buffer)

# 保存图像
plot_file = os.path.join(output_dir, 'rf_prediction_combined_regularized.png')
plt.savefig(plot_file, dpi=300, bbox_inches='tight')
plt.close()
print(f"Prediction plot saved to: {plot_file}")

print("\nProcessing completed.")