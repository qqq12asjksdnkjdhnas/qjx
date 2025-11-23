import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import matplotlib.pyplot as plt
import os
import glob
import gc
from sklearn.preprocessing import StandardScaler

# 基础配置
base_dir = r'E:\d3plot_data\d3plot04\output'  # 修改为新的基础目录
output_dir = r'E:\d3plot_data\d3plot04\model_output'  # 模型和图像输出目录
os.makedirs(output_dir, exist_ok=True)  # 创建输出目录

# 获取所有CSV文件列表 (从nodes_d3plot_time_0到nodes_d3plot_time_41)
csv_files = glob.glob(os.path.join(base_dir, 'nodes_d3plot_time_*.csv'))  # 修改为匹配节点文件
print(f"Found {len(csv_files)} CSV files to process")

# 创建一个空的DataFrame用于存储所有数据
all_data = pd.DataFrame()

# 读取并合并所有CSV文件
for i, csv_file in enumerate(csv_files):
    print(f"\nProcessing file {i + 1}/{len(csv_files)}: {os.path.basename(csv_file)}")

    try:
        # 从文件名提取时间步
        time_step = int(os.path.basename(csv_file).split('_')[-1].split('.')[0])

        # 读取文件
        df = pd.read_csv(csv_file)

        # 查看数据列名，帮助调试
        print(f"Columns in file {os.path.basename(csv_file)}: {list(df.columns)}")

        # 添加时间步信息
        df['time_step'] = time_step

        # 添加到总数据
        all_data = pd.concat([all_data, df], ignore_index=True)
        print(f"Added {len(df)} rows to combined dataset")

    except Exception as e:
        print(f"Error processing file {csv_file}: {str(e)}")

# 检查是否有有效数据
if len(all_data) == 0:
    print("No valid data collected from any file. Exiting.")
    exit()

print(f"\n{'=' * 50}")
print(f"Total combined dataset size: {len(all_data)} rows")
print(f"{'=' * 50}")

# 查看合并后的数据列名
print(f"Columns in combined dataset: {list(all_data.columns)}")

# 选择特征和目标变量 - 修改为使用'disp_z'
features = [
    'init_x', 'init_y', 'init_z',  # 假设节点数据中的初始坐标列名
    'current_x', 'current_y', 'current_z',  # 假设节点数据中的当前坐标列名
    'disp_x', 'disp_y',  # 不包括disp_z作为特征
    'vx', 'vy', 'vz',  # 假设节点数据中的速度列名
    'num_valid_nodes',
    'time_step'
]

target = 'disp_z'  # 修改为实际的目标列名

# 验证特征列是否存在
missing_features = [col for col in features if col not in all_data.columns]
if missing_features:
    print(f"Warning: The following features are missing from the dataset: {missing_features}")
    # 使用实际存在的列
    features = [col for col in features if col in all_data.columns]
    print(f"Using available features: {features}")

# 验证目标列是否存在
if target not in all_data.columns:
    print(f"Error: The target column '{target}' is not present in the dataset.")
    # 尝试寻找可能的替代列名
    possible_targets = [col for col in all_data.columns if 'disp' in col.lower() and 'z' in col.lower()]
    if possible_targets:
        print(f"Possible alternatives: {possible_targets}")
        target = possible_targets[0]
        print(f"Using '{target}' as the target instead.")
    else:
        exit("Unable to find a suitable target column. Exiting.")

# 数据预处理
print("\nPreprocessing data...")
# 删除包含NaN目标值的行
all_data = all_data.dropna(subset=[target])
print(f"Data size after dropping NaN in target: {len(all_data)}")

# 划分特征和目标
X = all_data[features]
Y = all_data[target]

# 划分数据集
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)
print(f"Training set size: {len(X_train)}")
print(f"Testing set size: {len(X_test)}")

# 数据标准化 (KNN对特征尺度敏感)
print("\nStandardizing features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 保存标准化器
scaler_file = os.path.join(output_dir, 'disp_z_scaler.pkl')
joblib.dump(scaler, scaler_file)
print(f"Scaler saved to: {scaler_file}")

# 释放内存
del all_data
gc.collect()

# 训练KNN回归模型
print("\nTraining KNN model...")
model = KNeighborsRegressor(
    n_neighbors=10,  # K值选择，可根据实际情况调整
    weights='distance',  # 权重计算方式，distance表示距离越近权重越大
    algorithm='auto',  # 自动选择合适的算法
    leaf_size=30,  # 叶子节点大小
    p=2,  # 使用欧氏距离
    n_jobs=-1  # 使用所有CPU核心
)

model.fit(X_train_scaled, Y_train)

# 预测和评估
print("Making predictions and evaluating model...")
Y_pred = model.predict(X_test_scaled)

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
model_file = os.path.join(output_dir, 'disp_z_knn_model.pkl')
joblib.dump(model, model_file)
print(f"\nModel saved to: {model_file}")

# 创建预测结果对比图
plt.figure(figsize=(10, 8))

# 散点图（使用部分数据点避免内存问题）
sample_size = min(10000, len(Y_test))
indices = np.random.choice(len(Y_test), sample_size, replace=False)
Y_test_sample = Y_test.iloc[indices]
Y_pred_sample = Y_pred[indices]

plt.scatter(Y_test_sample, Y_pred_sample, alpha=0.3, s=10)

# 添加参考线
max_val = max(np.max(Y_test_sample), np.max(Y_pred_sample))
min_val = min(np.min(Y_test_sample), np.min(Y_pred_sample))
plt.plot([min_val, max_val], [min_val, max_val], 'r--')

# 设置标签和标题
plt.xlabel('True disp_z Value')
plt.ylabel('Predicted disp_z Value')
plt.title('KNN Model Prediction for disp_z')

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
plot_file = os.path.join(output_dir, 'disp_z_prediction_knn.png')
plt.savefig(plot_file, dpi=300, bbox_inches='tight')
plt.close()
print(f"Prediction plot saved to: {plot_file}")

print("\nProcessing completed.")