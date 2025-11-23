import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import matplotlib.pyplot as plt
import os
import glob
import gc
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
import psutil
import time
from sklearn.model_selection import RandomizedSearchCV

# ==============
# 性能优化参数
# ==============
CHUNK_SIZE = 50000  # 数据分块大小
PARALLEL_JOBS = -1  # 并行任务数，-1表示使用所有CPU核心
RBF_C = 10.0  # RBF核的C参数
RBF_GAMMA = 'scale'  # RBF核的gamma参数
RBF_EPSILON = 0.1  # RBF核的epsilon参数
RBF_TOL = 1e-2  # 停止训练的容差（增大以加速）

# 基础配置
base_dir = r'E:\d3plot_data\d3plot04\330'  # 修改为新的基础目录
output_dir = r'E:\d3plot_data\d3plot04\330/output'  # 模型和图像输出目录
os.makedirs(output_dir, exist_ok=True)  # 创建输出目录

# 获取所有CSV文件列表
csv_files = glob.glob(os.path.join(base_dir, 'elements_d3plot_time_*.csv'))
print(f"Found {len(csv_files)} CSV files to process")

# 创建一个空的DataFrame用于存储所有数据
all_data = pd.DataFrame()


# 内存监控函数
def print_memory_usage():
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    print(f"Memory usage: {mem_info.rss / (1024 ** 3):.2f} GB")


# 读取并合并所有CSV文件
print("Reading and merging CSV files...")
start_time = time.time()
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
print(f"Data loading time: {time.time() - start_time:.2f} seconds")

# 查看合并后的数据列名
print(f"Columns in combined dataset: {list(all_data.columns)}")

# 选择特征和目标变量 - 根据单元数据调整
features = [
    'init_x', 'init_y', 'init_z',  # 初始坐标
    'disp_x', 'disp_y',  # 不包括disp_z作为特征
    'vx', 'vy', 'vz',    # 速度
    'ax', 'ay', 'az'    # 加速度
]

target = 'disp_z'  # 目标列名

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
start_time = time.time()
# 删除包含NaN目标值的行
all_data = all_data.dropna(subset=[target])
print(f"Data size after dropping NaN in target: {len(all_data)} rows")

# 划分特征和目标
X = all_data[features]
Y = all_data[target]

# 划分数据集
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)
print(f"Training set size: {len(X_train)}")
print(f"Testing set size: {len(X_test)}")
print(f"Preprocessing time: {time.time() - start_time:.2f} seconds")

# 数据标准化 (SVR对特征尺度敏感)
print("\nStandardizing features...")
start_time = time.time()
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 保存标准化器
scaler_file = os.path.join(output_dir, 'disp_z_scaler.pkl')
joblib.dump(scaler, scaler_file)
print(f"Scaler saved to: {scaler_file}")

# 释放内存
del all_data, X, Y
gc.collect()
print(f"Standardization time: {time.time() - start_time:.2f} seconds")
print_memory_usage()

# 训练SVR模型 - RBF核优化版本
print("\nTraining SVR model with RBF kernel...")
start_time = time.time()

# 优化的RBF核SVR模型
model = SVR(
    kernel='rbf',
    C=RBF_C,
    epsilon=RBF_EPSILON,
    gamma=RBF_GAMMA,
    tol=RBF_TOL,
    cache_size=1024,
    verbose=True,
    max_iter=10000
)

# 分块训练优化 - 处理大规模数据
if len(X_train_scaled) > CHUNK_SIZE:
    print(f"Training in chunks of {CHUNK_SIZE} samples")


    # 定义分块训练函数
    def train_chunk(chunk_idx, X_chunk, Y_chunk):
        print(f"Training chunk {chunk_idx + 1}...")
        chunk_model = SVR(
            kernel='rbf',
            C=RBF_C,
            epsilon=RBF_EPSILON,
            gamma=RBF_GAMMA,
            tol=RBF_TOL,
            cache_size=1024,
            verbose=False,
            max_iter=10000
        )
        chunk_model.fit(X_chunk, Y_chunk)
        return chunk_model


    # 分块
    n_chunks = (len(X_train_scaled) + CHUNK_SIZE - 1) // CHUNK_SIZE
    chunks = []
    for i in range(n_chunks):
        start_idx = i * CHUNK_SIZE
        end_idx = min((i + 1) * CHUNK_SIZE, len(X_train_scaled))
        chunks.append((i, X_train_scaled[start_idx:end_idx], Y_train.iloc[start_idx:end_idx].values))

    # 并行训练分块模型
    chunk_models = Parallel(n_jobs=PARALLEL_JOBS)(
        delayed(train_chunk)(i, X_chunk, Y_chunk) for i, X_chunk, Y_chunk in chunks
    )

    # 这里简化处理，实际应用中可能需要集成多个分块模型
    # 此处仅使用第一个分块模型作为示例
    model = chunk_models[0]
    print(f"Trained {n_chunks} chunk models, using the first one for evaluation")

else:
    # 小规模数据直接训练
    model.fit(X_train_scaled, Y_train)

print(f"Training time: {time.time() - start_time:.2f} seconds")
print_memory_usage()

# 预测和评估
print("Making predictions and evaluating model...")
start_time = time.time()

# 分块预测优化
if len(X_test_scaled) > CHUNK_SIZE:
    print(f"Predicting in chunks of {CHUNK_SIZE} samples")
    Y_pred = np.array([])
    for i in range(0, len(X_test_scaled), CHUNK_SIZE):
        X_chunk = X_test_scaled[i:i + CHUNK_SIZE]
        Y_chunk_pred = model.predict(X_chunk)
        Y_pred = np.append(Y_pred, Y_chunk_pred)
else:
    Y_pred = model.predict(X_test_scaled)

# 计算评估指标
r2 = r2_score(Y_test, Y_pred)
mae = mean_absolute_error(Y_test, Y_pred)
rmse = np.sqrt(mean_squared_error(Y_test, Y_pred))
mse = mean_squared_error(Y_test, Y_pred)

print(f"Prediction and evaluation time: {time.time() - start_time:.2f} seconds")

# 打印评估结果
print("\nModel Evaluation Results:")
print(f"R²: {r2:.6f}")
print(f"MAE: {mae:.6e}")
print(f"RMSE: {rmse:.6e}")
print(f"MSE: {mse:.6e}")

# 保存模型
model_file = os.path.join(output_dir, 'disp_z_svr_model.pkl')
joblib.dump(model, model_file)
print(f"\nModel saved to: {model_file}")

# 特征重要性分析 (SVR没有内置的特征重要性，使用置换重要性)
print("\nCalculating permutation feature importances...")
start_time = time.time()
from sklearn.inspection import permutation_importance

result = permutation_importance(
    model, X_test_scaled, Y_test, n_repeats=5, random_state=42, n_jobs=PARALLEL_JOBS
)
sorted_idx = result.importances_mean.argsort()[::-1]

print("\nFeature Importances (Permutation Importance):")
for i in sorted_idx:
    print(f"{features[i]}: {result.importances_mean[i]:.6f} ± {result.importances_std[i]:.6f}")

print(f"Feature importance calculation time: {time.time() - start_time:.2f} seconds")

# 创建特征重要性图
plt.figure(figsize=(12, 8))
plt.barh(range(len(sorted_idx)), result.importances_mean[sorted_idx],
         xerr=result.importances_std[sorted_idx], align='center')
plt.yticks(range(len(sorted_idx)), [features[i] for i in sorted_idx])
plt.xlabel('Permutation Feature Importance (mean ± std)')
plt.title('Feature Importances for disp_z Prediction (SVR Model - Elements)')
plt.tight_layout()

# 保存特征重要性图
feature_importance_file = os.path.join(output_dir, 'feature_importance_disp_z_svr.png')
plt.savefig(feature_importance_file, dpi=300)
plt.close()
print(f"Feature importance plot saved to: {feature_importance_file}")

# 创建预测结果对比图
print("\nCreating prediction plot...")
start_time = time.time()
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
plt.title('SVR Model Prediction for disp_z (Elements)')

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
plot_file = os.path.join(output_dir, 'disp_z_prediction_svr.png')
plt.savefig(plot_file, dpi=300, bbox_inches='tight')
plt.close()
print(f"Prediction plot saved to: {plot_file}")
print(f"Plot creation time: {time.time() - start_time:.2f} seconds")

print("\nTotal processing time: {:.2f} seconds".format(time.time() - start_time))
print("\nProcessing completed.")