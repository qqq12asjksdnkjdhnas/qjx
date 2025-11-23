import pandas as pd
import numpy as np
import joblib
import glob
import os
from sklearn.ensemble import RandomForestRegressor

# ==============
# 参数配置（同原代码）
# ==============
data_path = r"E:\d3plot_data\d3plot04\output"
csv_files = sorted(glob.glob(os.path.join(data_path, "nodes_d3plot_time_*.csv")))
model_dir = r"E:\d3plot_data\d3plot04\model_output"
os.makedirs(model_dir, exist_ok=True)
model_file = os.path.join(model_dir, "disp_z_rf_model.pkl")
export_dir = r"E:\d3plot_data\d3plot04\unity_data"  # 新增：导出Unity数据的目录
os.makedirs(export_dir, exist_ok=True)

# 特征列和过滤参数（同原代码）
FEATURE_COLS = [
    'init_x', 'init_y', 'init_z',
    'current_x', 'current_y', 'current_z',
    'disp_x', 'disp_y',
    'vx', 'vy', 'vz',
    'time_step'
]
INIT_Z_FILTER = {'min': -2.0, 'max': -0.008}


# ==============
# 数据加载与过滤（同原代码，修改返回值）
# ==============
def load_and_filter_data(csv_files):
    all_data = []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            time_step = int(os.path.basename(csv_file).split('_')[-1].split('.')[0])
            df['time_step'] = time_step
            if 'init_z' in df.columns:
                df = df[(df['init_z'] < INIT_Z_FILTER['min']) | (df['init_z'] > INIT_Z_FILTER['max'])]
            all_data.append(df)
        except Exception as e:
            print(f"Error processing {csv_file}: {e}")
    if not all_data:
        return None
    combined_df = pd.concat(all_data, ignore_index=True)
    return combined_df


# ==============
# 模型训练与导出（修改为导出模型和预处理数据）
# ==============
def process_data_for_unity(combined_df):
    print("Processing data for Unity...")
    target = 'disp_z'
    combined_df = combined_df.dropna(subset=FEATURE_COLS + [target])

    # 训练模型（若不存在）
    if not os.path.exists(model_file):
        print("Training model...")
        X = combined_df[FEATURE_COLS]
        Y = combined_df[target]
        model = RandomForestRegressor(n_estimators=150, max_depth=15, random_state=42)
        model.fit(X, Y)
        joblib.dump(model, model_file)
        print(f"Model saved to: {model_file}")
    else:
        model = joblib.load(model_file)
        print(f"Loaded model from: {model_file}")

    # 预测所有数据的disp_z
    X = combined_df[FEATURE_COLS]
    combined_df['disp_z_pred'] = model.predict(X)

    # 按时间步分组并导出为CSV
    time_steps = combined_df['time_step'].unique()
    for time_step in time_steps:
        step_df = combined_df[combined_df['time_step'] == time_step]
        # 导出格式：x,y,z,disp_z
        step_data = step_df[['current_x', 'current_y', 'current_z', 'disp_z_pred']]
        step_file = os.path.join(export_dir, f"time_step_{time_step}.csv")
        step_data.to_csv(step_file, index=False, header=["x", "y", "z", "disp_z"])
        print(f"Exported time step {time_step} to {step_file}")

    # 导出所有时间步的元数据（时间步列表）
    np.savetxt(os.path.join(export_dir, "time_steps.txt"), time_steps, fmt="%d")
    print(f"Time steps saved to {export_dir}/time_steps.txt")

    return model, combined_df


# ==============
# 主程序（修改为仅预处理数据）
# ==============
def main():
    combined_df = load_and_filter_data(csv_files)
    if combined_df is None:
        print("No data loaded!")
        return
    process_data_for_unity(combined_df)
    print("Data processing completed for Unity!")


if __name__ == "__main__":
    main()