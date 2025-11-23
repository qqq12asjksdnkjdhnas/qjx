import pandas as pd
import numpy as np
import pyvista as pv
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
import glob
import gc
from scipy import stats
import imageio
import torch  # 确保导入torch


# ==============
# 神经网络模型定义（与训练时保持一致）
# ==============
class DisplacementNN(torch.nn.Module):
    def __init__(self, input_dim, hidden_layers, dropout_rate=0.2):
        super(DisplacementNN, self).__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_layers:
            layers.append(torch.nn.Linear(prev_dim, hidden_dim))
            layers.append(torch.nn.ReLU())
            layers.append(torch.nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        layers.append(torch.nn.Linear(prev_dim, 1))
        self.model = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


# ==============
# Parameter configuration
# ==============
# 神经网络参数（与训练时保持一致）
BATCH_SIZE = 128
LEARNING_RATE = 5e-4
NUM_EPOCHS = 150
HIDDEN_LAYERS = [256, 512, 512, 256]
DROPOUT_RATE = 0.2

# 数据路径（已更新）
data_path = r"E:\d3plot_data\d3plot04\model_output_disp_z\cleaned_data"
csv_files = sorted(glob.glob(os.path.join(data_path, "cleaned_nodes_d3plot_time_*.csv")))

# 模型路径（已更新）
model_dir = r"E:\d3plot_data\d3plot04\model_output_disp_z"
model_file = os.path.join(model_dir, "disp_z_nn_model.pkl")

# 输出动画路径
animation_dir = r"E:\d3plot_data\d3plot04\animation_disp_z"
os.makedirs(animation_dir, exist_ok=True)
png_output_dir = os.path.join(animation_dir, "frames")
os.makedirs(png_output_dir, exist_ok=True)
gif_output_file = os.path.join(animation_dir, "disp_z_animation.gif")

# 可视化参数
point_size = 5.0
cmap = 'jet'
background_color = 'white'
CLIM_MIN = -0.1  # 可根据实际数据调整
CLIM_MAX = 1.00  # 可根据实际数据调整

# 去噪参数
z_threshold = 3.0

# 模型使用的特征列
FEATURE_COLS = [
    'init_x', 'init_y', 'init_z',
    'current_x', 'current_y', 'current_z',
    'disp_x',
    'vx', 'vy', 'vz',
    'bullet_velocity',
    'time_step'
]

# 新增：每次处理的批次大小（控制内存使用）
PREDICTION_BATCH_SIZE = 10000  # 每批预测10000个点


# ==============
# 单时间步数据加载与过滤（避免一次性加载所有数据）
# ==============
def load_time_step_data(csv_file):
    """加载单个时间步的数据并进行基础过滤"""
    try:
        df = pd.read_csv(csv_file)
        # 提取时间步
        time_step = int(os.path.basename(csv_file).split('_')[-1].split('.')[0])
        df['time_step'] = time_step

        # 确保子弹速度特征存在
        if 'bullet_velocity' not in df.columns:
            df['bullet_velocity'] = 0.032999999821186066  # 训练时的子弹速度值

        # 基础去噪（Z-score过滤）
        coords = df[['current_x', 'current_y', 'current_z']].values
        z_scores = np.abs(stats.zscore(coords))
        statistical_filter = (z_scores < z_threshold).all(axis=1)
        df = df[statistical_filter].copy()

        return df, time_step
    except Exception as e:
        print(f"处理 {csv_file} 失败: {e}")
        return None, None


# ==============
# 分批预测（解决内存不足）
# ==============
def batch_predict(model, X):
    """分批预测，避免一次性处理过大张量"""
    model.eval()
    predictions = []
    with torch.no_grad():
        # 按批次分割数据
        for i in range(0, len(X), PREDICTION_BATCH_SIZE):
            batch_X = X.iloc[i:i + PREDICTION_BATCH_SIZE].values
            batch_tensor = torch.FloatTensor(batch_X)
            batch_pred = model(batch_tensor).numpy().flatten()
            predictions.extend(batch_pred)
    return np.array(predictions)


# ==============
# 单时间步点云可视化
# ==============
def visualize_single_time_step(df, time_step, model):
    """可视化单个时间步的点云"""
    # 检查特征列
    missing_cols = [col for col in FEATURE_COLS if col not in df.columns]
    if missing_cols:
        print(f"警告：时间步 {time_step} 缺少特征列 {missing_cols}")
        return

    # 分批预测
    X = df[FEATURE_COLS]
    df['disp_z_pred'] = batch_predict(model, X)

    # 计算误差（如果有真实值）
    if 'disp_z' in df.columns:
        rmse = np.sqrt(mean_squared_error(df['disp_z'], df['disp_z_pred']))
        mae = mean_absolute_error(df['disp_z'], df['disp_z_pred'])
        r2 = r2_score(df['disp_z'], df['disp_z_pred'])
        print(f"时间步 {time_step} - RMSE: {rmse:.6e}, MAE: {mae:.6e}, R²: {r2:.6f}")

    # 创建点云
    points = df[['current_x', 'current_y', 'current_z']].values
    point_cloud = pv.PolyData(points)
    point_cloud['Disp_Z'] = df['disp_z_pred'].values

    # 绘图
    plotter = pv.Plotter()
    plotter.set_background(background_color)
    plotter.add_mesh(
        point_cloud,
        scalars='Disp_Z',
        point_size=point_size,
        render_points_as_spheres=True,
        cmap=cmap,
        clim=(CLIM_MIN, CLIM_MAX),
        scalar_bar_args={
            'title': f'Predicted Disp_Z (Time Step {time_step})',
            'color': 'black',
            'vertical': False,
            'position_x': 0.1,
            'position_y': 0.05,
            'width': 0.8,
            'height': 0.1,
        },
    )
    plotter.add_title(f"Disp_Z 分布 (Time Step {time_step})", font_size=16)
    plotter.add_axes(xlabel='X', ylabel='Y', zlabel='Z', color='black')
    plotter.view_xy(negative=False)
    plotter.camera.zoom(1.2)
    plotter.show()

    # 释放内存
    del df, point_cloud, plotter
    gc.collect()


# ==============
# 动画生成（按时间步分批处理）
# ==============
def generate_animation(model, csv_files):
    print("开始生成动画...")
    plotter = pv.Plotter(off_screen=True, window_size=(1200, 900))
    plotter.set_background(background_color)
    fixed_camera = None  # 固定相机位置
    frame_files = []

    for csv_file in tqdm(csv_files, desc="生成动画帧"):
        # 加载单个时间步数据
        df, time_step = load_time_step_data(csv_file)
        if df is None or len(df) == 0:
            continue

        # 分批预测
        X = df[FEATURE_COLS]
        df['disp_z_pred'] = batch_predict(model, X)

        # 创建点云
        points = df[['current_x', 'current_y', 'current_z']].values
        point_cloud = pv.PolyData(points)
        point_cloud['Disp_Z'] = df['disp_z_pred'].values

        # 绘制帧
        plotter.clear()
        plotter.add_mesh(
            point_cloud,
            scalars='Disp_Z',
            point_size=point_size,
            render_points_as_spheres=True,
            cmap=cmap,
            clim=(CLIM_MIN, CLIM_MAX),
            scalar_bar_args={
                'title': f'Time Step {time_step}',
                'color': 'black',
                'vertical': False,
                'position_x': 0.1,
                'position_y': 0.05,
                'width': 0.8,
                'height': 0.1,
            },
        )
        plotter.add_title(f"Disp_Z at Time Step {time_step}", font_size=16)
        plotter.add_axes(xlabel='X', ylabel='Y', zlabel='Z', color='black')

        # 固定相机位置（第一帧设置后保持不变）
        if fixed_camera is None:
            plotter.view_xy(negative=False)
            plotter.camera.zoom(1.2)
            fixed_camera = plotter.camera_position
        else:
            plotter.camera_position = fixed_camera

        # 保存帧
        frame_file = os.path.join(png_output_dir, f"frame_{time_step:04d}.png")
        plotter.screenshot(frame_file)
        frame_files.append(frame_file)

        # 释放内存
        del df, point_cloud
        gc.collect()

    plotter.close()
    print(f"所有帧生成完成，共 {len(frame_files)} 帧")

    # 创建GIF
    create_gif_animation(frame_files, gif_output_file)


# ==============
# 创建GIF动画
# ==============
def create_gif_animation(frame_files, output_file):
    try:
        if not frame_files:
            print("没有生成帧文件，无法创建GIF")
            return

        # 按时间步排序帧文件
        frame_files.sort(key=lambda x: int(os.path.basename(x).split('_')[1].split('.')[0]))

        with imageio.get_writer(output_file, mode='I', fps=10) as writer:
            for frame_file in tqdm(frame_files, desc="合成GIF"):
                image = imageio.imread(frame_file)
                writer.append_data(image)
        print(f"GIF动画已保存至: {output_file}")
    except Exception as e:
        print(f"创建GIF失败: {e}")


# ==============
# 主程序（按时间步分批处理）
# ==============
def main():
    # 1. 检查模型文件
    if not os.path.exists(model_file):
        print(f"错误：模型文件 {model_file} 不存在！")
        return

    # 2. 加载模型
    print(f"从 {model_file} 加载模型...")
    model = joblib.load(model_file)
    model.eval()  # 设置为评估模式

    # 3. 可视化第一个时间步（示例）
    if csv_files:
        first_csv = csv_files[0]
        df, time_step = load_time_step_data(first_csv)
        if df is not None and len(df) > 0:
            print(f"可视化时间步 {time_step} 的点云...")
            visualize_single_time_step(df, time_step, model)
            del df  # 释放内存
            gc.collect()

    # 4. 生成动画
    generate_animation(model, csv_files)

    print("所有任务完成！")


if __name__ == "__main__":
    main()