import pandas as pd
import numpy as np
import pyvista as pv
from sklearn.preprocessing import StandardScaler
import joblib
from tqdm import tqdm
import os
import glob
import gc
from scipy import stats
import psutil
from joblib import Parallel, delayed

# ==============
# 参数配置
# ==============
data_path = r"E:\d3plot_data\d3plot04\output"
csv_files = sorted(glob.glob(os.path.join(data_path, "nodes_d3plot_time_*.csv")))

model_dir = r"E:\d3plot_data\d3plot04\model_output_svr"
model_file = os.path.join(model_dir, "disp_z_svr_model.pkl")
scaler_file = os.path.join(model_dir, "disp_z_scaler.pkl")

animation_dir = r"E:\d3plot_data\d3plot04\animation"
png_output_dir = os.path.join(animation_dir, "frames")
gif_output_file = os.path.join(animation_dir, "disp_z_animation.gif")

point_size = 2.5  # 增大点尺寸（原1.0→2.5）
cmap = 'jet'
background_color = 'white'
CLIM_MIN = -0.1
CLIM_MAX = 1.00
z_threshold = 3.0  # 去噪阈值，可调整
min_neighbors = 5

FEATURE_COLS = [
    'init_x', 'init_y', 'init_z',
    'current_x', 'current_y', 'current_z',
    'disp_x', 'disp_y',
    'vx', 'vy', 'vz',
    'time_step'
]

INIT_Z_FILTER = {
    'min': -2.0,
    'max': -0.008
}

# 性能参数
CHUNK_SIZE = 100000
PARALLEL_JOBS = -1


# ==============
# 内存监控
# ==============
def print_memory_usage():
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    print(f"内存使用: {mem_info.rss / (1024 ** 3):.2f} GB")


# ==============
# 数据加载
# ==============
def load_and_filter_data(csv_files):
    print("加载并过滤数据...")
    all_data = []
    for csv_file in tqdm(csv_files, desc="处理文件"):
        try:
            df = pd.read_csv(csv_file)
            if 'init_z' not in df.columns:
                print(f"警告: {csv_file} 缺少init_z列，跳过过滤")
                init_z_filter = False
            else:
                init_z_filter = True
                time_step = int(os.path.basename(csv_file).split('_')[-1].split('.')[0])
                df['time_step'] = time_step
                if init_z_filter:
                    original = len(df)
                    df = df[(df['init_z'] < INIT_Z_FILTER['min']) | (df['init_z'] > INIT_Z_FILTER['max'])]
                    print(f"{os.path.basename(csv_file)}: 过滤 {original - len(df)} 个点")
            all_data.append(df)
        except Exception as e:
            print(f"处理 {csv_file} 失败: {e}")
    if not all_data:
        print("无有效数据！")
        return None
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"过滤后总点数: {len(combined_df)}")
    return combined_df


# ==============
# 并行预测
# ==============
def predict_chunk(chunk, model, scaler):
    X = chunk[FEATURE_COLS]
    X_scaled = scaler.transform(X)
    return model.predict(X_scaled)


# ==============
# 点云可视化（全量点）
# ==============
def visualize_point_cloud(df, model, scaler):
    print("准备全量点可视化...")
    print_memory_usage()

    if [col for col in FEATURE_COLS if col not in df.columns]:
        print("缺少特征列，跳过可视化")
        return

    # 并行预测
    chunks = [df[i:i + CHUNK_SIZE] for i in range(0, len(df), CHUNK_SIZE)]
    predictions = Parallel(n_jobs=PARALLEL_JOBS)(delayed(predict_chunk)(c, model, scaler) for c in chunks)
    df['disp_z_pred'] = np.concatenate(predictions)
    del chunks, predictions
    gc.collect()

    # 构建点云
    points = df[['current_x', 'current_y', 'current_z']].values
    point_cloud = pv.PolyData(points)
    point_cloud['Disp_Z'] = df['disp_z_pred'].values

    # 渲染优化：色轴右侧垂直布局 + 球体点
    plotter = pv.Plotter(window_size=(1920, 1080))
    plotter.set_background(background_color)
    plotter.add_mesh(
        point_cloud,
        scalars='Disp_Z',
        point_size=point_size,
        render_points_as_spheres=True,  # 球体更清晰
        cmap=cmap,
        clim=(CLIM_MIN, CLIM_MAX),
        scalar_bar_args={
            'title': 'Predicted Disp_Z',
            'color': 'black',
            'vertical': True,  # 垂直布局
            'position_x': 0.85,  # 右侧对齐
            'position_y': 0.1,
            'width': 0.1,
            'height': 0.6,
        },
        show_edges=False,
        lighting=False,
        opacity=1.0,
        style='points',
    )
    plotter.add_title("Disp_Z Distribution (Full Points)", font_size=16, color='black')
    plotter.add_axes(xlabel='X', ylabel='Y', zlabel='Z', color='black')
    plotter.view_xy(negative=False)
    plotter.camera.zoom(1.2)

    try:
        plotter.enable_anti_aliasing('ssaa')
    except:
        print("抗锯齿不支持，跳过")

    print("开始可视化（全量点可能较慢...）")
    plotter.show()
    print("可视化完成")

    del plotter, point_cloud, points
    gc.collect()
    print_memory_usage()


# ==============
# 动画生成（全量点）
# ==============
def generate_animation(df, model, scaler):
    print("生成全量点动画...")
    print_memory_usage()

    if not os.path.exists(png_output_dir):
        os.makedirs(png_output_dir, exist_ok=True)

    df = df.sort_values('time_step')
    time_steps = df['time_step'].unique()
    plotter = pv.Plotter(off_screen=True, window_size=(1920, 1080))
    plotter.set_background(background_color)
    fixed_cam = None

    for step in tqdm(time_steps, desc="生成帧"):
        step_df = df[df['time_step'] == step].copy()

        # 并行预测当前时间步
        chunks = [step_df[i:i + CHUNK_SIZE] for i in range(0, len(step_df), CHUNK_SIZE)]
        predictions = Parallel(n_jobs=PARALLEL_JOBS)(delayed(predict_chunk)(c, model, scaler) for c in chunks)
        step_df['disp_z_pred'] = np.concatenate(predictions)
        del chunks, predictions
        gc.collect()

        points = step_df[['current_x', 'current_y', 'current_z']].values
        point_cloud = pv.PolyData(points)
        point_cloud['Disp_Z'] = step_df['disp_z_pred'].values

        plotter.clear()
        plotter.add_mesh(
            point_cloud,
            scalars='Disp_Z',
            point_size=point_size,
            render_points_as_spheres=True,
            cmap=cmap,
            clim=(CLIM_MIN, CLIM_MAX),
            scalar_bar_args={
                'title': f'Time Step {step}',
                'vertical': True,
                'position_x': 0.85,
                'position_y': 0.1,
                'width': 0.1,
                'height': 0.6,
            },
            lighting=False,
            opacity=1.0,
            style='points',
        )
        plotter.add_title(f"Disp_Z at Step {step}", font_size=16, color='black')
        plotter.add_axes(xlabel='X', ylabel='Y', zlabel='Z', color='black')

        if not fixed_cam:
            plotter.view_xy(negative=False)
            plotter.camera.zoom(1.2)
            fixed_cam = plotter.camera_position
        else:
            plotter.camera_position = fixed_cam

        plotter.screenshot(os.path.join(png_output_dir, f"frame_{step:04d}.png"))
        del step_df, points, point_cloud
        gc.collect()

    plotter.close()
    print(f"帧保存至: {png_output_dir}")
    create_gif_animation(png_output_dir, gif_output_file)
    del df
    gc.collect()
    print_memory_usage()


# ==============
# GIF生成
# ==============
def create_gif_animation(frame_dir, output_file):
    try:
        import imageio
        frames = sorted(glob.glob(os.path.join(frame_dir, "frame_*.png")))
        if not frames:
            print("无帧数据！")
            return
        with imageio.get_writer(output_file, mode='I', fps=10) as writer:
            for f in tqdm(frames, desc="生成GIF"):
                writer.append_data(imageio.imread(f))
        print(f"GIF保存至: {output_file}")
    except ImportError:
        print("请安装imageio: pip install imageio")
    except Exception as e:
        print(f"GIF生成失败: {e}")


# ==============
# 点云去噪
# ==============
def denoise_point_cloud(df):
    print("点云去噪...")
    print_memory_usage()
    points = df[['current_x', 'current_y', 'current_z']].values
    z_scores = np.abs(stats.zscore(points))
    mask = (z_scores < z_threshold).all(axis=1)
    filtered_df = df[mask].copy()
    print(f"原始点数: {len(df)}, 去噪后: {len(filtered_df)}")
    del df, points, z_scores, mask
    gc.collect()
    print_memory_usage()
    return filtered_df


# ==============
# 主程序
# ==============
def main():
    print("程序启动...")
    print_memory_usage()

    df = load_and_filter_data(csv_files)
    if df is None:
        return

    if not (os.path.exists(model_file) and os.path.exists(scaler_file)):
        print("模型或标量器未找到！")
        return
    model = joblib.load(model_file)
    scaler = joblib.load(scaler_file)

    # 可选：临时注释去噪，验证点数量
    # df = denoise_point_cloud(df)

    visualize_point_cloud(df, model, scaler)
    generate_animation(df, model, scaler)

    print("程序完成！")
    print_memory_usage()


if __name__ == "__main__":
    main()