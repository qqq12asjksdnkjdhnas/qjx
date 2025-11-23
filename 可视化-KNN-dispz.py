import pandas as pd
import numpy as np
import pyvista as pv
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
import joblib
from tqdm import tqdm
import os
import glob
import gc
from scipy import stats
from joblib import Parallel, delayed
import psutil

# ==============
# Parameter configuration
# ==============
data_path = r"E:\d3plot_data\d3plot04\output"
csv_files = sorted(glob.glob(os.path.join(data_path, "nodes_d3plot_time_*.csv")))

model_dir = r"E:\d3plot_data\d3plot04\model_output"
model_file = os.path.join(model_dir, "disp_z_knn_model.pkl")
scaler_file = os.path.join(model_dir, "disp_z_scaler.pkl")

animation_dir = r"E:\d3plot_data\d3plot04\animation"
png_output_dir = os.path.join(animation_dir, "frames")
gif_output_file = os.path.join(animation_dir, "disp_z_animation.gif")

point_size = 5.0
cmap = 'jet'
background_color = 'white'
CLIM_MIN = -0.1
CLIM_MAX = 1.00
z_threshold = 3.0
CHUNK_SIZE = 1000000
MAX_POINTS = 500000
PARALLEL_JOBS = -1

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


def print_memory_usage():
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    print(f"Memory usage: {mem_info.rss / (1024 ** 3):.2f} GB")


def create_directories():
    """创建所有需要的目录，包含错误处理"""
    directories = [model_dir, animation_dir, png_output_dir]
    for dir_path in directories:
        try:
            os.makedirs(dir_path, exist_ok=True)
            print(f"Directory created: {dir_path}")
        except Exception as e:
            print(f"Failed to create directory {dir_path}: {e}")


def load_and_filter_data(csv_files):
    print("Loading and filtering data...")
    all_data = []

    for i, csv_file in enumerate(tqdm(csv_files, desc="Processing files")):
        try:
            df = pd.read_csv(csv_file)
            if 'init_z' not in df.columns:
                init_z_filter = False
                print(f"Warning: 'init_z' column not found in {csv_file}, skipping filter")
            else:
                init_z_filter = True

            time_step = int(os.path.basename(csv_file).split('_')[-1].split('.')[0])
            df['time_step'] = time_step

            if init_z_filter:
                original_size = len(df)
                df = df[(df['init_z'] < INIT_Z_FILTER['min']) | (df['init_z'] > INIT_Z_FILTER['max'])]
                filtered_size = len(df)
                print(f"File {os.path.basename(csv_file)}: Filtered {original_size - filtered_size} nodes")

            all_data.append(df)

        except Exception as e:
            print(f"Error processing {csv_file}: {e}")

    if not all_data:
        print("No valid data loaded!")
        return None

    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"Total combined data size: {len(combined_df)}")
    del all_data
    gc.collect()
    return combined_df


def load_knn_model():
    print(f"Loading KNN model from {model_file}")
    try:
        model = joblib.load(model_file)
        scaler = joblib.load(scaler_file)
        print("Model and scaler loaded successfully")
        return model, scaler
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None


def predict_chunk(chunk, model, scaler):
    X = chunk[FEATURE_COLS]
    X_scaled = scaler.transform(X)
    return model.predict(X_scaled)


def visualize_point_cloud(df, model, scaler):
    print("Preparing point cloud visualization...")
    print_memory_usage()

    missing_cols = [col for col in FEATURE_COLS if col not in df.columns]
    if missing_cols:
        print(f"Warning: Missing columns {missing_cols}")
        return

    if len(df) > MAX_POINTS:
        print(f"Sampling data to {MAX_POINTS} points for performance")
        sample_indices = np.random.choice(len(df), MAX_POINTS, replace=False)
        df = df.iloc[sample_indices].copy()

    print("Performing predictions...")
    chunks = [df[i:i + CHUNK_SIZE] for i in range(0, len(df), CHUNK_SIZE)]
    predictions = Parallel(n_jobs=PARALLEL_JOBS)(
        delayed(predict_chunk)(chunk, model, scaler) for chunk in chunks
    )

    df['disp_z_pred'] = np.concatenate(predictions)
    del chunks, predictions
    gc.collect()

    points = df[['current_x', 'current_y', 'current_z']].values
    point_cloud = pv.PolyData(points)
    point_cloud['Disp_Z'] = df['disp_z_pred'].values

    plotter = pv.Plotter(window_size=(1920, 1080))
    plotter.set_background(background_color)

    plotter.add_mesh(
        point_cloud,
        scalars='Disp_Z',
        point_size=point_size,
        render_points_as_spheres=True,
        cmap=cmap,
        clim=(CLIM_MIN, CLIM_MAX),
        scalar_bar_args={
            'title': f'Predicted Disp_Z Values\nRange: [{CLIM_MIN:.6f}, {CLIM_MAX:.6f}]',
            'color': 'black',
            'vertical': False,
            'position_x': 0.1,
            'position_y': 0.05,
            'width': 0.8,
            'height': 0.1,
            'title_font_size': 14,
            'label_font_size': 12,
        },
        show_edges=False,
        rgb=False,
        opacity=1.0
    )

    plotter.add_title("Disp_Z Distribution Visualization", font_size=16, color='black')
    plotter.add_axes(xlabel='X', ylabel='Y', zlabel='Z', color='black')
    plotter.view_xy(negative=False)
    plotter.camera.zoom(1.2)

    print("Showing visualization...")
    print_memory_usage()
    plotter.show()
    print("Visualization complete")

    del plotter, point_cloud, points
    gc.collect()
    print_memory_usage()


def generate_animation(df, model, scaler):
    print("Generating animation...")
    print_memory_usage()

    # 确保输出目录存在
    if not os.path.exists(png_output_dir):
        try:
            os.makedirs(png_output_dir, exist_ok=True)
            print(f"Created missing directory: {png_output_dir}")
        except Exception as e:
            print(f"Failed to create directory {png_output_dir}: {e}")
            return

    df = df.sort_values(by='time_step')
    time_steps = df['time_step'].unique()
    points_per_frame = min(MAX_POINTS, len(df) // len(time_steps))

    plotter = pv.Plotter(off_screen=True, window_size=(1920, 1080))
    plotter.set_background(background_color)
    fixed_camera = None

    for time_step in tqdm(time_steps, desc="Generating frames"):
        step_df = df[df['time_step'] == time_step].copy()

        if len(step_df) > points_per_frame:
            sample_indices = np.random.choice(len(step_df), points_per_frame, replace=False)
            step_df = step_df.iloc[sample_indices].copy()

        chunks = [step_df[i:i + CHUNK_SIZE] for i in range(0, len(step_df), CHUNK_SIZE)]
        predictions = Parallel(n_jobs=PARALLEL_JOBS)(
            delayed(predict_chunk)(chunk, model, scaler) for chunk in chunks
        )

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
                'title': f'Time Step {time_step}',
                'color': 'black',
                'vertical': False,
                'position_x': 0.1,
                'position_y': 0.05,
                'width': 0.8,
                'height': 0.1,
            },
        )

        plotter.add_title(f"Disp_Z at Time Step {time_step}", font_size=16, color='black')
        plotter.add_axes(xlabel='X', ylabel='Y', zlabel='Z', color='black')

        if fixed_camera is None:
            plotter.view_xy(negative=False)
            plotter.camera.zoom(1.2)
            fixed_camera = plotter.camera_position
        else:
            plotter.camera_position = fixed_camera

        frame_file = os.path.join(png_output_dir, f"frame_{time_step:04d}.png")

        # 确保父目录存在
        frame_dir = os.path.dirname(frame_file)
        if not os.path.exists(frame_dir):
            try:
                os.makedirs(frame_dir, exist_ok=True)
                print(f"Created missing directory: {frame_dir}")
            except Exception as e:
                print(f"Failed to create directory {frame_dir}: {e}")
                continue

        try:
            plotter.screenshot(frame_file)
        except Exception as e:
            print(f"Error saving frame {frame_file}: {e}")
            continue

        del step_df, points, point_cloud
        gc.collect()

    plotter.close()
    print(f"Frames saved to {png_output_dir}")
    print_memory_usage()

    create_gif_animation(png_output_dir, gif_output_file)

    del df
    gc.collect()
    print_memory_usage()


def create_gif_animation(frame_dir, output_file):
    try:
        import imageio
        print("Creating GIF animation...")
        frame_files = sorted(glob.glob(os.path.join(frame_dir, "frame_*.png")))
        if not frame_files:
            print("No frames found!")
            return

        # 确保GIF输出目录存在
        gif_dir = os.path.dirname(output_file)
        if not os.path.exists(gif_dir):
            os.makedirs(gif_dir, exist_ok=True)

        with imageio.get_writer(output_file, mode='I', fps=10) as writer:
            for frame_file in tqdm(frame_files, desc="Creating GIF"):
                image = imageio.imread(frame_file)
                writer.append_data(image)

        print(f"GIF saved to {output_file}")
    except ImportError:
        print("Install 'imageio' to create GIF")
    except Exception as e:
        print(f"GIF creation error: {e}")


def denoise_point_cloud(df):
    print("Starting point cloud denoising...")
    print_memory_usage()

    points = df[['current_x', 'current_y', 'current_z']].values
    z_scores = np.abs(stats.zscore(points))
    filtered_indices = (z_scores < z_threshold).all(axis=1)
    filtered_df = df[filtered_indices].copy()

    original_size = len(df)
    filtered_size = len(filtered_df)
    print(f"Original points: {original_size}, Denoised points: {filtered_size}")

    del df, points, z_scores, filtered_indices
    gc.collect()
    print_memory_usage()

    return filtered_df


def main():
    print("Starting program with PID:", os.getpid())
    print_memory_usage()

    # 创建所有必要的目录
    create_directories()

    combined_df = load_and_filter_data(csv_files)
    if combined_df is None:
        return

    print_memory_usage()

    model, scaler = load_knn_model()
    if model is None:
        print("Failed to load KNN model, exiting...")
        return

    df_for_vis = denoise_point_cloud(combined_df)

    del combined_df
    gc.collect()
    print_memory_usage()

    visualize_point_cloud(df_for_vis, model, scaler)
    generate_animation(df_for_vis, model, scaler)

    print("Program completed successfully!")
    print_memory_usage()


if __name__ == "__main__":
    main()