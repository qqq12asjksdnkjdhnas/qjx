import pandas as pd
import numpy as np
import pyvista as pv
from joblib import load
from tqdm import tqdm
import os
import glob
import gc
from scipy import stats

# ==============
# Parameter configuration
# ==============
# Data path
data_path = r"E:\d3plot_data\d3plot04\csv_output"
csv_files = sorted(glob.glob(os.path.join(data_path, "d3plot_d3plot_time_*.csv")))

# Model path
model_dir = r"E:\d3plot_data\d3plot04\model_output"
model_file = os.path.join(model_dir, "rf_model_combined_regularized.pkl")

# Output animation paths
animation_dir = r"E:\d3plot_data\d3plot04\animation"
os.makedirs(animation_dir, exist_ok=True)
png_output_dir = os.path.join(animation_dir, "frames")  # PNG frame save directory
os.makedirs(png_output_dir, exist_ok=True)  # Create frame directory
gif_output_file = os.path.join(animation_dir, "stress_animation.gif")  # GIF output file

# Visualization parameters
point_size = 5.0  # Point cloud size
cmap = 'jet'  # Color map (try 'bwr' for better contrast of正负值)
background_color = 'white'  # Background color

# Fixed color range (adjust based on your data!)
CLIM_MIN = -3.570e-03  # -0.00357
CLIM_MAX = 2.690e-03  # 0.00269

# Denoising parameters
z_threshold = 3.0  # Z-score threshold for outlier detection
min_neighbors = 5  # Minimum number of neighbors for RadiusOutlier removal


# ==============
# Point cloud visualization and animation generation
# ==============
def visualize_point_cloud(df, model_dict):
    """
    Visualize point cloud data with fixed color range.
    """
    print("Preparing point cloud visualization...")

    model = model_dict['model']

    # Predict stress values
    print("Predicting stress values...")
    X = df[['x', 'y', 'z', 'sx', 'sy', 'sz']].values
    df['sz_pred'] = model.predict(X)

    # Create point cloud
    points = df[['x', 'y', 'z']].values
    point_cloud = pv.PolyData(points)
    point_cloud['Stress'] = df['sz_pred'].values

    # Create plotter
    plotter = pv.Plotter()
    plotter.set_background(background_color)

    # Add point cloud with fixed color range
    plotter.add_mesh(
        point_cloud,
        scalars='Stress',
        point_size=point_size,
        render_points_as_spheres=True,
        cmap=cmap,
        clim=(CLIM_MIN, CLIM_MAX),  # Fixed color range
        scalar_bar_args={
            'title': f'Predicted Stress Values\nRange: [{CLIM_MIN:.6f}, {CLIM_MAX:.6f}]',
            'color': 'black',
            'vertical': False,
            'position_x': 0.1,
            'position_y': 0.05,
            'width': 0.8,
            'height': 0.1,
            'title_font_size': 14,
            'label_font_size': 12,
            'n_labels': 5,
            'fmt': '%.6f',  # 显示6位小数
        },
        show_edges=False
    )

    # Add title and axes
    plotter.add_title("Stress Distribution Visualization", font_size=16, color='black')
    plotter.add_axes(xlabel='X', ylabel='Y', zlabel='Z', color='black')

    # Set view
    plotter.view_isometric()
    plotter.camera.zoom(1.2)

    # Show window
    plotter.show()
    print("Point cloud visualization complete")


# ==============
# Point cloud denoising function
# ==============
def denoise_point_cloud(df):
    """
    Denoise 3D point cloud data.
    """
    print("Starting point cloud denoising...")

    # Extract coordinate data
    points = df[['x', 'y', 'z']].values

    # Method 1: Statistical outlier removal using Z-score
    z_scores = np.abs(stats.zscore(points))
    filtered_indices = (z_scores < z_threshold).all(axis=1)

    # Apply filtering
    filtered_df = df[filtered_indices].copy()

    # Print denoising results
    original_size = len(df)
    filtered_size = len(filtered_df)
    print(
        f"Original points: {original_size}, Denoised points: {filtered_size}, Reduction: {100 * (1 - filtered_size / original_size):.2f}%")

    return filtered_df


# ==============
# Animation frame generation function
# ==============
def generate_png_frames(df, model_dict):
    """
    Generate animation frames of stress distribution with fixed color range.
    """
    print("Starting PNG frame generation...")

    model = model_dict['model']

    # Ensure data is organized by time step
    df = df.sort_values(by='time_step')
    time_steps = df['time_step'].unique()

    # Create plotter
    plotter = pv.Plotter(off_screen=True, window_size=(1200, 900))
    plotter.set_background(background_color)

    # Iterate over each time step
    for time_step in tqdm(time_steps, desc="Generating PNG frames"):
        # Get data for current time step
        step_df = df[df['time_step'] == time_step].copy()

        # If data points exceed limit, perform uniform downsampling
        if len(step_df) > 1_000_000:  # Adjust max points per frame
            print(f"Time step {time_step}: Downsampling (too many points)")
            indices = np.linspace(0, len(step_df) - 1, 1_000_000, dtype=int)
            step_df = step_df.iloc[indices].copy()

        # Predict stress values
        X = step_df[['x', 'y', 'z', 'sx', 'sy', 'sz']].values
        step_df['sz_pred'] = model.predict(X)

        # Create point cloud
        points = step_df[['x', 'y', 'z']].values
        point_cloud = pv.PolyData(points)
        point_cloud['Stress'] = step_df['sz_pred'].values

        # Clear and add mesh with fixed color range
        plotter.clear()
        plotter.add_mesh(
            point_cloud,
            scalars='Stress',
            point_size=point_size,
            render_points_as_spheres=True,
            cmap=cmap,
            clim=(CLIM_MIN, CLIM_MAX),  # Fixed color range
            scalar_bar_args={
                'title': f'Predicted Stress Values\nRange: [{CLIM_MIN:.6f}, {CLIM_MAX:.6f}]',
                'color': 'black',
                'vertical': False,
                'position_x': 0.1,
                'position_y': 0.05,
                'width': 0.8,
                'height': 0.1,
                'title_font_size': 14,
                'label_font_size': 12,
                'n_labels': 5,
                'fmt': '%.6f',  # 显示6位小数
            },
            show_edges=False
        )

        # Add title and axes
        plotter.add_title(f"Stress Distribution - Time Step {time_step}", font_size=16, color='black')
        plotter.add_axes(xlabel='X', ylabel='Y', zlabel='Z', color='black')

        # Set fixed view (only on first frame)
        if time_step == time_steps[0]:
            plotter.view_isometric()
            plotter.camera.zoom(1.2)

        # Save frame
        frame_file = os.path.join(png_output_dir, f"frame_{time_step:04d}.png")
        plotter.screenshot(frame_file, transparent_background=False)

    # Close plotter and generate GIF
    plotter.close()
    print(f"PNG frames saved to: {png_output_dir}")
    create_gif_animation(png_output_dir, gif_output_file)


# ==============
# Create GIF animation
# ==============
def create_gif_animation(frame_dir, output_file):
    """
    Create GIF animation from PNG frames.
    """
    print("Generating GIF animation...")

    try:
        import imageio

        frame_files = sorted(glob.glob(os.path.join(frame_dir, "frame_*.png")))
        if not frame_files:
            print("No PNG frames found!")
            return

        frames = [imageio.imread(frame) for frame in frame_files]
        imageio.mimsave(output_file, frames, fps=10)  # Adjust FPS as needed
        print(f"GIF saved to: {output_file}")

    except ImportError:
        print("Install 'imageio' to generate GIF: pip install imageio")
    except Exception as e:
        print(f"GIF error: {e}")


# ==============
# Main program
# ==============
def main():
    # Load model
    print(f"Loading model: {model_file}")
    try:
        model = load(model_file)
        model_dict = {'model': model}
        print("Model loaded successfully")
    except Exception as e:
        print(f"Model load failed: {e}")
        return

    # Load data
    print("Loading data...")
    all_data = []
    for csv_file in tqdm(csv_files, desc="Reading files"):
        try:
            df = pd.read_csv(csv_file)
            time_step = int(os.path.basename(csv_file).split('_')[-1].split('.')[0])
            df['time_step'] = time_step
            all_data.append(df)
        except Exception as e:
            print(f"Failed to read {csv_file}: {e}")

    if not all_data:
        print("No valid data!")
        return

    # Combine and clean data
    combined_df = pd.concat(all_data, ignore_index=True)
    del all_data;
    gc.collect()  # Free memory

    print(f"Original data size: {len(combined_df)}")
    combined_df = combined_df.dropna(subset=['x', 'y', 'z', 'sx', 'sy', 'sz'])
    print(f"After NaN removal: {len(combined_df)}")

    # Denoise
    combined_df = denoise_point_cloud(combined_df)

    # Generate visualization and animation
    generate_png_frames(combined_df, model_dict)
    visualize_point_cloud(combined_df, model_dict)


if __name__ == "__main__":
    main()