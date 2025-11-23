import pandas as pd
import numpy as np
import gc
import os
import hdbscan
from tqdm import tqdm

def identify_regions(df):
    """识别模型中心、子弹区域、层合板边界（基于初始坐标）"""
    model_center = (df['init_x'].mean(), df['init_y'].mean(), df['init_z'].mean())
    return model_center

def extract_features_per_step(df, model_center):
    """提取速度模长、到中心距离、区域标识等特征"""
    # 计算速度模长
    df['speed_magnitude'] = np.sqrt(df['vx'] ** 2 + df['vy'] ** 2 + df['vz'] ** 2)
    # 计算节点到模型中心距离
    df['dist_to_center'] = np.sqrt(
        (df['current_x'] - model_center[0]) ** 2 +
        (df['current_y'] - model_center[1]) ** 2 +
        (df['current_z'] - model_center[2]) ** 2
    )
    # 简单区域划分（可根据业务规则细化）
    df['region'] = 'laminate'  # 默认层合板
    df.loc[df['current_z'] > 10, 'region'] = 'bullet'  # Z>10 视为子弹区域
    return df

def detect_anomalies(df):
    """6类异常判别（HDBSCAN版，优化内存）"""
    anomalies = pd.Series(False, index=df.index)

    # 1. 距离中心异常（距离 > 均值 + 2 倍标准差）
    dist_mean, dist_std = df['dist_to_center'].mean(), df['dist_to_center'].std()
    anomalies |= (df['dist_to_center'] > dist_mean + 2 * dist_std)

    # 2. Z 坐标异常（与初始 Z 差异 > 95 分位数）
    z_diff = np.abs(df['current_z'] - df['init_z'])
    anomalies |= (z_diff > z_diff.quantile(0.95))

    # 3. 速度异常（速度模长 > 均值 + 2 倍标准差）
    speed_mean, speed_std = df['speed_magnitude'].mean(), df['speed_magnitude'].std()
    anomalies |= (df['speed_magnitude'] > speed_mean + 2 * speed_std)

    # 4. 位移异常（disp_z > 均值 + 2 倍标准差）
    disp_z_mean, disp_z_std = df['disp_z'].mean(), df['disp_z'].std()
    anomalies |= (df['disp_z'] > disp_z_mean + 2 * disp_z_std)

    # 5. HDBSCAN聚类孤立点
    coords = df[['current_x', 'current_y', 'current_z']].values
    n_samples = len(coords)

    # 数据量检查：如果数据点太少，跳过HDBSCAN聚类
    if n_samples < 15:  # 增加最小样本数要求
        print(f"警告：数据点数量太少({n_samples})，跳过HDBSCAN聚类")
        pass
    else:
        # 根据数据量动态调整参数
        min_cluster_size = min(15, n_samples // 3)
        min_samples = min(5, n_samples // 5)

        # 使用HDBSCAN替代DBSCAN（移除k参数，使用动态调整的参数）
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,  # 动态调整
            min_samples=min_samples,  # 动态调整
            memory='./hdbscan_cache',  # 使用磁盘缓存
            core_dist_n_jobs=10,  # 使用多核加速
            prediction_data=True  # 添加此参数以提高稳定性
        ).fit(coords)

        anomalies |= (clusterer.labels_ == -1)  # -1为孤立点

    # 6. 局部速度突变异常（简化版：相邻时间步速度差 > 95 分位数）
    if 'speed_magnitude_prev' in df.columns:
        speed_diff = np.abs(df['speed_magnitude'] - df['speed_magnitude_prev'])
        anomalies |= (speed_diff > speed_diff.quantile(0.95))

    # 差异化判定（区分子弹与层合板区域）
    bullet_mask = (df['region'] == 'bullet')
    if bullet_mask.any():
        speed_mean_bullet = df[bullet_mask]['speed_magnitude'].mean()
        speed_std_bullet = df[bullet_mask]['speed_magnitude'].std()
        bullet_speed_anomaly = (df['speed_magnitude'] > speed_mean_bullet + 3 * speed_std_bullet)
        anomalies[bullet_mask] = anomalies[bullet_mask] | bullet_speed_anomaly

    return anomalies

def anomaly_identification_and_cleaning(all_data):
    """整合：区域识别→特征提取→异常检测→清洗"""
    # 识别模型中心（基于首时间步数据）
    first_time_step_df = all_data[all_data['time_step'] == all_data['time_step'].min()]
    model_center = identify_regions(first_time_step_df)

    print("\n开始特征提取...")
    # 逐时间步提取特征（避免内存爆炸，分组处理）
    time_steps = all_data['time_step'].unique()
    processed_data = []

    # 使用tqdm显示特征提取进度
    for time_step in tqdm(time_steps, desc="特征提取进度"):
        time_step_df = all_data[all_data['time_step'] == time_step].copy()
        # 数据块大小检查
        if len(time_step_df) < 5:
            print(f"警告：时间步 {time_step} 数据量太小({len(time_step_df)})，跳过特征提取")
            processed_data.append(time_step_df)
            continue
        processed_df = extract_features_per_step(time_step_df, model_center)
        processed_data.append(processed_df)

    all_data = pd.concat(processed_data, ignore_index=True)
    del processed_data
    gc.collect()

    print("\n开始异常检测...")
    # 异常检测（HDBSCAN优化内存）
    # 将数据按区域分块处理，避免一次性处理过大数据
    regions = all_data['region'].unique()
    all_anomalies = pd.Series(False, index=all_data.index)

    # 使用tqdm显示异常检测进度
    for region in tqdm(regions, desc="异常检测进度"):
        region_data = all_data[all_data['region'] == region]
        if len(region_data) == 0:
            continue

        # 进一步按时间步分块处理
        region_time_steps = region_data['time_step'].unique()
        for ts in region_time_steps:
            ts_data = region_data[region_data['time_step'] == ts].copy()
            if len(ts_data) == 0:
                continue

            # 检测异常
            anomalies = detect_anomalies(ts_data)
            # 更新总异常标记
            all_anomalies.loc[ts_data.index] = anomalies

    # 清洗异常值
    clean_data = all_data[~all_anomalies]
    print(f"原始数据量: {len(all_data)}, 清洗后数据量: {len(clean_data)}")
    return clean_data

def main():
    # 文件路径设置
    data_dir = r"E:\d3plot_data\d3plot04\500"
    output_dir = data_dir  # 输出到源文件夹
    os.makedirs(output_dir, exist_ok=True)

    # 读取所有 time_step 的 CSV 文件
    all_data_list = []
    for time_step in range(42):  # 假设时间步是 0 到 41
        file_path = os.path.join(data_dir, f"nodes_d3plot_time_{time_step}.csv")
        if not os.path.exists(file_path):
            print(f"警告：文件 {file_path} 不存在，跳过")
            continue
        df = pd.read_csv(file_path)
        all_data_list.append(df)

    if not all_data_list:
        print("错误：没有找到任何有效的 CSV 文件")
        return

    all_data = pd.concat(all_data_list, ignore_index=True)

    # 执行异常识别与清洗
    cleaned_data = anomaly_identification_and_cleaning(all_data)

    # 按时间步保存清洗后的数据
    print("\n开始保存清洗后的数据...")
    time_steps = cleaned_data['time_step'].unique()
    for time_step in tqdm(time_steps, desc="保存清洗后数据进度"):
        time_step_cleaned = cleaned_data[cleaned_data['time_step'] == time_step]
        output_path = os.path.join(output_dir, f"cleaned_nodes_d3plot_time_{time_step}.csv")
        time_step_cleaned.to_csv(output_path, index=False)
        print(f"已保存：{output_path}")

if __name__ == "__main__":
    main()