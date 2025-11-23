import pandas as pd
import numpy as np
import os
import warnings
from tqdm import tqdm
import time

# 忽略特定警告
warnings.filterwarnings("ignore", category=RuntimeWarning)

# 配置路径和参数
base_dir = r"E:\d3plot_data\d3plot04\output"
output_dir = os.path.join(base_dir, "element_averages")
time_steps = range(42)  # 从time_0到time_41

# 确保目录存在
os.makedirs(output_dir, exist_ok=True)

# 查找单元索引文件
element_index_file = os.path.join(base_dir, "element_nodes.csv")
if not os.path.exists(element_index_file):
    raise FileNotFoundError(f"找不到单元索引文件: {element_index_file}")

print(f"找到单元索引文件: {element_index_file}")

# 读取单元节点索引文件
print(f"读取单元索引文件: {element_index_file}")

# 安全读取CSV文件 - 只加载需要的列
try:
    # 先读取列名
    col_names = pd.read_csv(element_index_file, nrows=0).columns.tolist()

    # 识别需要的列
    element_id_col = None
    node_columns = []

    for col in col_names:
        if "ElementID" in col or "Element" in col:
            element_id_col = col
        elif "NodeIDList" in col or "NodeID" in col or "Node" in col:
            node_columns.append(col)

    if not element_id_col:
        element_id_col = col_names[0]

    if not node_columns:
        # 如果找不到节点列，假设第2-9列是节点ID
        node_columns = col_names[1:9] if len(col_names) >= 9 else col_names[1:]

    # 只读取需要的列
    usecols = [element_id_col] + node_columns
    element_df = pd.read_csv(element_index_file, usecols=usecols, low_memory=False)

    # 重命名列
    element_df = element_df.rename(columns={element_id_col: 'ElementID'})

    print(f"使用节点列: {node_columns}")

except Exception as e:
    print(f"读取单元索引文件时出错: {str(e)}")
    # 使用更简单的方法作为后备
    element_df = pd.read_csv(element_index_file, low_memory=False)
    node_columns = element_df.columns[1:9] if len(element_df.columns) >= 9 else element_df.columns[1:]
    element_df = element_df.rename(columns={element_df.columns[0]: 'ElementID'})
    print(f"使用默认列名: {node_columns}")


# 更健壮的节点ID处理
def safe_convert_to_int(x):
    """安全地将值转换为整数"""
    try:
        return int(float(x))
    except (ValueError, TypeError):
        return 0


# 处理节点ID列
print("处理节点ID列...")
start_time = time.time()

# 并行处理节点ID转换
for col in node_columns:
    element_df[col] = element_df[col].apply(safe_convert_to_int)
    # 将0值替换为NaN
    element_df[col] = element_df[col].replace(0, np.nan)

# 移除所有节点ID都为NaN的行
element_df = element_df.dropna(subset=node_columns, how='all').reset_index(drop=True)

print(f"处理后剩余单元数: {len(element_df)}")
print(f"节点ID处理耗时: {time.time() - start_time:.2f}秒")

# 重塑数据结构以提高效率
print("重塑数据结构...")
start_time = time.time()

# 创建长格式的数据结构
element_ids = []
node_ids = []

# 准备数据
for _, row in element_df.iterrows():
    element_id = row['ElementID']
    for col in node_columns:
        node_id = row[col]
        if pd.notna(node_id):
            element_ids.append(element_id)
            node_ids.append(node_id)

# 创建映射关系DataFrame
element_node_map = pd.DataFrame({
    'ElementID': element_ids,
    'node_id': node_ids
})

# 移除重复项
element_node_map = element_node_map.drop_duplicates()

print(f"重塑数据结构耗时: {time.time() - start_time:.2f}秒")
print(f"映射关系记录数: {len(element_node_map)}")

# 释放不需要的内存
del element_df, element_ids, node_ids

# 处理每个时间步
for time_index in tqdm(time_steps, desc="处理时间步"):
    # 构建节点文件路径
    node_file = os.path.join(base_dir, f"nodes_d3plot_time_{time_index}.csv")

    if not os.path.exists(node_file):
        print(f"\n警告: 节点文件不存在 - {node_file}")
        continue

    try:
        start_time = time.time()
        # 读取节点数据 - 只读取需要的列
        required_columns = ['node_id', 'init_x', 'init_y', 'init_z',
                            'current_x', 'current_y', 'current_z',
                            'disp_x', 'disp_y', 'disp_z',
                            'vx', 'vy', 'vz']

        # 尝试读取列名
        try:
            node_cols = pd.read_csv(node_file, nrows=0).columns.tolist()
            available_cols = [col for col in required_columns if col in node_cols]

            # 如果缺少关键列，跳过
            if 'node_id' not in available_cols:
                print(f"\n警告: 节点文件 {node_file} 缺少node_id列，跳过处理")
                continue
        except:
            available_cols = required_columns

        # 读取数据
        node_df = pd.read_csv(node_file, usecols=available_cols, low_memory=False)

        # 安全处理node_id列
        node_df['node_id'] = node_df['node_id'].apply(safe_convert_to_int)
        # 移除无效节点ID
        node_df = node_df[node_df['node_id'] != 0]

        # 如果节点数据为空，跳过
        if node_df.empty:
            print(f"\n警告: 节点文件 {node_file} 没有有效数据，跳过处理")
            continue

        # 合并单元-节点映射和节点数据
        merged_df = pd.merge(element_node_map, node_df, on='node_id', how='left')

        # 按单元ID分组计算平均值
        grouped = merged_df.groupby('ElementID')

        # 准备结果字典
        result_data = {'ElementID': list(grouped.groups.keys())}

        # 计算平均值
        for col in available_cols:
            if col != 'node_id':
                result_data[f'avg_{col}'] = grouped[col].mean().values

        # 添加有效节点计数
        result_data['num_valid_nodes'] = grouped['node_id'].count().values

        # 创建结果DataFrame
        result_df = pd.DataFrame(result_data)

        # 保存结果
        output_file = os.path.join(output_dir, f"elements_d3plot_time_{time_index}.csv")
        result_df.to_csv(output_file, index=False)

        print(f"\n时间步 {time_index} 处理完成: 单元数={len(result_df)}, "
              f"耗时={time.time() - start_time:.2f}秒, 保存到: {output_file}")

    except Exception as e:
        print(f"\n处理时间步 {time_index} 时出错: {str(e)}")
        import traceback

        traceback.print_exc()
        continue

print("\n处理完成! 所有时间步的单元平均值已保存到:", output_dir)