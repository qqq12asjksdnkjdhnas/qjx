from lsreader import D3plotReader, DataType as dt, D3P_Parameter
import os
import pandas as pd

# 文件路径设置
data_dir = r"E:\d3plot_data\d3plot04\500"
output_dir = data_dir  # 输出到源文件夹
os.makedirs(output_dir, exist_ok=True)

# 检查数据目录是否存在
if not os.path.exists(data_dir):
    print(f"错误：数据目录不存在 - {data_dir}")
    print("请检查路径是否正确，注意文件夹名称的拼写和大小写")
    exit(1)

# 列出目录中的所有文件，帮助调试
print(f"\n数据目录中的文件列表: {data_dir}")
all_files = os.listdir(data_dir)
for file in all_files[:10]:  # 只显示前10个文件
    print(f"  - {file}")
if len(all_files) > 10:
    print(f"  ... 还有 {len(all_files) - 10} 个文件")

# 尝试的文件扩展名（可能需要根据实际文件调整）
extensions = ["", ".d3plot", ".bin", ".dat"]

# 遍历所有d3plot文件（0到41，共42个）
for i in range(42):
    base_name = "d3plot" if i == 0 else f"d3plot{i:02}"
    found = False
    data_path = None

    # 尝试不同的扩展名
    for ext in extensions:
        test_path = os.path.join(data_dir, f"{base_name}{ext}")
        if os.path.exists(test_path):
            data_path = test_path
            found = True
            break

    if not found:
        print(f"\n文件 {base_name} 未找到，尝试了以下路径:")
        for ext in extensions:
            print(f"  - {os.path.join(data_dir, f'{base_name}{ext}')}")
        continue

    print(f"\n处理文件: {os.path.basename(data_path)}")
    print(f"文件路径: {data_path}")

    try:
        dr = D3plotReader(data_path)

        # 检查文件是否正确加载
        try:
            num_nodes = dr.get_data(dt.D3P_NUM_NODES)
            num_solid_element = dr.get_data(dt.D3P_NUM_SOLID)
            num_states = dr.get_data(dt.D3P_NUM_STATES)
            print(f"  文件信息: 节点数={num_nodes}, 单元数={num_solid_element}, 状态数={num_states}")
        except Exception as e:
            print(f"  读取文件信息错误: {e}")
            continue

        # 获取节点ID和初始坐标（只需要获取一次）
        nodes_ids = dr.get_data(dt.D3P_NODE_IDS)
        nodes_init_coor = dr.get_data(dt.D3P_NODE_INITIAL_COORDINATES, ist=0)

        # 提取初始坐标
        node_ids_list = [id for id in nodes_ids]
        node_init_coords_x = [node.x() for node in nodes_init_coor]
        node_init_coords_y = [node.y() for node in nodes_init_coor]
        node_init_coords_z = [node.z() for node in nodes_init_coor]

        for time_current in range(num_states):
            print(f"  处理时间步 {time_current}...")

            try:
                # 解析节点当前坐标、位移、速度和加速度数据
                nodes_coor = dr.get_data(dt.D3P_NODE_COORDINATES, ist=time_current)
                nodes_velocity = dr.get_data(dt.D3P_NODE_VELOCITIES, ist=time_current)
                nodes_acceleration = dr.get_data(dt.D3P_NODE_ACCELERATIONS, ist=time_current)

                # 计算位移
                node_coords_x = [node.x() for node in nodes_coor]
                node_coords_y = [node.y() for node in nodes_coor]
                node_coords_z = [node.z() for node in nodes_coor]

                node_disp_x = [current - init for current, init in zip(node_coords_x, node_init_coords_x)]
                node_disp_y = [current - init for current, init in zip(node_coords_y, node_init_coords_y)]
                node_disp_z = [current - init for current, init in zip(node_coords_z, node_init_coords_z)]

                node_velocity_x = [node.x() for node in nodes_velocity]
                node_velocity_y = [node.y() for node in nodes_velocity]
                node_velocity_z = [node.z() for node in nodes_velocity]

                node_acceleration_x = [node.x() for node in nodes_acceleration]
                node_acceleration_y = [node.y() for node in nodes_acceleration]
                node_acceleration_z = [node.z() for node in nodes_acceleration]

                # 构造节点数据，bullet_velocity固定为0.390
                node_data = {
                    'node_id': node_ids_list,
                    'init_x': node_init_coords_x,
                    'init_y': node_init_coords_y,
                    'init_z': node_init_coords_z,
                    'disp_x': node_disp_x,
                    'disp_y': node_disp_y,
                    'disp_z': node_disp_z,
                    'vx': node_velocity_x,
                    'vy': node_velocity_y,
                    'vz': node_velocity_z,
                    'ax': node_acceleration_x,
                    'ay': node_acceleration_y,
                    'az': node_acceleration_z,
                    'time_step': [time_current] * len(node_ids_list),
                    'bullet_velocity': [0.05000000074505806] * len(node_ids_list)  # 固定设置为0.390
                }

                df_node = pd.DataFrame(node_data)
                print(f'  时间步 {time_current} 的节点数据已准备')

            except Exception as e:
                print(f"  读取时间步 {time_current} 的节点数据错误: {e}")
                continue

            # 保存到CSV文件
            try:
                # 构建文件名，去除可能的扩展名
                file_base = os.path.splitext(os.path.basename(data_path))[0]
                node_csv_filename = os.path.join(output_dir, f'nodes_{file_base}_time_{time_current}.csv')

                df_node.to_csv(node_csv_filename, index=False)

                print(f'  时间步 {time_current} 的数据已保存')
            except Exception as e:
                print(f"  保存时间步 {time_current} 的数据错误: {e}")

    except Exception as e:
        print(f"处理文件 {os.path.basename(data_path)} 时出错: {e}")

print("\n处理完成")