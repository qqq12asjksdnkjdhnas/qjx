from lsreader import D3plotReader, DataType as dt
import os
import pandas as pd

DEFAULT_DATA_DIR = r"E:\d3plot_data\d3plot04\500"
EXTENSIONS = ["", ".d3plot", ".bin", ".dat"]
BULLET_VELOCITY = 0.05000000074505806


def split_coordinates(nodes):
    return (
        [node.x() for node in nodes],
        [node.y() for node in nodes],
        [node.z() for node in nodes],
    )


def build_node_data(
    node_ids,
    node_init_coords,
    node_coords,
    node_velocity,
    node_acceleration,
    time_step,
    bullet_velocity=BULLET_VELOCITY,
):
    node_ids_list = [node_id for node_id in node_ids]
    init_x, init_y, init_z = split_coordinates(node_init_coords)
    current_x, current_y, current_z = split_coordinates(node_coords)
    velocity_x, velocity_y, velocity_z = split_coordinates(node_velocity)
    acceleration_x, acceleration_y, acceleration_z = split_coordinates(node_acceleration)

    return {
        'node_id': node_ids_list,
        'init_x': init_x,
        'init_y': init_y,
        'init_z': init_z,
        'current_x': current_x,
        'current_y': current_y,
        'current_z': current_z,
        'disp_x': [current - init for current, init in zip(current_x, init_x)],
        'disp_y': [current - init for current, init in zip(current_y, init_y)],
        'disp_z': [current - init for current, init in zip(current_z, init_z)],
        'vx': velocity_x,
        'vy': velocity_y,
        'vz': velocity_z,
        'ax': acceleration_x,
        'ay': acceleration_y,
        'az': acceleration_z,
        'time_step': [time_step] * len(node_ids_list),
        'bullet_velocity': [bullet_velocity] * len(node_ids_list),
    }


def main(data_dir=DEFAULT_DATA_DIR, output_dir=None):
    output_dir = output_dir or data_dir
    os.makedirs(output_dir, exist_ok=True)

    # 检查数据目录是否存在
    if not os.path.exists(data_dir):
        print(f"错误：数据目录不存在 - {data_dir}")
        print("请检查路径是否正确，注意文件夹名称的拼写和大小写")
        raise SystemExit(1)

    # 列出目录中的所有文件，帮助调试
    print(f"\n数据目录中的文件列表: {data_dir}")
    all_files = os.listdir(data_dir)
    for file in all_files[:10]:  # 只显示前10个文件
        print(f"  - {file}")
    if len(all_files) > 10:
        print(f"  ... 还有 {len(all_files) - 10} 个文件")

    # 遍历所有d3plot文件（0到41，共42个）
    for i in range(42):
        base_name = "d3plot" if i == 0 else f"d3plot{i:02}"
        found = False
        data_path = None

        # 尝试不同的扩展名
        for ext in EXTENSIONS:
            test_path = os.path.join(data_dir, f"{base_name}{ext}")
            if os.path.exists(test_path):
                data_path = test_path
                found = True
                break

        if not found:
            print(f"\n文件 {base_name} 未找到，尝试了以下路径:")
            for ext in EXTENSIONS:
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

            for time_current in range(num_states):
                print(f"  处理时间步 {time_current}...")

                try:
                    # 解析节点当前坐标、位移、速度和加速度数据
                    nodes_coor = dr.get_data(dt.D3P_NODE_COORDINATES, ist=time_current)
                    nodes_velocity = dr.get_data(dt.D3P_NODE_VELOCITIES, ist=time_current)
                    nodes_acceleration = dr.get_data(dt.D3P_NODE_ACCELERATIONS, ist=time_current)
                    node_data = build_node_data(
                        nodes_ids,
                        nodes_init_coor,
                        nodes_coor,
                        nodes_velocity,
                        nodes_acceleration,
                        time_current,
                    )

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


if __name__ == "__main__":
    main()