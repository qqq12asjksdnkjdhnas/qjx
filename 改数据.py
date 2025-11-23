import pandas as pd
import os

# 文件目录
csv_dir = r"E:\d3plot_data\d3plot04\450"
# 要修改的列名
col_name = "bullet_velocity"
# 要设置的新值
new_value =0.04500000178813934

for i in range(42):  # 从 time_0 到 time_41 共 42 个文件
    file_stem = f"elements_d3plot_time_{i}"
    src_path = os.path.join(csv_dir, file_stem + ".csv")
    if os.path.exists(src_path):
        try:
            # 读取 CSV 文件
            df = pd.read_csv(src_path)
            # 修改指定列的值（若列不存在会抛错，与原逻辑一致）
            df[col_name] = new_value
            # 覆盖保存原文件
            df.to_csv(src_path, index=False)

            # 生成新文件名并重命名
            new_stem = f"elements_d3plot_time_{i}"
            dst_path = os.path.join(csv_dir, new_stem + ".csv")
            os.replace(src_path, dst_path)

            print(f"已处理并重命名：{dst_path}")
        except Exception as e:
            print(f"处理文件时出错：{src_path} —— {e}")
    else:
        print(f"文件不存在：{src_path}")
