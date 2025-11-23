import os
import glob


def rename_files_with_pattern(directory, file_pattern, suffix_number):
    """
    根据文件模式重命名文件，添加数字后缀

    参数:
        directory: 包含文件的目录路径
        file_pattern: 文件匹配模式，如"elements_d3plot_time_*.csv"
        suffix_number: 要添加的数字后缀
    """
    # 构建完整路径模式
    pattern = os.path.join(directory, file_pattern)

    # 获取所有匹配的文件
    files = glob.glob(pattern)

    if not files:
        print(f"在目录 {directory} 中未找到匹配的文件")
        return

    print(f"找到 {len(files)} 个匹配的文件")

    # 遍历所有文件并进行重命名
    for old_file_path in files:
        # 获取文件名（不含路径）
        old_filename = os.path.basename(old_file_path)

        # 分离文件名和扩展名
        filename_without_ext, ext = os.path.splitext(old_filename)

        # 构建新文件名
        new_filename = f"{filename_without_ext}_{suffix_number}{ext}"
        new_file_path = os.path.join(directory, new_filename)

        # 重命名文件
        try:
            os.rename(old_file_path, new_file_path)
            print(f"重命名: {old_filename} -> {new_filename}")
        except Exception as e:
            print(f"重命名 {old_filename} 时出错: {e}")

    print("文件重命名完成！")


def main():
    # 设置目录、文件模式和要添加的数字
    directory = r"E:\d3plot_data\d3plot04\500"  # 修改为您的目录路径
    file_pattern = "elements_d3plot_time_*.csv"  # 可以修改为其他模式
    suffix_number = 500  # 修改为您想要添加的数字

    # 执行重命名
    rename_files_with_pattern(directory, file_pattern, suffix_number)


if __name__ == "__main__":
    main()