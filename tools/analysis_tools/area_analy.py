import os
import torch


def calculate_area(corners):
    """计算旋转矩形的面积，四个角点坐标 (x1, y1, x2, y2, x3, y3, x4, y4)"""
    x1, y1, x2, y2, x3, y3, x4, y4 = corners
    area = 0.5 * abs(x1 * y2 + x2 * y3 + x3 * y4 + x4 * y1 - (y1 * x2 + y2 * x3 + y3 * x4 + y4 * x1))
    return area


def read_txt_and_calculate_area(file_path):
    """从txt文件读取四个角点坐标并计算面积"""
    with open(file_path, 'r') as f:
        lines = f.readlines()

    areas = []
    for line in lines:
        # 去除行末尾的空白字符，并按空格拆分成各个元素
        values = line.strip().split()

        # 提取前 8 个值作为四个角点坐标
        try:
            corners = list(map(float, values[:8]))  # 只取前8个值（四个角点坐标）
            # 计算面积
            area = calculate_area(torch.tensor(corners))
            areas.append(area)
        except ValueError:
            # 如果无法转换为浮动数（例如，无法转换类别名），跳过当前行
            continue

    return areas


def get_max_min_area_in_folder(folder_path):
    """遍历文件夹中的所有txt文件，计算最大和最小面积"""
    max_area = float('-inf')
    min_area = float('inf')

    for filename in os.listdir(folder_path):
        if filename.endswith(".txt"):
            file_path = os.path.join(folder_path, filename)
            areas = read_txt_and_calculate_area(file_path)

            # 仅当 areas 非空时才进行最大值和最小值计算
            if areas:
                max_area = max(max_area, max(areas))
                min_area = min(min_area, min(areas))

    # 确保至少有一个有效的文件（areas 非空）
    if max_area == float('-inf') or min_area == float('inf'):
        raise ValueError("没有有效的面积数据，所有文件可能为空或格式错误。")

    return max_area, min_area

# 读取文件夹中的所有txt文件并计算最大和最小面积
folder_path = '/home/zhangfeng/wangjiaofeng/data/dataset-O/DIOR-R/split_ss_dota/train/annfiles/'  # 替换为实际的文件夹路径
max_area, min_area = get_max_min_area_in_folder(folder_path)

print(f"最大面积: {max_area}")
print(f"最小面积: {min_area}")