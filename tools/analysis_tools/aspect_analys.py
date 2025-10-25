import os
import numpy as np
import math


def calculate_rotated_bbox_aspect_ratio(corners):
    """
    计算旋转边界框的长宽比。
    :param corners: 物体四个角点 [(x1, y1), (x2, y2), (x3, y3), (x4, y4)].
    :return: 旋转边界框的长宽比 (longer side / shorter side).
    """
    # 将角点转换为 NumPy 数组
    corners = np.array(corners)

    # 计算四个角点的质心（即四个角点的平均值）
    center = np.mean(corners, axis=0)

    # 将角点移到质心
    centered_corners = corners - center

    # 计算协方差矩阵
    cov_matrix = np.cov(centered_corners.T)

    # 计算协方差矩阵的特征值（长轴和短轴的方差）
    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

    # 长轴对应最大的特征值，短轴对应最小的特征值
    major_axis = np.sqrt(np.max(eigenvalues))  # 长轴（最大特征值对应的标准差）
    minor_axis = np.sqrt(np.min(eigenvalues))  # 短轴（最小特征值对应的标准差）

    # 计算长宽比
    aspect_ratio = major_axis / minor_axis

    return aspect_ratio


def parse_dota_txt(txt_file):
    """
    解析 DOTA 类型的 TXT 文件，提取每个物体的角点坐标。
    :param txt_file: DOTA 类型的 TXT 文件路径.
    :return: 物体的长宽比列表.
    """
    aspect_ratios = []

    with open(txt_file, 'r') as file:
        lines = file.readlines()

        for line in lines:
            # 每行包含：x1 y1 x2 y2 x3 y3 x4 y4 label difficult
            parts = line.strip().split()

            # 解析四个角点
            corners = [
                (float(parts[0]), float(parts[1])),
                (float(parts[2]), float(parts[3])),
                (float(parts[4]), float(parts[5])),
                (float(parts[6]), float(parts[7]))
            ]

            # 计算物体的长宽比（旋转边界框的长宽比）
            aspect_ratio = calculate_rotated_bbox_aspect_ratio(corners)
            aspect_ratios.append(aspect_ratio)

    return aspect_ratios


def find_max_min_aspect_ratio_in_folder(folder_path):
    """
    遍历文件夹中的所有 TXT 文件，计算每个文件中物体的最大和最小长宽比。
    :param folder_path: 包含 DOTA TXT 文件的文件夹路径.
    :return: 最大和最小长宽比.
    """
    max_aspect_ratio = -math.inf
    min_aspect_ratio = math.inf

    # 获取文件夹中所有 TXT 文件
    txt_files = [f for f in os.listdir(folder_path) if f.endswith('.txt')]

    for txt_file in txt_files:
        txt_file_path = os.path.join(folder_path, txt_file)
        aspect_ratios = parse_dota_txt(txt_file_path)
        if aspect_ratios:  # 确保该文件有长宽比
            max_aspect_ratio = max(max_aspect_ratio, max(aspect_ratios))
            min_aspect_ratio = min(min_aspect_ratio, min(aspect_ratios))

    return max_aspect_ratio, min_aspect_ratio


# 你的 DOTA TXT 文件所在文件夹路径
folder_path = "/home/zhangfeng/wangjiaofeng/data/dataset-O/DOTAv1/split_ss_dota/train/annfiles/"  # 替换为实际文件夹路径

max_ratio, min_ratio = find_max_min_aspect_ratio_in_folder(folder_path)

print(f"最大长宽比: {max_ratio}")
print(f"最小长宽比: {min_ratio}")
