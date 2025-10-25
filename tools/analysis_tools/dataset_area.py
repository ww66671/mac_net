import matplotlib.pyplot as plt
import pandas as pd
import os

# 定义 DOTAv1.0 标注文件路径
annotation_folder = "/home/zhangfeng/wangjiaofeng/data/dataset-O/DIOR-R/split_ss_dota/train/annfiles/"

# 定义面积阈值
area_threshold = 30 * 30

# 计算多边形面积的函数
def polygon_area(points):
    x1, y1, x2, y2, x3, y3, x4, y4 = points
    return 0.5 * abs(
        x1 * y2 + x2 * y3 + x3 * y4 + x4 * y1 - y1 * x2 - y2 * x3 - y3 * x4 - y4 * x1
    )

# # 读取 DOTAv1.0 标注文件
# category_counts = {}
# for filename in os.listdir(annotation_folder):
#     file_path = os.path.join(annotation_folder, filename)
#     if not os.path.isfile(file_path):
#         continue
#
#     with open(file_path, "r") as f:
#         lines = f.readlines()
#         for line in lines:
#             line = line.strip().split()
#             if len(line) < 10:  # 跳过格式不正确的行
#                 continue
#             points = list(map(float, line[:8]))  # 提取四点坐标
#             category = line[8]  # 提取类别
#             area = polygon_area(points)  # 计算多边形面积
#
#             if category not in category_counts:
#                 category_counts[category] = 0
#             if area <= area_threshold:
#                 category_counts[category] += 1
#
# # 转换为 DataFrame 以便排序和绘图
# df = pd.DataFrame(list(category_counts.items()), columns=["Category", "Small Instances (<=30x30)"])
# df = df.sort_values(by="Small Instances (<=30x30)", ascending=False)
#
# # 绘制柱状图
# plt.figure(figsize=(12, 6))
# plt.bar(df["Category"], df["Small Instances (<=30x30)"], color="lightblue")
# plt.xlabel("Category")
# plt.ylabel("Number of Small Instances (<=30x30)")
# plt.title("Number of Small Instances by Category (Area <= 30x30 pixels)")
# plt.xticks(rotation=45, ha="right")
# plt.tight_layout()
#
# # 保存或显示图片
# output_image = "/home/zhangfeng/wangjiaofeng/lsk/Large-Selective-Kernel-Network/work_dirs/small_instances_by_category.png"
# 初始化数据存储
category_small_counts = {}  # 小实例数量
category_areas = {}  # 面积总和
category_counts = {}  # 实例总数

# 遍历标注文件
for filename in os.listdir(annotation_folder):
    file_path = os.path.join(annotation_folder, filename)
    if not os.path.isfile(file_path):
        continue

    with open(file_path, "r") as f:
        lines = f.readlines()
        for line in lines:
            line = line.strip().split()
            if len(line) < 10:  # 跳过格式不正确的行
                continue
            points = list(map(float, line[:8]))  # 提取四点坐标
            category = line[8]  # 提取类别
            area = polygon_area(points)  # 计算多边形面积

            # 更新类别数据
            if category not in category_small_counts:
                category_small_counts[category] = 0
                category_areas[category] = 0
                category_counts[category] = 0

            if area <= area_threshold:  # 小实例统计
                category_small_counts[category] += 1

            category_areas[category] += area
            category_counts[category] += 1

# 计算各类别的平均面积
category_avg_area = {
    category: category_areas[category] / category_counts[category]
    for category in category_areas
}

# 将数据转换为 DataFrame
df_small = pd.DataFrame(list(category_small_counts.items()), columns=["Category", "Small Instances"])
df_avg_area = pd.DataFrame(list(category_avg_area.items()), columns=["Category", "Average Area"])

# 合并两个数据框
df = pd.merge(df_small, df_avg_area, on="Category")

# 绘制分组柱状图
x = range(len(df))  # x轴位置
width = 0.4  # 柱状宽度

plt.figure(figsize=(14, 7))
plt.bar([i - width / 2 for i in x], df["Small Instances"], width=width, label="Small Instances (<=30x30)",
        color="lightblue")
plt.bar([i + width / 2 for i in x], df["Average Area"], width=width, label="Average Area", color="lightgreen")

# 添加标签和标题
plt.xlabel("Category")
plt.ylabel("Value")
plt.title("Small Instances Count and Average Area by Category in DOTAv1.0")
plt.xticks(x, df["Category"], rotation=45, ha="right")
plt.legend()
plt.tight_layout()

# 保存或显示图片
output_image = "/home/zhangfeng/wangjiaofeng/lsk/Large-Selective-Kernel-Network/work_dirs/dior_small_instances_and_avg_area_by_category.png"
plt.savefig(output_image, dpi=300)
plt.show()

print(f"The plot has been saved as {output_image}.")