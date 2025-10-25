import matplotlib.pyplot as plt
import pandas as pd
import os

# 定义 DOTAv1.0 标注文件夹路径
annotation_folder = "/home/zhangfeng/wangjiaofeng/data/dataset-O/DIOR-R/split_ss_dota/train/annfiles/"


# 计算多边形面积的函数
def polygon_area(points):
    x1, y1, x2, y2, x3, y3, x4, y4 = points
    return 0.5 * abs(
        x1 * y2 + x2 * y3 + x3 * y4 + x4 * y1 - y1 * x2 - y2 * x3 - y3 * x4 - y4 * x1
    )


# 遍历文件夹中的所有标注文件
category_areas = {}
category_counts = {}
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

            if category not in category_areas:
                category_areas[category] = 0
                category_counts[category] = 0
            category_areas[category] += area
            category_counts[category] += 1

# 计算各类别的平均面积
category_avg_area = {
    category: category_areas[category] / category_counts[category]
    for category in category_areas
}

# 转换为 DataFrame 以便排序和绘图
df = pd.DataFrame(list(category_avg_area.items()), columns=["Category", "Average Area"])
df = df.sort_values(by="Average Area", ascending=False)

# 绘制柱状图
plt.figure(figsize=(12, 6))
plt.bar(df["Category"], df["Average Area"], color="lightgreen")
plt.xlabel("Category")
plt.ylabel("Average Area")
plt.title("Average Instance Area by Category in DIOR-R")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

# 保存或显示图片
output_image = "/home/zhangfeng/wangjiaofeng/lsk/Large-Selective-Kernel-Network/work_dirs/dioraverage_area_by_category.png"
plt.savefig(output_image, dpi=300)
plt.show()

print(f"The plot has been saved as {output_image}.")