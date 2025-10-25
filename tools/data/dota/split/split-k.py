import os
import shutil
import random
from pathlib import Path
from sklearn.model_selection import KFold

# 设置路径
root_dir = '/home/zhangfeng/wangjiaofeng/data/dataset-O/DOTAv1/split_ss_dota/trainval/'
output_dir = '/home/zhangfeng/wangjiaofeng/data/dataset-O/DOTAv1/split_ss_dota/dota_splits'
k = 5
random_seed = 42

# 读取所有图像文件名（不含扩展名）
image_dir = Path(root_dir) / 'images'
ann_dir = Path(root_dir) / 'annfiles'

image_names = [f.stem for f in image_dir.glob('*.png')]  # or .jpg depending on dataset
image_names.sort()

# 使用 KFold 划分
kf = KFold(n_splits=k, shuffle=True, random_state=random_seed)

for fold_idx, (_, val_indices) in enumerate(kf.split(image_names)):
    fold_name = f'fold_{fold_idx+1}'
    fold_val_dir = Path(output_dir) / fold_name / 'val'
    img_out_dir = fold_val_dir / 'images'
    ann_out_dir = fold_val_dir / 'annfiles'
    img_out_dir.mkdir(parents=True, exist_ok=True)
    ann_out_dir.mkdir(parents=True, exist_ok=True)

    for idx in val_indices:
        base_name = image_names[idx]
        # 拷贝图像文件
        for ext in ['.png', '.jpg']:
            src_img = image_dir / f"{base_name}{ext}"
            if src_img.exists():
                shutil.copy(src_img, img_out_dir / src_img.name)
                break

        # 拷贝对应的标注文件
        src_ann = ann_dir / f"{base_name}.txt"
        if src_ann.exists():
            shutil.copy(src_ann, ann_out_dir / src_ann.name)

    print(f"Fold {fold_idx+1} created with {len(val_indices)} samples.")

print(" 5-fold DOTA split complete.")