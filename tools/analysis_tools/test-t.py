import os
import numpy as np
from mmengine.config import Config
from mmengine.runner import Runner
import json
from scipy.stats import ttest_rel
from mmrotate.models.detectors import roi_transformer
# 注册 mmrotate 模块（必须放在最前面）
import mmrotate.models
import mmrotate.datasets
from mmdet.apis import init_detector, inference_detector
from mmrotate.datasets import build_dataset
from mmrotate.models import build_detector


# Step 1: 设置你的模型config和ckpt路径
models = {
    "MACNet": ("/home/zhangfeng/wangjiaofeng/lsk/Large-Selective-Kernel-Network/configs/kfiou/roi_trans_dkfiou_ln_mac_fpn_1x_dota_le90.py",
               "/home/zhangfeng/wangjiaofeng/lsk/Large-Selective-Kernel-Network/work_dirs/roi_trans_dkfiou_ln_mac_fpn_1x_dota_le90/epoch_12.pth"),
    # "PKINet": ("/home/zhangfeng/wangjiaofeng/lsk/Large-Selective-Kernel-Network/configs/oriented_rcnn/oriented_rcnn_pki_fpn_1x_dota_le90.py",
    #            "/home/zhangfeng/wangjiaofeng/lsk/Large-Selective-Kernel-Network/work_dirs/pkinet_t_o-rcnn_dotav1-ss.pth"),
    "LSKNet": ("/home/zhangfeng/wangjiaofeng/lsk/Large-Selective-Kernel-Network/configs/lsknet/lsk_t_fpn_1x_dota_le90.py",
                "/home/zhangfeng/wangjiaofeng/lsk/Large-Selective-Kernel-Network/work_dirs/lsk_t_fpn_1x_dota_le90_20230206-3ccee254.pth"),


}

# Step 2: 定义5折路径（假设你已经准备好了5份划分的数据）
data_folds = [f'/home/zhangfeng/wangjiaofeng/data/dataset-O/DIOR-R/split_ss_dota/dota_splits/fold_{i}' for i in range(1, 6)]
# 设置基准模型
baseline = "MACNet"
# Step 3: 存放每个模型在每个fold上的mAP结果
results = {model_name: [] for model_name in models}

for fold_idx, fold_path in enumerate(data_folds):
    print(f"\n=== Evaluating Fold {fold_idx+1} ===")

    for model_name, (cfg_path, checkpoint_path) in models.items():
        print(f"→ Evaluating {model_name} on Fold {fold_idx+1}")

        # 加载 config
        cfg = Config.fromfile(cfg_path)
        cfg.load_from = checkpoint_path
        cfg.work_dir = f'work_dirs/{model_name}_fold{fold_idx+1}'

        # 修改数据路径（适配 test_dataloader 或 data.test）
        ann_file_path = os.path.join(fold_path, 'val/annfiles/')
        img_prefix_path = os.path.join(fold_path, 'val/images/')

        if hasattr(cfg, 'test_dataloader'):
            cfg.test_dataloader.dataset.ann_file = ann_file_path
            cfg.test_dataloader.dataset.img_prefix = img_prefix_path
        else:
            cfg.data.test.ann_file = ann_file_path
            cfg.data.test.img_prefix = img_prefix_path

        if hasattr(cfg, 'test_evaluator'):
            cfg.test_evaluator.ann_file = ann_file_path
        elif hasattr(cfg, 'evaluation'):
            cfg.evaluation.ann_file = ann_file_path

        # 运行验证
        runner = Runner.from_cfg(cfg)
        val_results = runner.test()

        map_value = val_results.get('mAP', 0)
        print(f"{model_name} Fold {fold_idx+1} mAP: {map_value:.4f}")
        results[model_name].append(map_value)

# ------------------- 结果分析 -------------------

# 保存为 JSON
with open("crossval_results.json", "w") as f:
    json.dump(results, f, indent=2)

# 打印结果表格
print("\n=== Fold-wise mAP Results Table ===")
header = "Model      " + "".join([f"Fold{i + 1:<8}" for i in range(5)]) + "Mean ± Std"
print(header)
print("-" * len(header))

for model_name, fold_scores in results.items():
    mean_score = np.mean(fold_scores)
    std_score = np.std(fold_scores)
    scores_str = "".join([f"{score:<10.4f}" for score in fold_scores])
    print(f"{model_name:<10}{scores_str}{mean_score:.4f} ± {std_score:.4f}")

# t 检验
print("\n=== Paired t-test Results (vs {}) ===".format(baseline))
for model_name in models:
    if model_name == baseline:
        continue
    t_stat, p_val = ttest_rel(results[baseline], results[model_name])
    print(f"{baseline} vs {model_name}: p-value = {p_val:.4f} {' Significant' if p_val < 0.05 else ' Not significant'}")

