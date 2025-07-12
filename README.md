# mac_net

## Abstract

Remote sensing object detection (RSOD) is a cornerstone of Earth observation, vital for tasks ranging from environmental monitoring to infrastructure analysis. However, the unique perspective of remote sensing imagery, characterized by a bird’s-eye view and broad spatial coverage, creates distinct challenges in reliably detecting small and high-aspect-ratio objects due to feature attenuation and localization errors. To address these limitations, we propose the Multi-Axis Convolution Network (MACNet), a novel architecture designed to enhance feature representation for small objects and improve shape discrimination for high-aspect-ratio objects. MACNet introduces two innovative modules: the Large-Kernel Dual-Branch (LKDB) module, which utilizes large-kernel convolutions and parallel spatial and channel attention mechanisms to enhance contextual understanding and mitigate feature degradation in small objects; and the Direction-aware Convolution (DC) module, employing dual orthogonal strip convolutions to capture distinctive shape patterns that is crucial for high-aspect-ratio targets. Additionally, we propose a Dynamically weighted KFIoU (DKFIoU) loss function to dynamically balance the contribution of center point loss and IoU loss. DKFIoU adaptively weights the center point loss and a Gaussian-approximated IoU based on object size and aspect ratio, thereby improving the detection of high-aspect-ratio objects and prioritizing small objects by reducing localization errors. Comprehensive evaluations on the benchmark datasets demonstrate that MACNet significantly outperforms current state-of-the-art methods, particularly for small and high-aspect-ratio objects. Ablation studies provide valuable insights into the efficacy of our proposed components.
## Introduction

The master branch is built on MMRotate which works with **PyTorch 1.6+**.

MACNet backbone code is placed under mmrotate/models/backbones/, and the train configure files are placed under configs/macnet/ 



## Installation

MMRotate depends on [PyTorch](https://pytorch.org/), [MMCV](https://github.com/open-mmlab/mmcv) and [MMDetection](https://github.com/open-mmlab/mmdetection).
Below are quick steps for installation.
Please refer to [Install Guide](https://mmrotate.readthedocs.io/en/latest/install.html) for more detailed instruction.

```shell
conda create --name openmmlab python=3.8 -y
conda activate openmmlab
conda install pytorch==1.8.0 torchvision==0.9.0 cudatoolkit=10.2 -c pytorch
pip install -U openmim
mim install mmcv-full
mim install mmdet
pip install -v -e .
```

## Get Started

Please see [get_started.md](docs/en/get_started.md) for the basic usage of MMRotate.
We provide [colab tutorial](demo/MMRotate_Tutorial.ipynb), and other tutorials for:

- [learn the basics](docs/en/intro.md)
- [learn the config](docs/en/tutorials/customize_config.md)
- [customize dataset](docs/en/tutorials/customize_dataset.md)
- [customize model](docs/en/tutorials/customize_models.md)
- [useful tools](docs/en/tutorials/useful_tools.md)



## Results and models


DOTA1.0

|           Model            |  mAP  | Angle | lr schd | Batch Size |                                      Configs                                      |
|:--------------------------:|:-----:|:-----:|:-------:|:----------:|:---------------------------------------------------------------------------------:|
|           MACNet           | 77.68 | le90  |   1x    |     2      |             [roi_trans_dkfiou_ln_mac_fpn_1x_dota_le90]                            |


DIOR-R

|             Model             |    mAP    | Angle | lr schd | Batch Size |                                    Configs                                    |
|:-----------------------------:|:---------:| :---: | :-----: |:----------:|:-----------------------------------------------------------------------------:|
|            MACNet             |   68.47   | le90  |   1x    |     2      |                  [roi_trans_dkfiou_ln_mac_fpn_1x_dior_le90]                   |

HRSC2016 

|                    Model                     | mAP(07) | Angle | lr schd | Batch Size |                  Configs                   |
|:--------------------------------------------:|:-------:|:-----:| :-----: |:----------:|:------------------------------------------:|
| [RTMDet-l](https://arxiv.org/abs/2212.07784) |  90.60  | le90  |   3x    |     -      |                     -                      |
|  [ReDet](https://arxiv.org/abs/2103.07733)   |  90.46  | le90  |   3x    |    2\*4    |      [redet_re50_refpn_3x_hrsc_le90]       |
|                    MACNet                    |  90.7   | le90  |   3x    |     2      | [roi_trans_dkfiou_ln_mac_fpn_3x_hrsc_le90] |

