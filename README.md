# CIFAR-10 图像分类实验（当代人工智能 作业三）

本仓库包含本次实验的完整可复现代码：一个基于 PyTorch 的 CNN，在 CIFAR-10 上完成训练、验证、测试、可视化与误差分析。

## 1. 环境依赖

- Python 3.9+
- PyTorch / torchvision
- numpy、matplotlib

安装依赖：

```bash
pip install -r requirements.txt
```

## 2. 目录结构

```text
.
├── train_cifar10.py     # 训练 + 验证 + 测试 + 绘图主程序
├── requirements.txt     # 依赖列表
├── README.md            # 本说明
├── data/                # 首次运行时自动下载 CIFAR-10（无需手动上传）
└── outputs/             # 运行后自动生成
    ├── best_model.pth   # 验证集最优权重
    ├── metrics.json     # 测试准确率、每类准确率、混淆矩阵、训练历史
    ├── training_curves.png
    ├── confusion_matrix.png
    └── misclassified_examples.png
```

## 3. 运行方式

在仓库根目录执行：

```bash
python train_cifar10.py --epochs 10
```

常用参数：

- `--epochs`：训练轮数，默认 10
- `--batch-size`：批大小，默认 128
- `--val-size`：验证集大小，默认 5000（从原训练集划分）
- `--lr`：初始学习率，默认 1e-3
- `--seed`：随机种子，默认 42，保证结果可复现
- `--patience`：早停耐心值，默认 4

示例（更短的训练）：

```bash
python train_cifar10.py --epochs 5 --batch-size 256
```

## 4. 方法简述

- 数据增强：随机裁剪（padding=4）、随机水平翻转；测试时仅做 ToTensor 与归一化。
- 归一化：`mean=(0.4914, 0.4822, 0.4465)`，`std=(0.2470, 0.2435, 0.2616)`。
- 模型：VGG 风格 CNN，3 个卷积阶段（32/64/128 通道），每阶段两次卷积 + BN + ReLU + MaxPool + Dropout，最后自适应平均池化 + 全连接分类。
- 训练：AdamW（lr=1e-3，weight_decay=5e-4），CosineAnnealingLR，CrossEntropyLoss(label_smoothing=0.05)，按验证集准确率保存最优模型并早停。
- 评估：测试集总准确率、每类准确率、混淆矩阵，并抽取误分类样本可视化。

## 5. 结果

在默认参数下（seed=42，10 epochs，batch size=128），本次运行得到：

- 验证集最优准确率：76.98%（第 10 轮）
- 测试集总准确率：77.33%
- 测试集损失：0.8798
- 可训练参数：288,746

核心指标在 `outputs/metrics.json`，图表在 `outputs/` 目录。实验报告中的准确率、曲线、混淆矩阵和误分类分析均来自这些文件。

主要误分类方向：cat→dog（201 次）、dog→cat（143 次）、bird→frog（90 次）、bird→deer（81 次）。最低的每类准确率出现在 bird（59.2%）和 cat（55.9%）。

## 6. 复现说明

代码固定了随机种子；首次运行会自动下载 CIFAR-10。若无法联网，可手动将 CIFAR-10 Python 版本放到 `data/cifar-10-batches-py/` 后重新运行。
