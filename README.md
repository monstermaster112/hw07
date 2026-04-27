# 肺炎 X 光图像分类 (Pneumonia Chest X-Ray Classification)

基于深度学习的胸部 X 光图像肺炎检测系统，使用 ResNet50 迁移学习方案实现 Normal vs Pneumonia 二分类。

## 📁 项目结构

```
hw07/
├── hw07-train.py          # 主训练脚本
├── requirements.txt        # Python 依赖包列表
├── report.md              # 完整实验报告
├── README.md              # 本文件
├── loss_acc_curve.png     # 训练/验证曲线
├── confusion_matrix.png   # 混淆矩阵
├── resnet50_pneumonia.pth # 训练好的模型权重
├── split_train/           # 训练集 (80%)
│   ├── NORMAL/
│   └── PNEUMONIA/
├── split_val/             # 验证集 (20%)
│   ├── NORMAL/
│   └── PNEUMONIA/
└── chest-xray-pneumonia/  # 原始数据集
    └── chest_xray/
        ├── train/
        ├── test/
        └── val/
```

## 🚀 快速开始

### 环境要求
- Python >= 3.8, <= 3.12 (推荐 3.10)
- PyTorch >= 2.0.0
- GPU 可选 (CUDA 加速训练)

### 本地运行

#### 1. 安装依赖
```bash
# CPU 版本
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# GPU 版本 (CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 或使用 requirements.txt
pip install -r requirements.txt
```

#### 2. 下载数据集
从 Kaggle 下载 [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia):
```bash
# 使用 kaggle CLI
kaggle datasets download paultimothymooney/chest-xray-pneumonia
unzip chest-xray-pneumonia.zip
mv chest_xray chest-xray-pneumonia/
```

或手动下载后解压到 `chest-xray-pneumonia/chest_xray/` 目录。

#### 3. 运行训练
```bash
python hw07-train.py
```

### Google Colab 运行

```python
# 1. 上传数据集或挂载 Google Drive
from google.colab import drive
drive.mount('/content/drive')

# 2. 安装依赖
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 3. 克隆代码并运行
!git clone https://your-repo-url/hw07
%cd hw07
!python hw07-train.py
```

### Kaggle Kernel 运行

Kaggle 环境已预装 PyTorch，直接运行：
```python
# 数据已在 /kaggle/input/chest-xray-pneumonia/
!cp -r /kaggle/input/chest-xray-pneumonia/chest_xray ./chest-xray-pneumonia/
!python hw07-train.py
```

## 📊 测试结果

| 指标 | 值 |
|------|-----|
| **Accuracy** | 76.44% |
| **Precision** | 72.71% |
| **Recall** | 99.74% |
| **F1 Score** | 84.11% |

**关键发现**: 模型具有极高的召回率 (99.74%)，几乎不会漏诊肺炎患者，符合医疗场景需求。

## 🔧 超参数配置

| 参数 | 值 |
|------|-----|
| 优化器 | Adam |
| 学习率 | 1e-4 |
| Batch Size | 64 |
| Epochs | 8 |
| 输入尺寸 | 224×224 |

## 📈 训练效果

- **最佳验证准确率**: 97.70%
- **训练时间**: ~10-15 分钟 (GPU) / ~2 小时 (CPU)

## 📄 文档

详细实验报告请查看 [report.md](report.md)，包含：
- 数据集统计分析
- 模型架构详解
- 训练过程可视化
- 结果分析与讨论

## 📝 License

MIT License