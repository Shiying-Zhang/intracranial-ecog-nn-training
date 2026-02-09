# 颅内脑电神经网络模型训练架构部署与优化项目

## 项目简介

本项目旨在设计合适的数据结构与计算架构，用于高效部署基于颅内脑电（ECoG）的大规模神经网络模型训练。

## 项目结构

```
├── modelArchitecture/          # 模型架构与训练代码
│   ├── 25-10-30 22tokenizer.pt        # Tokenizer模型文件
│   ├── 25-10-30 22tokenizercheckpoint.pt  # Tokenizer检查点
│   ├── train-fast-Copy1.ipynb          # 训练Notebook
│   └── training_curves_new.svg         # 训练曲线可视化
│
├── projectData/               # 训练数据集（12GB，需从魔塔下载）
│   └── ECoG_Data/
│       ├── HS10/              # 患者HS10的脑电数据
│       ├── HS11/              # 患者HS11的脑电数据
│       ├── HS30/              # 患者HS30的脑电数据
│       └── HS31/              # 患者HS31的脑电数据
│
└── projectIntroduction/       # 项目文档
    └── 颅内脑电神经网络模型训练架构部署与优化任务书.md
```

## 数据集说明

### 术中颅内脑电预训练数据集

| 数据类型 | 格式 | 说明 |
|---------|------|------|
| 原始脑电数据 | .npy (float16) | 200例模拟患者，128/256电极，4-6试次组 |
| 电极特征数据 | .npy (float16) | 每患者每电极41维特征 |
| 行为特征数据 | .npy (float16) | 每患者100维，100Hz |
| 脑电自回归特征 | .npy (float16) | 每患者每电极6维，400Hz |

### 长期植入训练数据集

| 数据类型 | 格式 | 说明 |
|---------|------|------|
| 原始脑电数据 | .npy (float16) | 1例模拟患者，512电极，100天数据 |
| 行为特征数据 | .npy (float16) | 每患者100维，100Hz |

## 模型架构

输入格式：`通道数 × 3000时间点 + 通道数 × 41特征`

输出格式：
- 行为特征：100特征 × 10时间点
- 脑电自回归特征：通道数 × 40时间点

输入通道模式：
- 连续16电极（4×4 patch）
- 随机16电极
- 全部电极（128/256/512）

## 获取数据集

大型数据集（12GB）托管在魔搭社区（ModelScope），请访问：

**[ECoG数据集下载页面](https://www.modelscope.cn/datasets/Shiying-Zhang/intracranial-ecog-data)**

或者使用ModelScope SDK：

```python
from modelscope import snapshot_download

data_path = snapshot_download(
    repo_id='Shiying-Zhang/intracranial-ecog-data',
    revision='master'
)
```

## 许可证

Apache License 2.0

## 作者

- Shiying-Zhang (ouzhang57@gmail.com)