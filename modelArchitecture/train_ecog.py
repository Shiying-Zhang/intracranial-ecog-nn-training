"""
ECoG Neural Network Training Script
颅内脑电神经网络训练脚本
"""

import os
import numpy as np
import scipy.io as scio
from pathlib import Path
from datetime import datetime, timezone, timedelta
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
from tqdm import tqdm


class VariableLengthDataset(Dataset):
    """处理可变长度序列的数据集"""

    def __init__(self, ecog_list, feats_list):
        self.ecog_list = ecog_list
        self.feats_list = feats_list

    def __len__(self):
        return len(self.ecog_list)

    def __getitem__(self, idx):
        return torch.FloatTensor(self.ecog_list[idx]), torch.FloatTensor(self.feats_list[idx])


def variable_collate_fn(batch):
    """处理可变长度序列的collate函数"""
    ecogs, feats = zip(*batch)
    return list(ecogs), list(feats)

print("=" * 60)
print("ECoG Neural Network Training")
print("颅内脑电神经网络训练")
print("=" * 60)

# 时间
utc_now = datetime.now(timezone.utc)
cst_now = utc_now + timedelta(hours=8)
print(f"\n开始时间: {cst_now.strftime('%Y-%m-%d %H:%M:%S')}")

# 配置
DATA_DIR = Path("/home/SHBCIlab/zsy/intracranial-ecog-nn-training/ECoG_Data")
OUTPUT_DIR = Path("/home/SHBCIlab/zsy/intracranial-ecog-nn-training/modelArchitecture/output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

# 训练参数
BATCH_SIZE = 4  # 增加批次大小以充分利用GPU
EPOCHS = 100
LEARNING_RATE = 1e-5
NUM_WORKERS = 0
MAX_SAMPLES = 0  # 0表示加载所有样本

print(f"批次大小: {BATCH_SIZE}")
print(f"训练轮数: {EPOCHS}")
print(f"学习率: {LEARNING_RATE}")

# ==================== 数据加载 ====================

def load_ecog(filepath):
    """加载ECoG数据"""
    try:
        data = scio.loadmat(filepath)
        return data.get('data', None)
    except Exception as e:
        print(f"  加载失败: {e}")
    return None

def load_feats(filepath):
    """加载特征数据"""
    try:
        data = scio.loadmat(filepath)
        features = []
        target_len = None

        # 第一遍：找出所有数组的实际长度
        raw_features = {}
        for key in ['f0', 'env', 'peakRate', 'peakEnv']:
            arr = data.get(key, np.array([]))
            if arr.size > 0:
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                raw_features[key] = arr  # shape: (1, time)

        for key in ['abs_pitch', 'rel_pitch', 'change_pitch']:
            arr = data.get(key, np.array([]))
            if arr.size > 0:
                raw_features[key] = arr  # shape: (time, 10)

        # 找出所有数组的最小公共长度
        for key, arr in raw_features.items():
            if target_len is None:
                target_len = arr.shape[1] if arr.ndim == 2 and arr.shape[0] == 1 else arr.shape[0]
            else:
                arr_len = arr.shape[1] if arr.ndim == 2 and arr.shape[0] == 1 else arr.shape[0]
                target_len = min(target_len, arr_len)

        # 第二遍：截取统一长度并转换
        for key in ['f0', 'env', 'peakRate', 'peakEnv']:
            arr = raw_features.get(key)
            if arr is not None:
                arr = arr[:, :target_len]  # shape: (1, target_len)
                arr = arr.T  # shape: (target_len, 1)
                features.append(arr)

        for key in ['abs_pitch', 'rel_pitch', 'change_pitch']:
            arr = raw_features.get(key)
            if arr is not None:
                arr = arr[:target_len, :]  # shape: (target_len, 10)
                features.append(arr)

        if features:
            return np.hstack(features)
    except Exception as e:
        print(f"  加载失败: {e}")
    return None

def sync_data(ecog, feats, max_len=30000):
    """同步数据长度"""
    min_len = min(ecog.shape[1], feats.shape[0], max_len)
    return ecog[:, :min_len], feats[:min_len, :]

def load_all_data(data_dir, max_samples=4):
    """加载所有患者数据"""
    print("\n" + "=" * 60)
    print("加载数据...")
    print("=" * 60)

    all_ecog = []
    all_feats = []
    patient_info = []

    patients = sorted([p for p in os.listdir(data_dir) if p.startswith('HS')])
    print(f"找到 {len(patients)} 个患者: {patients}")

    for patient in patients:
        patient_dir = data_dir / patient
        ecog_dir = patient_dir / "ECoG"
        feats_dir = patient_dir / "Feats"

        if not ecog_dir.exists() or not feats_dir.exists():
            continue

        ecog_files = sorted([f for f in os.listdir(ecog_dir) if f.endswith('.mat')])
        print(f"\n{patient}: {len(ecog_files)} 个试次")

        loaded = 0
        for f in ecog_files:
            if max_samples > 0 and loaded >= max_samples:
                break

            ecog_path = ecog_dir / f
            base_name = f.split('_ECoG')[0]
            feats_path = feats_dir / (base_name + '_Feats.mat')

            if not feats_path.exists():
                continue

            ecog = load_ecog(ecog_path)
            feats = load_feats(feats_path)

            if ecog is not None and feats is not None:
                ecog, feats = sync_data(ecog, feats)
                print(f"  {f}: ECoG={ecog.shape}, Feats={feats.shape}")
                all_ecog.append(ecog)
                all_feats.append(feats)
                patient_info.append(patient)
                loaded += 1

    print(f"\n总共加载: {len(all_ecog)} 个样本")
    return all_ecog, all_feats, patient_info

# ==================== 数据预处理 ====================

def normalize(ecog_list, feats_list):
    """标准化（处理NaN值）"""
    print("\n数据标准化...")

    # 找出最大通道数
    max_channels = max(e.shape[0] for e in ecog_list)
    print(f"最大通道数: {max_channels}")

    # 标准化ECoG（每个样本单独标准化）
    normalized_ecog = []
    for e in ecog_list:
        e_mean, e_std = np.nanmean(e), np.nanstd(e) + 1e-8
        e_norm = (e - e_mean) / e_std
        # 填充或截断到最大通道数
        if e.shape[0] < max_channels:
            pad = np.zeros((max_channels - e.shape[0], e.shape[1]))
            e_norm = np.vstack([e_norm, pad])
        normalized_ecog.append(e_norm)

    # 标准化特征（使用nanmean/nanstd处理NaN）
    normalized_feats = []
    for f in feats_list:
        f_mean = np.nanmean(f)
        f_std = np.nanstd(f) + 1e-8
        f_norm = (f - f_mean) / f_std
        # 将NaN替换为0
        f_norm = np.nan_to_num(f_norm, nan=0.0)
        normalized_feats.append(f_norm)

    # 计算全局统计量（仅用于日志）
    all_feats = np.concatenate([f for f in feats_list], axis=0)
    feats_mean, feats_std = np.nanmean(all_feats), np.nanstd(all_feats) + 1e-8
    print(f"Feats: mean={feats_mean:.4f}, std={feats_std:.4f}")

    return normalized_ecog, normalized_feats, (feats_mean, feats_std)

# ==================== 模型定义 ====================

class ECoGEncoder(nn.Module):
    """ECoG编码器"""
    def __init__(self, in_ch=128, embed=64):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, 64, 5, 2, 2)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, 3, 2, 1)
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, 256, 3, 2, 1)
        self.bn3 = nn.BatchNorm1d(256)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(256, embed)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)

class FeatsEncoder(nn.Module):
    """特征编码器"""
    def __init__(self, in_dim=31, embed=64):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 128)
        self.fc2 = nn.Linear(128, embed)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))

class ECoGPredictor(nn.Module):
    """预测器"""
    def __init__(self, ecog_dim=64, feats_dim=64, hidden=128, out_dim=31):
        super().__init__()
        self.fc1 = nn.Linear(ecog_dim + feats_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, out_dim)
        self.dropout = nn.Dropout(0.3)

    def forward(self, e, f):
        x = torch.cat([e, f], dim=-1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        return self.fc3(x)

class ECoGModel(nn.Module):
    """完整模型"""
    def __init__(self, ecog_ch=128, feats_dim=31):
        super().__init__()
        self.ecog_enc = ECoGEncoder(ecog_ch, 64)
        self.feats_enc = FeatsEncoder(feats_dim, 64)
        self.predictor = ECoGPredictor(64, 64, 128, feats_dim)

    def forward(self, ecog, feats):
        e = self.ecog_enc(ecog)
        f = self.feats_enc(feats)
        return self.predictor(e, f)

# ==================== 训练循环 ====================

def train_epoch(model, loader, opt, crit, dev):
    model.train()
    total_loss = 0
    n = 0
    pbar = tqdm(loader, desc="Training")
    for ecog_list, feats_list in pbar:
        # 处理列表中的每个样本
        batch_losses = []
        for ecog, feats in zip(ecog_list, feats_list):
            ecog = ecog.to(dev)  # shape: (channels, time)
            feats = feats.to(dev)  # shape: (time, features)

            # 对特征沿时间维度进行平均池化
            feats_pooled = feats.mean(dim=0, keepdim=True)  # shape: (1, features)

            opt.zero_grad()
            out = model(ecog.unsqueeze(0), feats_pooled)
            # 简化的自监督目标：预测池化后的特征
            target = feats_pooled
            loss = crit(out, target)

            loss.backward()
            opt.step()

            batch_losses.append(loss.item())

        avg_batch_loss = sum(batch_losses) / len(batch_losses)
        total_loss += avg_batch_loss
        n += 1
        pbar.set_postfix({'loss': f'{avg_batch_loss:.4f}'})

    return total_loss / n

def evaluate(model, loader, crit, dev):
    model.eval()
    total_loss = 0
    n = 0
    with torch.no_grad():
        for ecog_list, feats_list in loader:
            for ecog, feats in zip(ecog_list, feats_list):
                ecog = ecog.to(dev)
                feats = feats.to(dev)
                # 对特征沿时间维度进行平均池化
                feats_pooled = feats.mean(dim=0, keepdim=True)
                out = model(ecog.unsqueeze(0), feats_pooled)
                target = feats_pooled
                total_loss += crit(out, target).item()
                n += 1
    return total_loss / n

# ==================== 主程序 ====================

def main():
    print("\n步骤1: 加载数据")
    all_ecog, all_feats, patient_info = load_all_data(DATA_DIR, max_samples=MAX_SAMPLES)

    if not all_ecog:
        print("错误: 没有加载到数据!")
        return

    # 标准化
    all_ecog, all_feats, stats = normalize(all_ecog, all_feats)

    print("\n步骤2: 创建数据集")
    ecog_tensors = [torch.FloatTensor(e) for e in all_ecog]
    feats_tensors = [torch.FloatTensor(f) for f in all_feats]

    # 使用所有样本，按8:2比例划分
    n_samples = len(ecog_tensors)
    n_train = max(1, int(n_samples * 0.8))
    n_val = max(1, n_samples - n_train)

    train_ecog = ecog_tensors[:n_train]
    train_feats = feats_tensors[:n_train]
    val_ecog = ecog_tensors[n_train:]
    val_feats = feats_tensors[n_train:]

    train_ds = VariableLengthDataset(train_ecog, train_feats)
    val_ds = VariableLengthDataset(val_ecog, val_feats)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=variable_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, collate_fn=variable_collate_fn)

    print(f"训练集: {len(train_ds)}, 验证集: {len(val_ds)}")

    print("\n步骤3: 初始化模型")
    in_ch = max(e.shape[0] for e in all_ecog)
    feats_dim = all_feats[0].shape[1]
    print(f"ECoG通道: {in_ch}, 特征维度: {feats_dim}")

    model = ECoGModel(in_ch, feats_dim).to(device)
    print(f"\n模型结构:\n{model}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n参数量: {total_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    crit = nn.MSELoss()

    # 尝试从最佳模型恢复
    best_ckpt = OUTPUT_DIR / "best_model.pt"
    start_epoch = 0
    best_loss = float('inf')
    if best_ckpt.exists():
        try:
            ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(ckpt['model'])
            opt.load_state_dict(ckpt['opt'])
            best_loss = ckpt.get('best_val_loss', float('inf'))
            start_epoch = ckpt.get('epoch', -1) + 1
            print(f"\n从 epoch {start_epoch} 恢复训练，最佳损失: {best_loss:.4f}")
        except Exception as e:
            print(f"\n无法从检查点恢复: {e}")
            print("从头开始训练...")

    print("\n步骤4: 开始训练")
    train_losses = []
    val_losses = []

    for epoch in range(start_epoch, EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        t_loss = train_epoch(model, train_loader, opt, crit, device)
        v_loss = evaluate(model, val_loader, crit, device)
        train_losses.append(t_loss)
        val_losses.append(v_loss)
        print(f"Train: {t_loss:.4f}, Val: {v_loss:.4f}")

        if v_loss < best_loss:
            best_loss = v_loss
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'opt': opt.state_dict(),
                'stats': stats,
                'best_val_loss': best_loss,
            }, OUTPUT_DIR / "best_model.pt")
            print("  [保存最佳模型]")

    print("\n步骤5: 保存结果")
    torch.save({
        'epoch': EPOCHS-1,
        'model': model.state_dict(),
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_val_loss': best_loss,
    }, OUTPUT_DIR / "final_model.pt")

    with open(OUTPUT_DIR / "training_log.txt", 'w') as f:
        f.write(f"完成时间: {cst_now.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"患者数: {len(set(patient_info))}\n")
        f.write(f"样本数: {len(all_ecog)}\n")
        f.write(f"ECoG通道: {in_ch}, 特征维度: {feats_dim}\n")
        f.write(f"轮数: {EPOCHS}, 批次: {BATCH_SIZE}, 学习率: {LEARNING_RATE}\n")
        f.write(f"最佳验证损失: {best_loss:.4f}\n")

    # 绘制训练曲线
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 5))
        plt.plot(range(1, EPOCHS+1), train_losses, 'b-', label='Train')
        plt.plot(range(1, EPOCHS+1), val_losses, 'r-', label='Val')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig(OUTPUT_DIR / "training_curves.png", dpi=150)
        plt.close()
    except:
        print("警告: 无法生成训练曲线图")

    print(f"\n结果已保存到: {OUTPUT_DIR}")
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)

if __name__ == "__main__":
    main()
