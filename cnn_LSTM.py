import os
import time
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from torch.amp import autocast, GradScaler

from dataset_multiduration import MultiDurationGravitySpyDataset, split_dataset_stratified

try:
    from fvcore.nn import FlopCountAnalysis
    _FV_CORE_AVAILABLE = True
except ImportError:
    _FV_CORE_AVAILABLE = False


# 适配器：返回所有 4 个时长的图像，叠成序列 (4, 3, 224, 224)
class MultiViewAdapter(Dataset):
    def __init__(self, subset):
        self.subset = subset

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        item = self.subset[idx]
        # 将 4 张图堆叠为序列: (4, 3, 224, 224)
        imgs = torch.stack([item["img1"], item["img2"], item["img3"], item["img4"]], dim=0)
        return imgs, item["label"]


# CNN-LSTM 混合模型（中间融合：4 个独立 CNN 分支 + 单向 LSTM）
class CNNLSTM(nn.Module):
    """
    CNN 部分：4 个独立卷积分支，每个分支 4 个卷积块
    （Conv2d 5×5, padding=2 + ReLU + MaxPool2d(2)），无 BN、无 Dropout
    通道：3 → 16 → 32 → 64 → 64，输入 224×224 → 14×14
    LSTM 部分：隐藏单元 256，单向 → 输出 256
    分类器：Linear(256, num_classes)
    """
    def __init__(self, num_classes):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        def make_branch():
            return nn.Sequential(
                block(3, 16),
                block(16, 32),
                block(32, 64),
                block(64, 64),
                nn.Flatten(),  # (B, 64, 14, 14) → (B, 12544)
            )

        # 4 个独立 CNN 分支
        self.branches = nn.ModuleList([make_branch() for _ in range(4)])

        self.lstm = nn.LSTM(
            input_size=12544,
            hidden_size=256,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )

        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        # x: (B, 4, 3, 224, 224)
        B, T, C, H, W = x.shape
        # 每个视图通过独立 CNN 分支
        branch_out = []
        for t in range(T):
            out = self.branches[t](x[:, t, :, :, :])  # (B, 12544)
            branch_out.append(out)
        x = torch.stack(branch_out, dim=1)            # (B, 4, 12544)

        # LSTM: out (B, 4, 256)，取最后时间步
        out, _ = self.lstm(x)
        last_out = out[:, -1, :]                      # (B, 256)

        return self.classifier(last_out)              # (B, num_classes)


# ===================== 模型指标计算 =====================

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, total / 1e6


def _lstm_flops():
    """LSTM FLOPs: fvcore 不统计 LSTM，手动计算（MACs 约定，与 fvcore 一致）"""
    return 4 * (4 * 256 * 12544 + 4 * 256 * 256)


def estimate_flops(model, batch_size=1, device='cpu'):
    # fvcore 不统计 LSTM，需手动补上
    lstm_flops = _lstm_flops()

    if _FV_CORE_AVAILABLE:
        try:
            dummy = torch.randn(batch_size, 4, 3, 224, 224).to(device)
            flops = FlopCountAnalysis(model, dummy)
            total = flops.total() + lstm_flops
            return total, total / 1e9
        except Exception as e:
            print(f"  fvcore 计算 FLOPs 失败 ({e})，使用估算方式")

    # CNN: 4 branches × 4 conv2d(5×5), fixed 3→16→32→64→64 (MACs 约定)
    if isinstance(model.classifier, nn.Sequential):
        num_classes = model.classifier[-1].out_features
    else:
        num_classes = model.classifier.out_features

    conv_flops_per_branch = 0
    conv_flops_per_branch += 224 * 224 * 5 * 5 * 3 * 16
    conv_flops_per_branch += 112 * 112 * 5 * 5 * 16 * 32
    conv_flops_per_branch += 56 * 56 * 5 * 5 * 32 * 64
    conv_flops_per_branch += 28 * 28 * 5 * 5 * 64 * 64
    total_conv_flops = 4 * conv_flops_per_branch

    # classifier (Linear: in × out, MACs 约定)
    classifier_flops = 256 * num_classes

    total = total_conv_flops + lstm_flops + classifier_flops
    return total, total / 1e9


def measure_inference_time(model, loader, device, num_samples=500):
    model.eval()
    times = []
    count = 0
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(device)
            batch_size = imgs.size(0)
            if count == 0:
                for _ in range(10):
                    _ = model(imgs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(imgs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            times.append(elapsed / batch_size)
            count += batch_size
            if count >= num_samples:
                break
    times_ms = np.array(times) * 1000
    return float(np.median(times_ms)), float(np.mean(times_ms)), float(np.std(times_ms))


def train_epoch(model, loader, opt, loss_fn, device, scaler):
    model.train()
    loss_sum, correct, total = 0, 0, 0
    for imgs, lab in loader:
        imgs, lab = imgs.to(device), lab.to(device)
        opt.zero_grad()

        with autocast(device_type='cuda'):
            out = model(imgs)
            loss = loss_fn(out, lab)

        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        loss_sum += loss.item()
        correct += (out.argmax(1) == lab).sum().item()
        total += lab.size(0)
    return loss_sum / len(loader), correct / total


def eval_epoch(model, loader, loss_fn, device):
    model.eval()
    loss_sum, correct, total = 0, 0, 0
    with torch.no_grad():
        for imgs, lab in loader:
            imgs, lab = imgs.to(device), lab.to(device)
            out = model(imgs)
            loss_sum += loss_fn(out, lab).item()
            correct += (out.argmax(1) == lab).sum().item()
            total += lab.size(0)
    return loss_sum / len(loader), correct / total


def test_and_save(model, loader, dataset, save_dir, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for imgs, lab in loader:
            out = model(imgs.to(device))
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(lab.numpy())

    acc = accuracy_score(labels, preds)
    class_names = list(dataset.class_to_idx.keys())

    report_dict = classification_report(
        labels, preds,
        target_names=class_names,
        output_dict=True
    )
    pd.DataFrame(report_dict).transpose().to_csv(
        os.path.join(save_dir, "CNNLSTM_test_report.csv"),
        encoding="utf-8-sig"
    )

    print(f"\n{'='*60}")
    print(f"测试集准确率: {acc:.4f} ({acc*100:.2f}%)")
    ma = report_dict["macro avg"]
    wa = report_dict["weighted avg"]
    print(f"Macro F1: {ma['f1-score']:.4f}  Precision: {ma['precision']:.4f}  Recall: {ma['recall']:.4f}")
    print(f"Weighted F1: {wa['f1-score']:.4f}  Precision: {wa['precision']:.4f}  Recall: {wa['recall']:.4f}")
    print(f"{'='*60}")
    print(f"\n{'类别':<25} {'Precision':<10} {'Recall':<10} {'F1':<10} {'样本数':<8}")
    print("-" * 63)
    for name in class_names:
        m = report_dict[name]
        print(f"{name:<25} {m['precision']:<10.4f} {m['recall']:<10.4f} {m['f1-score']:<10.4f} {m['support']:<8.0f}")
    print("-" * 63)
    print(f"{'='*60}\n")

    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(20, 20))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=dataset.class_to_idx.keys(),
                yticklabels=dataset.class_to_idx.keys(),
                annot_kws={"size": 16})

    plt.xticks(fontsize=14, rotation=90, ha='center')
    plt.yticks(fontsize=14, rotation=0)
    plt.xlabel('Predicted Class', fontsize=30, fontweight='bold', labelpad=15)
    plt.ylabel('Actual Class', fontsize=30, fontweight='bold', labelpad=15)
    plt.title(f"CNNLSTM Confusion Matrix (Counts) Acc={acc:.4f}", fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "CNNLSTM confusion_counts.png"), dpi=300)
    plt.close()

    cm_p = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(20, 20))
    sns.heatmap(cm_p, annot=True, fmt='.2f', cmap='Greens',
                xticklabels=dataset.class_to_idx.keys(),
                yticklabels=dataset.class_to_idx.keys(),
                annot_kws={"size": 16})

    plt.xticks(fontsize=14, rotation=90, ha='center')
    plt.yticks(fontsize=14, rotation=0)
    plt.xlabel('Predicted Class', fontsize=30, fontweight='bold', labelpad=15)
    plt.ylabel('Actual Class', fontsize=30, fontweight='bold', labelpad=15)
    plt.title("CNNLSTM Confusion Matrix (Percent)", fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "CNNLSTM confusion_percent.png"), dpi=300)
    plt.close()


# 主程序
if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    base_dir = "/home/liujuanjuan/dataset/H1_O3_0.9"
    save_dir = "/home/liujuanjuan/gw_detect/glitch_classfication/cnn_lstm_00"
    os.makedirs(save_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    print("=== 加载多时长数据集 ===")
    full_dataset = MultiDurationGravitySpyDataset(
        base_dir=base_dir,
        transform=transform,
    )

    print("=== 划分数据集 (6:2:2) ===")
    train_idx, val_idx, test_idx = split_dataset_stratified(
        full_dataset,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        random_state=42,
    )

    # 使用 MultiViewAdapter 返回 4 张图序列
    train_subset = MultiViewAdapter(Subset(full_dataset, train_idx))
    val_subset = MultiViewAdapter(Subset(full_dataset, val_idx))
    test_subset = MultiViewAdapter(Subset(full_dataset, test_idx))

    print(f"训练集: {len(train_subset)}, 验证集: {len(val_subset)}, 测试集: {len(test_subset)}")

    # 输出每个类别的样本分布
    from collections import defaultdict
    split_counts = defaultdict(lambda: {"train": 0, "val": 0, "test": 0})
    for idx in train_idx:
        split_counts[full_dataset.samples[idx]["label_name"]]["train"] += 1
    for idx in val_idx:
        split_counts[full_dataset.samples[idx]["label_name"]]["val"] += 1
    for idx in test_idx:
        split_counts[full_dataset.samples[idx]["label_name"]]["test"] += 1

    print("\n=== 各类别样本分布 ===")
    print(f"{'类别':<30} {'训练集':<8} {'验证集':<8} {'测试集':<8} {'合计':<8}")
    print("-" * 62)
    for label in sorted(split_counts.keys()):
        c = split_counts[label]
        total = c["train"] + c["val"] + c["test"]
        print(f"{label:<30} {c['train']:<8} {c['val']:<8} {c['test']:<8} {total:<8}")
    print("-" * 62)
    print(f"{'合计':<30} {len(train_idx):<8} {len(val_idx):<8} {len(test_idx):<8} {len(full_dataset):<8}")
    print()

    batch_size = 16
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size)
    test_loader = DataLoader(test_subset, batch_size=batch_size)

    num_classes = len(full_dataset.class_to_idx)
    model = CNNLSTM(num_classes).to(device)

    # ---- 计算模型指标 ----
    total_params, params_m = count_parameters(model)
    total_flops, flops_g = estimate_flops(model, batch_size=1, device=device)
    print(f"\n{'='*50}")
    print(f"模型复杂度指标:")
    print(f"  可训练参数量: {total_params:,} ({params_m:.2f} M)")
    print(f"  计算量 FLOPs: {total_flops:,} ({flops_g:.2f} G)")
    print(f"{'='*50}\n")

    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=5)
    loss_fn = nn.CrossEntropyLoss()

    scaler = GradScaler('cuda')

    epochs = 50
    tr_loss, va_loss = [], []
    early_stop_patience = 7
    early_stop_counter = 0

    print("=== 训练 CNN-LSTM 模型 ===")
    best_val_loss = float('inf')
    train_start = time.time()
    epoch_times = []
    for ep in range(epochs):
        epoch_start = time.time()
        tl, ta = train_epoch(model, train_loader, opt, loss_fn, device, scaler)
        vl, va = eval_epoch(model, val_loader, loss_fn, device)
        tr_loss.append(tl)
        va_loss.append(vl)
        if vl < best_val_loss:
            best_val_loss = vl
            early_stop_counter = 0
            torch.save(model.state_dict(),
                       os.path.join(save_dir, "best_model.pth"))
        else:
            early_stop_counter += 1
        print(
            f"Epoch {ep + 1}/{epochs} | "
            f"训练损失: {tl:.4f} 准确率: {ta:.4f} | "
            f"验证损失: {vl:.4f} 准确率: {va:.4f}"
        )
        scheduler.step(vl)

        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)
        print(f"  ⏱ {epoch_time:.1f}s")

        if early_stop_counter >= early_stop_patience:
            print(f"验证损失 {early_stop_patience} 轮未下降，提前停止训练")
            break

    total_train_time = time.time() - train_start
    print(f"\n=== 训练完成，总耗时: {total_train_time / 60:.1f} 分钟 ===")

    pd.DataFrame([{
        "total_seconds": total_train_time,
        "total_minutes": round(total_train_time / 60, 1),
        "epochs": len(epoch_times),
        "avg_epoch_seconds": round(np.mean(epoch_times), 1),
    }]).to_csv(os.path.join(save_dir, "training_time.csv"), index=False, encoding="utf-8-sig")

    epochs_range = range(1, len(tr_loss) + 1)
    plt.figure()
    plt.plot(epochs_range, tr_loss, label="train loss")
    plt.plot(epochs_range, va_loss, label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("CNN-LSTM loss")
    plt.legend()
    plt.grid()

    plt.savefig(os.path.join(save_dir, "loss_curve.png"))
    plt.close()

    print("=== 测试 ===")
    model.load_state_dict(torch.load(os.path.join(save_dir, "best_model.pth"), weights_only=True))
    test_and_save(model, test_loader, full_dataset, save_dir, device)
    print("=== 测试完成 ===")

    # ---- 测量单样本推理时间 ----
    print("\n=== 测量单样本推理时间 ===")
    infer_median, infer_mean, infer_std = measure_inference_time(
        model, test_loader, device, num_samples=500
    )
    print(f"  单样本推理时间（中位数）: {infer_median:.3f} ms")
    print(f"  单样本推理时间（均值）  : {infer_mean:.3f} ms")
    print(f"  标准差                  : {infer_std:.3f} ms")

    # ---- 保存综合指标 ----
    metrics = {
        "trainable_params": total_params,
        "trainable_params_M": round(params_m, 2),
        "flops": total_flops,
        "flops_G": round(flops_g, 2),
        "inference_time_median_ms": round(infer_median, 3),
        "inference_time_mean_ms": round(infer_mean, 3),
        "inference_time_std_ms": round(infer_std, 3),
    }
    pd.DataFrame([metrics]).to_csv(
        os.path.join(save_dir, "model_metrics.csv"), index=False, encoding="utf-8-sig"
    )
    print(f"\n模型综合指标已保存至 {os.path.join(save_dir, 'model_metrics.csv')}")

    torch.save(model.state_dict(), os.path.join(save_dir, "cnn_lstm_model.pth"))
