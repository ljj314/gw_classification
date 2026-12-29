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


# 适配器：从 MultiDurationGravitySpyDataset 中提取 0.5s 图像和标签
class SingleDurationAdapter(Dataset):
    def __init__(self, subset):
        self.subset = subset

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        item = self.subset[idx]
        return item["img1"], item["label"]  # 只取 0.5s


# 基准 CNN 模型（固定架构，不搜索超参数）
class BaseCNN(nn.Module):
    """
    表 4-1 CNN 网络结构
    特征提取器：4个卷积块，每个为 Conv2d(5×5, padding=2) + BN + ReLU + MaxPool2d(2) + Dropout(0.5)
    通道数：3 → 16 → 32 → 64 → 64
    输入 224×224 → 经过 4 次池化 → 14×14
    分类器：Linear(12544, 256) + ReLU + Dropout(0.5) + Linear(256, C)
    """
    def __init__(self, num_classes):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, kernel_size=5, padding=2),
                nn.BatchNorm2d(o),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout(0.5)
            )

        self.features = nn.Sequential(
            block(3, 16),
            block(16, 32),
            block(32, 64),
            block(64, 64),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 14 * 14, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ===================== 模型指标计算 =====================

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, total / 1e6


def estimate_flops(model, batch_size=1, device='cpu'):
    if _FV_CORE_AVAILABLE:
        try:
            dummy = torch.randn(batch_size, 3, 224, 224).to(device)
            flops = FlopCountAnalysis(model, dummy)
            total = flops.total()
            return total, total / 1e9
        except Exception as e:
            print(f"  fvcore 计算 FLOPs 失败 ({e})，使用估算方式")
    conv = 0
    # Conv at pre-pooling resolution (padding preserves spatial size)
    conv += 224 * 224 * 5 * 5 * 3 * 16
    conv += 112 * 112 * 5 * 5 * 16 * 32
    conv += 56 * 56 * 5 * 5 * 32 * 64
    conv += 28 * 28 * 5 * 5 * 64 * 64
    fc1 = 12544 * 256
    fc2 = 256 * 23
    total = conv + fc1 + fc2
    return total, total / 1e9


def measure_inference_time(model, loader, device, num_samples=500):
    model.eval()
    times = []
    count = 0
    with torch.no_grad():
        for img, _ in loader:
            img = img.to(device)
            bs = img.size(0)
            if count == 0:
                for _ in range(10):
                    _ = model(img)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(img)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            times.append(elapsed / bs)
            count += bs
            if count >= num_samples:
                break
    times_ms = np.array(times) * 1000
    return float(np.median(times_ms)), float(np.mean(times_ms)), float(np.std(times_ms))


def train_epoch(model, loader, opt, loss_fn, device, scaler):
    model.train()
    loss_sum, correct, total = 0, 0, 0
    for img, lab in loader:
        img, lab = img.to(device), lab.to(device)
        opt.zero_grad()

        with autocast(device_type='cuda'):
            out = model(img)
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
        for img, lab in loader:
            img, lab = img.to(device), lab.to(device)
            out = model(img)
            loss_sum += loss_fn(out, lab).item()
            correct += (out.argmax(1) == lab).sum().item()
            total += lab.size(0)
    return loss_sum / len(loader), correct / total


def test_and_save(model, loader, dataset, save_dir, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for img, lab in loader:
            out = model(img.to(device))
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
        os.path.join(save_dir, "BaseCNN_test_report.csv"),
        encoding="utf-8-sig"
    )

    # 控制台输出详细指标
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

    plt.xticks(fontsize=18, rotation=45)
    plt.yticks(fontsize=18, rotation=0)
    plt.xlabel('Predicted Class', fontsize=30, fontweight='bold', labelpad=15)
    plt.ylabel('Actual Class', fontsize=30, fontweight='bold', labelpad=15)
    plt.title(f"BaseCNN Confusion Matrix (Counts) Acc={acc:.4f}", fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "BaseCNN confusion_counts.png"), dpi=300)
    plt.close()

    cm_p = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(20, 20))
    sns.heatmap(cm_p, annot=True, fmt='.2f', cmap='Greens',
                xticklabels=dataset.class_to_idx.keys(),
                yticklabels=dataset.class_to_idx.keys(),
                annot_kws={"size": 16})

    plt.xticks(fontsize=18, rotation=45)
    plt.yticks(fontsize=18, rotation=0)
    plt.xlabel('Predicted Class', fontsize=30, fontweight='bold', labelpad=15)
    plt.ylabel('Actual Class', fontsize=30, fontweight='bold', labelpad=15)
    plt.title("BaseCNN Confusion Matrix (Percent)", fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "BaseCNN confusion_percent.png"), dpi=300)
    plt.close()


# 主程序
if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    base_dir = r"D:\dataset\H1_O3_0.9"
    save_dir = r"E:\PycharmProjects\glitch_classification_O3\base_cnn_0_5"
    os.makedirs(save_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 加载多时长数据集
    print("=== 加载多时长数据集 ===")
    full_dataset = MultiDurationGravitySpyDataset(
        base_dir=base_dir,
        transform=transform,
    )

    # 按 6:2:2 分层划分
    print("=== 划分数据集 (6:2:2) ===")
    train_idx, val_idx, test_idx = split_dataset_stratified(
        full_dataset,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        random_state=42,
    )

    # 用 Subset 包装 + 适配器只取 0.5s 图像
    train_subset = SingleDurationAdapter(Subset(full_dataset, train_idx))
    val_subset = SingleDurationAdapter(Subset(full_dataset, val_idx))
    test_subset = SingleDurationAdapter(Subset(full_dataset, test_idx))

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

    batch_size = 32
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size)
    test_loader = DataLoader(test_subset, batch_size=batch_size)

    num_classes = len(full_dataset.class_to_idx)
    model = BaseCNN(num_classes).to(device)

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

    print("=== 训练基准 CNN 模型（0.5s）===")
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
    plt.title("BaseCNN loss (0.5s)")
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

    torch.save(model.state_dict(), os.path.join(save_dir, "base_cnn_model.pth"))
