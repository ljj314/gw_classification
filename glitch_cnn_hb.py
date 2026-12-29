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


# 适配器：将 0.5s/1.0s/2.0s/4.0s 四张图拼成 2×2 网格 (3, 224, 224)
class GridAdapter(Dataset):
    def __init__(self, subset):
        self.subset = subset

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        item = self.subset[idx]
        # 每张图从 224×224 缩放到 112×112
        imgs = []
        for key in ["img1", "img2", "img3", "img4"]:
            img = item[key].unsqueeze(0)  # (1, 3, 224, 224)
            img = nn.functional.interpolate(img, size=(112, 112), mode='bilinear', align_corners=False)
            imgs.append(img.squeeze(0))   # (3, 112, 112)

        # 拼成 2×2:
        #   img1 (0.5s) | img2 (1.0s)
        #   img3 (2.0s) | img4 (4.0s)
        top = torch.cat([imgs[0], imgs[1]], dim=2)     # (3, 112, 224)
        bottom = torch.cat([imgs[2], imgs[3]], dim=2)  # (3, 112, 224)
        grid = torch.cat([top, bottom], dim=1)          # (3, 224, 224)

        return grid, item["label"]


# CNN-HB 模型（2×2 网格拼接输入，4 个时长融合为单张图）
class CNN_HB(nn.Module):
    """
    特征提取器：4个卷积块，每个为 Conv2d(5×5, padding=2) + BN + ReLU + MaxPool2d(2) + Dropout(0.5)
    通道数：3 → 16 → 32 → 64 → 64
    输入 224×224 → 14×14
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
    """计算可训练参数量（返回 M 为单位的值）"""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, total / 1e6


def estimate_flops(model, batch_size=1, device='cpu'):
    """估算模型 FLOPs"""
    ch_in = 3
    feat_dim = 64 * 14 * 14
    classifier_in = 256

    conv_flops = 0
    conv_flops += 224 * 224 * 5 * 5 * 3 * 16      # block1: 3→16
    conv_flops += 112 * 112 * 5 * 5 * 16 * 32      # block2: 16→32
    conv_flops += 56 * 56 * 5 * 5 * 32 * 64        # block3: 32→64
    conv_flops += 28 * 28 * 5 * 5 * 64 * 64        # block4: 64→64
    classifier_flops = feat_dim * classifier_in + classifier_in * 22  # 22 classes

    total = conv_flops + classifier_flops
    return total, total / 1e9


def measure_inference_time(model, loader, device, num_samples=500):
    """测量单样本平均推理时间（ms），取中位数以减少波动"""
    model.eval()
    times = []
    count = 0
    with torch.no_grad():
        for img, _ in loader:
            img = img.to(device)
            batch_size = img.size(0)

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

            times.append(elapsed / batch_size)
            count += batch_size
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
        os.path.join(save_dir, "CNN_HB_test_report.csv"),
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
    plot_confusion_matrices(cm, class_names, acc, save_dir, prefix="CNN_HB")

    return acc, report_dict


def plot_confusion_matrices(cm, class_names, acc, save_dir, prefix="CNN_HB"):
    """绘制计数和百分比两个混淆矩阵"""
    plt.figure(figsize=(20, 20))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                annot_kws={"size": 16})

    plt.xticks(fontsize=18, rotation=45)
    plt.yticks(fontsize=18, rotation=0)
    plt.xlabel('Predicted Class', fontsize=30, fontweight='bold', labelpad=15)
    plt.ylabel('Actual Class', fontsize=30, fontweight='bold', labelpad=15)
    plt.title(f"{prefix} Confusion Matrix (Counts) Acc={acc:.4f}", fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix} confusion_counts.png"), dpi=300)
    plt.close()

    cm_p = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(20, 20))
    sns.heatmap(cm_p, annot=True, fmt='.2f', cmap='Greens',
                xticklabels=class_names,
                yticklabels=class_names,
                annot_kws={"size": 16})

    plt.xticks(fontsize=18, rotation=45)
    plt.yticks(fontsize=18, rotation=0)
    plt.xlabel('Predicted Class', fontsize=30, fontweight='bold', labelpad=15)
    plt.ylabel('Actual Class', fontsize=30, fontweight='bold', labelpad=15)
    plt.title(f"{prefix} Confusion Matrix (Percent)", fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix} confusion_percent.png"), dpi=300)
    plt.close()


# 主程序
if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    base_dir = r"/home/liujuanjuan/dataset/H1_O3_0.9"
    save_dir = "/home/liujuanjuan/gw_detect/glitch_classfication/cnn_base_hb"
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

    # 用 GridAdapter 将 4 张图拼成 2×2 网格
    train_subset = GridAdapter(Subset(full_dataset, train_idx))
    val_subset = GridAdapter(Subset(full_dataset, val_idx))
    test_subset = GridAdapter(Subset(full_dataset, test_idx))

    print(f"训练集: {len(train_subset)}, 验证集: {len(val_subset)}, 测试集: {len(test_subset)}")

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
    model = CNN_HB(num_classes).to(device)

    # ---- 模型复杂度指标 ----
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
    tr_acc, va_acc = [], []  # 记录每轮准确率
    early_stop_patience = 7
    early_stop_counter = 0

    print("=== 训练 CNN-HB 模型 ===")
    best_val_loss = float('inf')
    for ep in range(epochs):
        tl, ta = train_epoch(model, train_loader, opt, loss_fn, device, scaler)
        vl, va = eval_epoch(model, val_loader, loss_fn, device)
        tr_loss.append(tl)
        va_loss.append(vl)
        tr_acc.append(ta)
        va_acc.append(va)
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

        if early_stop_counter >= early_stop_patience:
            print(f"验证损失 {early_stop_patience} 轮未下降，提前停止训练")
            break

    epochs_range = range(1, len(tr_loss) + 1)

    # ---- 保存每轮训练指标到 CSV ----
    epoch_metrics = pd.DataFrame({
        "epoch": epochs_range,
        "train_loss": tr_loss,
        "val_loss": va_loss,
        "train_acc": tr_acc,
        "val_acc": va_acc,
    })
    epoch_metrics.to_csv(
        os.path.join(save_dir, "CNN_HB_epoch_metrics.csv"),
        index=False, encoding="utf-8-sig"
    )

    # ---- 损失曲线 ----
    plt.figure()
    plt.plot(epochs_range, tr_loss, label="train loss")
    plt.plot(epochs_range, va_loss, label="val loss")
    plt.xticks(epochs_range)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("CNN-HB loss")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(save_dir, "loss_curve.png"))
    plt.close()

    # ---- 准确率曲线 ----
    plt.figure()
    plt.plot(epochs_range, tr_acc, label="train acc")
    plt.plot(epochs_range, va_acc, label="val acc")
    plt.xticks(epochs_range)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("CNN-HB accuracy")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(save_dir, "accuracy_curve.png"))
    plt.close()

    print("=== 测试 ===")
    model.load_state_dict(torch.load(os.path.join(save_dir, "best_model.pth"), weights_only=True))
    # test_and_save 返回准确率和分类报告
    acc, report_dict = test_and_save(model, test_loader, full_dataset, save_dir, device)
    print("=== 测试完成 ===")

    # ---- 测量单样本推理时间 ----
    print("\n=== 测量单样本推理时间 ===")
    infer_median, infer_mean, infer_std = measure_inference_time(
        model, test_loader, device, num_samples=500
    )
    print(f"  单样本推理时间（中位数）: {infer_median:.3f} ms")
    print(f"  单样本推理时间（均值）  : {infer_mean:.3f} ms")
    print(f"  标准差                  : {infer_std:.3f} ms")

    # ---- 保存综合指标到 CSV ----
    metrics = {
        "trainable_params": total_params,
        "trainable_params_M": round(params_m, 2),
        "flops": total_flops,
        "flops_G": round(flops_g, 2),
        "test_accuracy": acc,
        "inference_time_median_ms": round(infer_median, 3),
        "inference_time_mean_ms": round(infer_mean, 3),
        "inference_time_std_ms": round(infer_std, 3),
    }
    pd.DataFrame([metrics]).to_csv(
        os.path.join(save_dir, "model_metrics.csv"), index=False, encoding="utf-8-sig"
    )
    print(f"模型综合指标已保存至 {os.path.join(save_dir, 'model_metrics.csv')}")

    # ---- 保存所有指标到 pickle (.p) 文件 ----
    import pickle
    all_results = {
        "model_name": "CNN_HB",
        "class_names": list(full_dataset.class_to_idx.keys()),
        "num_classes": num_classes,
        "epochs_trained": len(tr_loss),
        "best_val_loss": best_val_loss,
        "epoch_metrics": epoch_metrics,
        "model_metrics": metrics,
    }
    pkl_path = os.path.join(save_dir, "glitch_cnn_hb.p")
    with open(pkl_path, "wb") as f:
        pickle.dump(all_results, f)
    print(f"训练指标已保存至 {pkl_path}")

    torch.save(model.state_dict(), os.path.join(save_dir, "cnn_hb_model.pth"))
