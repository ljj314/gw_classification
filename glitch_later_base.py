import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from torch.amp import autocast, GradScaler
from collections import defaultdict

from dataset_multiduration import MultiDurationGravitySpyDataset, split_dataset_stratified

DURATION_NAMES = ["0.5s", "1.0s", "2.0s", "4.0s"]


# ===================== 适配器：提取单一时长视图 =====================
class SingleViewAdapter(Dataset):
    """从多时长数据集中提取指定时长的单张图片"""
    def __init__(self, subset, view_idx):
        self.subset = subset
        self.img_key = f"img{view_idx + 1}"

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        item = self.subset[idx]
        return item[self.img_key], item["label"]


# ===================== 基准 CNN 模型（固定架构） =====================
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


# ===================== 训练 / 评估 =====================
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


def train_model(train_loader, val_loader, num_classes, device, save_dir, duration_name):
    """训练固定架构的 CNN 模型，返回模型和最佳验证准确率"""
    model = BaseCNN(num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=5)
    loss_fn = nn.CrossEntropyLoss()
    scaler = GradScaler('cuda')

    epochs = 50
    tr_loss, va_loss = [], []
    early_stop_patience = 5
    early_stop_counter = 0
    best_val_loss = float('inf')
    best_val_acc = 0

    print(f"\n[{duration_name}] 训练基准 CNN 模型")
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
            best_val_acc = va
            early_stop_counter = 0
            torch.save(model.state_dict(), os.path.join(save_dir, f"best_model_{duration_name}.pth"))
        else:
            early_stop_counter += 1
        print(f"  [{duration_name}] Epoch {ep + 1}/{epochs} | "
              f"训练损失: {tl:.4f} 准确率: {ta:.4f} | "
              f"验证损失: {vl:.4f} 准确率: {va:.4f}")
        scheduler.step(vl)

        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)
        print(f"  ⏱ {epoch_time:.1f}s")

        if early_stop_counter >= early_stop_patience:
            print(f"  [{duration_name}] 验证损失 {early_stop_patience} 轮未下降，提前停止训练")
            break

    # 绘制损失曲线
    plt.figure()
    plt.plot(range(1, len(tr_loss) + 1), tr_loss, label="train loss")
    plt.plot(range(1, len(tr_loss) + 1), va_loss, label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"BaseCNN loss ({duration_name})")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(save_dir, f"loss_curve_{duration_name}.png"))
    plt.close()

    total_train_time = time.time() - train_start
    print(f"  [{duration_name}] 训练完成，总耗时: {total_train_time / 60:.1f} 分钟")

    pd.DataFrame([{
        "duration": duration_name,
        "total_seconds": total_train_time,
        "total_minutes": round(total_train_time / 60, 1),
        "epochs": len(epoch_times),
        "avg_epoch_seconds": round(np.mean(epoch_times), 1),
    }]).to_csv(os.path.join(save_dir, f"training_time_{duration_name}.csv"), index=False, encoding="utf-8-sig")

    # 加载最佳模型
    model.load_state_dict(torch.load(os.path.join(save_dir, f"best_model_{duration_name}.pth")))
    return model, best_val_acc


# ===================== 集成预测 =====================
def ensemble_predict(models, loaders, device):
    """
    集成多个模型的预测
    返回: (avg_prob_preds, hard_vote_preds) 两种方法的结果
    """
    all_probs = []
    for v, model in enumerate(models):
        model.eval()
        view_probs = []
        with torch.no_grad():
            for img, _ in loaders[v]:
                out = model(img.to(device))
                view_probs.append(F.softmax(out, dim=1).cpu())
        all_probs.append(torch.cat(view_probs))

    # 方法1: 平均概率 (soft voting)
    avg_probs = torch.stack(all_probs).mean(dim=0)
    preds_avg = avg_probs.argmax(dim=1).numpy()

    # 方法2: 硬投票 (hard voting)
    all_preds = torch.stack([p.argmax(dim=1) for p in all_probs])
    preds_vote = []
    for i in range(all_preds.size(1)):
        counts = torch.bincount(all_preds[:, i])
        preds_vote.append(counts.argmax().item())
    preds_vote = np.array(preds_vote)

    return preds_avg, preds_vote


# ===================== 测试与保存 =====================
def evaluate_and_save(name, preds, labels, class_names, save_dir):
    """评估预测结果并保存报告和混淆矩阵"""
    acc = accuracy_score(labels, preds)
    report = classification_report(labels, preds, target_names=class_names, output_dict=True)
    pd.DataFrame(report).transpose().to_csv(
        os.path.join(save_dir, f"report_{name}.csv"), encoding="utf-8-sig"
    )

    print(f"\n{'='*60}")
    print(f"测试集准确率: {acc:.4f} ({acc*100:.2f}%)")
    ma = report["macro avg"]
    wa = report["weighted avg"]
    print(f"Macro F1: {ma['f1-score']:.4f}  Precision: {ma['precision']:.4f}  Recall: {ma['recall']:.4f}")
    print(f"Weighted F1: {wa['f1-score']:.4f}  Precision: {wa['precision']:.4f}  Recall: {wa['recall']:.4f}")
    print(f"{'='*60}")
    print(f"\n{'类别':<25} {'Precision':<10} {'Recall':<10} {'F1':<10} {'样本数':<8}")
    print("-" * 63)
    for name in class_names:
        m = report[name]
        print(f"{name:<25} {m['precision']:<10.4f} {m['recall']:<10.4f} {m['f1-score']:<10.4f} {m['support']:<8.0f}")
    print("-" * 63)
    print(f"{'='*60}\n")

    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(20, 20))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, annot_kws={"size": 16})
    plt.xticks(fontsize=18, rotation=45)
    plt.yticks(fontsize=18, rotation=0)
    plt.xlabel('Predicted Class', fontsize=30, fontweight='bold', labelpad=15)
    plt.ylabel('Actual Class', fontsize=30, fontweight='bold', labelpad=15)
    plt.title(f"{name} Confusion Matrix (Counts) Acc={acc:.4f}", fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"confusion_counts_{name}.png"), dpi=300)
    plt.close()

    cm_p = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(20, 20))
    sns.heatmap(cm_p, annot=True, fmt='.2f', cmap='Greens',
                xticklabels=class_names, yticklabels=class_names, annot_kws={"size": 16})
    plt.xticks(fontsize=18, rotation=45)
    plt.yticks(fontsize=18, rotation=0)
    plt.xlabel('Predicted Class', fontsize=30, fontweight='bold', labelpad=15)
    plt.ylabel('Actual Class', fontsize=30, fontweight='bold', labelpad=15)
    plt.title(f"{name} Confusion Matrix (Percent)", fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"confusion_percent_{name}.png"), dpi=300)
    plt.close()

    return acc


# ===================== 主程序 =====================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    base_dir = r"G:\L1O3a"
    save_dir = r"G:\model1\SABOCNN_LATER"
    os.makedirs(save_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # ========== 1. 加载数据集 ==========
    print("=== 加载多时长数据集 ===")
    full_dataset = MultiDurationGravitySpyDataset(base_dir=base_dir, transform=transform)

    print("=== 划分数据集 (6:2:2) ===")
    train_idx, val_idx, test_idx = split_dataset_stratified(
        full_dataset, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, random_state=42,
    )

    # 打印类别分布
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
    total_train = len(train_idx)
    total_val = len(val_idx)
    total_test = len(test_idx)
    print(f"{'合计':<30} {total_train:<8} {total_val:<8} {total_test:<8} {len(full_dataset):<8}")
    print()

    num_classes = len(full_dataset.class_to_idx)
    class_names = list(full_dataset.class_to_idx.keys())

    # ========== 2. 分别为 4 个时长训练模型 ==========
    models = []
    val_accs = []

    for v in range(4):
        print(f"\n{'='*60}")
        print(f"  训练视图 {v + 1}: {DURATION_NAMES[v]}")
        print(f"{'='*60}")

        # 创建该视图的数据集
        train_view = SingleViewAdapter(Subset(full_dataset, train_idx), v)
        val_view = SingleViewAdapter(Subset(full_dataset, val_idx), v)
        test_view = SingleViewAdapter(Subset(full_dataset, test_idx), v)

        # 固定超参数训练
        batch_size = 32
        train_loader = DataLoader(train_view, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_view, batch_size=batch_size)

        model, val_acc = train_model(train_loader, val_loader, num_classes, device, save_dir, DURATION_NAMES[v])
        models.append(model)
        val_accs.append(val_acc)

        # 额外保存该视图单独的测试结果（用于对比）
        test_loader = DataLoader(test_view, batch_size=batch_size)
        test_labels = []
        test_preds = []
        model.eval()
        with torch.no_grad():
            for img, lab in test_loader:
                out = model(img.to(device))
                test_preds.extend(out.argmax(1).cpu().numpy())
                test_labels.extend(lab.numpy())
        acc = evaluate_and_save(
            f"single_{DURATION_NAMES[v]}", np.array(test_preds), np.array(test_labels),
            class_names, save_dir
        )
        print(f"[{DURATION_NAMES[v]}] 单视图测试准确率: {acc:.4f}")

    # ========== 3. 集成测试 ==========
    print(f"\n{'='*60}")
    print("  集成测试（4 视图融合）")
    print(f"{'='*60}")

    # 构建 4 个视图的测试 DataLoader
    test_loaders = []
    for v in range(4):
        test_view = SingleViewAdapter(Subset(full_dataset, test_idx), v)
        test_loaders.append(DataLoader(test_view, batch_size=32, shuffle=False))

    # 获取真实标签
    true_labels = np.array([full_dataset.samples[i]["label"] for i in test_idx])

    # 集成预测
    preds_avg, preds_vote = ensemble_predict(models, test_loaders, device)

    # 评估集成结果
    acc_avg = evaluate_and_save("ensemble_avg_prob", preds_avg, true_labels, class_names, save_dir)
    acc_vote = evaluate_and_save("ensemble_hard_vote", preds_vote, true_labels, class_names, save_dir)

    # 打印对比汇总表
    print(f"\n{'='*60}")
    print("  性能对比汇总")
    print(f"{'='*60}")
    print(f"\n{'模型':<25} {'验证准确率':<15} {'测试准确率':<15}")
    print("-" * 55)
    for v in range(4):
        report_df = pd.read_csv(os.path.join(save_dir, f"report_single_{DURATION_NAMES[v]}.csv"))
        test_acc = report_df[report_df.iloc[:, 0] == "accuracy"]["precision"].values[0]
        print(f"{DURATION_NAMES[v]:<25} {val_accs[v]:<15.4f} {test_acc:<15.4f}")
    print("-" * 55)
    print(f"{'集成(平均概率)':<25} {'-':<15} {acc_avg:<15.4f}")
    print(f"{'集成(硬投票)':<25} {'-':<15} {acc_vote:<15.4f}")
    print("-" * 55)

    print(f"\n所有结果已保存至: {save_dir}")
