import os, time
import random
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


# 适配器：从 MultiDurationGravitySpyDataset 中提取 2.0s 图像和标签
class SingleDurationAdapter(Dataset):
    def __init__(self, subset):
        self.subset = subset

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        item = self.subset[idx]
        return item["img3"], item["label"]  # 只取 2.0s


# CNN类
class SABOCNN(nn.Module):
    def __init__(self, num_classes, ch, kernel, dropout, fc):
        super().__init__()
        pad = kernel // 2

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, kernel, padding=pad),
                nn.BatchNorm2d(o),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout(dropout)
            )

        self.features = nn.Sequential(
            block(3, ch),
            block(ch, ch * 2),
            block(ch * 2, ch * 4),
            block(ch * 4, ch * 4)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(ch * 4 * 14 * 14, fc),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ===================== 模型指标计算 =====================

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, total / 1e6


def estimate_flops(model):
    """手动估算 FLOPs（无需 fvcore）"""
    ch = model.features[0][0].out_channels
    kernel = model.features[0][0].kernel_size[0]
    fc = model.classifier[1].out_features
    num_classes = model.classifier[4].out_features

    conv = 0
    conv += 224 * 224 * kernel * kernel * 3 * ch
    conv += 112 * 112 * kernel * kernel * ch * (ch * 2)
    conv += 56 * 56 * kernel * kernel * (ch * 2) * (ch * 4)
    conv += 28 * 28 * kernel * kernel * (ch * 4) * (ch * 4)
    fc1 = (ch * 4 * 14 * 14) * fc
    fc2 = fc * num_classes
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


def init_population(N, bounds):
    """在搜索空间内均匀随机初始化 N=8 个个体，每个个体对应一组超参数编码"""
    pop = np.zeros((N, len(bounds)))
    for d, (lb, ub) in enumerate(bounds):
        pop[:, d] = lb + np.random.rand(N) * (ub - lb)
    return pop


def sabo_update(X, F, bounds):
    """
    严格按作者 MATLAB 代码实现 SABO 更新（与论文 Eq(4) 的修正版本一致）：
        X_i_new = X_i + r̄_i ⊙ (1/N) Σ_{j=1}^N sign(F_i-F_j) · (X_j - v ⊙ X_i)
    其中 v ∈ {1,2}, r̄_i ~ U[0,1)
    """
    N, D = X.shape
    Xnew = np.zeros_like(X)

    for i in range(N):
        total = np.zeros(D)
        for j in range(N):
            v = np.random.randint(1, 3)                     # 标量 v ∈ {1,2}
            sign = float(np.sign(F[i] - F[j]))              # sign(F_i - F_j)
            term = sign * (X[j] - v * X[i])                 # sign·(X_j - v·X_i)
            total += term

        avg_dir = total / N                                  # (1/N) Σ
        r_vec = np.random.rand(D)                            # r̄_i ~ U[0,1)
        Xnew[i] = X[i] + r_vec * avg_dir

        # 边界处理
        np.clip(Xnew[i], [b[0] for b in bounds], [b[1] for b in bounds], out=Xnew[i])

    return Xnew


def decode(x):
    lr = float(np.clip(x[0], 1e-5, 1e-3))
    batch = max(8, int(x[1] // 8 * 8))
    dropout = float(np.clip(x[2], 0.2, 0.7))
    ch = max(8, int(x[3] // 8 * 8))
    fc = max(32, int(x[4] // 32 * 32))

    kernel_list = [3, 5, 7]
    k_idx = int(np.clip(round(x[5]), 0, 2))
    kernel = kernel_list[k_idx]

    return lr, batch, dropout, ch, fc, kernel


def fitness(x, train_set, val_set, device, num_classes):
    lr, batch, drop, ch, fc, k = decode(x)

    model = SABOCNN(num_classes, ch, k, drop, fc).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    scaler = GradScaler('cuda')
    train_loader = DataLoader(train_set, batch_size=batch, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch)

    for _ in range(5):
        model.train()
        for img, lab in train_loader:
            img, lab = img.to(device), lab.to(device)
            opt.zero_grad()

            with autocast(device_type='cuda'):
                out = model(img)
                loss = loss_fn(out, lab)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for img, lab in val_loader:
            img, lab = img.to(device), lab.to(device)
            out = model(img)
            val_loss += loss_fn(out, lab).item()

    return val_loss / len(val_loader)


def run_sabo(train_set, val_set, device, save_dir, num_classes):
    bounds = [
        (1e-5, 1e-3),  # lr
        (16, 64),       # batch
        (0.2, 0.7),     # dropout
        (16, 64),       # channels
        (128, 512),     # fc
        (0, 2)          # kernel index -> {3,5,7}
    ]

    N, T = 8, 5

    X = init_population(N, bounds)
    F = np.array([fitness(x, train_set, val_set, device, num_classes) for x in X])

    log_path = os.path.join(save_dir, "SABO_detailed_log.txt")
    with open(log_path, "w", encoding='utf-8') as log:
        log.write("=== SABO 优化详细日志 ===\n")
        log.write(f"种群大小: {N}, 最大迭代次数: {T}\n\n")
        log.write("--- 初始种群 ---\n")
        for i in range(N):
            decoded = decode(X[i])
            log.write(f"个体 {i + 1}: 原始向量={X[i]}, 解码参数={decoded}, 适应度={F[i]:.6f}\n")
            print(f"初始化 {i + 1}: 解码参数={decoded}, 适应度={F[i]:.6f}")

        # 记录全局最优
        global_best_idx = np.argmin(F)
        global_best_X = X[global_best_idx].copy()
        global_best_F = F[global_best_idx]

        for t in range(T):
            log.write(f"\n--- 第 {t + 1} 次迭代 ---\n")
            print(f"\n=== 迭代 {t + 1} ===")

            old_F = F.copy()
            Xnew = sabo_update(X, F, bounds)

            # 逐个体评估 + 贪婪选择（论文 Eq 6）
            for i in range(N):
                new_f = fitness(Xnew[i], train_set, val_set, device, num_classes)
                improved = new_f < old_F[i]
                log.write(
                    f"个体 {i + 1}: 旧适应度={old_F[i]:.6f}, 新适应度={new_f:.6f}, 改善={improved}\n")
                print(f"  个体 {i + 1}: 旧适应度={old_F[i]:.4f}, 新适应度={new_f:.4f}, 改善={improved}")
                if improved:
                    X[i] = Xnew[i]
                    F[i] = new_f

            # 更新全局最优
            best_idx = np.argmin(F)
            if F[best_idx] < global_best_F:
                global_best_F = F[best_idx]
                global_best_X = X[best_idx].copy()

            best_params = decode(X[best_idx])
            log.write(f"第 {t + 1} 次迭代最优: 适应度={F[best_idx]:.6f}, 参数={best_params}\n")
            log.write(f"全局最优适应度: {global_best_F:.6f}\n")
            print(f"第 {t + 1} 次迭代最优: 适应度={F[best_idx]:.4f}, 参数={best_params}")
            print(f"全局最优适应度: {global_best_F:.4f}")

        best_decoded = decode(global_best_X)
        log.write("\n=== 最终最优结果 (全局) ===\n")
        log.write(f"原始向量={global_best_X}, 解码参数={best_decoded}, 适应度={global_best_F:.6f}\n")
        print("\n最终最优参数 (全局):", best_decoded)

    return best_decoded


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
        os.path.join(save_dir, "SABOCNN_test_report.csv"),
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

    plt.xticks(fontsize=14, rotation=90, ha='center')
    plt.yticks(fontsize=14, rotation=0)
    plt.xlabel('Predicted Class', fontsize=30, fontweight='bold', labelpad=15)
    plt.ylabel('Actual Class', fontsize=30, fontweight='bold', labelpad=15)
    plt.title(f"SABOCNN Confusion Matrix (Counts) Acc={acc:.4f}", fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "SABO confusion_counts.png"), dpi=300)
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
    plt.title("SABOCNN Confusion Matrix (Percent)", fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "SABO confusion_percent.png"), dpi=300)
    plt.close()


# 主程序
if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    #base_dir = r"D:\dataset\H1_O3_0.9"
    #save_dir =r"E:\PycharmProjects\glitch_classification_O3\sabo_2_O3_01"
    base_dir = "/home/liujuanjuan/dataset/H1_O3_0.9"
    save_dir = "/home/liujuanjuan/gw_detect/glitch_classfication/base_cnn_sabo"
    os.makedirs(save_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 加载多时长数据集（四时长齐全）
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

    # 用 Subset 包装 + 适配器只取 2.0s 图像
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

    # === SABO 优化已注释，直接使用已找到的最优超参数 ===
    # print("=== 运行 SABO 优化 ===")
    # num_classes = len(full_dataset.class_to_idx)
    # best_params = run_sabo(train_subset, val_subset, device, save_dir, num_classes)
    # print("最佳超参数:", best_params)
    num_classes = len(full_dataset.class_to_idx)
    best_params = (0.00018116216310166093, 40, 0.27128289832834435, 32, 128, 3)
    print("使用 SABO 最优超参数:", best_params)

    lr, batch, drop, ch, fc, k = best_params

    train_loader = DataLoader(train_subset, batch_size=batch, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch)
    test_loader = DataLoader(test_subset, batch_size=batch)

    model = SABOCNN(len(full_dataset.class_to_idx), ch, k, drop, fc).to(device)

    # ---- 计算模型指标 ----
    total_params, params_m = count_parameters(model)
    total_flops, flops_g = estimate_flops(model)
    print(f"\n{'='*50}")
    print(f"模型复杂度指标:")
    print(f"  可训练参数量: {total_params:,} ({params_m:.2f} M)")
    print(f"  计算量 FLOPs: {total_flops:,} ({flops_g:.2f} G)")
    print(f"{'='*50}\n")

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=3)
    loss_fn = nn.CrossEntropyLoss()

    scaler_final = GradScaler('cuda')

    epochs = 50
    tr_loss, va_loss = [], []
    early_stop_patience = 5
    early_stop_counter = 0

    print("=== 训练最终 CNN 模型 ===")
    best_val_loss = float('inf')
    for ep in range(epochs):
        tl, ta = train_epoch(model, train_loader, opt, loss_fn, device, scaler_final)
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

        if early_stop_counter >= early_stop_patience:
            print(f"验证损失 {early_stop_patience} 轮未下降，提前停止训练")
            break

    epochs_range = range(1, len(tr_loss) + 1)
    plt.figure()
    plt.plot(epochs_range, tr_loss, label="train loss")
    plt.plot(epochs_range, va_loss, label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("SABOCNN loss")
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

    torch.save(model.state_dict(), os.path.join(save_dir, "sabocnn_model.pth"))