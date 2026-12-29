import os, time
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
        imgs = torch.stack([item["img1"], item["img2"], item["img3"], item["img4"]], dim=0)
        return imgs, item["label"]


# CNN-BiLSTM 混合模型（SABO 可搜 ch、kernel、bilstm_hidden、dropout）
class CNNBiLSTM(nn.Module):
    """
    CNN 部分：4 个独立卷积分支，每个分支 4 个卷积块
    （Conv2d + ReLU + MaxPool2d(2)），无 BN
    通道：3 → ch → ch*2 → ch*4 → ch*4
    BiLSTM 部分：隐藏单元 bilstm_hidden，双向 → 输出 bilstm_hidden*2
    分类器：Linear(bilstm_hidden*2, num_classes)，可选 Dropout
    """
    def __init__(self, num_classes, ch, kernel, bilstm_hidden, dropout):
        super().__init__()
        pad = kernel // 2

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, kernel_size=kernel, padding=pad),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        def make_branch():
            return nn.Sequential(
                block(3, ch),
                block(ch, ch * 2),
                block(ch * 2, ch * 4),
                block(ch * 4, ch * 4),
                nn.Flatten(),
            )

        self.branches = nn.ModuleList([make_branch() for _ in range(4)])
        self.bilstm_hidden = bilstm_hidden
        cnn_feat_dim = ch * 4 * 14 * 14

        self.bilstm = nn.LSTM(
            input_size=cnn_feat_dim,
            hidden_size=bilstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        if dropout > 0:
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(bilstm_hidden * 2, num_classes),
            )
        else:
            self.classifier = nn.Linear(bilstm_hidden * 2, num_classes)

    def forward(self, x):
        B, T, C, H, W = x.shape
        branch_out = []
        for t in range(T):
            out = self.branches[t](x[:, t, :, :, :])
            branch_out.append(out)
        x = torch.stack(branch_out, dim=1)

        out, _ = self.bilstm(x)
        # 前后向各自最后一步拼接，确保双向都看过完整 4 个视图
        h_fwd_last = out[:, -1, :self.bilstm_hidden]
        h_bwd_last = out[:, 0, self.bilstm_hidden:]
        last_out = torch.cat([h_fwd_last, h_bwd_last], dim=-1)

        return self.classifier(last_out)


# ===================== 模型指标计算 =====================

def count_parameters(model):
    """计算可训练参数量（返回 M 为单位的值）"""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, total / 1e6


def estimate_flops(model, batch_size=1, device='cpu'):
    """
    估算模型 FLOPs
    优先使用 fvcore 精确计算，否则手动估算
    """
    # 从模型中提取架构参数（两个路径都需要）
    ch = model.branches[0][0][0].out_channels
    kernel = model.branches[0][0][0].kernel_size[0]
    bilstm_hidden = model.bilstm.hidden_size
    if isinstance(model.classifier, nn.Sequential):
        num_classes = model.classifier[-1].out_features
    else:
        num_classes = model.classifier.out_features
    cnn_feat_dim = ch * 4 * 14 * 14

    # fvcore 不统计 BiLSTM，需手动补上
    lstm_flops = 2 * 4 * (4 * bilstm_hidden * cnn_feat_dim + 4 * bilstm_hidden * bilstm_hidden)

    if _FV_CORE_AVAILABLE:
        try:
            dummy = torch.randn(batch_size, 4, 3, 224, 224).to(device)
            flops = FlopCountAnalysis(model, dummy)
            total = flops.total() + lstm_flops
            return total, total / 1e9
        except Exception as e:
            print(f"  fvcore 计算 FLOPs 失败 ({e})，使用估算方式")

    # 手动估算（从模型中提取架构参数）
    # CNN 部分：4 个独立分支，每个分支 4 个 Conv2d
    conv_flops_per_branch = 0
    conv_flops_per_branch += 224 * 224 * kernel * kernel * 3 * ch
    conv_flops_per_branch += 112 * 112 * kernel * kernel * ch * (ch * 2)
    conv_flops_per_branch += 56 * 56 * kernel * kernel * (ch * 2) * (ch * 4)
    conv_flops_per_branch += 28 * 28 * kernel * kernel * (ch * 4) * (ch * 4)
    total_conv_flops = 4 * conv_flops_per_branch

    # classifier FLOPs
    classifier_flops = (bilstm_hidden * 2) * num_classes

    total = total_conv_flops + lstm_flops + classifier_flops
    return total, total / 1e9


def measure_inference_time(model, loader, device, num_samples=500):
    """测量单样本平均推理时间（ms），取中位数以减少波动"""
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


# ===================== SABO 算法 =====================
def init_population(N, bounds):
    pop = np.zeros((N, len(bounds)))
    for d, (lb, ub) in enumerate(bounds):
        pop[:, d] = lb + np.random.rand(N) * (ub - lb)
    return pop


def sabo_update(X, F, bounds):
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

        np.clip(Xnew[i], [b[0] for b in bounds], [b[1] for b in bounds], out=Xnew[i])
        # NaN 防护：如果出现 NaN 则回退到当前位置
        if np.any(np.isnan(Xnew[i])):
            Xnew[i] = X[i].copy()

    return Xnew


def decode(x):
    lr = float(np.clip(x[0], 1e-5, 1e-3))
    batch = max(8, int(x[1] // 8 * 8))
    ch = max(8, int(x[2] // 8 * 8))

    kernel_list = [3, 5, 7]
    k_idx = int(np.clip(round(x[3]), 0, 2))
    kernel = kernel_list[k_idx]

    bilstm_hidden = max(32, int(x[4] // 32 * 32))
    dropout = float(np.clip(x[5], 0, 0.5))

    return lr, batch, ch, kernel, bilstm_hidden, dropout


def fitness(x, train_set, val_set, device, num_classes):
    lr, batch, ch, kernel, bilstm_hidden, dropout = decode(x)

    model = CNNBiLSTM(num_classes, ch, kernel, bilstm_hidden, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    train_loader = DataLoader(train_set, batch_size=batch, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch)

    scaler = GradScaler('cuda')
    for _ in range(5):
        model.train()
        for imgs, lab in train_loader:
            imgs, lab = imgs.to(device), lab.to(device)
            opt.zero_grad()

            with autocast(device_type='cuda'):
                out = model(imgs)
                loss = loss_fn(out, lab)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for imgs, lab in val_loader:
            imgs, lab = imgs.to(device), lab.to(device)
            out = model(imgs)
            val_loss += loss_fn(out, lab).item()

    avg_loss = val_loss / len(val_loader)
    if np.isnan(avg_loss) or np.isinf(avg_loss):
        return float('inf')
    return avg_loss


def run_sabo(train_set, val_set, device, save_dir, num_classes):
    bounds = [
        (1e-5, 1e-3),   # lr
        (16, 40),        # batch 16-40
        (16, 48),         # ch (base channels) 16-48
        (0, 2),          # kernel index -> {3,5,7}
        (128, 256),      # bilstm_hidden
        (0, 0.5),        # dropout
    ]

    N, T = 8, 5

    X = init_population(N, bounds)
    F = np.array([fitness(x, train_set, val_set, device, num_classes) for x in X])

    log_path = os.path.join(save_dir, "SABO_detailed_log.txt")
    with open(log_path, "w", encoding='utf-8') as log:
        log.write("=== SABO 优化日志 (CNN-BiLSTM) ===\n")
        log.write(f"种群大小: {N}, 最大迭代次数: {T}\n\n")
        log.write("--- 初始种群 ---\n")
        for i in range(N):
            decoded = decode(X[i])
            log.write(f"个体 {i + 1}: 原始向量={X[i]}, 解码参数={decoded}, 适应度={F[i]:.6f}\n")
            print(f"初始化 {i + 1}: 解码参数={decoded}, 适应度={F[i]:.6f}")

        global_best_idx = np.argmin(F)
        global_best_X = X[global_best_idx].copy()
        global_best_F = F[global_best_idx]

        for t in range(T):
            log.write(f"\n--- 第 {t + 1} 次迭代 ---\n")
            print(f"\n=== 迭代 {t + 1} ===")

            old_F = F.copy()
            Xnew = sabo_update(X, F, bounds)

            for i in range(N):
                new_f = fitness(Xnew[i], train_set, val_set, device, num_classes)
                improved = new_f < old_F[i]
                log.write(
                    f"个体 {i + 1}: 旧适应度={old_F[i]:.6f}, 新适应度={new_f:.6f}, 改善={improved}\n")
                print(f"  个体 {i + 1}: 旧适应度={old_F[i]:.4f}, 新适应度={new_f:.4f}, 改善={improved}")
                if improved:
                    X[i] = Xnew[i]
                    F[i] = new_f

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


# ===================== 训练 / 评估 =====================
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
        os.path.join(save_dir, "CNNBiLSTM_test_report.csv"),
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
    plt.title(f"CNNBiLSTM Confusion Matrix (Counts) Acc={acc:.4f}", fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "CNNBiLSTM confusion_counts.png"), dpi=300)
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
    plt.title("CNNBiLSTM Confusion Matrix (Percent)", fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "CNNBiLSTM confusion_percent.png"), dpi=300)
    plt.close()


# 主程序
if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    base_dir = "/home/liujuanjuan/dataset/H1_O3_0.9"
    save_dir = "/home/liujuanjuan/gw_detect/glitch_classfication/cnn_bilstm_sabo_00"
    #base_dir = r"D:\dataset\H1_O3_0.9"
    #save_dir = r"E:\PycharmProjects\glitch_classification_O3\cnn_bilstm_sabo_03"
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

    train_subset = MultiViewAdapter(Subset(full_dataset, train_idx))
    val_subset = MultiViewAdapter(Subset(full_dataset, val_idx))
    test_subset = MultiViewAdapter(Subset(full_dataset, test_idx))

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

    num_classes = len(full_dataset.class_to_idx)

    print("=== 运行 SABO 优化 (CNN-BiLSTM) ===")
    #best_params = run_sabo(train_subset, val_subset, device, save_dir, num_classes)
    best_params =(6.750277604651747e-05, 16, 16, 5, 192, 0.15585553804470548)
    print("最佳超参数:", best_params)

    lr, batch, ch, kernel, bilstm_hidden, dropout = best_params

    train_loader = DataLoader(train_subset, batch_size=batch, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch)
    test_loader = DataLoader(test_subset, batch_size=batch)

    model = CNNBiLSTM(num_classes, ch, kernel, bilstm_hidden, dropout).to(device)

    # ---- 计算模型指标 ----
    total_params, params_m = count_parameters(model)
    total_flops, flops_g = estimate_flops(model, batch_size=1, device=device)
    print(f"\n{'='*50}")
    print(f"模型复杂度指标:")
    print(f"  可训练参数量: {total_params:,} ({params_m:.2f} M)")
    print(f"  计算量 FLOPs: {total_flops:,} ({flops_g:.2f} G)")
    print(f"{'='*50}\n")

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=5)
    loss_fn = nn.CrossEntropyLoss()

    scaler_final = GradScaler('cuda')

    epochs = 70
    tr_loss, va_loss = [], []
    early_stop_patience = 7
    early_stop_counter = 0

    print("=== 训练最终 CNN-BiLSTM 模型 ===")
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
    plt.title("CNN-BiLSTM loss")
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

    torch.save(model.state_dict(), os.path.join(save_dir, "cnn_bilstm_sabo_model.pth"))
