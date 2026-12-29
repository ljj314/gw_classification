"""
ConvNeXt V2-Tiny-LSTM 的 SABO 超参数搜索 + 完整训练评估。

搜索空间（4 维）：
  1. 学习率 (lr)
  2. Batch size
  3. LSTM 隐藏单元数 (lstm_hidden)
  4. Dropout 率

ConvNeXt V2-Tiny 主干结构固定（四独立分支不共享参数），
SABO 仅搜索融合层和训练相关的超参数。

注意：
  ConvNeXt V2-Tiny 四分支合计 ~112.87M 参数，SABO 适应度评估中
  每个候选需训练 5 个 epoch，计算开销远大于自建 CNN 的 SABO。
  若训练时间过长，可适当减小种群数 N 或迭代数 T。

依赖：
    pip install timm fvcore seaborn scikit-learn pandas matplotlib pillow
"""

import copy
import json
import os
import random
import time
from collections import defaultdict
from contextlib import nullcontext

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import timm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

from dataset_multiduration import (
    MultiDurationGravitySpyDataset,
    split_dataset_stratified,
)

try:
    from fvcore.nn import FlopCountAnalysis

    _FV_CORE_AVAILABLE = True
except ImportError:
    _FV_CORE_AVAILABLE = False


# =============================================================================
# 固定实验配置（SABO 不搜索的部分）
# =============================================================================
SEED = 42
IMAGE_SIZE = 224
NUM_VIEWS = 4

BACKBONE_NAME = "convnextv2_tiny.fcmae_ft_in22k_in1k"
PRETRAINED = False  # 严格对照不使用预训练

# SABO 搜索空间的默认参数（用作回退或确定性模式）
DEFAULT_LR = 1e-4
DEFAULT_BATCH = 24
DEFAULT_LSTM_HIDDEN = 320
DEFAULT_DROPOUT = 0.16512637109725764

# 训练配置
WEIGHT_DECAY = 1e-4
EPOCHS = 60
EARLY_STOP_PATIENCE = 7
LR_SCHEDULER_PATIENCE = 5
LR_SCHEDULER_FACTOR = 0.5
USE_GRADIENT_CHECKPOINTING = True
NUM_WORKERS = 0
PIN_MEMORY = torch.cuda.is_available()

# SABO 超参数
SABO_N = 8       # 种群大小
SABO_T = 5       # 最大迭代次数
SABO_EPOCHS = 5  # 适应度评估中的训练轮数

# 路径配置
BASE_DIR = "/home/liujuanjuan/dataset/H1_O3_0.9"
SAVE_DIR = "/home/liujuanjuan/gw_detect/glitch_classfication/convnextv2_tiny_lstm_sabo"


# =============================================================================
# 工具函数
# =============================================================================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_amp_context(device: torch.device):
    if device.type == "cuda":
        return autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def create_grad_scaler(device: torch.device) -> GradScaler:
    return GradScaler("cuda", enabled=(device.type == "cuda"))


def make_loader(dataset, batch_size: int, shuffle: bool, drop_last: bool = False) -> DataLoader:
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": NUM_WORKERS,
        "pin_memory": PIN_MEMORY,
        "drop_last": drop_last,
    }
    if NUM_WORKERS > 0:
        kwargs["persistent_workers"] = True
    return DataLoader(**kwargs)


def get_class_names(dataset) -> list[str]:
    return [
        name
        for name, _ in sorted(
            dataset.class_to_idx.items(),
            key=lambda item: item[1],
        )
    ]


# =============================================================================
# 数据适配器
# =============================================================================
class MultiViewAdapter(Dataset):
    """返回四个时间窗口图像，形状为 (4, 3, 224, 224)。"""

    def __init__(self, subset):
        self.subset = subset

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        item = self.subset[idx]
        imgs = torch.stack(
            [item["img1"], item["img2"], item["img3"], item["img4"]],
            dim=0,
        )
        return imgs, item["label"]


# =============================================================================
# 四个独立 ConvNeXt V2-Tiny + LSTM
# =============================================================================
class ConvNeXtV2TinyLSTM(nn.Module):
    """
    四个时间窗口分别进入四个独立 ConvNeXt V2-Tiny 分支。
    """

    def __init__(
        self,
        num_classes: int,
        lstm_hidden: int = 320,
        dropout: float = 0.16512637109725764,
        pretrained: bool = False,
        backbone_name: str = BACKBONE_NAME,
        num_views: int = 4,
        use_gradient_checkpointing: bool = True,
    ):
        super().__init__()

        self.num_views = num_views
        self.backbone_name = backbone_name
        self.pretrained = pretrained

        first_branch = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )

        feature_dim = int(first_branch.num_features)

        branches = [first_branch]
        if pretrained:
            for _ in range(num_views - 1):
                branches.append(copy.deepcopy(first_branch))
        else:
            for _ in range(num_views - 1):
                branches.append(
                    timm.create_model(
                        backbone_name,
                        pretrained=False,
                        num_classes=0,
                        global_pool="avg",
                    )
                )

        self.branches = nn.ModuleList(branches)
        self.feature_dim = feature_dim

        if use_gradient_checkpointing:
            for branch in self.branches:
                if hasattr(branch, "set_grad_checkpointing"):
                    branch.set_grad_checkpointing(enable=True)

        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"输入应为 5 维张量 (B,T,C,H,W)，实际形状为 {tuple(x.shape)}")

        batch_size, num_views, _, _, _ = x.shape
        if num_views != self.num_views:
            raise ValueError(
                f"模型要求 {self.num_views} 个时间窗口，实际输入 {num_views} 个。"
            )

        branch_features = []
        for view_idx, branch in enumerate(self.branches):
            feature = branch(x[:, view_idx, :, :, :])
            branch_features.append(feature)

        feature_sequence = torch.stack(branch_features, dim=1)

        lstm_out, _ = self.lstm(feature_sequence)
        last_out = lstm_out[:, -1, :]
        return self.classifier(last_out)


# =============================================================================
# 模型复杂度
# =============================================================================
def count_parameters(model: nn.Module):
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, total / 1e6


def estimate_flops(
    model: ConvNeXtV2TinyLSTM,
    device: torch.device,
    image_size: int = 224,
):
    if not _FV_CORE_AVAILABLE:
        print("未安装 fvcore，无法计算 FLOPs。请执行: pip install fvcore")
        return float("nan"), float("nan")

    try:
        branch = model.branches[0]
        branch_was_training = branch.training
        branch.eval()

        dummy_img = torch.randn(1, 3, image_size, image_size, device=device)
        analysis = FlopCountAnalysis(branch, dummy_img)
        analysis.unsupported_ops_warnings(False)
        analysis.uncalled_modules_warnings(False)
        branch_flops = float(analysis.total())

        if branch_was_training:
            branch.train()

        total_backbone_flops = model.num_views * branch_flops

        input_size = model.feature_dim
        hidden_size = model.lstm.hidden_size
        sequence_length = model.num_views
        lstm_flops = sequence_length * 4 * (
            input_size * hidden_size + hidden_size * hidden_size + hidden_size
        )

        num_classes = model.classifier[-1].out_features
        classifier_flops = hidden_size * num_classes

        total_flops = total_backbone_flops + lstm_flops + classifier_flops
        return total_flops, total_flops / 1e9

    except Exception as exc:
        print(f"FLOPs 计算失败：{exc}")
        return float("nan"), float("nan")


# =============================================================================
# SABO 算法
# =============================================================================

# 搜索空间边界：[lr, batch, lstm_hidden, dropout]
SABO_BOUNDS = [
    (1e-5, 1e-3),   # lr
    (8, 40),         # batch size（步长 8）
    (128, 512),      # lstm_hidden（步长 32）
    (0, 0.5),        # dropout
]


def init_population(N: int, bounds):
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
            v = np.random.randint(1, 3)
            sign = float(np.sign(F[i] - F[j]))
            term = sign * (X[j] - v * X[i])
            total += term

        avg_dir = total / N
        r_vec = np.random.rand(D)
        Xnew[i] = X[i] + r_vec * avg_dir

        np.clip(Xnew[i], [b[0] for b in bounds], [b[1] for b in bounds], out=Xnew[i])
        if np.any(np.isnan(Xnew[i])):
            Xnew[i] = X[i].copy()

    return Xnew


def decode_sabo(x):
    """将 SABO 连续向量解码为 ConvNeXt V2-Tiny-LSTM 的超参数。"""
    lr = float(np.clip(x[0], 1e-5, 1e-3))
    batch = max(8, int(round(x[1] / 8) * 8))
    lstm_hidden = max(32, int(round(x[2] / 32) * 32))
    dropout = float(np.clip(x[3], 0, 0.5))

    return lr, batch, lstm_hidden, dropout


def fitness_sabo(x, train_set, val_set, device, num_classes):
    """
    SABO 适应度函数：用候选超参数训练 ConvNeXt V2-Tiny-LSTM 5 个 epoch，
    返回验证集平均损失。
    """
    lr, batch, lstm_hidden, dropout = decode_sabo(x)

    model = ConvNeXtV2TinyLSTM(
        num_classes=num_classes,
        lstm_hidden=lstm_hidden,
        dropout=dropout,
        pretrained=PRETRAINED,
        backbone_name=BACKBONE_NAME,
        num_views=NUM_VIEWS,
        use_gradient_checkpointing=USE_GRADIENT_CHECKPOINTING,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss()
    scaler = create_grad_scaler(device)

    train_loader = make_loader(train_set, batch_size=batch, shuffle=True)
    val_loader = make_loader(val_set, batch_size=batch, shuffle=False)

    for _ in range(SABO_EPOCHS):
        model.train()
        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with get_amp_context(device):
                logits = model(imgs)
                loss = loss_fn(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

    model.eval()
    val_loss_sum = 0.0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with get_amp_context(device):
                logits = model(imgs)
                loss = loss_fn(logits, labels)
            val_loss_sum += loss.item()

    avg_loss = val_loss_sum / len(val_loader)

    # 清理显存
    del model, optimizer, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if np.isnan(avg_loss) or np.isinf(avg_loss):
        return float("inf")
    return avg_loss


def run_sabo(train_set, val_set, device, save_dir, num_classes):
    """执行 SABO 超参数搜索，返回最优超参数元组。"""
    N, T = SABO_N, SABO_T

    print(f"\n{'=' * 60}")
    print("SABO 超参数搜索 (ConvNeXt V2-Tiny-LSTM)")
    print(f"  搜索空间: lr∈[1e-5,1e-3], batch∈[8,40], lstm_hidden∈[128,512], dropout∈[0,0.5]")
    print(f"  种群大小 N={N}, 最大迭代 T={T}, 适应度 epoch={SABO_EPOCHS}")
    print(f"  每次适应度评估训练 {SABO_EPOCHS} epoch（四分支 ~112M 参数，训练可能较慢）")
    print(f"{'=' * 60}\n")

    X = init_population(N, SABO_BOUNDS)

    log_path = os.path.join(save_dir, "SABO_detailed_log.txt")
    os.makedirs(save_dir, exist_ok=True)

    with open(log_path, "w", encoding="utf-8") as log:
        log.write("=== SABO 优化日志 (ConvNeXt V2-Tiny-LSTM) ===\n")
        log.write(f"种群大小: {N}, 最大迭代次数: {T}\n")
        log.write(f"搜索空间: {SABO_BOUNDS}\n\n")

        # ---- 初始化种群适应度 ----
        print("--- 初始种群适应度评估 ---")
        F = np.zeros(N)
        for i in range(N):
            decoded = decode_sabo(X[i])
            print(f"  评估个体 {i + 1}/{N}: lr={decoded[0]:.2e}, batch={decoded[1]}, "
                  f"lstm_hidden={decoded[2]}, dropout={decoded[3]:.4f}")
            t0 = time.perf_counter()
            F[i] = fitness_sabo(X[i], train_set, val_set, device, num_classes)
            elapsed = time.perf_counter() - t0
            print(f"    适应度={F[i]:.6f}, 耗时={elapsed:.1f}s")

            log.write(f"个体 {i + 1}: 原始向量={X[i]}, 解码参数={decoded}, "
                      f"适应度={F[i]:.6f}, 耗时={elapsed:.1f}s\n")

        global_best_idx = int(np.argmin(F))
        global_best_X = X[global_best_idx].copy()
        global_best_F = F[global_best_idx]

        # ---- SABO 迭代 ----
        for t in range(T):
            print(f"\n=== SABO 迭代 {t + 1}/{T} ===")
            log.write(f"\n--- 第 {t + 1} 次迭代 ---\n")

            old_F = F.copy()
            Xnew = sabo_update(X, F, SABO_BOUNDS)

            for i in range(N):
                decoded_new = decode_sabo(Xnew[i])
                print(f"  评估个体 {i + 1}/{N}: lr={decoded_new[0]:.2e}, batch={decoded_new[1]}, "
                      f"lstm_hidden={decoded_new[2]}, dropout={decoded_new[3]:.4f}")
                t0 = time.perf_counter()
                new_f = fitness_sabo(Xnew[i], train_set, val_set, device, num_classes)
                elapsed = time.perf_counter() - t0

                improved = new_f < old_F[i]
                if improved:
                    X[i] = Xnew[i]
                    F[i] = new_f

                print(f"    适应度={new_f:.6f}, 旧适应度={old_F[i]:.6f}, "
                      f"改善={improved}, 耗时={elapsed:.1f}s")
                log.write(f"个体 {i + 1}: 旧适应度={old_F[i]:.6f}, 新适应度={new_f:.6f}, "
                          f"改善={improved}, 耗时={elapsed:.1f}s\n")

            best_idx = int(np.argmin(F))
            if F[best_idx] < global_best_F:
                global_best_F = F[best_idx]
                global_best_X = X[best_idx].copy()

            best_params = decode_sabo(X[best_idx])
            log.write(f"第 {t + 1} 次迭代最优: 适应度={F[best_idx]:.6f}, 参数={best_params}\n")
            log.write(f"全局最优适应度: {global_best_F:.6f}\n")
            print(f"  第 {t + 1} 次迭代最优: 适应度={F[best_idx]:.4f}, "
                  f"参数=lr={best_params[0]:.2e}, batch={best_params[1]}, "
                  f"lstm_hidden={best_params[2]}, dropout={best_params[3]:.4f}")
            print(f"  全局最优适应度: {global_best_F:.6f}")

        best_decoded = decode_sabo(global_best_X)
        log.write("\n=== 最终最优结果 (全局) ===\n")
        log.write(f"原始向量={global_best_X}, 解码参数={best_decoded}, 适应度={global_best_F:.6f}\n")
        print(f"\n{'=' * 60}")
        print("SABO 搜索完成!")
        print(f"最优参数: lr={best_decoded[0]:.2e}, batch={best_decoded[1]}, "
              f"lstm_hidden={best_decoded[2]}, dropout={best_decoded[3]:.4f}")
        print(f"最优适应度: {global_best_F:.6f}")
        print(f"{'=' * 60}")

    return best_decoded


# =============================================================================
# 训练与评估
# =============================================================================
def train_epoch(
    model,
    loader,
    optimizer,
    loss_fn,
    device,
    scaler,
):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    loss_sum = 0.0
    correct = 0
    total = 0

    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with get_amp_context(device):
            logits = model(imgs)
            loss = loss_fn(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        batch_size = labels.size(0)
        loss_sum += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size

    return loss_sum / total, correct / total


@torch.no_grad()
def eval_epoch(model, loader, loss_fn, device):
    model.eval()

    loss_sum = 0.0
    correct = 0
    total = 0

    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with get_amp_context(device):
            logits = model(imgs)
            loss = loss_fn(logits, labels)

        batch_size = labels.size(0)
        loss_sum += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size

    return loss_sum / total, correct / total


@torch.no_grad()
def test_and_save(model, loader, dataset, save_dir, device):
    model.eval()
    preds = []
    labels = []

    for imgs, batch_labels in loader:
        imgs = imgs.to(device, non_blocking=True)

        with get_amp_context(device):
            logits = model(imgs)

        preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
        labels.extend(batch_labels.numpy().tolist())

    class_names = get_class_names(dataset)
    class_indices = list(range(len(class_names)))
    acc = accuracy_score(labels, preds)

    report_dict = classification_report(
        labels,
        preds,
        labels=class_indices,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    report_path = os.path.join(save_dir, "ConvNeXtV2TinyLSTM_test_report.csv")
    pd.DataFrame(report_dict).transpose().to_csv(report_path, encoding="utf-8-sig")

    print(f"\n{'=' * 68}")
    print(f"测试集准确率: {acc:.4f} ({acc * 100:.2f}%)")

    macro_avg = report_dict["macro avg"]
    weighted_avg = report_dict["weighted avg"]

    print(
        f"Macro F1: {macro_avg['f1-score']:.4f}  "
        f"Precision: {macro_avg['precision']:.4f}  "
        f"Recall: {macro_avg['recall']:.4f}"
    )
    print(
        f"Weighted F1: {weighted_avg['f1-score']:.4f}  "
        f"Precision: {weighted_avg['precision']:.4f}  "
        f"Recall: {weighted_avg['recall']:.4f}"
    )
    print(f"{'=' * 68}")

    print(f"\n{'类别':<28} {'Precision':<11} {'Recall':<11} {'F1':<11} {'样本数':<8}")
    print("-" * 73)
    for name in class_names:
        metrics = report_dict[name]
        print(
            f"{name:<28} "
            f"{metrics['precision']:<11.4f} "
            f"{metrics['recall']:<11.4f} "
            f"{metrics['f1-score']:<11.4f} "
            f"{metrics['support']:<8.0f}"
        )
    print("-" * 73)

    cm = confusion_matrix(labels, preds, labels=class_indices)

    # 计数混淆矩阵
    plt.figure(figsize=(20, 20))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={"size": 16},
        square=True,
        cbar=True,
    )
    plt.xticks(fontsize=14, rotation=90, ha="center")
    plt.yticks(fontsize=14, rotation=0)
    plt.xlabel("Predicted Class", fontsize=30, fontweight="bold", labelpad=15)
    plt.ylabel("Actual Class", fontsize=30, fontweight="bold", labelpad=15)
    plt.title(f"ConvNeXt V2-Tiny-LSTM Confusion Matrix (Counts), Acc={acc:.4f}", fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "ConvNeXtV2TinyLSTM_confusion_counts.png"), dpi=300)
    plt.close()

    # 行归一化混淆矩阵
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_percent = np.divide(
        cm.astype(float),
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0,
    )

    plt.figure(figsize=(20, 20))
    sns.heatmap(
        cm_percent,
        annot=True,
        fmt=".2f",
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={"size": 16},
        square=True,
        cbar=True,
    )
    plt.xticks(fontsize=14, rotation=90, ha="center")
    plt.yticks(fontsize=14, rotation=0)
    plt.xlabel("Predicted Class", fontsize=30, fontweight="bold", labelpad=15)
    plt.ylabel("Actual Class", fontsize=30, fontweight="bold", labelpad=15)
    plt.title("ConvNeXt V2-Tiny-LSTM Confusion Matrix (Row-normalized)", fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "ConvNeXtV2TinyLSTM_confusion_percent.png"), dpi=300)
    plt.close()

    summary = {
        "accuracy": acc,
        "macro_precision": macro_avg["precision"],
        "macro_recall": macro_avg["recall"],
        "macro_f1": macro_avg["f1-score"],
        "weighted_precision": weighted_avg["precision"],
        "weighted_recall": weighted_avg["recall"],
        "weighted_f1": weighted_avg["f1-score"],
    }
    pd.DataFrame([summary]).to_csv(
        os.path.join(save_dir, "test_summary_metrics.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    return summary


@torch.no_grad()
def measure_inference_time(model, loader, device, num_samples: int = 500):
    model.eval()
    per_sample_times = []
    processed = 0
    warmed_up = False

    for imgs, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        batch_size = imgs.size(0)

        if not warmed_up:
            for _ in range(10):
                with get_amp_context(device):
                    _ = model(imgs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            warmed_up = True

        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        with get_amp_context(device):
            _ = model(imgs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        per_sample_times.extend([elapsed / batch_size] * batch_size)
        processed += batch_size
        if processed >= num_samples:
            break

    times_ms = np.asarray(per_sample_times[:num_samples], dtype=float) * 1000.0
    return float(np.median(times_ms)), float(np.mean(times_ms)), float(np.std(times_ms))


# =============================================================================
# 主程序
# =============================================================================
def main():
    set_seed(SEED)

    os.makedirs(SAVE_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"\n=== SABO 搜索配置 ===")
    print(f"种群大小: {SABO_N}")
    print(f"最大迭代: {SABO_T}")
    print(f"适应度训练 epoch: {SABO_EPOCHS}")
    print(f"搜索维度: lr, batch_size, lstm_hidden, dropout")

    transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    print("\n=== 加载多时长数据集 ===")
    full_dataset = MultiDurationGravitySpyDataset(
        base_dir=BASE_DIR,
        transform=transform,
    )

    print("=== 划分数据集 (6:2:2) ===")
    train_idx, val_idx, test_idx = split_dataset_stratified(
        full_dataset,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        random_state=SEED,
    )

    train_subset = MultiViewAdapter(Subset(full_dataset, train_idx))
    val_subset = MultiViewAdapter(Subset(full_dataset, val_idx))
    test_subset = MultiViewAdapter(Subset(full_dataset, test_idx))

    print(
        f"训练集: {len(train_subset)}, "
        f"验证集: {len(val_subset)}, "
        f"测试集: {len(test_subset)}"
    )

    split_counts = defaultdict(lambda: {"train": 0, "val": 0, "test": 0})
    for idx in train_idx:
        split_counts[full_dataset.samples[idx]["label_name"]]["train"] += 1
    for idx in val_idx:
        split_counts[full_dataset.samples[idx]["label_name"]]["val"] += 1
    for idx in test_idx:
        split_counts[full_dataset.samples[idx]["label_name"]]["test"] += 1

    print("\n=== 各类别样本分布 ===")
    print(f"{'类别':<30} {'训练集':<8} {'验证集':<8} {'测试集':<8} {'合计':<8}")
    print("-" * 66)
    for label in sorted(split_counts.keys()):
        counts = split_counts[label]
        total = counts["train"] + counts["val"] + counts["test"]
        print(
            f"{label:<30} "
            f"{counts['train']:<8} "
            f"{counts['val']:<8} "
            f"{counts['test']:<8} "
            f"{total:<8}"
        )
    print("-" * 66)
    print(
        f"{'合计':<30} "
        f"{len(train_idx):<8} "
        f"{len(val_idx):<8} "
        f"{len(test_idx):<8} "
        f"{len(full_dataset):<8}"
    )

    num_classes = len(full_dataset.class_to_idx)

    # ========== SABO 搜索 ==========
    print("\n=== 运行 SABO 优化 (ConvNeXt V2-Tiny-LSTM) ===")
    best_params = run_sabo(train_subset, val_subset, device, SAVE_DIR, num_classes)

    lr, batch, lstm_hidden, dropout = best_params
    print(f"\nSABO 最优超参数:")
    print(f"  学习率: {lr:.2e}")
    print(f"  Batch size: {batch}")
    print(f"  LSTM hidden: {lstm_hidden}")
    print(f"  Dropout: {dropout:.4f}")

    # ========== 用最优参数训练最终模型 ==========
    print("\n=== 创建最终模型 (最优超参数) ===")
    model = ConvNeXtV2TinyLSTM(
        num_classes=num_classes,
        lstm_hidden=lstm_hidden,
        dropout=dropout,
        pretrained=PRETRAINED,
        backbone_name=BACKBONE_NAME,
        num_views=NUM_VIEWS,
        use_gradient_checkpointing=USE_GRADIENT_CHECKPOINTING,
    ).to(device)

    # 验证四分支独立
    first_param_ptrs = [
        next(branch.parameters()).data_ptr() for branch in model.branches
    ]
    if len(set(first_param_ptrs)) != NUM_VIEWS:
        raise RuntimeError("ConvNeXt 分支存在参数共享。")
    print("已确认：四个 ConvNeXt V2-Tiny 分支参数彼此独立。")
    print(f"每个窗口输出特征维度: {model.feature_dim}")

    total_params, params_m = count_parameters(model)
    total_flops, flops_g = estimate_flops(model, device=device, image_size=IMAGE_SIZE)

    print(f"\n{'=' * 58}")
    print("模型复杂度指标:")
    print(f"  可训练参数量: {total_params:,} ({params_m:.2f} M)")
    if np.isfinite(flops_g):
        print(f"  估算计算量: {total_flops:,.0f} ({flops_g:.2f} G)")
    else:
        print("  估算计算量: 未计算")
    print(f"{'=' * 58}\n")

    train_loader = make_loader(train_subset, batch_size=batch, shuffle=True)
    val_loader = make_loader(val_subset, batch_size=batch, shuffle=False)
    test_loader = make_loader(test_subset, batch_size=batch, shuffle=False)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.branches.parameters(), "lr": lr},
            {
                "params": list(model.lstm.parameters())
                + list(model.classifier.parameters()),
                "lr": lr,
            },
        ],
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_SCHEDULER_FACTOR, patience=LR_SCHEDULER_PATIENCE
    )
    loss_fn = nn.CrossEntropyLoss()
    scaler = create_grad_scaler(device)

    best_model_path = os.path.join(SAVE_DIR, "best_model.pth")
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []

    best_val_loss = float("inf")
    early_stop_counter = 0

    print("=== 训练 ConvNeXt V2-Tiny-LSTM (SABO 最优参数) ===")
    for epoch in range(EPOCHS):
        start_time = time.perf_counter()

        train_loss, train_acc = train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            scaler=scaler,
        )
        val_loss, val_acc = eval_epoch(
            model=model,
            loader=val_loader,
            loss_fn=loss_fn,
            device=device,
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            early_stop_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            early_stop_counter += 1

        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.perf_counter() - start_time

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"训练损失: {train_loss:.4f} 准确率: {train_acc:.4f} | "
            f"验证损失: {val_loss:.4f} 准确率: {val_acc:.4f} | "
            f"LR: {current_lr:.2e} | "
            f"耗时: {elapsed:.1f}s"
        )

        if early_stop_counter >= EARLY_STOP_PATIENCE:
            print(f"验证损失连续 {EARLY_STOP_PATIENCE} 轮未下降，提前停止训练。")
            break

    # 保存训练历史
    history = pd.DataFrame(
        {
            "epoch": np.arange(1, len(train_losses) + 1),
            "train_loss": train_losses,
            "val_loss": val_losses,
            "train_accuracy": train_accuracies,
            "val_accuracy": val_accuracies,
        }
    )
    history.to_csv(os.path.join(SAVE_DIR, "training_history.csv"), index=False, encoding="utf-8-sig")

    # 损失曲线
    epochs_range = np.arange(1, len(train_losses) + 1)
    plt.figure(figsize=(8, 6))
    plt.plot(epochs_range, train_losses, label="Train Loss")
    plt.plot(epochs_range, val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("ConvNeXt V2-Tiny-LSTM Loss (SABO)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "loss_curve.png"), dpi=300)
    plt.close()

    # 准确率曲线
    plt.figure(figsize=(8, 6))
    plt.plot(epochs_range, train_accuracies, label="Train Accuracy")
    plt.plot(epochs_range, val_accuracies, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("ConvNeXt V2-Tiny-LSTM Accuracy (SABO)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "accuracy_curve.png"), dpi=300)
    plt.close()

    # ========== 测试 ==========
    print("\n=== 测试最优模型 ===")
    model.load_state_dict(
        torch.load(best_model_path, map_location=device, weights_only=True)
    )
    test_summary = test_and_save(
        model=model,
        loader=test_loader,
        dataset=full_dataset,
        save_dir=SAVE_DIR,
        device=device,
    )

    print("=== 测量单样本推理时间 ===")
    infer_median, infer_mean, infer_std = measure_inference_time(
        model=model,
        loader=test_loader,
        device=device,
        num_samples=500,
    )
    print(f"  单样本推理时间（中位数）: {infer_median:.3f} ms")
    print(f"  单样本推理时间（均值）  : {infer_mean:.3f} ms")
    print(f"  标准差                  : {infer_std:.3f} ms")

    # 保存综合指标
    metrics = {
        "model": "ConvNeXtV2-Tiny-LSTM-SABO",
        "backbone_name": BACKBONE_NAME,
        "pretrained": PRETRAINED,
        "independent_branches": True,
        "sabo_N": SABO_N,
        "sabo_T": SABO_T,
        "sabo_epochs": SABO_EPOCHS,
        "best_lr": lr,
        "best_batch_size": batch,
        "best_lstm_hidden": lstm_hidden,
        "best_dropout": dropout,
        "num_views": NUM_VIEWS,
        "image_size": IMAGE_SIZE,
        "feature_dim": model.feature_dim,
        "weight_decay": WEIGHT_DECAY,
        "trainable_params": total_params,
        "trainable_params_M": round(params_m, 4),
        "flops": total_flops,
        "flops_G": round(flops_g, 4) if np.isfinite(flops_g) else np.nan,
        "inference_time_median_ms": round(infer_median, 4),
        "inference_time_mean_ms": round(infer_mean, 4),
        "inference_time_std_ms": round(infer_std, 4),
        **test_summary,
    }
    pd.DataFrame([metrics]).to_csv(
        os.path.join(SAVE_DIR, "model_metrics.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    config = {
        "seed": SEED,
        "base_dir": BASE_DIR,
        "save_dir": SAVE_DIR,
        "backbone_name": BACKBONE_NAME,
        "pretrained": PRETRAINED,
        "independent_branches": True,
        "num_views": NUM_VIEWS,
        "image_size": IMAGE_SIZE,
        "sabo_N": SABO_N,
        "sabo_T": SABO_T,
        "sabo_epochs": SABO_EPOCHS,
        "best_lr": lr,
        "best_batch_size": batch,
        "best_lstm_hidden": lstm_hidden,
        "best_dropout": dropout,
        "weight_decay": WEIGHT_DECAY,
        "epochs": EPOCHS,
        "early_stop_patience": EARLY_STOP_PATIENCE,
        "gradient_checkpointing": USE_GRADIENT_CHECKPOINTING,
    }
    with open(os.path.join(SAVE_DIR, "experiment_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    torch.save(model.state_dict(), os.path.join(SAVE_DIR, "convnextv2_tiny_lstm_sabo_best.pth"))

    print("\n=== 实验完成 ===")
    print(f"所有结果已保存至: {SAVE_DIR}")


if __name__ == "__main__":
    main()
