import os
import time
import numpy as np
import torch
import torch.nn as nn
import argparse
import csv
from pathlib import Path
from datetime import datetime
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from torch.amp import autocast, GradScaler

from dataset_multiduration import MultiDurationGravitySpyDataset, split_dataset_stratified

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


# CNN-BiLSTM 混合模型（中间融合：4 个独立 CNN 分支）
class CNNBiLSTM(nn.Module):
    """
    4.4.1 网络构建
    CNN 部分：4 个独立卷积分支，每个分支 4 个卷积块
    （Conv2d 5×5, padding=2 + ReLU + MaxPool2d(2)），无 BN、无 Dropout
    通道：3 → 16 → 32 → 64 → 64，输入 224×224 → 14×14
    BiLSTM 部分：隐藏单元 256，双向 → 输出 512
    分类器：Linear(512, num_classes)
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

        self.bilstm = nn.LSTM(
            input_size=12544,
            hidden_size=256,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        self.classifier = nn.Linear(512, num_classes)  # 256*2 (双向)

    def forward(self, x):
        # x: (B, 4, 3, 224, 224)
        B, T, C, H, W = x.shape
        # 每个视图通过独立 CNN 分支
        branch_out = []
        for t in range(T):
            out = self.branches[t](x[:, t, :, :, :])  # (B, 12544)
            branch_out.append(out)
        x = torch.stack(branch_out, dim=1)            # (B, 4, 12544)

        # BiLSTM: out (B, 4, 512)，out[t] = [h_fwd(t); h_bwd(t)]
        out, _ = self.bilstm(x)
        # 取前后向各自最后一步拼接，确保双向都看过完整的 4 个视图
        h_fwd_last = out[:, -1, :256]   # (B, 256)  t=1→2→3→4
        h_bwd_last = out[:, 0, 256:]    # (B, 256)  t=4→3→2→1
        last_out = torch.cat([h_fwd_last, h_bwd_last], dim=-1)  # (B, 512)

        return self.classifier(last_out)     # (B, num_classes)


# ===================== 模型指标计算 =====================

def count_parameters(model):
    """计算可训练参数量（返回 M 为单位的值）"""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, total / 1e6


def save(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def complexity(model):
    """Per event. Dense MACs only; exclude bias, gates' elementwise ops,
    nonlinearities, pooling, memory movement. One MAC = two FLOPs."""
    counts = dict(conv=0, lstm=0, linear=0)
    def hook(m, args, out):
        if isinstance(m, nn.Conv2d):
            counts['conv'] += out.numel()*m.weight[0].numel()
        elif isinstance(m, nn.Linear):
            counts['linear'] += out.numel()*m.in_features
        else:
            assert m.num_layers == 1 and m.bidirectional and m.batch_first and not m.proj_size
            # Four scales, both directions, all gate input and recurrent weights.
            counts['lstm'] += args[0].size(1) * sum(
                w.numel() for name, w in m.named_parameters() if name.startswith('weight_')
            )
    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m,(nn.Conv2d,nn.LSTM,nn.Linear))]
    was_training = model.training
    try:
        model.eval()(next(model.parameters()).new_zeros(1,4,3,224,224))
    finally:
        model.train(was_training)
        for h in handles:
            h.remove()
    mac = sum(counts.values())
    return dict(params=sum(p.numel() for p in model.parameters()),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                **{k+'_macs':v for k,v in counts.items()}, macs=mac,
                GMAC=mac/1e9, FLOPs=2*mac, GFLOPs=2*mac/1e9)


@torch.inference_mode()
def benchmark(model, device, repeats, warmup, batch):
    """Synchronized FP32 forward only, fixed input resident on device."""
    model.eval()
    result = {}
    for b in (1,batch):
        x = torch.randn(b,4,3,224,224,device=device)
        def sync():
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
        for _ in range(warmup):
            model(x)
        sync()
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            model(x)
            sync()
            samples.append((time.perf_counter()-start)*1000)
        prefix = f'B{b}_'
        for k,v in dict(mean_ms=np.mean(samples),median_ms=np.median(samples),
                        std_ms=np.std(samples),p95_ms=np.percentile(samples,95),
                        median_ms_per_event=np.median(samples)/b,
                        events_per_sec=1000*b/np.mean(samples)).items():
            result[prefix+k] = float(v)
    return result


def plot_results(folder, history, names, matrices):
    # Keep the training script independent of pandas, seaborn and matplotlib.
    from PIL import ImageDraw, ImageFont
    def font(size):
        for family in ('DejaVuSans.ttf', 'arial.ttf'):
            try:
                return ImageFont.truetype(family,size)
            except OSError:
                pass
        return ImageFont.load_default()
    im = Image.new('RGB',(880,480),'white')
    draw = ImageDraw.Draw(im)
    peak = max(1e-12,max(max(r['train_loss'],r['val_loss']) for r in history))
    draw.text((68,12),'Cross-entropy per event',font=font(19),fill='black')
    for j in range(6):
        y = 420-j*70
        draw.line((70,y,830,y),fill='#cfd7db')
        draw.text((8,y-9),f'{peak*j/5:.3f}',font=font(14),fill='black')
    for j,(key,color) in enumerate([('train_loss','#206aa7'),('val_loss','#bd4b2a')]):
        points=[(70+i*760/max(1,len(history)-1),420-r[key]*350/peak) for i,r in enumerate(history)]
        draw.line(points,fill=color,width=3)
        for x,y in points:
            draw.ellipse((x-2,y-2,x+2,y+2),fill=color)
        draw.text((530+j*150,12),key,font=font(17),fill=color)
    draw.text((70,435),f'Epoch 1 to {len(history)}',font=font(16),fill='black')
    im.save(folder/'loss_curve.png')
    for title,cm in matrices.items():
        side = 300+76*len(names)
        im = Image.new('RGB',(side,side+60),'white')
        draw = ImageDraw.Draw(im)
        draw.text((20,12),title+' | rows: reference, columns: prediction',fill='black',font=font(17))
        for i,name in enumerate(names):
            y=305+i*76
            draw.text((8,y+26),name,font=font(18),fill='black')
            label=Image.new('RGB',(245,35),'white')
            ImageDraw.Draw(label).text((0,2),name,font=font(18),fill='black')
            im.paste(label.transpose(Image.ROTATE_90),(285+i*76,55))
            for j,v in enumerate(cm[i]):
                x=265+j*76
                frac=float(v)/max(1,cm.max())
                color=tuple(int(255-(255-k)*frac) for k in (16,73,126))
                draw.rectangle((x,y,x+75,y+75),fill=color,outline='#dae3ec')
                txt=f'{v:.3f}' if title=='normalized' else str(v)
                draw.text((x+9,y+26),txt,font=font(18),fill='white' if frac>.6 else 'black')
        im.save(folder/(title+'.png'))


def train_epoch(model, loader, opt, loss_fn, device, scaler):
    model.train()
    loss_sum, correct, total = 0, 0, 0
    for imgs, lab in loader:
        imgs, lab = imgs.to(device), lab.to(device)
        opt.zero_grad()

        with autocast(device_type=device.type, enabled=device.type == 'cuda'):
            out = model(imgs)
            loss = loss_fn(out, lab)

        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        loss_sum += loss.item() * lab.size(0)
        correct += (out.argmax(1) == lab).sum().item()
        total += lab.size(0)
    return loss_sum / total, correct / total


def eval_epoch(model, loader, loss_fn, device):
    model.eval()
    loss_sum, correct, total = 0, 0, 0
    with torch.no_grad():
        for imgs, lab in loader:
            imgs, lab = imgs.to(device), lab.to(device)
            out = model(imgs)
            loss_sum += loss_fn(out, lab).item() * lab.size(0)
            correct += (out.argmax(1) == lab).sum().item()
            total += lab.size(0)
    return loss_sum / total, correct / total


def test_and_save(model, loader, dataset, save_dir, device):
    save_dir = Path(save_dir)
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for imgs, lab in loader:
            out = model(imgs.to(device))
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(lab.numpy())

    acc = accuracy_score(labels, preds)
    class_names = sorted(dataset.class_to_idx, key=dataset.class_to_idx.get)
    ids = list(range(len(class_names)))
    report_dict = classification_report(labels, preds, labels=ids, target_names=class_names,
                                        zero_division=0, output_dict=True)
    save(save_dir/"CNNBiLSTM_test_report.csv",
         [dict(label=k, **v) for k,v in report_dict.items() if isinstance(v,dict)])
    save(save_dir/"predictions.csv", [dict(reference=class_names[y], prediction=class_names[p])
                                      for y,p in zip(labels,preds)])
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
    matrices = {}
    for name, norm in [('counts',None), ('normalized','true')]:
        cm = confusion_matrix(labels, preds, labels=ids, normalize=norm)
        matrices[name] = cm
        save(save_dir/(name+'.csv'), [dict(reference=c, **dict(zip(class_names,row)))
                                      for c,row in zip(class_names,cm)])
    return dict(accuracy=acc, macro_f1=ma['f1-score'], weighted_f1=wa['f1-score']), class_names, matrices


if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    parser = argparse.ArgumentParser(description="正序 CNN-BiLSTM 基准训练与指标统计")
    parser.add_argument('--data', default='/home/liujuanjuan/dataset/H1_O3_0.9')
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'cnn_bilstm_new_runs')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=100)
    parser.add_argument('--audit', action='store_true', help='仅核算23类模型的参数量和运算量')
    args = parser.parse_args()
    if args.audit:
        print(complexity(CNNBiLSTM(23)))
        raise SystemExit
    if min(args.epochs,args.warmup,args.repeats)<1:
        parser.error('epochs, warmup and repeats must be positive')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base_dir = args.data
    save_dir = args.out/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    save_dir.mkdir(parents=True)
    print('输出目录:', save_dir)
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

    save(save_dir/'split.csv', [dict(split=part, **full_dataset.samples[i])
        for part, indices in zip(('train','val','test'),(train_idx,val_idx,test_idx)) for i in indices])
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
    model = CNNBiLSTM(num_classes).to(device)

    # ---- 计算模型指标 ----
    total_params, params_m = count_parameters(model)
    costs = complexity(model)
    print(f"参数量 {params_m:.6f} M | 每事件 {costs['GMAC']:.6f} GMAC | {costs['GFLOPs']:.6f} GFLOPs")
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=5)
    loss_fn = nn.CrossEntropyLoss()

    scaler = GradScaler('cuda', enabled=device.type == 'cuda')

    epochs = args.epochs
    tr_loss, va_loss = [], []
    early_stop_patience = 7
    early_stop_counter = 0

    print("=== 训练 CNN-BiLSTM 模型 ===")
    best_val_loss = float('inf')
    train_start = time.perf_counter()
    epoch_times = []
    for ep in range(epochs):
        epoch_start = time.perf_counter()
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

        epoch_time = time.perf_counter() - epoch_start
        epoch_times.append(epoch_time)
        print(f"  耗时 {epoch_time:.1f}s")

        if early_stop_counter >= early_stop_patience:
            print(f"验证损失 {early_stop_patience} 轮未下降，提前停止训练")
            break

    total_train_time = time.perf_counter() - train_start
    print(f"\n=== 训练完成，总耗时: {total_train_time / 60:.1f} 分钟 ===")

    save(save_dir/'training_time.csv',[dict(total_seconds=total_train_time,
         total_minutes=total_train_time/60, epochs=len(epoch_times), avg_epoch_seconds=np.mean(epoch_times))])
    history = [dict(epoch=i+1,train_loss=t,val_loss=v,seconds=epoch_times[i])
               for i,(t,v) in enumerate(zip(tr_loss,va_loss))]
    save(save_dir/'history.csv',history)
    model.load_state_dict(torch.load(save_dir/'best_model.pth',map_location='cpu',weights_only=True))
    scores,names,matrices = test_and_save(model,test_loader,full_dataset,save_dir,device)
    torch.save(model.state_dict(),save_dir/'cnn_bilstm_model.pth')
    # FP32，输入已驻留设备；计时包括前向及同步，不包括读图、传输、后处理。
    timings = benchmark(model,device,args.repeats,args.warmup,batch_size)
    metrics = dict(**costs, **scores, **timings, trainable_params_M=params_m,
                   device=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU',
                   threads=torch.get_num_threads(), torch_version=torch.__version__,
                   cuda_version=torch.version.cuda, precision='FP32', warmup=args.warmup,
                   repeats=args.repeats, batch_size=batch_size, seed=42,
                   best_epoch=int(np.argmin(va_loss))+1, best_val_loss=min(va_loss))
    save(save_dir/'model_metrics.csv',[metrics])
    print(f"单样本延迟中位数 {timings['B1_median_ms']:.3f} ms")
    print(f"批量 {batch_size} 每样本摊销耗时中位数 {timings[f'B{batch_size}_median_ms_per_event']:.3f} ms")
    plot_results(save_dir,history,names,matrices)

