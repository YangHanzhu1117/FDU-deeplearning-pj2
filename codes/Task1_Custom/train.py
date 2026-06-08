import os
import sys
import json
import random
import torch
import torch.nn as nn
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
codes_root = os.path.abspath(os.path.join(current_dir, ".."))
if codes_root not in sys.path:
    sys.path.insert(0, codes_root)

# ── 【改动1】用独立的强数据增强 loader，不再复用任务二的 get_cifar_loader ──
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from Task1_Custom.model import CustomCIFARNet, get_number_of_parameters

task1_reports = os.path.join(current_dir, 'reports')
models_path = os.path.join(task1_reports, 'models')
os.makedirs(models_path, exist_ok=True)

if torch.cuda.is_available():
    device = torch.device("cuda:0")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

def fix_seed(seed=2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if 'cuda' in str(device):
        torch.cuda.manual_seed_all(seed)

# ── 【改动2】强数据增强 loader，替换原来弱增强的 get_cifar_loader ──
_DATA_ROOT = os.path.abspath(os.path.join(codes_root, 'VGG_BatchNorm', 'data'))

def get_train_loader(batch_size=128, num_workers=4, data_root=_DATA_ROOT):
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.4914, 0.4822, 0.4465],
                             [0.2023, 0.1994, 0.2010]),
    ])
    ds = datasets.CIFAR10(root=data_root, train=True, download=True, transform=train_tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=True,
                      num_workers=num_workers, pin_memory=True)

def get_val_loader(batch_size=128, num_workers=4, data_root=_DATA_ROOT):
    val_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.4914, 0.4822, 0.4465],
                             [0.2023, 0.1994, 0.2010]),
    ])
    ds = datasets.CIFAR10(root=data_root, train=False, download=True, transform=val_tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)

# ── 【改动3】训练函数加入 scheduler 参数，其余逻辑完全不变 ──
def train_one_config(model, optimizer, criterion, train_loader, val_loader,
                     epochs=25, scheduler=None):
    model.to(device)
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_acc = 0.0
    best_weights = None

    for epoch in range(epochs):
        model.train()
        running_loss, correct_t, total_t, batches = 0.0, 0, 0, 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_t += y.size(0)
            correct_t += (predicted == y).sum().item()
            batches += 1

        epoch_train_loss = running_loss / batches
        epoch_train_acc  = correct_t / total_t

        model.eval()
        val_loss, correct_v, total_v, batches_v = 0.0, 0, 0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                outputs = model(X)
                v_loss = criterion(outputs, y)
                val_loss += v_loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_v += y.size(0)
                correct_v += (predicted == y).sum().item()
                batches_v += 1

        epoch_val_loss = val_loss / batches_v
        epoch_val_acc  = correct_v / total_v

        # ── 【改动4】scheduler 在每个 epoch 末调用 ──
        if scheduler is not None:
            scheduler.step()

        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_acc'].append(epoch_val_acc)

        print(f"Epoch {epoch+1:02d} | Loss(T/V): {epoch_train_loss:.3f}/{epoch_val_loss:.3f} "
              f"| Acc(T/V): {epoch_train_acc*100:.2f}%/{epoch_val_acc*100:.2f}%")

        if epoch_val_acc > best_acc:
            best_acc = epoch_val_acc
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    return history, best_acc, best_weights


if __name__ == '__main__':
    print(f"运行设备: {device}")

    train_loader = get_train_loader(num_workers=4)
    val_loader   = get_val_loader(num_workers=4)

    # ── 【改动5】epoch 统一改为 50，消融实验用 cosine scheduler ──
    epochs_n = 50
    all_results = {}

    # ==========================================
    # Base 基准配置
    # ==========================================
    print("\n>>> 正在训练核心基准 Base Model (GELU + AdamW + Res)...")
    fix_seed()
    base_model = CustomCIFARNet(channels=[32, 64, 128], act_type='gelu', use_residual=True)
    optimizer  = torch.optim.AdamW(base_model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs_n)
    criterion  = nn.CrossEntropyLoss()

    base_history, base_best_acc, base_weights = train_one_config(
        base_model, optimizer, criterion, train_loader, val_loader,
        epochs_n, scheduler)

    torch.save(base_weights, os.path.join(models_path, 'A_Base_base32_best.pth'))
    torch.save(base_weights, os.path.join(models_path, 'E_WithRes_best.pth'))
    base_params = get_number_of_parameters(base_model)
    all_results['Base_Model'] = {'history': base_history,
                                 'best_acc': base_best_acc,
                                 'params':   base_params}

    # ==========================================
    # 实验 A：不同 neurons/filters 数量消融
    # ==========================================
    print("\n>>> [实验 A] 正在训练 Small 变体...")
    fix_seed()
    model_small = CustomCIFARNet(channels=[16, 32, 64], act_type='gelu')
    opt = torch.optim.AdamW(model_small.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_n)
    hist, acc, weights = train_one_config(model_small, opt, criterion,
                                          train_loader, val_loader, epochs_n, sch)
    torch.save(weights, os.path.join(models_path, 'A_Small_base16_best.pth'))
    all_results['ExpA_Small'] = {'history': hist, 'best_acc': acc,
                                  'params': get_number_of_parameters(model_small)}

    print("\n>>> [实验 A] 正在训练 Large 变体...")
    fix_seed()
    model_large = CustomCIFARNet(channels=[64, 128, 256], act_type='gelu')
    opt = torch.optim.AdamW(model_large.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_n)
    hist, acc, weights = train_one_config(model_large, opt, criterion,
                                          train_loader, val_loader, epochs_n, sch)
    torch.save(weights, os.path.join(models_path, 'A_Large_base64_best.pth'))
    all_results['ExpA_Large'] = {'history': hist, 'best_acc': acc,
                                  'params': get_number_of_parameters(model_large)}

    # ==========================================
    # 实验 B：不同 loss + 正则化消融
    # ==========================================
    print("\n>>> [实验 B] 正在消融带有标签平滑的 CrossEntropyLoss...")
    fix_seed()
    model_b = CustomCIFARNet(channels=[32, 64, 128], act_type='gelu')
    opt = torch.optim.AdamW(model_b.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_n)
    criterion_smooth = nn.CrossEntropyLoss(label_smoothing=0.1)
    hist, acc, weights = train_one_config(model_b, opt, criterion_smooth,
                                          train_loader, val_loader, epochs_n, sch)
    all_results['ExpB_LabelSmoothing'] = {'history': hist, 'best_acc': acc,
                                           'params': base_params}
    save_w = weights if acc > base_best_acc else base_weights
    torch.save(save_w, os.path.join(models_path, 'B_best.pth'))

    # ==========================================
    # 实验 C：不同激活函数消融
    # ==========================================
    print("\n>>> [实验 C] 正在消融 ReLU 激活函数...")
    fix_seed()
    model_c_relu = CustomCIFARNet(channels=[32, 64, 128], act_type='relu')
    opt = torch.optim.AdamW(model_c_relu.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_n)
    hist, acc, weights = train_one_config(model_c_relu, opt, criterion,
                                          train_loader, val_loader, epochs_n, sch)
    all_results['ExpC_ReLU'] = {'history': hist, 'best_acc': acc, 'params': base_params}
    save_w = weights if acc > base_best_acc else base_weights
    torch.save(save_w, os.path.join(models_path, 'C_best.pth'))

    # ==========================================
    # 实验 D：不同优化器策略消融
    # ==========================================
    print("\n>>> [实验 D] 正在消融经典 SGD 优化器...")
    fix_seed()
    model_d_sgd = CustomCIFARNet(channels=[32, 64, 128], act_type='gelu')
    # ── 【改动6】SGD 用 cosine scheduler，lr 稍高以匹配其收敛特性 ──
    opt_sgd = torch.optim.SGD(model_d_sgd.parameters(), lr=0.05,
                               momentum=0.9, weight_decay=5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt_sgd, T_max=epochs_n)
    hist, acc, weights = train_one_config(model_d_sgd, opt_sgd, criterion,
                                          train_loader, val_loader, epochs_n, sch)
    all_results['ExpD_SGD'] = {'history': hist, 'best_acc': acc, 'params': base_params}
    save_w = weights if acc > base_best_acc else base_weights
    torch.save(save_w, os.path.join(models_path, 'D_best.pth'))

    # ==========================================
    # 实验 E：结构消融 —— 切断残差旁路
    # ==========================================
    print("\n>>> [实验 E] 正在切断残差连接 (NoRes 纯卷积化状态)...")
    fix_seed()
    model_no_res = CustomCIFARNet(channels=[32, 64, 128], act_type='gelu', use_residual=False)
    opt = torch.optim.AdamW(model_no_res.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_n)
    hist, acc, weights = train_one_config(model_no_res, opt, criterion,
                                          train_loader, val_loader, epochs_n, sch)
    torch.save(weights, os.path.join(models_path, 'E_NoRes_best.pth'))
    all_results['ExpE_NoRes'] = {'history': hist, 'best_acc': acc,
                                  'params': get_number_of_parameters(model_no_res)}

    with open(os.path.join(task1_reports, 'all_results.json'), 'w') as f:
        json.dump(all_results, f, indent=4)

    print("\n" + "="*20 + "  任务一全部训练结束！  " + "="*20)