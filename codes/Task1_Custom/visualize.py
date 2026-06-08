import os
import sys
import json
import torch
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
codes_root = os.path.abspath(os.path.join(current_dir, ".."))
if codes_root not in sys.path:
    sys.path.insert(0, codes_root)

# ── 【改动1】val_loader 改用独立 loader，不依赖任务二 ──
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from Task1_Custom.model import CustomCIFARNet

task1_reports = os.path.join(current_dir, 'reports')
figures_path  = os.path.join(task1_reports, 'figures')
models_path   = os.path.join(task1_reports, 'models')
os.makedirs(figures_path, exist_ok=True)

_DATA_ROOT = os.path.abspath(os.path.join(codes_root, 'VGG_BatchNorm', 'data'))

def _get_val_loader(data_root=_DATA_ROOT):
    val_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.4914, 0.4822, 0.4465],
                             [0.2023, 0.1994, 0.2010]),
    ])
    ds = datasets.CIFAR10(root=data_root, train=False, download=True, transform=val_tf)
    return DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)

def _load_json():
    path = os.path.join(task1_reports, 'all_results.json')
    if not os.path.exists(path):
        print("找不到 all_results.json，请先运行 train.py。")
        return None
    with open(path) as f:
        return json.load(f)

# ── 【改动2】把单张大图拆成 3 张独立对比图，每张只比一个变量 ──
def plot_ablation_curves():
    """按实验分组分别出图，对比更清晰"""
    data = _load_json()
    if data is None:
        return

    # 分组定义：(图片文件名, 标题, [key列表])
    groups = [
        ('task1_expA_filters.png',
         'Exp-A: Effect of Filter Size',
         ['Base_Model', 'ExpA_Small', 'ExpA_Large']),
        ('task1_expBC_loss_act.png',
         'Exp-B/C: Loss Function & Activation',
         ['Base_Model', 'ExpB_LabelSmoothing', 'ExpC_ReLU']),
        ('task1_expDE_opt_res.png',
         'Exp-D/E: Optimizer & Residual Connection',
         ['Base_Model', 'ExpD_SGD', 'ExpE_NoRes']),
    ]

    for fname, title, keys in groups:
        # 过滤掉 JSON 里不存在的 key
        keys = [k for k in keys if k in data]
        if not keys:
            continue

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(title, fontsize=13, fontweight='bold')

        for label in keys:
            res    = data[label]
            epochs = range(1, len(res['history']['val_loss']) + 1)
            # Base_Model 用加粗线突出显示
            lw     = 2.5 if label == 'Base_Model' else 1.8
            ls     = '-' if label == 'Base_Model' else '--'
            best   = res['best_acc'] * 100
            axes[0].plot(epochs, res['history']['val_loss'],
                         linewidth=lw, linestyle=ls, label=label)
            axes[1].plot(epochs, res['history']['val_acc'],
                         linewidth=lw, linestyle=ls,
                         label=f"{label} (best {best:.2f}%)")

        for ax, ylabel, ytitle in zip(
                axes,
                ['Validation Loss', 'Validation Accuracy'],
                ['Val Loss', 'Val Acc']):
            ax.set_xlabel('Epochs')
            ax.set_ylabel(ylabel)
            ax.set_title(ytitle)
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.legend(fontsize=9)

        fig.tight_layout()
        fig.savefig(os.path.join(figures_path, fname), dpi=300)
        plt.close(fig)
        print(f"-> [曲线图] {fname} 保存成功")

# ── 【改动3】柱状图加 Δ 标注，直接显示相对 Base_Model 的增减 ──
def plot_accuracy_bar_chart():
    data = _load_json()
    if data is None:
        return

    models    = list(data.keys())
    best_accs = [data[k]['best_acc'] * 100 for k in models]
    params    = [data[k]['params'] for k in models]
    base_acc  = data['Base_Model']['best_acc'] * 100 if 'Base_Model' in data else 0

    # 终端打印 Markdown 表格
    print("\n| Config | Best Val Acc | Δ vs Base | Params |")
    print("| :--- | :---: | :---: | :---: |")
    for m, acc, p in zip(models, best_accs, params):
        delta = f"{acc - base_acc:+.2f}%" if m != 'Base_Model' else '—'
        print(f"| {m} | {acc:.2f}% | {delta} | {p:,} |")

    # 绘图
    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860', '#DA8BC3']
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(models, best_accs,
                  color=colors[:len(models)], edgecolor='black', alpha=0.85, width=0.5)

    for bar, acc, m in zip(bars, best_accs, models):
        # 柱顶标准确率
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{acc:.2f}%", ha='center', va='bottom', fontsize=9, fontweight='bold')
        # 非 Base_Model 额外标 Δ
        if m != 'Base_Model':
            delta = acc - base_acc
            color = 'green' if delta >= 0 else 'red'
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                    f"({delta:+.2f}%)", ha='center', va='bottom',
                    fontsize=8, color=color)

    ax.set_title('Task1: Best Validation Accuracy — All Configurations',
                 fontsize=13, fontweight='bold', pad=15)
    ax.set_ylabel('Top-1 Accuracy (%)', fontsize=11)
    ax.set_ylim(0, 108)
    ax.axhline(y=base_acc, color='navy', linewidth=1.2,
               linestyle=':', label=f'Base_Model baseline ({base_acc:.2f}%)')
    ax.legend(fontsize=9)
    plt.xticks(rotation=15, ha='right', fontsize=10)
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_path, 'task1_model_comparison_bar.png'), dpi=300)
    plt.close(fig)
    print("-> [柱状图] task1_model_comparison_bar.png 保存成功")

# ── 以下三个函数与原版完全一致，只修复了 get_cifar_loader 的调用 ──

def visualize_filters():
    weight_path = os.path.join(models_path, 'A_Base_base32_best.pth')
    if not os.path.exists(weight_path):
        print("找不到权重文件，跳过 filter 可视化")
        return

    model = CustomCIFARNet(act_type='gelu')
    model.load_state_dict(torch.load(weight_path, map_location='cpu'))

    kernels = model.prep_conv[0].weight.data.clone().numpy()
    k_min, k_max = kernels.min(), kernels.max()
    kernels = (kernels - k_min) / (k_max - k_min)

    fig, axes = plt.subplots(4, 8, figsize=(10, 5))
    fig.suptitle('Task1: Learned First Layer Filters (Conv1 Grid)',
                 fontsize=12, fontweight='bold')
    for i in range(32):
        ax = axes[i // 8, i % 8]
        ax.imshow(np.transpose(kernels[i], (1, 2, 0)))
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(figures_path, 'task1_filters_visualization.png'), dpi=300)
    plt.close(fig)
    print("-> [滤波器] task1_filters_visualization.png 保存成功")


def plot_2d_loss_landscape():
    weight_path = os.path.join(models_path, 'A_Base_base32_best.pth')
    if not os.path.exists(weight_path):
        print("找不到权重文件，跳过 loss landscape")
        return

    model = CustomCIFARNet(act_type='gelu')
    model.load_state_dict(torch.load(weight_path, map_location='cpu'))
    model.eval()

    val_loader           = _get_val_loader()
    X_sample, y_sample   = next(iter(val_loader))
    criterion            = torch.nn.CrossEntropyLoss()

    d1_list, d2_list = [], []
    torch.manual_seed(42)
    for p in model.parameters():
        d1_p = torch.randn_like(p)
        d2_p = torch.randn_like(p)
        if p.dim() >= 2:
            p_norm = p.norm()
            d1_p = d1_p / (d1_p.norm() + 1e-10) * p_norm * 0.4
            d2_p = d2_p / (d2_p.norm() + 1e-10) * p_norm * 0.4
        else:
            d1_p = torch.zeros_like(p)
            d2_p = torch.zeros_like(p)
        d1_list.append(d1_p)
        d2_list.append(d2_p)

    theta_star = [p.data.clone() for p in model.parameters()]
    x_coords   = np.linspace(-1.0, 1.0, 13)
    y_coords   = np.linspace(-1.0, 1.0, 13)
    X_grid, Y_grid = np.meshgrid(x_coords, y_coords)
    Z_loss = np.zeros_like(X_grid)

    for i in range(len(x_coords)):
        for j in range(len(y_coords)):
            x, y = X_grid[i, j], Y_grid[i, j]
            for p, p_star, d1_p, d2_p in zip(model.parameters(), theta_star, d1_list, d2_list):
                p.data.copy_(p_star + x * d1_p + y * d2_p)
            with torch.no_grad():
                loss = criterion(model(X_sample), y_sample)
                Z_loss[i, j] = loss.item()

    for p, p_star in zip(model.parameters(), theta_star):
        p.data.copy_(p_star)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    contour = ax.contourf(X_grid, Y_grid, Z_loss, levels=30, cmap='terrain')
    cbar = fig.colorbar(contour)
    cbar.set_label('Loss Value', fontsize=10, fontweight='bold')
    ax.set_title('Task1: Filter-wise 2D Loss Landscape Contour',
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Perturbation Axis X')
    ax.set_ylabel('Perturbation Axis Y')
    ax.grid(True, linestyle=':', alpha=0.3)
    fig.savefig(os.path.join(figures_path, 'task1_loss_landscape_2D.png'), dpi=300)
    plt.close(fig)
    print("-> [Loss Landscape] task1_loss_landscape_2D.png 保存成功")


def network_interpretation_hook():
    weight_path = os.path.join(models_path, 'A_Base_base32_best.pth')
    if not os.path.exists(weight_path):
        print("找不到权重文件，跳过 feature map 可视化")
        return

    model = CustomCIFARNet(act_type='gelu')
    model.load_state_dict(torch.load(weight_path, map_location='cpu'))
    model.eval()

    val_loader     = _get_val_loader()
    X_all, _       = next(iter(val_loader))
    img_tensor     = X_all[0:1]

    activation = {}
    def get_activation(name):
        def hook(m, inp, out):
            activation[name] = out.detach()
        return hook

    model.prep_conv.register_forward_hook(get_activation('prep_conv'))
    model.stage2.register_forward_hook(get_activation('stage2'))
    model.stage3.register_forward_hook(get_activation('stage3'))
    model(img_tensor)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Task1 Network Interpretation: Feature Maps Evolution',
                 fontsize=13, fontweight='bold')
    stages = ['prep_conv', 'stage2', 'stage3']
    titles = ['Shallow Layer (Edges/Colors)',
              'Middle Layer (Textures)',
              'Deep Layer (Semantic Parts)']

    for i, stage in enumerate(stages):
        feat    = activation[stage].squeeze(0).numpy()
        heatmap = np.mean(feat, axis=0)
        heatmap = np.maximum(heatmap, 0)
        heatmap /= (heatmap.max() + 1e-8)
        axes[i].imshow(heatmap, cmap='viridis')
        axes[i].set_title(titles[i], fontsize=10)
        axes[i].axis('off')

    fig.tight_layout()
    fig.savefig(os.path.join(figures_path, 'task1_feature_interpretation.png'), dpi=300)
    plt.close(fig)
    print("-> [Feature Map] task1_feature_interpretation.png 保存成功")


if __name__ == '__main__':
    plot_ablation_curves()
    plot_accuracy_bar_chart()
    visualize_filters()
    plot_2d_loss_landscape()
    network_interpretation_hook()