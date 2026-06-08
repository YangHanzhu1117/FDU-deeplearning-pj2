import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
import numpy as np
import torch
import os
import random
from tqdm import tqdm as tqdm

from models.vgg import VGG_A
from models.vgg import VGG_A_BatchNorm
from data.loaders import get_cifar_loader

device_id = [0,1,2,3]
num_workers = 4
batch_size = 128

# 自动获取路径
current_dir = os.path.dirname(os.path.abspath(__file__))
home_path = os.path.dirname(os.path.dirname(current_dir))
figures_path = os.path.join(current_dir, 'reports', 'figures')
models_path = os.path.join(current_dir, 'reports', 'models')

os.makedirs(figures_path, exist_ok=True)
os.makedirs(models_path, exist_ok=True)

try:
    import torch_npu
    if torch.npu.is_available():
        device = torch.device("npu:0")
        torch.npu.set_device(device)
        print(f"成功挂载华为昇腾 NPU: {torch.npu.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("未找到可用 NPU，降级使用 CPU")
except ImportError:
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"本地环境运行，自动选择设备: {device}")


def set_random_seeds(seed_value=2020, device=device):
    """固定随机种子以保证有无 BN 的对比绝对公平"""
    np.random.seed(seed_value)
    random.seed(seed_value)
    torch.manual_seed(seed_value)
    if 'cuda' in str(device):
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# 初始化数据加载器
train_loader = get_cifar_loader(train=True)
val_loader = get_cifar_loader(train=False)


def get_accuracy(model, loader):
    """补全空缺 2：在 eval 模式下统计模型在验证集/测试集上的 top-1 准确率"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            _, predicted = torch.max(outputs.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
    return correct / total

def train(model, optimizer, criterion, train_loader, val_loader, epochs_n=20):
    """补全空缺 3：核心训练函数。记录每一步的 loss 和最后一层 FC 的梯度范数"""
    model.to(device)
    learning_curve = np.zeros(epochs_n)
    losses = []
    grads = []

    for epoch in range(epochs_n):
        model.train()
        batches_n = 0
        epoch_loss = 0.0
        
        # 使用 tqdm 包裹训练集，方便在终端查看进度
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs_n}")
        for X, y in progress_bar:
            X, y = X.to(device), y.to(device)
            
            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            loss.backward()
            
            # --- 核心统计：计算最后一层全连接层（FC）的梯度 L2 范数 ---
            # 查找最后一层具有梯度的线性层权重
            last_layer_weight = None
            for name, param in reversed(list(model.named_parameters())):
                if 'classifier' in name and 'weight' in name and param.grad is not None:
                    last_layer_weight = param
                    break
            
            if last_layer_weight is not None:
                grad_norm = torch.norm(last_layer_weight.grad, p=2).item()
            else:
                grad_norm = 0.0
                
            optimizer.step()

            # 存储每个 Step 的数据
            losses.append(loss.item())
            grads.append(grad_norm)
            
            epoch_loss += loss.item()
            batches_n += 1
            progress_bar.set_postfix(loss=loss.item())

        # 记录 Epoch 平均损失
        learning_curve[epoch] = epoch_loss / batches_n
        val_acc = get_accuracy(model, val_loader)
        print(f"Epoch {epoch+1} 完成 - 训练平均 Loss: {learning_curve[epoch]:.4f} - 验证集 Acc: {val_acc*100:.2f}%")

    return np.array(losses), np.array(grads)

# =====================================================================
# ## 补全空缺 4：核心实验板块（ Section 2.2 和 2.3 ）
# =====================================================================

if __name__ == '__main__':
    
    for X, y in train_loader:
        print(f"成功加载 Batch 数据! 图像形状 (X): {X.shape}, 标签形状 (y): {y.shape}")
        print(f"单张图像特征值范围: 极小值={X.min().item():.4f}, 极大值={X.max().item():.4f}")
        break

    learning_rates = [1e-3, 1e-2, 1e-1, 1e-0]
    epo = 10  

    # 存储所有结果的列表
    vgg_all_losses = []
    vgg_all_grads = []
    bn_all_losses = []
    bn_all_grads = []

    # 1. 训练原版 Standard VGG_A 模型
    print("\n" + "="*20 + " 开始训练 Standard VGG_A (不同学习率) " + "="*20)
    for lr in learning_rates:
        print(f"\n>> 正在以学习率 lr={lr} 训练 Standard VGG_A...")
        set_random_seeds(seed_value=2020, device=device)
        model = VGG_A()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        
        losses, grads = train(model, optimizer, criterion, train_loader, val_loader, epochs_n=epo)
        vgg_all_losses.append(losses)
        vgg_all_grads.append(grads)

    # 2. 训练带 BatchNorm 的 VGG_BatchNorm 模型
    print("\n" + "="*20 + " 开始训练 Standard VGG + BatchNorm (不同学习率) " + "="*20)
    for lr in learning_rates:
        print(f"\n>> 正在以学习率 lr={lr} 训练 VGG_BatchNorm...")
        set_random_seeds(seed_value=2020, device=device)
        model = VGG_A_BatchNorm()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        
        losses, grads = train(model, optimizer, criterion, train_loader, val_loader, epochs_n=epo)
        bn_all_losses.append(losses)
        bn_all_grads.append(grads)

    # 3. 提取各个 Step 的极大、极小曲线
    vgg_all_losses = np.array(vgg_all_losses)
    bn_all_losses = np.array(bn_all_losses)

    vgg_min_curve = np.min(vgg_all_losses, axis=0)
    vgg_max_curve = np.max(vgg_all_losses, axis=0)
    bn_min_curve = np.min(bn_all_losses, axis=0)
    bn_max_curve = np.max(bn_all_losses, axis=0)

    vgg_all_grads = np.array(vgg_all_grads)
    bn_all_grads = np.array(bn_all_grads)
    vgg_min_grad = np.min(vgg_all_grads, axis=0)
    vgg_max_grad = np.max(vgg_all_grads, axis=0)
    bn_min_grad = np.min(bn_all_grads, axis=0)
    bn_max_grad = np.max(bn_all_grads, axis=0)

    # 4. 使用 fill_between 绘图
    steps = np.arange(len(vgg_min_curve))

    plt.figure(figsize=(10, 6))
    plt.fill_between(steps, vgg_min_curve, vgg_max_curve, color='blue', alpha=0.2, label='Standard VGG')
    plt.fill_between(steps, bn_min_curve, bn_max_curve, color='red', alpha=0.2, label='Standard VGG + BatchNorm')
    plt.title('Loss Landscape Comparison', fontsize=14)
    plt.xlabel('Steps', fontsize=12)
    plt.ylabel('Loss Value', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=12)

    loss_pic_path = os.path.join(figures_path, 'loss_landscape.png')
    plt.savefig(loss_pic_path, dpi=300, bbox_inches='tight')
    print(f"\n成功！Loss Landscape 对比图已保存至: {loss_pic_path}")

    plt.figure(figsize=(10, 6))
    plt.fill_between(steps, vgg_min_grad, vgg_max_grad, color='blue', alpha=0.2, label='Standard VGG (Grad)')
    plt.fill_between(steps, bn_min_grad, bn_max_grad, color='red', alpha=0.2, label='Standard VGG + BatchNorm (Grad)')
    plt.title('Gradient Landscape Comparison', fontsize=14)
    plt.xlabel('Steps', fontsize=12)
    plt.ylabel('Gradient L2 Norm', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=12)

    grad_pic_path = os.path.join(figures_path, 'gradient_landscape.png')
    plt.savefig(grad_pic_path, dpi=300, bbox_inches='tight')
    print(f"成功！Gradient 稳定性对比图已保存至: {grad_pic_path}")