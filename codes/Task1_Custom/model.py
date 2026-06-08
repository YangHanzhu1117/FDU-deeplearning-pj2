import torch
import torch.nn as nn
import numpy as np

def get_number_of_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

class CustomResidualBlock(nn.Module):
    """融合了Conv2d + BatchNorm + 激活函数 + 残差连接"""
    def __init__(self, in_channels, out_channels, stride=1, act_layer=nn.ReLU, use_residual=True):
        super().__init__()
        self.use_residual = use_residual
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        # GELU 不支持 inplace 参数，单独判断一下
        if act_layer == nn.GELU:
            self.act = act_layer()
        else:
            self.act = act_layer(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # 当尺寸或通道数不一致时，使用 1x1 卷积和 BN 转换残差特征图
        self.shortcut = nn.Sequential()
        if (stride != 1 or in_channels != out_channels) and self.use_residual:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        # 实验 E：如果指定不使用残差连接，则旁路置零，不进行残差相加
        residual = self.shortcut(x) if self.use_residual else None
        
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        if self.use_residual and residual is not None:
            out += residual
        out = self.act(out)
        return out

class CustomCIFARNet(nn.Module):
    """
    自主设计的 CIFAR-10 分类网络：
    1. 滤波器通道数可调 (channels = [16, 32, 64] 或 [32, 64, 128] 等，满足实验 A)
    2. 激活函数自由切换 (relu / gelu / leaky_relu，满足实验 C)
    3. 残差连接可开关 (use_residual = True / False，满足实验 E)
    """
    def __init__(self, channels=[32, 64, 128], num_classes=10, act_type='gelu', use_residual=True, use_dropout=True):
        super().__init__()
        
        if act_type == 'relu':
            act_layer = nn.ReLU
        elif act_type == 'gelu':
            act_layer = nn.GELU
        elif act_type == 'leaky_relu':
            act_layer = nn.LeakyReLU
        else:
            raise ValueError(f"未知的激活函数类型: {act_type}")

        # 第一层：初始特征提取
        self.prep_conv = nn.Sequential(
            nn.Conv2d(3, channels[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            act_layer() if act_layer == nn.GELU else act_layer(inplace=True)
        )
        
        # 3个残差级联阶段 + 2D 池化
        self.stage1 = CustomResidualBlock(channels[0], channels[0], stride=1, act_layer=act_layer, use_residual=use_residual)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 32x32 -> 16x16
        
        self.stage2 = CustomResidualBlock(channels[0], channels[1], stride=1, act_layer=act_layer, use_residual=use_residual)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 16x16 -> 8x8
        
        self.stage3 = CustomResidualBlock(channels[1], channels[2], stride=1, act_layer=act_layer, use_residual=use_residual)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)  # 8x8 -> 4x4
        
        # 分类头段 (Fully-Connected layer)
        self.dropout_rate = 0.4 if use_dropout else 0.0
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=self.dropout_rate),
            nn.Linear(channels[2] * 4 * 4, 256),
            act_layer() if act_layer == nn.GELU else act_layer(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.prep_conv(x)
        x = self.pool1(self.stage1(x))
        x = self.pool2(self.stage2(x))
        x = self.pool3(self.stage3(x))
        x = self.classifier(x)
        return x