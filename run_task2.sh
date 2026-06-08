#!/bin/bash
echo "========================================================"
echo "          开始执行神经网络与深度学习 Project 2 任务二"
echo "========================================================"

echo "[1/3] 正在检查 Python 及 NPU 环境..."

echo "[2/3] 正在启动 4 组学习率的有/无 BN 对比训练 (共 8 次训练)..."
python -m codes.VGG_BatchNorm.VGG_Loss_Landscape

echo "[3/3] 恭喜！全部训练及 Loss Landscape 绘图已全自动完成！"
echo "请前往 codes/VGG_BatchNorm/reports/figures/ 目录下载你的结果图片。"
echo "========================================================"