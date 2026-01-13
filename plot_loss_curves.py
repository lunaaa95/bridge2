import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import argparse

# 设置中文字体（如果需要显示中文）
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False

# dset cw, tw, patch_len, stride, epochs_bridge, clusters, alpha, model_id作为参数传入
parser = argparse.ArgumentParser()
parser.add_argument('--dset', type=str, default='ettm1')
parser.add_argument('--cw', type=int, default=512)
parser.add_argument('--tw', type=int, default=96)
parser.add_argument('--patch_len', type=int, default=12)
parser.add_argument('--stride', type=int, default=12)
parser.add_argument('--epochs_bridge', type=int, default=30)
parser.add_argument('--clusters', type=int, default=100)
parser.add_argument('--alpha', type=float, default=0.1)
parser.add_argument('--model_id', type=int, default=1)
parser.add_argument('--epochs_finetune', type=int, default=10)
parser.add_argument('--method_tag', type=str, default='direct', choices=['direct', 'encoded'],
                    help='bridge model variant: direct (KMeans on y) or encoded (model-encoded y)')
parser.add_argument('--skip_bridge', action='store_true', help='Skip bridge stage and plot pretrain to finetune only')

args = parser.parse_args()
dset = args.dset
cw = args.cw
tw = args.tw
patch_len = args.patch_len
stride = args.stride
epochs_bridge = args.epochs_bridge
epochs_finetune = args.epochs_finetune
clusters = args.clusters
alpha = args.alpha
model_id = args.model_id
method_tag = args.method_tag
skip_bridge = args.skip_bridge

# 文件路径
base_dir = f"saved_models/{dset}/masked_patchtst/based_model"
pretrain_file = os.path.join(base_dir, f"patchtst_pretrained_cw{cw}_patch{patch_len}_stride{stride}_epochs-pretrain10_mask0.4_model1_losses.csv")
bridge_file = os.path.join(base_dir, f"{dset}_patchtst_bridged_cw{cw}_tw{tw}_patch{patch_len}_stride{stride}_epochs_bridge{epochs_bridge}_clusters{clusters}_alpha{alpha}_{method_tag}_model{model_id}_losses.csv")
finetune_file = os.path.join(base_dir, f"{dset}_patchtst_fine+bridge_cw{cw}_tw{tw}_patch{patch_len}_stride{stride}_epochs-finetune{epochs_finetune}_model{model_id}_losses.csv")
if skip_bridge:
    finetune_file = os.path.join(base_dir, f"{dset}_patchtst_finetuned_cw{cw}_tw{tw}_patch{patch_len}_stride{stride}_epochs-finetune{epochs_finetune}_model{model_id}_losses.csv")


# 读取数据
pretrain_df = pd.read_csv(pretrain_file)
finetune_df = pd.read_csv(finetune_file)
if not skip_bridge:
    bridge_df = pd.read_csv(bridge_file)

# 创建图形
fig, ax = plt.subplots(figsize=(12, 6))

# 计算每个阶段的起始epoch
pretrain_epochs = len(pretrain_df)
finetune_epochs = len(finetune_df)
if not skip_bridge:
    bridge_epochs = len(bridge_df)
else:
    bridge_epochs = 0

# 生成epoch编号
pretrain_epoch_nums = np.arange(1, pretrain_epochs + 1)
if not skip_bridge:
    bridge_epoch_nums = np.arange(pretrain_epochs + 1, pretrain_epochs + bridge_epochs + 1)
    finetune_epoch_nums = np.arange(pretrain_epochs + bridge_epochs + 1, pretrain_epochs + bridge_epochs + finetune_epochs + 1)
else:
    finetune_epoch_nums = np.arange(pretrain_epochs + 1, pretrain_epochs + finetune_epochs + 1)

# 绘制train loss
ax.plot(pretrain_epoch_nums, pretrain_df['train_loss'], 'b-', label='Pretrain Train Loss', linewidth=2)
if not skip_bridge:
    ax.plot(bridge_epoch_nums, bridge_df['train_loss'], 'g-', label='Bridge Train Loss', linewidth=2)
ax.plot(finetune_epoch_nums, finetune_df['train_loss'], 'r-', label='Finetune Train Loss', linewidth=2)

# 绘制valid loss
ax.plot(pretrain_epoch_nums, pretrain_df['valid_loss'], 'b--', label='Pretrain Valid Loss', linewidth=2, alpha=0.7)
if not skip_bridge:
    ax.plot(bridge_epoch_nums, bridge_df['valid_loss'], 'g--', label='Bridge Valid Loss', linewidth=2, alpha=0.7)
ax.plot(finetune_epoch_nums, finetune_df['valid_loss'], 'r--', label='Finetune Valid Loss', linewidth=2, alpha=0.7)

# 添加阶段分隔线
if not skip_bridge:
    ax.axvline(x=pretrain_epochs + 0.5, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)
    ax.axvline(x=pretrain_epochs + bridge_epochs + 0.5, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)
else:
    ax.axvline(x=pretrain_epochs + 0.5, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)

# 设置标签和标题
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Loss', fontsize=12)
if not skip_bridge:
    ax.set_title('Training Loss Curves: Pretrain → Bridge → Finetune', fontsize=14, fontweight='bold')
else:
    ax.set_title('Training Loss Curves: Pretrain → Finetune', fontsize=14, fontweight='bold')
ax.legend(loc='best', fontsize=10)
ax.grid(True, alpha=0.3)

# 添加阶段标注
ax.text(pretrain_epochs / 2, ax.get_ylim()[1] * 0.95, 'Pretrain', 
        ha='center', va='top', fontsize=11, fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
if not skip_bridge:
    ax.text(pretrain_epochs + bridge_epochs / 2, ax.get_ylim()[1] * 0.95, 'Bridge', 
            ha='center', va='top', fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    finetune_center = pretrain_epochs + bridge_epochs + finetune_epochs / 2
else:
    finetune_center = pretrain_epochs + finetune_epochs / 2
ax.text(finetune_center, ax.get_ylim()[1] * 0.95, 'Finetune', 
        ha='center', va='top', fontsize=11, fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))

# 调整布局
plt.tight_layout()

# 保存图片
if not skip_bridge:
    output_file = 'loss_curves_' + dset + '_cw' + str(cw) + '_tw' + str(tw) + '_patch' + str(patch_len) + '_stride' + str(stride) + '_epochs_bridge' + str(epochs_bridge) + '_clusters' + str(clusters) + '_alpha' + str(alpha) + method_tag + '_model' + str(model_id) + '.png'
else:
    output_file = 'loss_curves_' + dset + '_cw' + str(cw) + '_tw' + str(tw) + '_patch' + str(patch_len) + '_stride' + str(stride) + '_pretrain_finetune_model' + str(model_id) + '.png'
plt.savefig('figs/' + output_file, dpi=300, bbox_inches='tight')
print(f"Loss curves saved to {output_file}")

# 显示图片

# plt.show()

