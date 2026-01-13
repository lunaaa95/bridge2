
import numpy as np
import pandas as pd
import os
import re
import torch
from torch import nn

from src.models.patchTST import PatchTST
from src.learner import Learner, transfer_weights
from src.callback.core import *
from src.callback.tracking import *
from src.callback.patch_mask import *
from src.callback.transforms import *
from src.metrics import *
from src.basics import set_device
from src.utils import set_seed
from datautils import *


import argparse

parser = argparse.ArgumentParser()
# Do bridge tune or directly test tuned model
parser.add_argument('--is_bridge', type=int, default=1, help='do finetuning or not')
# Dataset and dataloader
parser.add_argument('--dset_bridge', type=str, default='etth1', help='dataset name')
parser.add_argument('--context_points', type=int, default=512, help='sequence length')
parser.add_argument('--target_points', type=int, default=96, help='forecast horizon')
parser.add_argument('--batch_size', type=int, default=128, help='batch size')
parser.add_argument('--num_workers', type=int, default=0, help='number of workers for DataLoader')
parser.add_argument('--scaler', type=str, default='standard', help='scale the input data')
parser.add_argument('--features', type=str, default='M', help='for multivariate model or univariate model')
# Patch
parser.add_argument('--patch_len', type=int, default=12, help='patch length')
parser.add_argument('--stride', type=int, default=12, help='stride between patch')
# RevIN
parser.add_argument('--revin', type=int, default=1, help='reversible instance normalization')
# Model args
parser.add_argument('--n_layers', type=int, default=3, help='number of Transformer layers')
parser.add_argument('--n_heads', type=int, default=16, help='number of Transformer heads')
parser.add_argument('--d_model', type=int, default=128, help='Transformer d_model')
parser.add_argument('--d_ff', type=int, default=256, help='Tranformer MLP dimension')
parser.add_argument('--dropout', type=float, default=0.2, help='Transformer dropout')
parser.add_argument('--head_dropout', type=float, default=0.2, help='head dropout')
# Optimization args
parser.add_argument('--n_epochs_bridge', type=int, default=20, help='number of bridge epochs')
parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
# Pretrained model name
parser.add_argument('--pretrained_model', type=str, default=None, help='pretrained model name')
# model id to keep track of the number of models saved
parser.add_argument('--bridged_model_id', type=int, default=1, help='id of the saved brigetuned model')
parser.add_argument('--model_type', type=str, default='based_model', help='for multivariate model or univariate model')
# Pretrain mask
parser.add_argument('--mask_ratio', type=float, default=0.4, help='masking ratio for the input')
# PsudoLabel num
parser.add_argument('--n_clusters', type=int, default=10, help='number of label clusters')
parser.add_argument('--alpha', type=float, default=10., help='weight of psudo label loss')
# Pseudo label generation method
parser.add_argument('--use_model_encoding', type=int, default=0, help='use pretrained model to encode y before clustering (1) or direct KMeans on y (0)')
# Bridge specific args
parser.add_argument('--bridge_weight', type=float, default=0.3, help='weight of bridge loss')
parser.add_argument('--temperature', type=float, default=0.5, help='temperature parameter for bridge loss')
parser.add_argument('--adaptive_weight', type=int, default=0, help='use adaptive weight for bridge loss (1) or fixed weight (0)')
parser.add_argument('--adaptive_momentum', type=float, default=0.9, help='momentum for adaptive weight smoothing')
# Learning rate finder
parser.add_argument('--set_lr', type=float, default=None, help='set learning rate directly (skip lr finder if provided)')

args = parser.parse_args()
print('args:', args)

# 验证参数：如果使用模型编码，必须提供预训练模型路径
if args.use_model_encoding and args.pretrained_model is None:
    raise ValueError("当使用 --use_model_encoding=1 时，必须提供 --pretrained_model 参数")

args.save_path = 'saved_models/' + args.dset_bridge + '/masked_patchtst/' + args.model_type + '/'
if not os.path.exists(args.save_path): os.makedirs(args.save_path)

# 格式化数字，确保与脚本中的格式一致
def format_num_for_path(num):
    """格式化数字用于路径名，去掉不必要的.0，统一格式"""
    if num is None:
        return 'None'
    # 如果是整数，直接返回字符串
    if isinstance(num, int):
        return str(num)
    # 如果是浮点数
    if isinstance(num, float):
        # 如果是整数（如 0.0, 1.0），返回整数形式
        if num.is_integer():
            return str(int(num))
        # 对于科学计数法格式（如 1e-5），保持原样但统一格式
        if abs(num) < 0.001 or abs(num) >= 1000:
            # 使用科学计数法，格式化为 1e-5 而不是 1e-05
            s = f"{num:.0e}"
            # 去掉 e+0 或 e-0 中的 0，以及 e+ 中的 +
            s = s.replace('e+0', 'e').replace('e-0', 'e-').replace('e+', 'e')
            # 如果指数是单个数字，去掉前导零（如 1e-05 -> 1e-5）
            s = re.sub(r'e-0(\d)', r'e-\1', s)
            s = re.sub(r'e\+0(\d)', r'e+\1', s)
            return s
        # 对于普通小数，去掉末尾的0
        s = f"{num}".rstrip('0').rstrip('.')
        return s
    return str(num)

# 构建模型保存名称，只包含bridge训练相关的参数
# 使用实际的学习率：如果提供了set_lr则使用它，否则使用lr
actual_lr = args.set_lr if args.set_lr is not None else args.lr
suffix_name = '_cw'+str(args.context_points)+'_tw'+str(args.target_points) + '_patch'+str(args.patch_len) + '_stride' + str(args.stride) + '_epochs_bridge' + str(args.n_epochs_bridge) + '_lr' + format_num_for_path(actual_lr) + '_bw' + format_num_for_path(args.bridge_weight) + '_t' + format_num_for_path(args.temperature) + '_mr' + format_num_for_path(args.mask_ratio)
if args.is_bridge: args.save_bridged_model = args.dset_bridge+'_patchtst_bridged'+suffix_name
else: args.save_bridged_model = args.dset_bridge+'_patchtst_bridged'+suffix_name



# get available GPU devide
set_device()


def get_model(c_in, args, head_type, weight_path=None):
    """
    c_in: number of variables
    """
    # get number of patches
    num_patch = (max(args.context_points, args.patch_len)-args.patch_len) // args.stride + 1    
    print('number of patches:', num_patch)
    
    # get model
    model = PatchTST(c_in=c_in,
                target_dim=args.target_points,
                patch_len=args.patch_len,
                stride=args.stride,
                num_patch=num_patch,
                n_layers=args.n_layers,
                n_heads=args.n_heads,
                d_model=args.d_model,
                shared_embedding=True,
                d_ff=args.d_ff,                        
                dropout=args.dropout,
                head_dropout=args.head_dropout,
                act='relu',
                head_type='bridge',
                res_attention=False
                )    
    if weight_path: model = transfer_weights(weight_path, model)
    # print out the model size
    print('number of model params', sum(p.numel() for p in model.parameters() if p.requires_grad))
    return model

def find_lr():
    # get dataloader
    dls = get_dls(args)    
    # transfer weight
    # weight_path = args.save_path + args.pretrained_model + '.pth'
    model = get_model(dls.vars, args, head_type='bridge', weight_path=args.pretrained_model)
    # PretrainHead和BridgeHead结构相同，所以需要传递head的权重
    # model = transfer_weights(args.pretrained_model, model, exclude_head=False)
    # get loss: will be overwritten by PsudoLableMaskCB
    loss_func = torch.nn.MSELoss(reduction='mean')
    # get callbacks
    cbs = [RevInCB(dls.vars, denorm=False)] if args.revin else []
    cbs += [
             # 注意：SimpleEffectiveBridgeCB继承自PatchMaskCB，已经包含了masking功能
             # 不需要再单独添加PatchMaskCB，否则会导致重复的masking操作
             SimpleEffectiveBridgeCB(
            patch_len=args.patch_len,
            stride=args.stride, 
            mask_ratio=args.mask_ratio,
            bridge_weight=args.bridge_weight,      # 桥接损失的权重
            temperature=args.temperature,         # 温度参数
            adaptive_weight=bool(args.adaptive_weight),  # 是否使用自适应权重
            adaptive_momentum=args.adaptive_momentum     # 自适应权重平滑动量
    ),]

    # define learner
    learn = Learner(dls, model, 
                        loss_func, 
                        lr=args.lr, 
                        cbs=cbs,
                        n_inp=3
                        )                        
    # fit the data to the model
    suggested_lr = learn.lr_finder()
    print('suggested_lr', suggested_lr)
    return suggested_lr

def save_recorders(learn):
    train_loss = learn.recorder['train_loss']
    valid_loss = learn.recorder['valid_loss']
    df = pd.DataFrame(data={'train_loss': train_loss, 'valid_loss': valid_loss})
    df.to_csv(args.save_path + args.save_bridged_model + '_losses.csv', float_format='%.6f', index=False)


def bridge_func(lr=args.lr):
    print('bridging the pretrained model..')
    # get dataloader
    dls = get_dls(args)
    # get model     
    model = get_model(dls.vars, args, head_type='bridge', weight_path=args.pretrained_model)
    # transfer weight
    # weight_path = args.pretrained_model + '.pth'
    # PretrainHead和BridgeHead结构相同，所以需要传递head的权重
    # model = transfer_weights(args.pretrained_model, model, exclude_head=False)
    # get loss: will be replaced by loss in 
    loss_func = torch.nn.MSELoss(reduction='mean')

    # get callbacks
    cbs = [RevInCB(dls.vars, denorm=False)] if args.revin else []
    cbs += [
         # 注意：SimpleEffectiveBridgeCB继承自PatchMaskCB，已经包含了masking功能
         # 不需要再单独添加PatchMaskCB，否则会导致重复的masking操作
         SimpleEffectiveBridgeCB(
            patch_len=args.patch_len,
            stride=args.stride, 
            mask_ratio=args.mask_ratio,
            bridge_weight=args.bridge_weight,      # 桥接损失的权重
            temperature=args.temperature,         # 温度参数
            adaptive_weight=bool(args.adaptive_weight),  # 是否使用自适应权重
            adaptive_momentum=args.adaptive_momentum     # 自适应权重平滑动量
        ),
        SaveModelCB(monitor='valid_loss', fname=args.save_bridged_model,                       
                        path=args.save_path)]
    # define learner
    learn = Learner(dls, model, 
                        loss_func, 
                        lr=lr, 
                        cbs=cbs,
                        n_inp=3
                        )                        
    # fit the data to the model
    # learn.fit_one_cycle(n_epochs=args.n_epochs_pretrain, lr_max=lr)
    learn.bridge(n_epochs=args.n_epochs_bridge, base_lr=lr)

    # 打印保存的模型路径
    model_path = os.path.join(args.save_path, args.save_bridged_model + '.pth')
    print(f'Model saved to: {model_path}')

    train_loss = learn.recorder['train_loss']
    valid_loss = learn.recorder['valid_loss']
    df = pd.DataFrame(data={'train_loss': train_loss, 'valid_loss': valid_loss})
    df.to_csv(args.save_path + args.save_bridged_model + '_losses.csv', float_format='%.6f', index=False)


if __name__ == '__main__':
    set_seed(42)    
    args.dset = args.dset_bridge
    
    # 如果提供了set_lr，直接使用；否则使用lr finder
    if args.set_lr is not None:
        suggested_lr = args.set_lr
        print(f'Using provided learning rate: {suggested_lr}')
    else:
        suggested_lr = find_lr()
        print(f'suggested_lr from finder: {suggested_lr}')
    
    # Bridge
    bridge_func(suggested_lr)
    print('bridge completed')
    print('----------- Complete! -----------')

    

