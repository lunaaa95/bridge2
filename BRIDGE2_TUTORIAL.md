# Bridge2 运行教程（CUDA 环境）

## 前置准备
- 环境：已激活的 conda 虚拟环境，含 PyTorch（CUDA 版）、pandas、numpy、scikit-learn。
- GPU：确认 `torch.cuda.is_available()` 为 True，可用 `CUDA_VISIBLE_DEVICES=0` 指定卡。
- 数据：`dataset/` 下已软链到 `/Users/fffantast/Desktop/data/all_datasets`，其中包含 `ETT-small/ETTh1.csv` 等；无需额外下载。

## 1. 预训练（可选但推荐）
示例（ETTh1）：
```bash
CUDA_VISIBLE_DEVICES=0 python patchtst_pretrain.py \
  --dset etth1 \
  --mask_ratio 0.4 \
  --n_epochs_pretrain 10 \
  --context_points 336 \
  > logs/pretrain_etth1.log
```
生成权重示例路径：`saved_models/etth1/masked_patchtst/based_model/patchtst_pretrained_cw336_patch12_stride12_epochs-pretrain10_mask0.4_model1.pth`

## 2. Bridge2 运行
核心参数：`--dset_bridge`（注意不是 --dset）、`--context_points/--target_points`、`--patch_len/--stride`、`--memory_size/--triplet_alpha/--triplet_beta`、`--use_pretrain_loss`、`--pretrained_model`（可选）。

### 2.1 轻量冒烟（纯 Triplet，验证流程）
```bash
CUDA_VISIBLE_DEVICES=0 python patchtst_bridge2.py \
  --dset_bridge etth1 \
  --context_points 64 --target_points 64 \
  --patch_len 8 --stride 8 \
  --batch_size 16 --num_workers 0 \
  --n_epochs_bridge 1 \
  --memory_size 64 --margin 1.0 \
  --triplet_alpha 0.5 --triplet_beta 0.5 \
  --n_layers 1 --n_heads 2 --d_model 32 --d_ff 64 \
  --use_pretrain_loss 0 \
  --pretrained_model None
```

### 2.2 正式配置（加载预训练）
```bash
CUDA_VISIBLE_DEVICES=0 python patchtst_bridge2.py \
  --dset_bridge etth1 \
  --context_points 512 --target_points 96 \
  --patch_len 12 --stride 12 \
  --batch_size 128 --num_workers 4 \
  --n_epochs_bridge 10 \
  --memory_size 1024 --margin 1.0 \
  --triplet_alpha 0.7 --triplet_beta 0.3 \
  --use_pretrain_loss 1 \
  --pretrained_model saved_models/etth1/masked_patchtst/based_model/patchtst_pretrained_cw512_patch12_stride12_epochs-pretrain10_mask0.4_model1.pth
```
输出模型将保存在 `saved_models/<dset>/masked_patchtst/based_model/`。

## 3. 可选微调
使用 `patchtst_finetune.py`，将 `--pretrained_model` 指向 bridge2 生成的权重，并设置 `--whether_bridge 1`。其他参数参考现有 finetune 脚本。

## 4. 脚本修正提示
- `scripts/bridge2/*.sh` 需将 `--dset` 改为 `--dset_bridge`，并补齐预训练轮次变量（如 `ech_p=10`），确保权重路径正确。
- 确认调用 `patchtst_bridge2.py` 而非旧版 `patchtst_bridge.py`。

## 5. 常见问题
- 报“unrecognized arguments: --dset”：脚本未替换为 `--dset_bridge`。
- 找不到预训练权重：先跑预训练，或将 `--pretrained_model None` 走纯 Triplet。
- Triplet 无梯度：已在回调中做保底梯度处理；若 batch 太小，可适当增大 batch 或减小 `mask_ratio`/`memory_size`。***
