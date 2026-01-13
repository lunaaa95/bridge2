dset=ettm1
mask_ratio=0.4

python patchtst_pretrain.py \
--dset $dset \
--mask_ratio $mask_ratio > logs/pretrain_${dset}_mask${mask_ratio}.log