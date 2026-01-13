dset=electricity
mask_ratio=0.4
cw=336
bsz=32

python patchtst_pretrain.py \
--dset $dset \
--mask_ratio $mask_ratio \
--context_points $cw \
--batch_size $bsz \
--n_epochs_pretrain 10 \
--device_id 1 \
> logs/pretrain_${dset}_mask${mask_ratio}.log