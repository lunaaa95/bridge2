dset=traffic
mask_ratio=0.4
cw=336
bsz=32

python patchtst_pretrain.py \
--dset $dset \
--mask_ratio $mask_ratio \
--context_points $cw \
--batch_size $bsz \
--n_epochs_pretrain 20 \
--device_id 3 \
> logs/pretrain_${dset}_mask${mask_ratio}_n20.log