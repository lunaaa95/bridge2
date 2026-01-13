dset=exchange
mask_ratio=0.4
patch_len=12
stride=12
ech_p=10
cw=336

python patchtst_pretrain.py \
--dset $dset \
--patch_len $patch_len \
--stride $stride \
--n_epochs_pretrain $ech_p \
--context_points $cw \
--mask_ratio $mask_ratio > logs/pretrain_${dset}_patch${patch_len}_stride${stride}_epochs-pretrain${ech_p}_cw${cw}_mask${mask_ratio}.log