dset=electricity
cw=336
tw=96
patch_len=12
stride=12
ech_p=10
ech_f=20
freeze_epochs=10
id=1
mask_ratio=0.4
bsz=32

if [ ! -d "logs/${dset}" ]; then
    mkdir -p logs/${dset}
fi

for tw in 96 192 336 720; do
    python patchtst_finetune.py \
    --dset ${dset} \
    --is_finetune 1 \
    --context_points $cw \
    --target_points $tw \
    --whether_bridge 0 \
    --n_epochs_freeze 10 \
    --batch_size $bsz \
    --lr_scale 0.5 \
    --n_epochs_finetune 20 \
    --pretrained_model saved_models/${dset}/masked_patchtst/based_model/patchtst_pretrained_cw${cw}_patch${patch_len}_stride${stride}_epochs-pretrain${ech_p}_mask${mask_ratio}_model1.pth \
    > logs/bridge2/${dset}/finetune_${dset}_${cw}_${tw}.log

    # plot
    python plot_loss_curves.py \
    --dset $dset \
    --cw $cw \
    --tw $tw \
    --patch_len $patch_len \
    --stride $stride \
    --epochs_finetune $ech_f \
    --model_id $id \
    --skip_bridge
done