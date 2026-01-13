dset=electricity
cw=336
tw=192
patch_len=12
stride=12
ech_p=10
ech_b=10
ech_f=20
freeze_epochs=10
id=1
mask_ratio=0.4
bridge_weight=100
temperature=0.5
bsz=16

# 0.9 0.1 ： 0.370 0.397
# 0.8 0.2 ： 0.367 0.394
# 0.7 0.3 ： 0.368 0.395
# 0.5 0.5 ： 0.369 0.396


# check and mkdir -p logs/${dset}
if [ ! -d "logs/bridge2/${dset}" ]; then
    mkdir -p logs/bridge2/${dset}
fi

for bridge_weight in 100; do
    for lr in 1e-5; do
        for tw in 96 192 336 720; do
            python patchtst_bridge2.py \
                --dset ${dset} \
                --pretrained_model saved_models/${dset}/masked_patchtst/based_model/patchtst_pretrained_cw${cw}_patch${patch_len}_stride${stride}_epochs-pretrain${ech_p}_mask${mask_ratio}_model1.pth \
                --n_epochs_bridge ${ech_b} \
                --context_points ${cw} \
                --target_points ${tw} \
                --patch_len ${patch_len} \
                --stride ${stride} \
                --mask_ratio ${mask_ratio} \
                --bridge_weight ${bridge_weight} \
                --temperature ${temperature} \
                --batch_size ${bsz} \
                --set_lr ${lr} \
                --d_model 128 \
                --d_ff 256 \
                --bridged_model_id ${id} \
                > logs/bridge2/${dset}/bridge_${dset}_${cw}_${tw}_lr${lr}_bw${bridge_weight}_t${temperature}.log

                python patchtst_finetune.py \
                --dset $dset \
                --is_finetune 1 \
                --context_points $cw \
                --target_points $tw \
                --n_epochs_finetune ${ech_f} \
                --n_epochs_freeze ${freeze_epochs} \
                --whether_bridge 1 \
                --batch_size ${bsz} \
                --pretrained_model saved_models/${dset}/masked_patchtst/based_model/${dset}_patchtst_bridged_cw${cw}_tw${tw}_patch${patch_len}_stride${stride}_epochs_bridge${ech_b}_lr${lr}_bw${bridge_weight}_t${temperature}_mr${mask_ratio}.pth \
                >> logs/bridge2/${dset}/bridge_${dset}_${cw}_${tw}_lr${lr}_bw${bridge_weight}_t${temperature}.log

            # plot
            # python plot_loss_curves.py \
            # --dset $dset \
            # --cw $cw \
            # --tw $tw \
            # --patch_len $patch_len \
            # --stride $stride \
            # --epochs_bridge $ech_b \
            # --epochs_finetune $ech_f \
            # --clusters $n_clusters \
            # --alpha $alpha \
            # --model_id $id \
            # --method_tag bridge2
        done
    done
done

for bridge_weight in 0; do
    for lr in 1e-5; do
        for tw in 96 192 336 720; do
            python patchtst_bridge2.py \
                --dset ${dset} \
                --pretrained_model saved_models/${dset}/masked_patchtst/based_model/patchtst_pretrained_cw${cw}_patch${patch_len}_stride${stride}_epochs-pretrain${ech_p}_mask${mask_ratio}_model1.pth \
                --n_epochs_bridge ${ech_b} \
                --context_points ${cw} \
                --target_points ${tw} \
                --patch_len ${patch_len} \
                --stride ${stride} \
                --mask_ratio ${mask_ratio} \
                --bridge_weight ${bridge_weight} \
                --temperature ${temperature} \
                --batch_size ${bsz} \
                --set_lr ${lr} \
                --d_model 128 \
                --d_ff 256 \
                --bridged_model_id ${id} \
                > logs/bridge2/${dset}/bridge_${dset}_${cw}_${tw}_lr${lr}_bw${bridge_weight}_t${temperature}.log

                python patchtst_finetune.py \
                --dset $dset \
                --is_finetune 1 \
                --context_points $cw \
                --target_points $tw \
                --n_epochs_finetune ${ech_f} \
                --n_epochs_freeze ${freeze_epochs} \
                --whether_bridge 1 \
                --batch_size ${bsz} \
                --pretrained_model saved_models/${dset}/masked_patchtst/based_model/${dset}_patchtst_bridged_cw${cw}_tw${tw}_patch${patch_len}_stride${stride}_epochs_bridge${ech_b}_lr${lr}_bw${bridge_weight}_t${temperature}_mr${mask_ratio}.pth \
                >> logs/bridge2/${dset}/bridge_${dset}_${cw}_${tw}_lr${lr}_bw${bridge_weight}_t${temperature}.log

            # plot
            # python plot_loss_curves.py \
            # --dset $dset \
            # --cw $cw \
            # --tw $tw \
            # --patch_len $patch_len \
            # --stride $stride \
            # --epochs_bridge $ech_b \
            # --epochs_finetune $ech_f \
            # --clusters $n_clusters \
            # --alpha $alpha \
            # --model_id $id \
            # --method_tag bridge2
        done
    done
done

for bridge_weight in 100; do
    for lr in 1e-4; do
        for tw in 96 192 336 720; do
            python patchtst_bridge2.py \
                --dset ${dset} \
                --pretrained_model saved_models/${dset}/masked_patchtst/based_model/patchtst_pretrained_cw${cw}_patch${patch_len}_stride${stride}_epochs-pretrain${ech_p}_mask${mask_ratio}_model1.pth \
                --n_epochs_bridge ${ech_b} \
                --context_points ${cw} \
                --target_points ${tw} \
                --patch_len ${patch_len} \
                --stride ${stride} \
                --mask_ratio ${mask_ratio} \
                --bridge_weight ${bridge_weight} \
                --temperature ${temperature} \
                --batch_size ${bsz} \
                --set_lr ${lr} \
                --d_model 128 \
                --d_ff 256 \
                --bridged_model_id ${id} \
                > logs/bridge2/${dset}/bridge_${dset}_${cw}_${tw}_lr${lr}_bw${bridge_weight}_t${temperature}.log

                python patchtst_finetune.py \
                --dset $dset \
                --is_finetune 1 \
                --context_points $cw \
                --target_points $tw \
                --n_epochs_finetune ${ech_f} \
                --n_epochs_freeze ${freeze_epochs} \
                --whether_bridge 1 \
                --batch_size ${bsz} \
                --pretrained_model saved_models/${dset}/masked_patchtst/based_model/${dset}_patchtst_bridged_cw${cw}_tw${tw}_patch${patch_len}_stride${stride}_epochs_bridge${ech_b}_lr${lr}_bw${bridge_weight}_t${temperature}_mr${mask_ratio}.pth \
                >> logs/bridge2/${dset}/bridge_${dset}_${cw}_${tw}_lr${lr}_bw${bridge_weight}_t${temperature}.log

            # plot
            # python plot_loss_curves.py \
            # --dset $dset \
            # --cw $cw \
            # --tw $tw \
            # --patch_len $patch_len \
            # --stride $stride \
            # --epochs_bridge $ech_b \
            # --epochs_finetune $ech_f \
            # --clusters $n_clusters \
            # --alpha $alpha \
            # --model_id $id \
            # --method_tag bridge2
        done
    done
done