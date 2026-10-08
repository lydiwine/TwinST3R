#!/bin/bash
set -e

cd ~/Monst3r/monst3r

# Dossiers
OUTPUT_DIR="results/MonST3REO_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt"
mkdir -p "$OUTPUT_DIR"

# Log horodaté
TS=$(date +%Y%m%d_%H%M%S)
LOG="$OUTPUT_DIR/train_${TS}.log"

echo "=== Démarrage : $(date) ===" | tee "$LOG"
echo "=== Log : $LOG ===" | tee -a "$LOG"

CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29604 launch_stereo.py --mode=train \
    --train_dataset="16_000 @ StereoTartanAirDUSt3R(dset='Hard', z_far=80, dataset_location='data/TartanAir', aug_crop=16, resolution=[(512, 288), (512, 384), (512, 336)], transform=ColorJitter, aug_focal=0.9) + 4_000 @ StereoSpringDUSt3R(dset='', z_far=80, dataset_location='data/spring', aug_crop=16, resolution=[(512, 288), (512, 384), (512, 336)], transform=ColorJitter, aug_focal=0.9) + 4_000 @ StereoDynamicReplicaDUSt3R(dataset_location='data/dr_v2', dset='valid', aug_crop=16, resolution=[(512, 288), (512, 384), (512, 336)], transform=ColorJitter, aug_focal=0.9)" \
    --test_dataset="200 @ StereoSintelDUSt3R(dset='clean', dataset_location='data/sintel_stereo/training', resolution=[(512, 288)]) + 200 @ StereoKittiDUSt3R(dataset_location='/datasets/kitti_stereo_2015/training', resolution=[(512, 160)])" \
    --train_criterion="ConfLoss(StereoRegr3D_ScaleShiftInv(L21, norm_mode='avg_dis'), alpha=0.2)" \
    --test_criterion="Regr3D_ScaleShiftInv(L21, gt_scale=True)" \
    --lr=0.00005 --min_lr=1e-06 --warmup_epochs=3 --epochs=50 --batch_size=4 --accum_iter=4 \
    --save_freq=3 --keep_freq=5 --eval_freq=1 \
    --output_dir="$OUTPUT_DIR" 2>&1 | tee -a "$LOG"

echo "=== Terminé : $(date) ===" | tee -a "$LOG"
