#!/bin/bash
# Mini run through the REAL launcher (real lr schedule, real eval pass, real checkpoint saving) with a tiny dataset size,
# plus a crash/resume test. Covers what the 100-step smoke test cannot: epoch-level lr schedule, evaluation every epoch,
# checkpoint writing and reading, resume after a kill, GPU memory over several epochs.
#
# Usage (from the repo root):
#   bash tests/smoke_pipeline.sh stereo
#   bash tests/smoke_pipeline.sh temporal
#
# Phase A: runs until "Epoch: [KILL_EPOCH]" appears in the log, then the whole process group is killed with SIGKILL.
# Phase B: the SAME command is started again and must resume from checkpoint-last.pth and finish.
# Then tests/smoke_pipeline_check.py writes <OUT_ROOT>/<mode>/report.md.
#
# Tunable through environment variables: EPOCHS (4), KILL_EPOCH (2), N_TA/N_SP/N_DR (342/85/85 = 512 samples per epoch,
# i.e. 16 optimizer steps of effective batch 32), NTEST (16), PORT, MAX_WAIT (seconds, 2400), OUT_ROOT.
set -uo pipefail
MODE=${1:?usage: bash tests/smoke_pipeline.sh stereo|temporal}
cd "$(dirname "$0")/.." || exit 1

OUT_ROOT=${OUT_ROOT:-results/smoke_pipeline}
EPOCHS=${EPOCHS:-4}
KILL_EPOCH=${KILL_EPOCH:-2}
N_TA=${N_TA:-342}; N_SP=${N_SP:-85}; N_DR=${N_DR:-85}
NTEST=${NTEST:-16}
PORT=${PORT:-29631}
MAX_WAIT=${MAX_WAIT:-2400}
WARMUP_EPOCHS=1
BS=2; ACCUM=8

BASE="$OUT_ROOT/$MODE"
RUN="$BASE/run"
if [ -d "$RUN" ] && [ -n "$(ls -A "$RUN" 2>/dev/null)" ]; then
    echo "$RUN is not empty: remove it first (otherwise phase A would resume from an old checkpoint)." >&2; exit 1
fi
mkdir -p "$BASE" "$RUN"

AUG="aug_crop=16, resolution=[(512, 288), (512, 384), (512, 336)], transform=ColorJitter"
if [ "$MODE" = "stereo" ]; then
    LAUNCHER=launch_twinst3r.py
    TWINST3R_MODE=stereo
    SAUG="${AUG}, aug_focal=0.9"
    TRAIN="${N_TA} @ StereoTartanAirDUSt3R(dset='Hard', z_far=80, dataset_location='data/tartanair', ${SAUG}) + ${N_SP} @ StereoSpringDUSt3R(dset='train', z_far=80, dataset_location='data/spring', ${SAUG}) + ${N_DR} @ StereoDynamicReplicaDUSt3R(dataset_location='data/dr_v2', dset='valid', ${SAUG})"
    TEST="${NTEST} @ StereoSintelDUSt3R(dset='clean', z_far=80, dataset_location='data/sintel/training', resolution=[(512, 288)]) + ${NTEST} @ StereoKittiDUSt3R(dataset_location='data/kitti_stereo_2015/training', resolution=[(512, 160)], baseline=0.54)"
    TRAIN_CRIT="ConfLoss(StereoRegr3D(L21), alpha=0.2)"
    TEST_CRIT="StereoRegr3D(L21)"
elif [ "$MODE" = "temporal" ]; then
    LAUNCHER=launch_twinst3r.py
    TWINST3R_MODE=temporal
    TMP="S=2, ${AUG}, strides=[1,2,3,4,5,6,7,8,9], dist_type='linear_1_2', aug_focal=0.9"
    TRAIN="${N_TA} @ TarTanAirDUSt3R(dset='Hard', z_far=80, dataset_location='data/tartanair', ${TMP}) + ${N_SP} @ SpringDUSt3R(dset='train', z_far=80, dataset_location='data/spring', ${TMP}) + ${N_DR} @ DynamicReplicaTemporalValid(dataset_location='data/dr_v2', dset='valid', ${TMP})"
    TEST="${NTEST} @ SintelDUSt3R(dset='final', z_far=80, S=2, strides=[1,2,3,4,5,6,7,8,9], resolution=[(512, 224)], seed=777)"
    TRAIN_CRIT="ConfLoss(Regr3D(L21, norm_mode='avg_dis'), alpha=0.2)"
    TEST_CRIT="Regr3D_ScaleShiftInv(L21, gt_scale=True)"
else
    echo "mode must be stereo or temporal" >&2; exit 1
fi

if ss -ltn 2>/dev/null | grep -q ":${PORT} "; then echo "port $PORT already in use" >&2; exit 1; fi
# disk: one mini-run wrote 18.6 GiB of checkpoints in the stereo test (4 x 4.11 GiB + 2.13 GiB); a full disk makes torch.save fail
MIN_FREE_GB=${MIN_FREE_GB:-20}
FREE_GB=$(df -BG --output=avail "$BASE" | tail -1 | tr -dc '0-9')
if [ "$FREE_GB" -lt "$MIN_FREE_GB" ]; then echo "only ${FREE_GB} GiB free on the disk of $BASE (< ${MIN_FREE_GB} GiB): free some space first (MIN_FREE_GB to override)" >&2; exit 1; fi
BUSY=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0,1 | awk '$1>500' | wc -l)
if [ "$BUSY" -gt 0 ]; then echo "GPU 0 or 1 already in use by another process" >&2; exit 1; fi

# same arguments as the real run, except: tiny dataset sizes, warmup_epochs, epochs, save_freq, keep_freq
run_training() {
    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port="$PORT" "$LAUNCHER" --twinst3r_mode="$TWINST3R_MODE" --mode=train \
        --train_dataset="$TRAIN" --test_dataset="$TEST" \
        --train_criterion="$TRAIN_CRIT" --test_criterion="$TEST_CRIT" \
        --lr=0.00005 --min_lr=1e-06 --warmup_epochs="$WARMUP_EPOCHS" --epochs="$EPOCHS" \
        --batch_size="$BS" --accum_iter="$ACCUM" --save_freq=1 --keep_freq=2 --eval_freq=1 \
        --output_dir="$RUN"
}
export -f run_training
export PORT LAUNCHER TWINST3R_MODE TRAIN TEST TRAIN_CRIT TEST_CRIT WARMUP_EPOCHS EPOCHS BS ACCUM RUN

# GPU memory sampling every 10 s (nvidia-smi reports what the process holds, i.e. allocated + cached)
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader,nounits -i 0,1 -l 10 > "$BASE/gpu.csv" &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

echo ">>> [$(date +%H:%M:%S)] phase A ($MODE): run until 'Epoch: [$KILL_EPOCH]' appears, then kill"
setsid bash -c run_training > "$BASE/phaseA.log" 2>&1 &
PID=$!
T0=$(date +%s); KILLED_BY=timeout
while kill -0 "$PID" 2>/dev/null; do
    # match the TRAINING header only: "Test Epoch: [n]" is printed before the checkpoint saves of that iteration
    if grep -qE "\] Epoch: \[$KILL_EPOCH\]" "$BASE/phaseA.log"; then KILLED_BY="epoch_${KILL_EPOCH}_started"; break; fi
    if [ $(( $(date +%s) - T0 )) -gt "$MAX_WAIT" ]; then break; fi
    sleep 5
done
if kill -0 "$PID" 2>/dev/null; then
    kill -9 -- "-$PID" 2>/dev/null
    pkill -9 -f -- "--output_dir=$RUN" 2>/dev/null
    echo "phase A killed ($KILLED_BY) after $(( $(date +%s) - T0 )) s" | tee "$BASE/phaseA.killed"
else
    echo "phase A ended by itself (exit before the kill point); see $BASE/phaseA.log" | tee "$BASE/phaseA.killed"
fi
sleep 30        # let the GPUs release their memory

echo ">>> [$(date +%H:%M:%S)] phase B: same command, must resume from checkpoint-last.pth"
run_training > "$BASE/phaseB.log" 2>&1
echo "phase B exit code: $?" | tee "$BASE/phaseB.exit"

kill $MON 2>/dev/null
python tests/smoke_pipeline_check.py --base "$BASE" --epochs "$EPOCHS" --warmup_epochs "$WARMUP_EPOCHS" \
    --lr 0.00005 --min_lr 1e-06 --samples_per_epoch $(( N_TA + N_SP + N_DR )) --eff_batch $(( BS * ACCUM * 2 )) \
    --real_samples_per_epoch 24000 --real_epochs 50
echo "report: $BASE/report.md"
