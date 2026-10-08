#!/bin/bash
# run_all_tests.sh
# Lance les 4 tests séquentiellement sur le GPU 1.
# Résistant à la déconnexion SSH (utilisé avec nohup).

set -e   # arrête si une commande échoue
set -u   # erreur si variable non définie

cd ~/Monst3r/monst3r

# Forcer le GPU 1
export CUDA_VISIBLE_DEVICES=1

# Créer le dossier de logs
mkdir -p runs/loss_diag

# Timestamp global
TS=$(date +%Y%m%d_%H%M%S)
GLOBAL_LOG="runs/loss_diag/sequence_${TS}.log"

echo "===============================================" | tee -a "$GLOBAL_LOG"
echo "Séquence de tests démarrée : $(date)" | tee -a "$GLOBAL_LOG"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" | tee -a "$GLOBAL_LOG"
echo "===============================================" | tee -a "$GLOBAL_LOG"

run_one() {
    local name="$1"
    shift
    local log="runs/loss_diag/${name}_${TS}.log"
    echo "" | tee -a "$GLOBAL_LOG"
    echo ">>> [$(date +%H:%M:%S)] Démarrage : $name" | tee -a "$GLOBAL_LOG"
    echo ">>> Commande : $@" | tee -a "$GLOBAL_LOG"
    echo ">>> Log : $log" | tee -a "$GLOBAL_LOG"

    if python "$@" > "$log" 2>&1; then
        echo ">>> [$(date +%H:%M:%S)] OK : $name" | tee -a "$GLOBAL_LOG"
    else
        echo ">>> [$(date +%H:%M:%S)] ÉCHEC : $name (voir $log)" | tee -a "$GLOBAL_LOG"
    fi
}

run_one "1_per_group_DynamicReplica" -m tests.loss_diagnostics --exp per_group --dataset DynamicReplica
run_one "2_clip_Spring"              -m tests.loss_diagnostics --exp clip     --dataset Spring
run_one "3_clip_TartanAir"           -m tests.loss_diagnostics --exp clip     --dataset TartanAir
run_one "4_clip_DynamicReplica"      -m tests.loss_diagnostics --exp clip     --dataset DynamicReplica

echo "" | tee -a "$GLOBAL_LOG"
echo "===============================================" | tee -a "$GLOBAL_LOG"
echo "Séquence terminée : $(date)" | tee -a "$GLOBAL_LOG"
echo "===============================================" | tee -a "$GLOBAL_LOG"
