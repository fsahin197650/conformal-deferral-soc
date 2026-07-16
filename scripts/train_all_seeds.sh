#!/bin/bash
set -e

SEEDS=(42 123 256 789 1024 2048 3333 4096 5555 7777)
TOTAL=${#SEEDS[@]}
START_ALL=$(date +%s)

echo "╔══════════════════════════════════════════════════════════╗"
echo "║   MAKALE A — C3 TRAINING: $TOTAL seeds × 1M timesteps         ║"
echo "║   $(date '+%Y-%m-%d %H:%M:%S')                                  ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

for i in "${!SEEDS[@]}"; do
    seed=${SEEDS[$i]}
    num=$((i + 1))
    
    echo "┌──────────────────────────────────────────────────────────┐"
    echo "│  ▶ SEED $seed BAŞLIYOR ($num/$TOTAL)  —  $(date '+%H:%M:%S')              │"
    echo "└──────────────────────────────────────────────────────────┘"
    
    START_SEED=$(date +%s)
    
    python -m src.makaleA.train_fusion --seed $seed \
        2>&1 | tee results/makaleA/logs/train_seed_${seed}.log
    
    END_SEED=$(date +%s)
    ELAPSED=$(( (END_SEED - START_SEED) / 60 ))
    
    echo "┌──────────────────────────────────────────────────────────┐"
    echo "│  ✅ SEED $seed BİTTİ ($num/$TOTAL)  —  ${ELAPSED} dakika  —  $(date '+%H:%M:%S')  │"
    echo "└──────────────────────────────────────────────────────────┘"
    echo ""
done

END_ALL=$(date +%s)
TOTAL_MIN=$(( (END_ALL - START_ALL) / 60 ))

echo "╔══════════════════════════════════════════════════════════╗"
echo "║  ✅ TÜM $TOTAL SEED TAMAMLANDI — Toplam: ${TOTAL_MIN} dakika       ║"
echo "║  Checkpoints: checkpoints/v2_fusion/fusion_seed*.zip    ║"
echo "╚══════════════════════════════════════════════════════════╝"
