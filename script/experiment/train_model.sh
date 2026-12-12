#!/bin/bash

# MODELS=("TGAT" "TGN" "CAW-N" "GraphMixer" "DyGFormer" "CTAN" "TPNet" "ReaCH-TGN")
MODELS=("ReaCH-TGN")
# DATASETS=("CollegeMsg" "email-Eu-core-temporal" "soc-sign-bitcoinalpha" "soc-sign-bitcoinotc")
DATASETS=("email-Eu-core-temporal" "soc-sign-bitcoinalpha" "soc-sign-bitcoinotc")
SEEDS=(1 2 3)
LRS=(0.0001 0.0005)

for MODEL in "${MODELS[@]}"; do
    for DATASET in "${DATASETS[@]}"; do
        for SEED in "${SEEDS[@]}"; do
            for LR in "${LRS[@]}"; do
                echo "Running: model=$MODEL, dataset=$DATASET, seed=$SEED, lr=$LR"

                python -m app.experiment.train_model \
                    --model_name "$MODEL" \
                    --dataset_name "$DATASET" \
                    --seed "$SEED" \
                    --lr "$LR" \
                    --use_mlflow 1 \
                    --experiment_name TRNet \
                    --save_model 1
            done
        done
    done
done