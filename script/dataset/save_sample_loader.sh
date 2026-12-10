#!/bin/bash
set -e

# bash script/dataset/save_sample_loader.sh

python -m app.dataset.save_sample_loader --dataset_name CollegeMsg --purpose val --seed 1 --batch_size 200
python -m app.dataset.save_sample_loader --dataset_name CollegeMsg --purpose test --seed 1 --batch_size 200

python -m app.dataset.save_sample_loader --dataset_name email-Eu-core-temporal --purpose val --seed 1 --batch_size 200
python -m app.dataset.save_sample_loader --dataset_name email-Eu-core-temporal --purpose test --seed 1 --batch_size 200

python -m app.dataset.save_sample_loader --dataset_name soc-sign-bitcoinalpha --purpose val --seed 1 --batch_size 200
python -m app.dataset.save_sample_loader --dataset_name soc-sign-bitcoinalpha --purpose test --seed 1 --batch_size 200

python -m app.dataset.save_sample_loader --dataset_name soc-sign-bitcoinotc --purpose val --seed 1 --batch_size 200
python -m app.dataset.save_sample_loader --dataset_name soc-sign-bitcoinotc --purpose test --seed 1 --batch_size 200