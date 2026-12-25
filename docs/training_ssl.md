# Reference Self-supervised Training Procedure

Before running any training scripts, set the `OMP_NUM_THREADS` environment variable appropriately for your system.

## SSL Pretraining

- [Barlow Twins](#barlow-twins)
- [BYOL](#byol)
- [CAPI](#capi)
- [CAPI-DINO](#capi-dino)
- [Data2Vec](#data2vec)
- [Data2Vec2](#data2vec2)
- [DINO v1](#dino-v1)
- [DINO v2](#dino-v2)
- [DINO v2 Dist](#dino-v2-dist)
- [Franca](#franca)
- [I-JEPA](#i-jepa)
- [iBOT](#ibot)
- [LeJEPA](#lejepa)
- [MMCR](#mmcr)
- [NEPA](#nepa)
- [RotNet](#rotnet)
- [SimCLR](#simclr)
- [SimDINO v2](#simdino-v2)
- [VICReg](#vicreg)

### Barlow Twins

#### Barlow Twins: EfficientNet v2 Small

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_barlow_twins --network efficientnet_v2_s --batch-size 192 --opt lars --lr 0.2 --bias-lr 0.0048 --lr-scale 256 --wd 0.000001 --lr-scheduler-update step --lr-scheduler cosine --epochs 800 --warmup-epochs 10 --sync-bn --amp --compile --data-path data/training data/raw_data data/detection_data/training ~/Datasets
```

#### Barlow Twins: RegNet Y 1.6 GF

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_barlow_twins --network regnet_y_1_6g --projector-dims 4096 4096 4096 --batch-size 256 --opt lars --lr 0.2 --bias-lr 0.0048 --lr-scale 256 --wd 0.000001 --lr-scheduler-update step --lr-scheduler cosine --epochs 800 --warmup-epochs 10 --sync-bn --amp --compile --data-path data/training
```

### BYOL

Use `--sync-bn` when batch size is 32 or below.

#### BYOL: RegNet X 4 GF

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_byol --network regnet_x_4g --batch-size 128 --opt lars --lr 0.2 --wd 0.0000015 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --epochs 600 --warmup-epochs 10 --amp --compile --data-path data/training data/raw_data data/detection_data/training ~/Datasets
```

### CAPI

#### CAPI: Hiera AbsWin Small

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_capi --network hiera_abswin_small --decoder-layers 6 --decoder-dim 768 --mask-ratio 0.6 --kept-mask-ratio 0.2 --batch-size 512 --opt adamw --opt-betas 0.9 0.95 --grad-accum-steps 16 --lr 0.001 --wd 0.1 --norm-wd 0.01 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 0 --epochs 600 --warmup-epochs 40 --amp --amp-dtype bfloat16 --compile --compile-opt --data-path data/training data/raw_data
```

#### CAPI: Hiera AbsWin Base Plus

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_capi --network hiera_abswin_base_plus --decoder-layers 8 --decoder-dim 768 --mask-ratio 0.6 --kept-mask-ratio 0.2 --batch-size 448 --opt adamw --opt-betas 0.9 0.95 --grad-accum-steps 16 --lr 0.001 --wd 0.1 --norm-wd 0.01 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 0 --epochs 400 --warmup-epochs 40 --amp --amp-dtype bfloat16 --compile --compile-opt --wds --wds-info data/ssl_packed/_info.json
```

#### CAPI: Hiera AbsWin Large

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_capi --network hiera_abswin_large --mask-ratio 0.6 --kept-mask-ratio 0.2 --batch-size 128 --opt adamw --opt-betas 0.9 0.95 --grad-accum-steps 64 --lr 0.001 --wd 0.1 --norm-wd 0.01 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 0 --epochs 400 --warmup-epochs 40 --amp --amp-dtype bfloat16 --compile --compile-opt --wds --wds-info data/ssl_packed/_info.json
```

DGX A100 training

```sh
torchrun --nproc_per_node=8 -m birder.scripts.train_capi --network hiera_abswin_large --mask-ratio 0.6 --kept-mask-ratio 0.2 --batch-size 512 --opt adamw --opt-betas 0.9 0.95 --grad-accum-steps 4 --lr 0.001 --wd 0.1 --norm-wd 0.01 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 0 --epochs 400 --warmup-epochs 40 --amp --amp-dtype bfloat16 --compile --keep-last 4 --wds --wds-info data/ssl_packed/_info.json
```

#### CAPI: RoPE ViT Reg4 M/14 AVG

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_capi --network rope_vit_reg4_m14_avg --decoder-layers 6 --decoder-dim 512 --momentum-teacher 0.998 --sinkhorn-queue-size 256 --batch-size 256 --opt adamw --opt-fused --opt-betas 0.9 0.95 --grad-accum-steps 4 --lr 0.0015 --wd 0.1 --norm-wd 0.01 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 0 --epochs 600 --warmup-epochs 60 --amp --amp-dtype bfloat16 --compile --no-broadcast-buffers --data-path data/training data/raw_data
```

#### CAPI: RoPE ViT Reg8 B/14 AP

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_capi --network rope_vit_reg8_b14_ap --decoder-layers 8 --decoder-dim 768 --batch-size 192 --opt adamw --opt-betas 0.9 0.95 --grad-accum-steps 32 --lr 0.001 --wd 0.1 --norm-wd 0.01 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 0 --epochs 400 --warmup-epochs 40 --amp --amp-dtype bfloat16 --compile --compile-opt --find-unused-parameters --data-path data/training data/raw_data data/detection_data/training ~/Datasets
```

Intermediate training: full fine-tuning with layer-wise learning rate decay

```sh
torchrun --nproc_per_node=2 train.py --network rope_vit_reg8_b14_ap --tag capi-intermediate --batch-size 192 --opt adamw --clip-grad-norm 1 --grad-accum-steps 4 --lr 0.0005 --wd 0.05 --norm-wd 0 --layer-decay 0.65 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 100 --warmup-epochs 5 --model-ema --size 252 --aug-level 8 --smoothing-alpha 0.1 --mixup-alpha 0.8 --cutmix --amp --amp-dtype bfloat16 --compile --compile-opt --save-frequency 1 --resume-epoch 0 --wds --wds-info data/intermediate_packed/_info.json --wds-class-file data/intermediate_packed/classes.txt
```

ImageNet 1K, full fine-tuning with layer-wise learning rate decay

```sh
torchrun --nproc_per_node=2 train.py --network rope_vit_reg8_b14_ap --tag capi-imagenet1k --batch-size 320 --opt adamw --clip-grad-norm 1 --grad-accum-steps 2 --lr 0.0005 --wd 0.05 --norm-wd 0 --layer-decay 0.65 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 100 --warmup-epochs 5 --size 196 --aug-type 3aug --smoothing-alpha 0.1 --mixup-alpha 0.8 --cutmix --amp --amp-dtype bfloat16 --compile --compile-opt --save-frequency 1 --resume-epoch 0 --wds --wds-class-file public_datasets_metadata/imagenet-1k-classes.txt --wds-train-size 1281167 --wds-val-size 50000 --data-path ~/Datasets/imagenet-1k-wds/training --val-path ~/Datasets/imagenet-1k-wds/validation
```

Cont. ImageNet 1K, full fine-tuning with layer-wise learning rate decay

```sh
torchrun --nproc_per_node=2 train.py --network rope_vit_reg8_b14_ap --tag capi-imagenet1k --batch-size 256 --opt adamw --clip-grad-norm 1 --grad-accum-steps 4 --lr 0.0001 --wd 0.02 --layer-decay 0.65 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 150 --warmup-epochs 5 --model-ema --size 224 --aug-type ra --ra-magnitude 15 --smoothing-alpha 0.1 --mixup-alpha 0.8 --cutmix --amp --amp-dtype bfloat16 --compile --compile-opt --save-frequency 1 --resume-epoch 100 --wds --wds-class-file public_datasets_metadata/imagenet-1k-classes.txt --wds-train-size 1281167 --wds-val-size 50000 --data-path ~/Datasets/imagenet-1k-wds/training --val-path ~/Datasets/imagenet-1k-wds/validation
```

ImageNet 21K, full fine-tuning with layer-wise learning rate decay

```sh
torchrun --nproc_per_node=2 train.py --network rope_vit_reg8_b14_ap --tag capi-imagenet21k --batch-size 256 --opt adamw --clip-grad-norm 1 --lr 0.0005 --wd 0.05 --norm-wd 0 --layer-decay 0.65 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 50 --warmup-epochs 5 --model-ema --size 224 --aug-type ra --re-prob 0.25 --smoothing-alpha 0.1 --mixup-alpha 0.2 --amp --amp-dtype bfloat16 --compile --compile-opt --save-frequency 1 --resume-epoch 0 --wds --wds-info ~/Datasets/imagenet-w21-webp-wds/_info.json --wds-class-file public_datasets_metadata/imagenet-21k-classes.txt --wds-training-split train
```

ImageNet 1K fine-tuning of ImageNet 21K (after linear probing)

```sh
torchrun --nproc_per_node=2 train.py --network rope_vit_reg8_b14_ap --tag capi-imagenet21k-imagenet1k --batch-size 256 --opt adamw --clip-grad-norm 1 --grad-accum-steps 4 --lr 0.0001 --wd 0.05 --layer-decay 0.6 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 50 --warmup-epochs 5 --model-ema --size 224 --aug-type ra --ra-magnitude 12 --re-prob 0.25 --smoothing-alpha 0.1 --mixup-alpha 0.8 --cutmix --amp --amp-dtype bfloat16 --compile --compile-opt --save-frequency 1 --resume-epoch 0 --wds --wds-class-file public_datasets_metadata/imagenet-1k-classes.txt --wds-train-size 1281167 --wds-val-size 50000 --data-path ~/Datasets/imagenet-1k-wds/training --val-path ~/Datasets/imagenet-1k-wds/validation
```

iNaturalist 2021, full fine-tuning with layer-wise learning rate decay

```sh
torchrun --nproc_per_node=2 train.py --network rope_vit_reg8_b14_ap --tag capi-inat21 --batch-size 256 --opt adamw --clip-grad-norm 1 --grad-accum-steps 2 --lr 0.0005 --wd 0.05 --norm-wd 0 --layer-decay 0.65 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 100 --warmup-epochs 5 --model-ema --size 224 --aug-level 8 --smoothing-alpha 0.1 --mixup-alpha 0.8 --cutmix --amp --amp-dtype bfloat16 --compile --compile-opt --save-frequency 1 --resume-epoch 0 --data-path ~/Datasets/inat2021/train --val-path ~/Datasets/inat2021/val
```

iNaturalist 2021 increase resolution

```sh
torchrun --nproc_per_node=2 train.py --network rope_vit_reg8_b14_ap --tag capi-inat21 --batch-size 128 --opt adamw --clip-grad-norm 1 --grad-accum-steps 4 --lr 0.0005 --wd 0.05 --norm-wd 0 --layer-decay 0.65 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 40 --warmup-epochs 5 --model-ema --size 336 --aug-level 8 --smoothing-alpha 0.1 --mixup-alpha 0.8 --cutmix --amp --amp-dtype bfloat16 --compile --compile-opt --save-frequency 1 --resume-epoch 0 --data-path ~/Datasets/inat2021/train --val-path ~/Datasets/inat2021/val
```

Places 365, full fine-tuning with layer-wise learning rate decay

```sh
torchrun --nproc_per_node=2 train.py --network rope_vit_reg8_b14_ap --tag capi-places365 --batch-size 256 --opt adamw --clip-grad-norm 1 --grad-accum-steps 2 --lr 0.0005 --wd 0.05 --norm-wd 0 --layer-decay 0.65 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 40 --warmup-epochs 5 --model-ema --size 224 --aug-level 8 --use-grayscale --resize-min-scale 0.3 --smoothing-alpha 0.1 --mixup-alpha 0.8 --cutmix --amp --amp-dtype bfloat16 --compile --compile-opt --save-frequency 1 --resume-epoch 0 --data-path ~/Datasets/Places365/training --val-path ~/Datasets/Places365/validation
```

#### CAPI: RoPE SoViT Reg8 150M/14 SwiGLU RMS AVG

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_capi --network rope_vit_reg8_so150m_p14_swiglu_rms_avg --decoder-layers 10 --decoder-dim 896 --batch-size 192 --opt adamw --opt-fused --opt-betas 0.9 0.95 --grad-accum-steps 32 --lr 0.001 --wd 0.1 --norm-wd 0.01 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 0 --epochs 400 --warmup-epochs 40 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --data-path data/training data/raw_data data/detection_data/training ~/Datasets
```

DGX A100 training

```sh
torchrun --nproc_per_node=8 -m birder.scripts.train_capi --network rope_vit_reg8_so150m_p14_swiglu_rms_avg --decoder-layers 10 --batch-size 1024 --opt adamw --opt-betas 0.9 0.95 --grad-accum-steps 2 --lr 0.001 --wd 0.1 --norm-wd 0.01 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 0 --epochs 400 --warmup-epochs 40 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --keep-last 4 --wds --wds-info data/ssl_packed/_info.json
```

Optional: Train attention pooling head using DINO

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_dino_v1 --network rope_vit_reg8_so150m_p14_swiglu_rms_aps --tag capi --out-dim 131072 --teacher-temp 0.07 --local-crops-number 8 --local-crop-size 98 --backbone-epoch 0 --freeze-encoder --batch-size 512 --opt adamw --clip-grad-norm 0.5 --grad-accum-steps 4 --lr 0.0005 --wd 0.04 --wd-end 0.4 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 100 --warmup-epochs 10 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --non-strict-weights --data-path data/training data/raw_data data/detection_data/training ~/Datasets
```

Optional: Linear probing (ImageNet 1K)

```sh
torchrun --nproc_per_node=2 train.py --network rope_vit_reg8_so150m_p14_swiglu_rms_aps --tag dino-v1-capi-imagenet1k --reset-head --freeze-body --batch-size 512 --lr 0.1 --wd 0.0 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 90 --warmup-epochs 10 --size 224 --aug-level 1 --rgb-mode centered --fast-matmul --compile --save-frequency 1 --resume-epoch 0 --wds --wds-class-file public_datasets_metadata/imagenet-1k-classes.txt --wds-train-size 1281167 --wds-val-size 50000 --data-path ~/Datasets/imagenet-1k-wds/training --val-path ~/Datasets/imagenet-1k-wds/validation
```

Use as backbone for RotNet

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_rotnet --network rope_vit_reg8_so150m_p14_swiglu_rms_ap --rotation-prob 0.5 --tag capi --freeze-body --unfreeze-features --batch-size 256 --opt adamw --lr 0.0007 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 10 --size 224 --aug-level 4 --rgb-mode centered --amp --compile --resume-epoch 0 --non-strict-weights --wds --wds-info data/ssl_micro_packed/_info.json
```

#### CAPI: RoPE ViT-5 Reg4 S/16

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_capi --network rope_vit5_reg4_s16 --decoder-layers 6 --decoder-dim 384 --momentum-teacher 0.998 --batch-size 256 --opt adamw --opt-fused --opt-betas 0.9 0.95 --grad-accum-steps 4 --lr 0.002 --wd 0.1 --norm-wd 0.01 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 0 --epochs 400 --warmup-epochs 40 --size 256 --fast-matmul --compile --distributed-mode fsdp --fsdp-sharding-strategy shard-grad-op --fsdp-param-dtype bfloat16 --fsdp-reduce-dtype float32 --no-broadcast-buffers --wds --wds-info data/ssl_packed/_info.json
```

### CAPI-DINO

#### CAPI-DINO: RoPE ViT Reg8 B/14 NPS AVG

```sh
torchrun --nproc_per_node=8 -m birder.scripts.train_capi_dino --network rope_vit_reg8_b14_nps_avg --tag bio --decoder-layers 8 --decoder-dim 768 --decoder-drop-path-rate 0.1 --batch-size 512 --opt adamw --opt-fused --opt-betas 0.9 0.95 --grad-accum-steps 2 --lr 0.001 --wd 0.1 --norm-wd 0.01 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 0 --epochs 400 --steps-per-epoch 1500 --warmup-epochs 40 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --no-broadcast-buffers --wds --wds-info data/ssl_bio_packed/_info.json
```

### Data2Vec

#### Data2Vec: ViT Parallel S/16 18x2 LS AVG

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_data2vec --network vit_parallel_s16_18x2_ls_avg --model-config drop_path_rate=0.25 --batch-size 192 --opt adamw --clip-grad-norm 3 --lr 0.001 --wd 0.05 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 400 --warmup-epochs 20 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --compile-opt --wds --wds-info data/ssl_micro_packed/_info.json
```

Intermediate training: full fine-tuning with layer-wise learning rate decay

```sh
torchrun --nproc_per_node=2 train.py --network vit_parallel_s16_18x2_ls_avg --tag data2vec-intermediate --batch-size 192 --opt adamw --clip-grad-norm 1 --lr 0.0005 --wd 0.05 --norm-wd 0 --layer-decay 0.75 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 100 --warmup-epochs 5 --model-ema --size 256 --aug-level 8 --smoothing-alpha 0.1 --mixup-alpha 0.8 --cutmix --rgb-mode centered --amp --compile --compile-opt --save-frequency 1 --resume-epoch 0 --wds --wds-info data/intermediate_packed/_info.json --wds-class-file data/intermediate_packed/classes.txt
```

Intermediate training: full fine-tuning with layer-wise learning rate decay, increase resolution

```sh
torchrun --nproc_per_node=2 train.py --network vit_parallel_s16_18x2_ls_avg --tag data2vec-intermediate --batch-size 96 --opt adamw --clip-grad-norm 1 --grad-accum-steps 4 --lr 0.0001 --wd 0.05 --norm-wd 0 --layer-decay 0.75 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 50 --warmup-epochs 5 --model-ema --size 320 --aug-level 8 --smoothing-alpha 0.1 --mixup-alpha 0.8 --cutmix --rgb-mode centered --amp --compile --compile-opt --save-frequency 1 --resume-epoch 0 --wds --wds-info data/intermediate_packed/_info.json --wds-class-file data/intermediate_packed/classes.txt
```

Intermediate training: specific fine-tuning with layer-wise learning rate decay, increase resolution

```sh
torchrun --nproc_per_node=2 train.py --network vit_parallel_s16_18x2_ls_avg --tag data2vec-intermediate-il-all --batch-size 96 --opt adamw --clip-grad-norm 1 --grad-accum-steps 8 --lr 0.000075 --wd 0.05 --norm-wd 0 --layer-decay 0.5 --layer-decay-no-opt-scale 0.001 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 50 --warmup-epochs 5 --model-ema --size 384 --aug-level 9 --smoothing-alpha 0.1 --mixup-alpha 0.8 --cutmix --rgb-mode centered --amp --compile --compile-opt --save-frequency 1 --resume-epoch 0 --data-path data/training_il-all_packed --val-path data/validation_il-all_packed
```

#### Data2Vec: ViT Reg1 S/16 LS

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_data2vec --network vit_reg1_s16_ls --model-config drop_path_rate=0.1 --batch-size 256 --opt adamw --clip-grad-norm 3 --lr 0.001 --wd 0.05 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 400 --warmup-epochs 10 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --data-path data/training
```

#### Data2Vec: ViT Reg4 B/16 AVG

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_data2vec --network vit_reg4_b16_avg --model-config drop_path_rate=0.25 --batch-size 192 --opt adamw --clip-grad-norm 3 --lr 0.001 --wd 0.05 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 600 --warmup-epochs 20 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --compile-opt --data-path data/training data/raw_data data/detection_data/training ~/Datasets
```

### Data2Vec2

#### Data2Vec2: ViT Reg4 M/16

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_data2vec2 --network vit_reg4_m16 --decoder-dim 512 --batch-size 128 --opt adamw --opt-fused --opt-betas 0.9 0.95 --clip-grad-norm 4 --lr 0.0005 --wd 0.05 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 200 --warmup-epochs 20 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --data-path data/training data/raw_data data/detection_data/training
```

#### Data2Vec2: ViT B/16

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_data2vec2 --network vit_b16 --batch-size 96 --opt adamw --opt-fused --opt-betas 0.9 0.95 --clip-grad-norm 4 --grad-accum-steps 16 --lr 0.0005 --wd 0.05 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 200 --warmup-epochs 20 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --data-path data/training data/raw_data data/detection_data/training
```

#### Data2Vec2: SoViT Reg8 150M/14 SwiGLU

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_data2vec2 --network vit_reg8_so150m_p14_swiglu --average-layers 12 --decoder-layers 3 --decoder-kernel-size 5 --decoder-dim 896 --batch-size 32 --opt adamw --opt-fused --opt-betas 0.9 0.95 --clip-grad-norm 4 --lr 0.0004 --wd 0.05 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 200 --warmup-epochs 20 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --wds --wds-info data/ssl_packed/_info.json
```

#### Data2Vec2: ViT Parallel S/16 18x2 LS

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_data2vec2 --network vit_parallel_s16_18x2_ls --average-layers 12 --batch-size 96 --opt adamw --opt-fused --opt-betas 0.9 0.95 --clip-grad-norm 4 --lr 0.0005 --wd 0.05 --norm-wd 0 --bias-weight-decay 0 --custom-layer-wd gamma=0 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 200 --warmup-epochs 20 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --wds --wds-info data/ssl_micro_packed/_info.json
```

#### Data2Vec2: ViT L/16

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_data2vec2 --network vit_l16 --average-layers 18 --decoder-layers 3 --decoder-kernel-size 5 --decoder-dim 1024 --mask-ratio 0.75 --mask-ratio-adjust 0.1 --clone-batch 16 --batch-size 16 --opt adamw --opt-fused --opt-betas 0.9 0.95 --clip-grad-norm 4 --grad-accum-steps 8 --lr 0.0004 --wd 0.05 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 200 --warmup-epochs 20 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --wds --wds-info data/ssl_packed/_info.json
```

### DINO v1

#### DINO v1: ConvNeXt v2 Tiny

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_dino_v1 --network convnext_v2_tiny --use-bn-in-head --norm-last-layer --teacher-temp 0.07 --local-crops-number 6 --batch-size 128 --opt adamw --lr 0.0008 --wd 0.05 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 800 --warmup-epochs 10 --amp --compile --data-path data/training data/raw_data data/detection_data/training ~/Datasets
```

#### DINO v1: EfficientNet v2 Small

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_dino_v1 --network efficientnet_v2_s --use-bn-in-head --norm-last-layer --teacher-temp 0.07 --local-crops-number 6 --batch-size 128 --opt lars --lr 0.3 --wd 0.000001 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 0.001 --epochs 800 --warmup-epochs 10 --amp --compile --data-path data/training data/raw_data data/detection_data/training ~/Datasets
```

#### DINO v1: RoPE DeiT3 Reg4 M/14

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_dino_v1 --network rope_deit3_reg4_m14 --norm-last-layer --teacher-temp 0.07 --local-crops-number 10 --local-crop-size 98 --batch-size 80 --opt adamw --clip-grad-norm 0.5 --lr 0.0005 --wd 0.04 --wd-end 0.4 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 600 --warmup-epochs 10 --amp --compile --data-path data/training data/raw_data data/detection_data/training ~/Datasets
```

#### DINO v1: XCiT Small-12 p16

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_dino_v1 --network xcit_small12_p16 --teacher-temp 0.07 --local-crops-number 10 --batch-size 96 --opt adamw --lr 0.00025 --wd 0.04 --wd-end 0.4 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 300 --warmup-epochs 10 --amp --compile --data-path data/training data/raw_data data/detection_data/training ~/Datasets
```

### DINO v2

#### DINO v2: ConvNeXt v1 Nano

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_dino_v2 --network convnext_v1_nano --dino-out-dim 32768 --batch-size 128 --opt adamw --clip-grad-norm 3 --grad-accum-steps 4 --lr 0.0002 --wd 0.04 --wd-end 0.2 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 100 --warmup-epochs 10 --amp --amp-dtype bfloat16 --compile --data-path data/training
```

#### DINO v2: DaViT Small

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_dino_v2 --network davit_small --dino-out-dim 49152 --ibot-separate-head --ibot-out-dim 49152 --centering sinkhorn_knopp --batch-size 64 --opt adamw --clip-grad-norm 3 --grad-accum-steps 8 --lr 0.0002 --wd 0.04 --wd-end 0.2 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 100 --warmup-epochs 10 --amp --amp-dtype bfloat16 --compile --wds --wds-info data/ssl_micro_packed/_info.json
```

#### DINO v2: DaViT Base

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_dino_v2 --network davit_base --ibot-separate-head --centering sinkhorn_knopp --batch-size 56 --opt adamw --clip-grad-norm 3 --grad-accum-steps 8 --lr 0.0002 --wd 0.04 --wd-end 0.2 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 400 --warmup-epochs 50 --amp --amp-dtype bfloat16 --compile --wds --wds-info data/ssl_packed/_info.json
```

#### DINO v2: HieraDet Small

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_dino_v2 --network hieradet_d_small --ibot-separate-head --centering sinkhorn_knopp --batch-size 64 --opt adamw --clip-grad-norm 3 --grad-accum-steps 8 --lr 0.0002 --wd 0.04 --wd-end 0.2 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 100 --warmup-epochs 10 --amp --amp-dtype bfloat16 --compile --wds --wds-info data/ssl_packed/_info.json
```

ImageNet 12K, full fine-tuning with layer-wise learning rate decay

```sh
torchrun --nproc_per_node=2 train.py --network hieradet_d_small --tag dino-v2-imagenet12k --batch-size 256 --opt adamw --lr 0.0005 --wd 0.05 --norm-wd 0 --layer-decay 0.65 --lr-scheduler cosine --lr-cosine-min 5e-7 --epochs 100 --warmup-epochs 5 --model-ema --size 256 --aug-level 8 --resize-min-scale 0.1 --smoothing-alpha 0.1 --mixup-alpha 0.8 --cutmix --amp --amp-dtype bfloat16 --compile --compile-opt --save-frequency 1 --resume-epoch 0 --wds --wds-info ~/Datasets/imagenet-12k-wds/_info.json --wds-class-file public_datasets_metadata/imagenet-12k-classes.txt --wds-training-split train
```

ImageNet 1K fine-tuning of ImageNet 12K (after linear probing)

```sh
torchrun --nproc_per_node=2 train.py --network hieradet_d_small --tag dino-v2-imagenet12k-imagenet1k --batch-size 256 --opt adamw --grad-accum-steps 4 --lr 7.5e-5 --wd 0.05 --norm-wd 0 --layer-decay 0.6 --lr-scheduler cosine --lr-cosine-min 5e-7 --epochs 50 --warmup-epochs 10 --model-ema --model-ema-steps 1 --model-ema-decay 0.9998 --model-ema-warmup 0 --size 256 --aug-level 9 --resize-min-scale 0.1 --smoothing-alpha 0.1 --mixup-alpha 0.8 --amp --amp-dtype bfloat16 --compile --save-frequency 1 --resume-epoch 0 --wds --wds-class-file public_datasets_metadata/imagenet-1k-classes.txt --wds-train-size 1281167 --wds-val-size 50000 --data-path ~/Datasets/imagenet-1k-wds/training --val-path ~/Datasets/imagenet-1k-wds/validation
```

iNaturalist 2021 next, full fine-tuning with layer-wise learning rate decay

```sh
torchrun --nproc_per_node=2 train.py --network hieradet_d_small --tag dino-v2-inat21 --batch-size 256 --opt adamw --lr 0.0005 --wd 0.05 --norm-wd 0 --layer-decay 0.65 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 100 --warmup-epochs 5 --model-ema --size 256 --aug-level 8 --smoothing-alpha 0.1 --mixup-alpha 0.8 --cutmix --amp --amp-dtype bfloat16 --compile --compile-opt --save-frequency 1 --resume-epoch 0 --data-path ~/Datasets/inat2021/train --val-path ~/Datasets/inat2021/val
```

iNaturalist 2021 increase resolution

```sh
torchrun --nproc_per_node=2 train.py --network hieradet_d_small --tag dino-v2-inat21 --batch-size 128 --opt adamw --grad-accum-steps 2 --lr 0.0001 --wd 0.05 --norm-wd 0 --layer-decay 0.65 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 50 --warmup-epochs 5 --model-ema --size 384 --aug-level 8 --smoothing-alpha 0.1 --mixup-alpha 0.8 --cutmix --amp --amp-dtype bfloat16 --compile --compile-opt --save-frequency 1 --resume-epoch 0 --data-path ~/Datasets/inat2021/train --val-path ~/Datasets/inat2021/val
```

#### DINO v2: HieraDet Base

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_dino_v2 --network hieradet_base --ibot-separate-head --centering sinkhorn_knopp --batch-size 64 --opt adamw --clip-grad-norm 3 --grad-accum-steps 8 --lr 0.0002 --wd 0.04 --wd-end 0.2 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 100 --warmup-epochs 10 --amp --amp-dtype bfloat16 --compile --wds --wds-info data/ssl_packed/_info.json
```

#### DINO v2: Next-ViT Base

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_dino_v2 --network nextvit_b --dino-out-dim 131072 --head-bottleneck-dim 384 --ibot-separate-head --ibot-out-dim 131072 --centering sinkhorn_knopp --batch-size 64 --opt adamw --clip-grad-norm 3 --grad-accum-steps 8 --lr 0.0002 --wd 0.04 --wd-end 0.2 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 100 --warmup-epochs 10 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --wds --wds-info data/ssl_packed/_info.json
```

#### DINO v2: ViT S/16 LS

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_dino_v2 --network vit_s16_ls --dino-out-dim 49152 --warmup-teacher-temp-epochs 10 --centering sinkhorn_knopp --batch-size 96 --opt adamw --clip-grad-norm 3 --grad-accum-steps 16 --lr 0.0002 --lr-scale 1024 --lr-scale-type sqrt --wd 0.04 --wd-end 0.2 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 200 --warmup-epochs 15 --amp --amp-dtype bfloat16 --compile --compile-opt --wds --wds-info data/intermediate_packed/_info.json
```

#### DINO v2: ViT Reg1 S/16 RMS LS

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_dino_v2 --network vit_reg1_s16_rms_ls --dino-out-dim 32768 --batch-size 96 --opt adamw --clip-grad-norm 3 --grad-accum-steps 4 --lr 0.0002 --wd 0.04 --wd-end 0.2 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 200 --warmup-epochs 10 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --wds --wds-info data/ssl_micro_packed/_info.json
```

Transform to FlexiViT (after linear probing)

```sh
inv flexivit-from-vit vit_reg1_s16_rms_ls --tag dino-v2 --epoch 0
```

Next, full fine-tuning with layer-wise learning rate decay

```sh
torchrun --nproc_per_node=2 train.py --network flexivit_reg1_s16_rms_ls --tag dino-v2 --model-config min_patch_size=10,max_patch_size=40 --batch-size 192 --opt adamw --clip-grad-norm 1 --grad-accum-steps 4 --lr 0.0004 --wd 0.05 --norm-wd 0 --layer-decay 0.7 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 100 --warmup-epochs 10 --model-ema --size 240 --aug-level 8 --smoothing-alpha 0.1 --mixup-alpha 0.8 --cutmix --rgb-mode centered --ra-sampler --ra-reps 2 --amp --amp-dtype bfloat16 --compile --resume-epoch 0
```

#### DINO v2: ViT Reg4 M/16 RMS AVG

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_dino_v2 --network vit_reg4_m16_rms_avg --dino-out-dim 32768 --batch-size 96 --opt adamw --clip-grad-norm 3 --grad-accum-steps 4 --lr 0.0002 --wd 0.04 --wd-end 0.2 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 100 --warmup-epochs 10 --amp --amp-dtype bfloat16 --compile --data-path data/training
```

#### DINO v2: SoViT Reg4 150M/14 LS

BIO, 8x R6000 training (2500x8x8x48 = 7.68M epoch, 7.68Mx250 = 1.92B)

```sh
torchrun --nproc_per_node=8 -m birder.scripts.train_dino_v2 --network vit_reg4_so150m_p14_ls --tag bio --dino-out-dim 98304 --head-bottleneck-dim 320 --ibot-separate-head --ibot-out-dim 98304 --warmup-teacher-temp-epochs 20 --local-crop-size 98 --batch-size 48 --opt adamw --opt-fused --clip-grad-norm 3 --grad-accum-steps 8 --lr 0.0004 --lr-scale 1024 --lr-scale-type sqrt --wd 0.04 --wd-end 0.2 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 250 --steps-per-epoch 2500 --warmup-epochs 40 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --wds --wds-info data/ssl_bio_packed/_info.json
```

Resolution adaption (2500x8x8x40 = 6.4M epoch, 6.4Mx80 = 512M)

```sh
torchrun --nproc_per_node=8 -m birder.scripts.train_dino_v2 --network vit_reg4_so150m_p14_ls --tag bio-252px --dino-out-dim 98304 --head-bottleneck-dim 320 --ibot-separate-head --ibot-out-dim 98304 --momentum-teacher 0.998 --warmup-teacher-temp-epochs 15 --freeze-last-layer-epochs 0 --local-crop-size 112 --adapt-size 252 --batch-size 40 --opt adamw --opt-fused --clip-grad-norm 3 --grad-accum-steps 8 --lr 0.0001 --lr-scale 1024 --lr-scale-type sqrt --wd 0.1 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 80 --steps-per-epoch 2500 --size 224 --rgb-mode centered --fast-matmul --compile --resume-epoch 0 --distributed-mode fsdp --fsdp-sharding-strategy shard-grad-op --fsdp-param-dtype bfloat16 --fsdp-reduce-dtype float32 --no-broadcast-buffers --wds --wds-info data/ssl_bio_packed/_info.json
```

High resolution adaption (1000x8x8x32 = 2M epoch, 2Mx30 = 61.4M)

```sh
torchrun --nproc_per_node=8 -m birder.scripts.train_dino_v2 --network vit_reg4_so150m_p14_ls --tag bio-336px --dino-out-dim 98304 --head-bottleneck-dim 320 --ibot-separate-head --ibot-out-dim 98304 --momentum-teacher 0.999 --warmup-teacher-temp-epochs 0 --freeze-last-layer-epochs 0 --local-crop-size 140 --adapt-size 336 --batch-size 32 --opt adamw --opt-fused --clip-grad-norm 3 --grad-accum-steps 8 --lr 0.00005 --lr-scale 1024 --lr-scale-type sqrt --wd 0.1 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 30 --steps-per-epoch 1000 --size 252 --rgb-mode centered --fast-matmul --compile --resume-epoch 0 --distributed-mode fsdp --fsdp-sharding-strategy full-shard --fsdp-param-dtype bfloat16 --fsdp-reduce-dtype float32 --no-broadcast-buffers --wds --wds-info data/ssl_bio_packed/_info.json
```

Distillation, ViT reg1 s14 LS (2500x8x4x96 = 7.68M epoch, 7.68Mx300 = 2.3B)

```sh
torchrun --nproc_per_node=8 -m birder.scripts.train_dino_v2_dist --network vit_reg1_s14_ls --tag bio --teacher vit_reg4_so150m_p14_ls --teacher-tag bio-252px --teacher-epoch 250 --dino-out-dim 98304 --head-bottleneck-dim 320 --ibot-separate-head --ibot-out-dim 98304 --warmup-teacher-temp-epochs 20 --local-crop-size 112 --batch-size 96 --opt adamw --opt-fused --clip-grad-norm 3 --grad-accum-steps 4 --lr 0.0004 --lr-scale 1024 --lr-scale-type sqrt --wd 0.04 --wd-end 0.2 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 300 --steps-per-epoch 2500 --size 252 --warmup-epochs 50 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --wds --wds-info data/ssl_bio_packed/_info.json
```

Intermediate training: first stage - linear probing (quick)

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train --network vit_reg4_so150m_p14_ls --tag dino-v2-bio-intermediate --reset-head --freeze-body --batch-size 256 --opt adamw --lr 0.0005 --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 10 --size 252 --aug-level 2 --smoothing-alpha 0.1 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --save-frequency 1 --resume-epoch 0 --wds --wds-info data/intermediate_packed/_info.json --wds-class-file data/intermediate_packed/classes.txt
```

Intermediate training: full fine-tuning with layer-wise learning rate decay

```sh
torchrun --nproc_per_node=2 train.py --network vit_reg4_so150m_p14_ls --tag dino-v2-bio-intermediate --batch-size 128 --opt adamw --opt-fused --clip-grad-norm 3 --grad-accum-steps 4 --lr 0.0004 --wd 0.05 --norm-wd 0 --layer-decay 0.75 --layer-decay-no-opt-scale 0.075 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 0 --epochs 100 --warmup-epochs 5 --model-ema --size 252 --aug-level 9 --smoothing-alpha 0.1 --mixup-alpha 0.8 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --save-frequency 1 --resume-epoch 0 --wds --wds-info data/intermediate_packed/_info.json --wds-class-file data/intermediate_packed/classes.txt
```

Intermediate training with NaFlex: full fine-tuning with layer-wise learning rate decay

```sh
torchrun --nproc_per_node=2 train.py --network naflex_vit_reg4_so150m_p14_ls --tag dino-v2-bio-intermediate --batch-size 128 --opt adamw --opt-fused --clip-grad-norm 3 --grad-accum-steps 4 --lr 0.0005 --wd 0.05 --norm-wd 0 --layer-decay 0.75 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 0 --epochs 100 --warmup-epochs 5 --model-ema --size 252 --naflex --naflex-sizes 196 224 252 280 --aug-level 9 --smoothing-alpha 0.1 --mixup-alpha 0.8 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --save-frequency 1 --resume-epoch 0 --wds --wds-info data/intermediate_packed/_info.json --wds-class-file data/intermediate_packed/classes.txt
```

Intermediate training with NaFlex: full fine-tuning with layer-wise learning rate decay (336px version)

```sh
torchrun --nproc_per_node=2 train.py --network naflex_vit_reg4_so150m_p14_ls --tag dino-v2-bio-intermediate --mesa --mesa-start-epoch 10 --batch-size 64 --opt adamw --opt-fused --clip-grad-norm 3 --grad-accum-steps 8 --lr 0.0005 --wd 0.075 --norm-wd 0 --layer-decay 0.7 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 0 --epochs 100 --steps-per-epoch 1000 --warmup-epochs 5 --model-ema --model-ema-steps 1 --model-ema-decay 0.9998 --size 336 --naflex --naflex-sizes 224 252 280 308 336 350 364 --aug-level 9 --smoothing-alpha 0.1 --mixup-alpha 0.8 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --save-frequency 1 --resume-epoch 0 --wds --wds-info data/intermediate_packed/_info.json --wds-class-file data/intermediate_packed/classes.txt
```

### DINO v2 Dist

#### DINO v2 Dist: ViT Reg1 T/16 with a ViT Reg1 S/16 RMS LS teacher

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_dino_v2_dist --network vit_reg1_t16 --teacher vit_reg1_s16_rms_ls --teacher-epoch 200 --dino-out-dim 32768 --batch-size 96 --opt adamw --clip-grad-norm 3 --grad-accum-steps 2 --lr 0.0002 --wd 0.04 --wd-end 0.2 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 200 --warmup-epochs 10 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --data-path data/training_il-all_packed
```

### Franca

#### Franca: ViT S/16 LS

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_franca --network vit_s16_ls --dino-out-dim 49152 --ibot-separate-head --ibot-out-dim 49152 --momentum-teacher 0.994 --warmup-teacher-temp-epochs 15 --batch-size 64 --opt adamw --clip-grad-norm 3 --grad-accum-steps 16 --lr 0.00075 --lr-scale 1024 --lr-scale-type sqrt --wd 0.04 --wd-end 0.2 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 100 --warmup-epochs 10 --amp --amp-dtype bfloat16 --compile --data-path data/training
```

#### Franca: ViT VMoE M/16 16E 2K Every2 LS

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_franca --network vit_vmoe_m16_16e_2k_every2_ls --model-config moe_top_k=1 --moe-training --dino-out-dim 65536 --head-bottleneck-dim 320 --ibot-separate-head --ibot-out-dim 49152 --nesting-levels 4 --sinkhorn-queue-size 2048 --ibot-sinkhorn-queue-size 4096 --batch-size 64 --opt adamw --opt-fused --clip-grad-norm 3 --grad-accum-steps 8 --lr 0.0007 --lr-scale 1024 --lr-scale-type sqrt --wd 0.04 --wd-end 0.2 --lr-scheduler-update step --lr-scheduler cosine --epochs 500 --steps-per-epoch 2000 --warmup-epochs 32 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --no-broadcast-buffers --wds --wds-info /mnt/data/imagenet-12k-wds/_info.json --wds-split train --wds-info /mnt/data/ssl_bio_packed/_info.json --wds-split training
```

#### Franca: ViT B/16 LS

DGX A100 training

```sh
torchrun --nproc_per_node=8 -m birder.scripts.train_franca --network vit_b16_ls --dino-out-dim 81920 --head-bottleneck-dim 320 --ibot-separate-head --ibot-out-dim 81920 --batch-size 32 --opt adamw --clip-grad-norm 3 --grad-accum-steps 8 --lr 0.0007 --lr-scale 1024 --lr-scale-type sqrt --wd 0.04 --wd-end 0.2 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 400 --warmup-epochs 64 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --wds --wds-info data/ssl_packed/_info.json
```

BIOSCAN-5M

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_franca --network vit_b16_ls --tag bioscan5m --dino-out-dim 65536 --head-bottleneck-dim 320 --ibot-separate-head --ibot-out-dim 65536 --nesting-levels 4 --sinkhorn-queue-size 1280 --ibot-sinkhorn-queue-size 2048 --batch-size 32 --opt adamw --opt-fused --clip-grad-norm 3 --grad-accum-steps 16 --lr 0.0007 --lr-scale 1024 --lr-scale-type sqrt --wd 0.04 --wd-end 0.2 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-7 --epochs 200 --steps-per-epoch 2000 --warmup-epochs 32 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --no-broadcast-buffers --data-path ~/Datasets/BIOSCAN-5M/pretrain
```

#### Franca: RoPEcs ViT MoE B/16 32E1S 2K Every2 NAPE LS AVG

DGX A100 training

```sh
torchrun --nproc_per_node=8 -m birder.scripts.train_franca --network rope_cs_vit_moe_b16_32e1s_2k_every2_nape_ls_avg --model-config drop_path_rate=0.2,rope_rescale_coords=1.5 --moe-training --dino-out-dim 65536 --head-bottleneck-dim 320 --ibot-separate-head --ibot-out-dim 65536 --nesting-levels 5 --momentum-teacher 0.994 --sinkhorn-queue-size 1408 --ibot-sinkhorn-queue-size 4096 --batch-size 72 --opt adamw --opt-fused --clip-grad-norm 3 --grad-accum-steps 8 --lr 0.0007 --lr-scale 1024 --lr-scale-type sqrt --wd 0.04 --wd-end 0.2 --lr-scheduler-update step --lr-scheduler cosine --epochs 500 --steps-per-epoch 2000 --warmup-epochs 32 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --no-broadcast-buffers --wds --wds-info /mnt/data/imagenet-21k-wds/_info.json --wds-split train --wds-info /mnt/data/ssl_bio_packed/_info.json --wds-split training --wds-info /mnt/data/ssl_packed/_info.json --wds-split training
```

### I-JEPA

#### I-JEPA: Simple ViT S/14

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_i_jepa --network simple_vit_s14 --batch-size 192 --opt adamw --lr 0.001 --wd 0.04 --wd-end 0.4 --norm-wd 0 --lr-scheduler cosine --lr-cosine-min 1e-6 --warmup-epochs 40 --amp --amp-dtype bfloat16 --compile --compile-opt --data-path data/training data/raw_data data/detection_data/training ~/Datasets
```

#### I-JEPA: Simple ViT B/14

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_i_jepa --network simple_vit_b14 --batch-size 128 --opt adamw --lr 0.001 --wd 0.04 --wd-end 0.4 --norm-wd 0 --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 300 --warmup-epochs 40 --amp --amp-dtype bfloat16 --compile --compile-opt --wds --wds-info data/ssl_packed/_info.json
```

#### I-JEPA: ViT Reg4 M/16 RMS AVG

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_i_jepa --network vit_reg4_m16_rms_avg --predictor-depth 6 --batch-size 320 --opt adamw --lr 0.001 --wd 0.04 --wd-end 0.4 --norm-wd 0 --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 100 --warmup-epochs 5 --amp --amp-dtype bfloat16 --compile --compile-opt --wds --wds-info data/ssl_packed/_info.json
```

#### I-JEPA: ViT Reg8 B/14 AP

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_i_jepa --network vit_reg8_b14_ap --batch-size 192 --opt adamw --lr 0.001 --wd 0.04 --wd-end 0.4 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 1e-6 --warmup-epochs 40 --amp --amp-dtype bfloat16 --compile --compile-opt --keep-last 10 --find-unused-parameters --wds --wds-info data/ssl_packed/_info.json
```

### iBOT

#### iBOT: ConvNeXt v2 Small

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_ibot --network convnext_v2_small --shared-head --local-crops-number 8 --teacher-temp 0.07 --warmup-teacher-temp-epochs 30 --freeze-last-layer-epochs 1 --batch-size 64 --opt adamw --clip-grad-norm 3 --lr 0.0005 --wd 0.04 --wd-end 0.4 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 800 --warmup-epochs 10 --amp --compile --data-path data/training
```

Large scale training

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_ibot --network convnext_v2_small --shared-head --local-crops-number 8 --teacher-temp 0.07 --warmup-teacher-temp-epochs 20 --freeze-last-layer-epochs 1 --batch-size 64 --opt adamw --clip-grad-norm 3 --lr 0.0005 --wd 0.04 --wd-end 0.4 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 80 --warmup-epochs 5 --amp --compile --data-path data/training data/raw_data data/detection_data/training ~/Datasets
```

#### iBOT: RDNet Tiny

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_ibot --network rdnet_t --shared-head --local-crops-number 8 --teacher-temp 0.07 --warmup-teacher-temp-epochs 30 --freeze-last-layer-epochs 1 --tag bioscan5m --batch-size 96 --opt adamw --clip-grad-norm 3 --grad-accum-steps 16 --lr 0.0005 --wd 0.04 --wd-end 0.4 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 800 --warmup-epochs 10 --size 192 --amp --compile-teacher --data-path ~/Datasets/BIOSCAN-5M/pretrain
```

#### iBOT: RegNet Y 1.6 GF

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_ibot --network regnet_y_1_6g --shared-head --local-crops-number 8 --teacher-temp 0.07 --warmup-teacher-temp-epochs 30 --freeze-last-layer-epochs 1 --batch-size 128 --opt adamw --clip-grad-norm 3 --lr 0.0005 --wd 0.04 --wd-end 0.4 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 800 --warmup-epochs 10 --sync-bn --amp --compile-teacher --data-path data/training
```

Full fine-tuning with layer-wise learning rate decay

```sh
torchrun --nproc_per_node=2 train.py --network regnet_y_1_6g --tag ibot --batch-size 256 --opt adamw --lr 0.000125 --wd 0.05 --layer-decay 0.9 --lr-scheduler cosine --lr-cosine-min 1e-8 --epochs 60 --warmup-epochs 5 --size 256 --aug-level 8 --smoothing-alpha 0.1 --mixup-alpha 0.2 --amp --compile --resume-epoch 0
```

#### iBOT: RegNet Y 4 GF

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_ibot --network regnet_y_4g --shared-head --local-crops-number 8 --teacher-temp 0.07 --warmup-teacher-temp-epochs 30 --freeze-last-layer-epochs 1 --batch-size 80 --opt adamw --clip-grad-norm 3 --grad-accum-steps 16 --lr 0.0005 --wd 0.04 --wd-end 0.4 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 800 --warmup-epochs 10 --sync-bn --amp --compile-teacher --data-path data/training
```

#### iBOT: Swin Transformer v2 Tiny

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_ibot --network swin_transformer_v2_t --shared-head --local-crops-number 10 --pred-start-epoch 50 --teacher-temp 0.07 --warmup-teacher-temp-epochs 30 --freeze-last-layer-epochs 1 --batch-size 64 --opt adamw --clip-grad-norm 3 --grad-accum-steps 16 --lr 0.0005 --wd 0.04 --wd-end 0.4 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 300 --warmup-epochs 10 --amp --compile --data-path data/training
```

#### iBOT: ViT S/16

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_ibot --network vit_s16 --shared-head --local-crops-number 10 --teacher-temp 0.07 --warmup-teacher-temp-epochs 30 --freeze-last-layer-epochs 1 --batch-size 64 --opt adamw --clip-grad-norm 3 --lr 0.0005 --wd 0.04 --wd-end 0.4 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 800 --warmup-epochs 10 --amp --compile --data-path data/training
```

#### iBOT: ViT B/16

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_ibot --network vit_b16 --shared-head --norm-last-layer --local-crops-number 10 --teacher-temp 0.07 --warmup-teacher-temp-epochs 50 --freeze-last-layer-epochs 3 --batch-size 48 --opt adamw --clip-grad-norm 0.3 --lr 0.00075 --wd 0.04 --wd-end 0.4 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 400 --warmup-epochs 10 --amp --compile --data-path data/training
```

Large scale training

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_ibot --network vit_b16 --shared-head --norm-last-layer --local-crops-number 10 --teacher-temp 0.07 --warmup-teacher-temp-epochs 30 --freeze-last-layer-epochs 3 --batch-size 48 --opt adamw --clip-grad-norm 0.3 --lr 0.0005 --wd 0.04 --wd-end 0.4 --norm-wd 0 --bias-weight-decay 0 --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 80 --warmup-epochs 5 --amp --compile --data-path data/training data/raw_data data/detection_data/training ~/Datasets
```

### LeJEPA

#### LeJEPA: ConvNeXt v1 Tiny

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_lejepa --network convnext_v1_tiny --batch-size 128 --opt adamw --lr 0.0005 --wd 0.0005 --lr-scheduler cosine --epochs 300 --warmup-epochs 20 --use-grayscale --amp --amp-dtype bfloat16 --compile --data-path data/training
```

#### LeJEPA: ViT B/16

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_lejepa --network vit_b16 --projection-dim 512 --loss-lambda 0.05 --num-slices 1024 --batch-size 128 --opt adamw --lr 0.0005 --wd 0.05 --lr-scheduler cosine --lr-scheduler-update step --epochs 300 --warmup-epochs 10 --use-grayscale --rgb-mode centered --amp --amp-dtype bfloat16 --compile --wds --wds-info data/ssl_packed/_info.json
```

#### LeJEPA: SoViT Reg4 150M/14

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_lejepa --network vit_reg4_so150m_p14_ls --projection-dim 512 --loss-lambda 0.05 --num-slices 1024 --local-crop-size 98 --batch-size 64 --opt adamw --lr 0.0005 --wd 0.05 --lr-scheduler cosine --epochs 300 --warmup-epochs 20 --use-grayscale --rgb-mode centered --amp --amp-dtype bfloat16 --compile --wds --wds-info data/ssl_packed/_info.json
```

### MMCR

#### MMCR: EfficientNet v2 Small

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_mmcr --network efficientnet_v2_s --batch-size 192 --opt lars --lr 0.6 --lr-scale 256 --wd 0.000001 --lr-scheduler-update step --lr-scheduler cosine --epochs 100 --warmup-epochs 10 --sync-bn --amp --compile --data-path data/training
```

#### MMCR: PVT v2 B1

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_mmcr --network pvt_v2_b1 --batch-size 128 --opt adamw --opt-betas 0.9 0.95 --lr 0.0005 --wd 0.000001 --lr-scheduler-update step --lr-scheduler cosine --epochs 100 --warmup-epochs 10 --amp --amp-dtype bfloat16 --compile --data-path data/training
```

### NEPA

#### NEPA: NaFlex ViT B/16

PyTorch 2.13.0 can fail to compile dynamic NaFlex sequence lengths with an internal Inductor `CantSplit` error.
Until the upstream issue is fixed, set the following variables before using `--naflex` with `--compile`:

```sh
export TORCHINDUCTOR_LOOP_ORDERING_AFTER_FUSION=0
export TORCHINDUCTOR_LOOP_REINDEXING_AFTER_FUSION=0
```

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_nepa --network naflex_vit_b16 --model-config drop_path_rate=0.0 --batch-size 192 --opt adamw --opt-fused --opt-betas 0.9 0.95 --clip-grad-norm 1 --lr 0.0002 --lr-scale 256 --wd 0.05 --norm-wd 0 --bias-weight-decay 0 --transformer-embedding-decay 0 --lr-scheduler-update step --lr-scheduler cosine --epochs 600 --warmup-epochs 40 --size 256 --naflex --naflex-sizes 192 224 256 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --no-broadcast-buffers --data-path data/training
```

ImageNet 12K pretraining

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_nepa --network naflex_vit_b16 --tag imagenet12k --model-config drop_path_rate=0.0 --batch-size 256 --opt adamw --opt-fused --opt-betas 0.9 0.95 --clip-grad-norm 1 --lr 0.0002 --lr-scale 256 --wd 0.05 --norm-wd 0 --bias-weight-decay 0 --transformer-embedding-decay 0 --lr-scheduler-update step --lr-scheduler cosine --epochs 600 --warmup-epochs 40 --size 224 --naflex --naflex-sizes 192 224 256 --naflex-patch-sizes 14 16 20 24 32 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --no-broadcast-buffers --wds --wds-info ~/Datasets/imagenet-12k-wds/_info.json --wds-split train
```

ImageNet 12K, fine-tuning with a frozen patch projection and layer-wise learning rate decay

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train --network naflex_vit_b16 --tag nepa-imagenet12k --reset-head --freeze-module conv_proj --batch-size 256 --opt adamw --opt-fused --lr 0.001 --wd 0.05 --norm-wd 0 --bias-weight-decay 0 --transformer-embedding-decay 0 --layer-decay 0.65 --lr-scheduler-update step --lr-scheduler cosine --epochs 30 --warmup-epochs 5 --size 256 --naflex --naflex-sizes 192 224 256 --naflex-patch-sizes 14 16 20 24 32 --aug-level 8 --resize-min-scale 0.1 --smoothing-alpha 0.1 --mixup-alpha 0.8 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --save-frequency 1 --resume-epoch 0 --no-broadcast-buffers --wds --wds-info ~/Datasets/imagenet-12k-wds/_info.json --wds-class-file public_datasets_metadata/imagenet-12k-classes.txt --wds-training-split train
```

#### NEPA: RoPE FlexiViT Reg4 B/16 QKN LS

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_nepa --network rope_flexivit_reg4_b16_qkn_ls --model-config min_patch_size=10,max_patch_size=30,drop_path_rate=0.0 --batch-size 128 --opt adamw --opt-fused --opt-betas 0.9 0.95 --clip-grad-norm 1 --lr 0.0002 --lr-scale 256 --wd 0.05 --norm-wd 0 --bias-weight-decay 0 --transformer-embedding-decay 0 --lr-scheduler-update step --lr-scheduler cosine --epochs 600 --warmup-epochs 40 --size 240 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --no-broadcast-buffers --data-path data/training
```

#### NEPA: RoPEcs ViT Reg4 150M/16 NAPE LS

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_nepa --network rope_cs_vit_reg4_so150m_p16_nape_ls --model-config drop_path_rate=0.0,rope_rescale_coords=1.5 --batch-size 192 --opt adamw --opt-fused --opt-betas 0.9 0.95 --clip-grad-norm 1 --lr 0.0002 --lr-scale 256 --wd 0.05 --norm-wd 0 --bias-weight-decay 0 --transformer-embedding-decay 0 --lr-scheduler-update step --lr-scheduler cosine --epochs 500 --steps-per-epoch 2000 --warmup-epochs 40 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --no-broadcast-buffers --wds --wds-info data/ssl_packed/_info.json
```

#### NEPA: RoPE ViT-5 Reg4 B/16

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_nepa --network rope_vit5_reg4_b16 --model-config drop_path_rate=0.0 --batch-size 256 --opt adamw --opt-fused --opt-betas 0.9 0.95 --clip-grad-norm 1 --lr 0.0002 --lr-scale 256 --wd 0.05 --norm-wd 0 --bias-weight-decay 0 --transformer-embedding-decay 0 --lr-scheduler-update step --lr-scheduler cosine --epochs 600 --warmup-epochs 40 --rgb-mode centered --amp --amp-dtype bfloat16 --compile --no-broadcast-buffers --data-path data/training
```

### RotNet

#### RotNet: RegNet Y 6.4 GF

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_rotnet --network regnet_y_6_4g --rotation-prob 0.75 --batch-size 128 --lr 0.4 --wd 0.00005 --lr-scheduler cosine --epochs 200 --warmup-epochs 5 --size 288 --aug-level 7 --amp --compile --wds --wds-info data/ssl_packed/_info.json
```

After 100 epochs, reduce the rotation probability

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_rotnet --network regnet_y_6_4g --rotation-prob 0.65 --batch-size 128 --lr 0.4 --wd 0.00005 --lr-scheduler cosine --epochs 200 --warmup-epochs 5 --size 288 --aug-level 7 --amp --compile --resume-epoch 100 --load-states --wds --wds-info data/ssl_packed/_info.json
```

### SimCLR

#### SimCLR: ResNet v1 50

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_simclr --network resnet_v1_50 --batch-size 256 --opt lars --lr 0.075 --lr-scale 4096 --lr-scale-type sqrt --wd 0.0001 --lr-scheduler cosine --epochs 100 --warmup-epochs 10 --sync-bn --amp --compile --data-path data/training
```

#### SimCLR: ConvNeXt v1 Small

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_simclr --network convnext_v1_small --batch-size 128 --opt lars --lr 0.075 --lr-scale 4096 --lr-scale-type sqrt --wd 0.0001 --lr-scheduler cosine --epochs 100 --warmup-epochs 10 --fast-matmul --compile --distributed-mode fsdp --fsdp-sharding-strategy full-shard --fsdp-param-dtype bfloat16 --fsdp-reduce-dtype bfloat16 --no-broadcast-buffers --data-path data/training
```

### SimDINO v2

#### SimDINO v2: ViT MoE M/14 16E 2K Every2 LS AVG

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_simdino_v2 --network vit_moe_m14_16e_2k_every2_ls_avg --model-config moe_grouped_token_choice=True,drop_path_rate=0.2,drop_path_uniform=True,layer_scale_init_value=0.1,pos_embed_antialias=True --reduce-cov --image-embedding-norm --local-crop-size 98 --moe-training --batch-size 64 --opt adamw --opt-fused --clip-grad-norm 3 --grad-accum-steps 4 --lr 0.004 --lr-scale 1024 --lr-scale-type sqrt --wd 0.04 --wd-end 0.4 --norm-wd 0 --bias-weight-decay 0 --custom-layer-wd gamma=0 --backbone-layer-decay 0.9 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 100 --steps-per-epoch 2500 --warmup-epochs 10 --size 224 --use-grayscale --resize-min-scale 0.4 --rgb-mode imagenet --amp --amp-dtype bfloat16 --compile --no-broadcast-buffers --wds --wds-info ~/Datasets/imagenet-12k-wds/_info.json --wds-split train
```

#### SimDINO v2: ViT Reg4 B/16

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_simdino_v2 --network vit_reg4_b16 --model-config drop_path_rate=0.2 --batch-size 128 --opt adamw --clip-grad-norm 3 --lr 0.004 --lr-scale 1024 --lr-scale-type sqrt --wd 0.04 --wd-end 0.4 --norm-wd 0 --bias-weight-decay 0 --backbone-layer-decay 0.9 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 1e-6 --epochs 100 --warmup-epochs 10 --size 224 --amp --amp-dtype bfloat16 --compile --data-path data/training
```

### VICReg

#### VICReg: ConvNeXt v2 Tiny

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_vicreg --network convnext_v2_tiny --mlp-dim 4096 --batch-size 192 --opt adamw --opt-betas 0.9 0.95 --lr 0.00015 --wd 0.000001 --lr-scheduler cosine --epochs 60 --warmup-epochs 6 --amp --compile --wds --wds-info data/ssl_packed/_info.json
```

#### VICReg: EfficientNet v2 Medium

```sh
torchrun --nproc_per_node=2 -m birder.scripts.train_vicreg --network efficientnet_v2_m --batch-size 128 --opt lars --lr 0.2 --lr-scale 256 --wd 0.000001 --lr-scheduler cosine --epochs 400 --warmup-epochs 10 --amp --compile --data-path data/training data/raw_data data/detection_data/training ~/Datasets
```
