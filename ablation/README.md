# PURE to MMPD ablations

Run commands from the repository root in the existing `mamba` environment.
`CUDA_VISIBLE_DEVICES` selects the physical GPU; the model sees it as `cuda:0`.
Choose a GPU that is available on the shared machine.

```bash
conda activate mamba

# Full model
CUDA_VISIBLE_DEVICES=0 python -m ablation.main --seed 100
# 2D motion stems in both encoder streams
CUDA_VISIBLE_DEVICES=0 python -m ablation.main --seed 100 --symmetric-encoder
# Bypass CASE
CUDA_VISIBLE_DEVICES=0 python -m ablation.main --seed 100 --no-case
# Bypass SATR
CUDA_VISIBLE_DEVICES=0 python -m ablation.main --seed 100 --no-satr
# Temporal component of hybrid loss only
CUDA_VISIBLE_DEVICES=0 python -m ablation.main --seed 100 --loss temporal
# Joint spectral ablation
CUDA_VISIBLE_DEVICES=0 python -m ablation.main --seed 100 --no-satr --loss temporal
# Optional alternative loss; not part of the 2x2 spectral comparison
CUDA_VISIBLE_DEVICES=0 python -m ablation.main --seed 100 --loss mse
```

Use the same seeds across variants. Additional repeats can be run with
`--seed 101` and `--seed 102`. Each run is trained from scratch and writes its
configuration, variant, seed, metrics, predictions, and checkpoints to a
separately named directory under `runs/`. The copied configuration uses the
same PURE subject split, MMPD test set, augmentation, optimizer settings,
validation selection, and data paths as the original configuration. Change
paths in `ablation/PURE_MMPD_SSMamba.yaml` if necessary.

CASE is the complete `SA_lca` cross-attention and enhancement block; its
bypass retains both streams and the original downstream attention masks.
SATR is the `Frequencydomain_FFN` residual in each Mamba block in both
streams; its bypass removes that entire residual, including its projections.
Both bypasses leave the other pathway interactions intact. The symmetric
variant changes only the chromatic motion stem from 3D to 2D; the later 3D
temporal downsampling layers are unchanged. The temporal-only loss is
`0.2 * negative Pearson`, exactly the temporal term of the original hybrid
loss. MSE is applied to the same normalized model output used by the trainer.

The original `Hybrid_Loss` currently uses `0.2 * negative Pearson` plus
frequency cross-entropy; although a KL term is computed, it is not included in
the returned loss. This ablation preserves that behavior for the full-model
control. The copied trainer also preserves the original validation-loss
calculation, which uses only the last sample in each validation batch.
Unlike the original trainer, it saves every epoch, ensuring an early
validation-selected checkpoint exists.

The copied configuration uses batch size 2, 30 epochs, learning rate `3e-4`,
and the trainer uses AdamW. These differ from the implementation details in
the current manuscript and should be reconciled before reporting results.
The existing `pretrained/PURE_MMPD_SSMamba_Epoch29.pth` does not load strictly
into either the original or copied current model: it lacks parameters for
`T_lca` and `fusion_gate`. Both are inactive in the current forward path,
but their absence prevents the original strict checkpoint loader from
loading that file. New ablation checkpoints use the current model structure.

For short synthetic model and loss checks, without training:

```bash
CUDA_VISIBLE_DEVICES=0 python -m unittest ablation.test_ablation
```
