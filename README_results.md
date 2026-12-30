### DP-SGD Sweep (20k Split, seed=0, 20 epochs)
Deltas (`dAcc`, `dF1`) are relative to the non-private MLP baseline (`acc=0.9759`, `f1=0.9291`, `mia_auc=0.4987`).
- `flat` (Opacus):
  - eps=1: acc=0.9543 (dAcc=-0.0216), f1=0.8588 (dF1=-0.0703), mia_auc=0.497, spent_eps=0.99
  - eps=5: acc=0.9585 (dAcc=-0.0174), f1=0.8746 (dF1=-0.0545), mia_auc=0.497, spent_eps=5.00
  - eps=10: acc=0.9591 (dAcc=-0.0168), f1=0.8768 (dF1=-0.0523), mia_auc=0.497, spent_eps=10.00
- `per_layer` (Opacus):
  - eps=1: acc=0.9527 (dAcc=-0.0232), f1=0.8538 (dF1=-0.0753), mia_auc=0.499, spent_eps=0.99
  - eps=5: acc=0.9563 (dAcc=-0.0196), f1=0.8676 (dF1=-0.0615), mia_auc=0.499, spent_eps=5.00
  - eps=10: acc=0.9566 (dAcc=-0.0193), f1=0.8685 (dF1=-0.0606), mia_auc=0.499, spent_eps=10.00
- `flat_manual` (eps=1 sanity check): acc=0.9545 (dAcc=-0.0214), f1=0.8594 (dF1=-0.0697), mia_auc=0.498
- `dc_p` (eps=1, normalized_by_c=1): acc=0.9236 (dAcc=-0.0523), f1=0.7082 (dF1=-0.2209), mia_auc=0.499, min_clip=7.11e-10
- `dc_e` (eps=1, normalized_by_c=1): acc=0.9235 (dAcc=-0.0524), f1=0.7079 (dF1=-0.2212), mia_auc=0.499, min_clip=1e-10

Takeaway: `flat` outperforms `per_layer` at every budget, `flat_manual` validates the custom DP-SGD loop, and DC-SGD collapses under threshold shrinkage on this split.
