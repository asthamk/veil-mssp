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
- `dc_p` (normalized_by_c=1):
  - eps=1: acc=0.9236 (dAcc=-0.0523), f1=0.7082 (dF1=-0.2209), mia_auc=0.499, min_clip=7.11e-10
  - eps=5: acc=0.9560 (dAcc=-0.0199), f1=0.8656 (dF1=-0.0635), mia_auc=0.498, spent_eps=5.00, min_clip=1e-10
  - eps=10: acc=0.9581 (dAcc=-0.0178), f1=0.8731 (dF1=-0.0560), mia_auc=0.499, spent_eps=9.99, min_clip=1e-10
- `dc_e` (normalized_by_c=1):
  - eps=1: acc=0.9235 (dAcc=-0.0524), f1=0.7079 (dF1=-0.2212), mia_auc=0.499, min_clip=1e-10
  - eps=5: acc=0.9555 (dAcc=-0.0204), f1=0.8637 (dF1=-0.0654), mia_auc=0.499, spent_eps=5.00, min_clip=2.39e-09
  - eps=10: acc=0.9579 (dAcc=-0.0180), f1=0.8722 (dF1=-0.0569), mia_auc=0.499, spent_eps=9.99, min_clip=5.74e-10

Takeaway: `flat` leads overall, `flat_manual` validates the custom loop, and dynamic clipping (`dc_p`/`dc_e`) suffers severe collapse at eps=1 but rebounds to rival `flat` (and edge `per_layer` at eps=10) at higher budgets.
#### DC-SGD Failure Mode Snapshot ($\varepsilon = 1$, seed=0)
- **Before fix (paper-faithful, unnormalized):** `dc_p` and `dc_e` collapsed to predicting "benign" for all flows (`acc=0.8311`, `f1=0.0000`).
- **After fix (`normalized_by_c=1`):** `dc_p` recovered to `acc=0.9236, f1=0.7082` (`min_clip=7.11e-10`); `dc_e` recovered to `acc=0.9235, f1=0.7079` (`min_clip=1e-10`). Still trails `flat` (`acc=0.9543, f1=0.8588`).
