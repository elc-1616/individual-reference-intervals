# Model

`mlp_quantile.pt` – istrenirani MLP iz `04_mlp_quantile.ipynb` (PyTorch, ~2 KB parametara):
- `state_dict` (mreža 3 → 16 → 16 → 3, ReLU, izlaz medijan ± softplus),
- `features` = `["RIDAGEYR", "BMXBMI", "female"]`,
- `x_mean`, `x_std`, `y_mean`, `y_std` – standardizacija izračunata samo na skupu za učenje.

Učitavanje: vidi `notebooks/06_individual_interval.ipynb` ili `app/app.py`.
