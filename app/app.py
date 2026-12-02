"""Streamlit demo: individual reference interval for serum creatinine.

Run:  streamlit run app.py
Looks for the model in this folder or ../models, and the classic interval table
in this folder or ../results/nonparametric_intervals_train.csv.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

HERE = Path(__file__).parent


def first_existing(*paths):
    """Return the first path that exists (app folder in Colab, repo layout otherwise)."""
    for p in paths:
        if p.exists():
            return p
    return paths[0]


MODEL_PATH = first_existing(HERE / "mlp_quantile.pt", HERE.parent / "models" / "mlp_quantile.pt")
POP_TABLE_PATH = first_existing(HERE / "baseline_nonparametric_table.csv",
                                HERE.parent / "results" / "nonparametric_intervals_train.csv")

# Ranges seen in the reference population (outside = extrapolation)
AGE_RANGE = (20, 80)
BMI_RANGE = (16, 45)


class QuantileMLP(nn.Module):
    """Same architecture as in notebook 04 (median +/- softplus offsets)."""

    def __init__(self, n_in=3, hidden=16):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 3),
        )

    def forward(self, x):
        out = self.body(x)
        median = out[:, 1:2]
        lower = median - nn.functional.softplus(out[:, 0:1])
        upper = median + nn.functional.softplus(out[:, 2:3])
        return torch.cat([lower, median, upper], dim=1)


@st.cache_resource
def load_model():
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    hidden = ckpt["state_dict"]["body.0.weight"].shape[0]  # read size from the weights themselves
    model = QuantileMLP(n_in=len(ckpt["features"]), hidden=hidden)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@st.cache_data
def load_pop_table():
    return pd.read_csv(POP_TABLE_PATH)


def predict(model, ckpt, age, bmi, female):
    """Return array (n, 3): q025, q500, q975 in umol/L."""
    df = pd.DataFrame({"RIDAGEYR": np.atleast_1d(age).astype(float),
                       "BMXBMI": np.atleast_1d(bmi).astype(float),
                       "female": np.atleast_1d(female).astype(float)})
    feats = ckpt["features"]
    x_mean = pd.Series(ckpt["x_mean"])[feats]
    x_std = pd.Series(ckpt["x_std"])[feats]
    x = torch.tensor(((df[feats] - x_mean) / x_std).values, dtype=torch.float32)
    with torch.no_grad():
        p = model(x).numpy()
    return p * ckpt["y_std"] + ckpt["y_mean"]


def approx_percentile(value, q025, q500, q975):
    """Rough percentile by linear interpolation between the 3 predicted quantiles."""
    if value < q025:
        return "< 2,5."
    if value > q975:
        return "> 97,5."
    p = np.interp(value, [q025, q500, q975], [2.5, 50, 97.5])
    return f"≈ {p:.0f}."


def population_interval(table, sex, age):
    group = "20-39" if age < 40 else ("40-59" if age < 60 else "60+")
    row = table[(table["sex"] == sex) & (table["age_group"] == group)].iloc[0]
    return group, row


# ---------------- UI ----------------
st.set_page_config(page_title="Individualni RI kreatinina", page_icon="🧪")
st.title("Individualni referentni interval kreatinina")
st.caption("Neuronska kvantilna regresija (MLP) na zdravoj referentnoj populaciji "
           "NHANES 2015–2016 i 2017–2020 (N = 908). Edukacijski prototip, nije za kliničku uporabu.")

model, ckpt = load_model()
pop_table = load_pop_table()

col1, col2 = st.columns(2)
with col1:
    sex_label = st.radio("Spol", ["Muški", "Ženski"], horizontal=True)
    age = st.number_input("Dob (godine)", min_value=18, max_value=100, value=40, step=1)
    height = st.number_input("Visina (cm)", min_value=120.0, max_value=220.0, value=175.0, step=1.0)
with col2:
    weight = st.number_input("Masa (kg)", min_value=30.0, max_value=250.0, value=80.0, step=0.5)
    crea = st.number_input("Kreatinin u serumu (µmol/L)", min_value=10.0, max_value=1500.0,
                           value=85.0, step=1.0)

bmi = weight / (height / 100) ** 2
female = 1 if sex_label == "Ženski" else 0
sex = "women" if female else "men"

q025, q500, q975 = predict(model, ckpt, age, bmi, female)[0]

st.markdown(f"**BMI:** {bmi:.1f} kg/m²")

# Warnings: small data or extrapolation
if age >= 60:
    st.warning("Za osobe ≥ 60 godina model se temelji na malo podataka (88 osoba u referentnoj "
               "populaciji). Interval tumačite s oprezom.")
if not (AGE_RANGE[0] <= age <= AGE_RANGE[1]) or not (BMI_RANGE[0] <= bmi <= BMI_RANGE[1]):
    st.warning("Dob ili BMI izvan raspona referentne populacije: model ekstrapolira.")

st.subheader("Rezultat")
m1, m2, m3 = st.columns(3)
m1.metric("Donja granica (2,5.)", f"{q025:.0f} µmol/L")
m2.metric("Medijan (50.)", f"{q500:.0f} µmol/L")
m3.metric("Gornja granica (97,5.)", f"{q975:.0f} µmol/L")

if crea < q025:
    st.info(f"Nalaz {crea:.0f} µmol/L je **ispod** individualnog intervala.")
elif crea > q975:
    st.error(f"Nalaz {crea:.0f} µmol/L je **iznad** individualnog intervala.")
else:
    st.success(f"Nalaz {crea:.0f} µmol/L je **unutar** individualnog intervala.")
st.write(f"Približni percentil nalaza: **{approx_percentile(crea, q025, q500, q975)}** "
         "(gruba procjena između tri procijenjena kvantila)")

group, row = population_interval(pop_table, sex, age)
note = " (N < 120, nepouzdano)" if row["n"] < 120 else ""
st.write(f"Usporedba: klasični interval za skupinu *{'muškarci' if sex == 'men' else 'žene'} "
         f"{group}*: **{row['q025']:.0f}–{row['q975']:.0f} µmol/L** (n = {int(row['n'])}{note}).")

# Plot: individual interval across ages for this sex and BMI
ages = np.arange(AGE_RANGE[0], AGE_RANGE[1] + 1)
curve = predict(model, ckpt, ages, np.full(len(ages), bmi), np.full(len(ages), female))
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.fill_between(ages, curve[:, 0], curve[:, 2], alpha=0.25, label="individualni 95 % interval")
ax.plot(ages, curve[:, 1], lw=1.5, label="medijan")
ax.scatter([age], [crea], color="black", zorder=3, label="nalaz")
ax.set_xlabel("dob (godine)")
ax.set_ylabel("kreatinin (µmol/L)")
ax.set_title(f"{'Muškarci' if sex == 'men' else 'Žene'}, BMI {bmi:.1f}")
ax.legend(loc="upper left", fontsize=8)
st.pyplot(fig)
