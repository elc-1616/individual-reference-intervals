# Individualni referentni intervali kreatinina: neuronska kvantilna regresija na podacima NHANES

Završni projekt programa *Stručnjak/inja za umjetnu inteligenciju*, AI centar Lipik.
Autorica: Elena, mag. med. biochem.

## Problem

Referentni interval kreatinina u serumu obično se izdaje za cijele skupine (npr. „muškarci”, „žene 40–59”). Kreatinin ovisi o mišićnoj masi, dobi i spolu, pa jedan interval za cijelu skupinu nije jednako primjeren za svakoga. Osim toga, klasični neparametrijski interval prema CLSI EP28-A3c traži barem 120 zdravih osoba po skupini, što se za starije dobne skupine rijetko postiže.

**Cilj:** model koji za pojedinu osobu, iz **spola, dobi i BMI-a**, procjenjuje njezin individualni referentni interval kreatinina: **2,5., 50. i 97,5. percentil** zdrave populacije.

## Podaci

- **Izvor:** NHANES (CDC), javno dostupni podaci; ciklusi **2017. – ožujak 2020.** i **2015. – 2016.** Poveznice i popis datoteka: [`data/README.md`](data/README.md). Podaci nisu u repozitoriju; bilježnica 02 ih sama preuzima.
- **Usklađivanje metoda:** 2015.–2016. kreatinin je mjeren Jaffeovom metodom (Beckman DxC), a od 2017. enzimski (Roche Cobas). Stariji ciklus preračunat je CDC-ovom jednadžbom za usklađivanje. Ciklus 2013.–2014. je isproban i isključen zbog analitičkog pomaka (+2,7 µmol/L, 95 % CI 1,1–4,2).
- **Zdrava referentna populacija (CLSI EP28-A3c):** isključeni su mlađi od 18 godina, bolest bubrega ili dijaliza, albuminurija (ACR ≥ 30 mg/g), dijabetes (anamneza, HbA1c, glukoza natašte izvan 3,9–5,5 mmol/L), hipertenzija (anamneza ili tlak ≥ 140/90 mmHg), trudnoća, zatajenje srca, bolest jetre, maligna bolest, ALT/AST i urea izvan referentnih intervala, nepoznati odgovori. Uključeni su samo ispitanici natašte (8–24 h). Namjerno **nije** korišten eGFR (računa se iz istog kreatinina) ni BMI (ulazna varijabla).
- **Rezultat:** **908 zdravih osoba** (384 muškarca, 524 žene), od toga 88 starijih od 60 godina.
- **Ulazi modela:** dob (`RIDAGEYR`), spol (`RIAGENDR`), BMI (`BMXBMI`). **Izlaz:** kreatinin u serumu, µmol/L (`LBDSCRSI`).
- **Podjela:** 80/20, stratificirano po spolu i dobi (< 60 / 60+), `random_state=42`: **726 za učenje, 182 za test**. Test je korišten samo za konačnu evaluaciju.

## Metode

| Model | Opis |
|---|---|
| Klasični neparametrijski | percentili po spolu × dobnoj skupini (20–39, 40–59, 60+), rangovna metoda CLSI; skupine s N < 120 označene |
| Linearna kvantilna regresija | `statsmodels`, `kreatinin ~ (dob + BMI) × spol`, zaseban model po kvantilu |
| XGBoost | `reg:quantileerror`, plitka stabla (max_depth 2), zaseban model po kvantilu |
| **MLP (glavni model)** | PyTorch, 3 → 16 → 16 → 3 (ReLU), pinball gubitak za sva tri kvantila odjednom, Adam (lr 0,001, weight_decay 1e-3), rano zaustavljanje na validaciji (15 % traina) |

Kod MLP-a se križanje kvantila sprječava konstrukcijom izlaza: donja granica = medijan − softplus(·), gornja = medijan + softplus(·). Ulazi i izlaz standardizirani su s prosjekom i SD-om izračunatim samo na skupu za učenje.

## Rezultati (testni skup, N = 182)

| Model | Pokrivenost | Ispod / iznad | Prosječna širina (µmol/L) | Pinball (2,5. / 50. / 97,5.) | Pinball prosjek |
|---|---|---|---|---|---|
| Klasični neparametrijski | 96,2 % | 2,7 / 1,1 % | 49,3 | 0,60 / 4,66 / 0,84 | 2,03 |
| Linearna kvantilna regresija | 96,2 % | 2,7 / 1,1 % | 47,2 | 0,58 / 4,56 / 0,80 | **1,98** |
| XGBoost | 96,2 % | 3,3 / 0,5 % | 49,1 | 0,62 / 4,60 / 0,79 | 2,00 |
| **MLP** | 95,6 % | **2,2 / 2,2 %** | **45,3** | 0,59 / 4,68 / 0,79 | 2,02 |

- Bootstrap (2000 ponavljanja) razlike pinball lossa MLP − ostali: sve 95 % CI uključuju nulu (npr. MLP − linearna QR: +0,039, CI −0,018 do +0,101). **Nijedan model nije dokazano bolji.**
- **MLP nije bolji od linearne kvantilne regresije.** S tri ulaza odnos je gotovo linearan. MLP daje najuži interval i jedini promašuje simetrično (2,2 % / 2,2 %).
- Individualni modeli daju 2–4 µmol/L uže intervale od klasičnog uz jednaku pokrivenost, bez potrebe za 120 osoba po skupini.
- Nema prenaučenosti: pokrivenost na skupu za učenje vs. testu iznosi 93,9 % vs. 95,6 % (MLP) i 96,6 % vs. 96,2 % (XGBoost).
- Pokrivenost po spolu, dobi, BMI-u i ciklusu: [`results/subgroup_coverage_test.md`](results/subgroup_coverage_test.md). Ciklusi I i P imaju jednaku pokrivenost, što potvrđuje usklađivanje metoda.
- Primjer: muškarac, 40 godina, BMI 26 → **63–107 µmol/L** (medijan 85); žena istih godina i BMI-a → **46–84 µmol/L** (medijan 63).

![Individualni interval kroz dob](results/figures/interval_vs_age.png)

*MLP interval (traka) za BMI 26 uz klasične intervale po skupinama (crte; isprekidano N < 120).*

Ostali rezultati i grafovi su u mapi [`results/`](results/).

## Ograničenja

- Malo starijih ispitanika: 88 starijih od 60 (18 u testu), pa su intervali za 60+ nesigurni.
- Testni skup od 182 osobe premalen je da pouzdano razlikuje modele.
- MLP je naučen s jednim seedom i jednom validacijskom podjelom (ansambl je mogući nastavak).
- Klasični interval nema 90 % CI granica; NHANES težinski faktori nisu korišteni.
- Model ne razlikuje etničku pripadnost; intervali vrijede za američku populaciju i strogo odabrane zdrave osobe te se ne smiju izravno prenijeti u kliničku praksu.
- Osjetljivost (na bolesnima) nije procijenjena; to je plan za nastavak.

## Struktura repozitorija

```
notebooks/
  01_data_loading.ipynb          # preuzimanje i spajanje NHANES datoteka
  02_reference_population.ipynb  # kriteriji isključivanja, usklađivanje ciklusa, N = 908
  03_baselines.ipynb             # podjela 80/20, klasični interval, linearna QR, XGBoost
  04_mlp_quantile.ipynb          # MLP s pinball gubitkom, spremanje modela
  05_evaluation.ipynb            # usporedba svih modela na testu
  06_individual_interval.ipynb   # demo: individualni interval za unesenu osobu + graf
app/app.py                       # Streamlit aplikacija (prototip)
models/                          # spremljeni MLP (mlp_quantile.pt)
results/                         # metrike, tablice, grafovi
data/README.md                   # izvor podataka (podaci nisu u repozitoriju)
requirements.txt
```

## Pokretanje

**Google Colab (preporučeno):** otvoriti bilježnice redom 01 → 06. Podaci se spremaju na Google Drive u `/content/drive/MyDrive/zavrsni_projekt/data/`. Za demo je dovoljna bilježnica `06_individual_interval.ipynb` uz spremljeni model `mlp_quantile.pt` u toj mapi.

**Lokalno:**
```bash
pip install -r requirements.txt
streamlit run app/app.py   # model se čita iz models/mlp_quantile.pt
```

*Edukacijski prototip, nije za kliničku uporabu.*
