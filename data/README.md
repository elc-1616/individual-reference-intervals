# Podaci

Podaci nisu u repozitoriju. Javno su dostupni na stranicama CDC-a (NHANES), a bilježnica `02_reference_population.ipynb` ih sama preuzima.

- NHANES 2017. – ožujak 2020. (pre-pandemic, datoteke `P_*`): https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2017-2020
- NHANES 2015. – 2016. (datoteke `*_I`): https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2015

Korištene datoteke (za oba ciklusa): DEMO, BMX, BIOPRO, KIQ_U, ALB_CR, DIQ, GHB, GLU, FASTQX, BPQ, BPX (P: BPXO), MCQ.
Primjer URL-a: `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_BIOPRO.xpt`

U Colabu se sve sprema u `/content/drive/MyDrive/zavrsni_projekt/data/`. Međurezultati: `reference_population.csv` (N = 908), `train.csv` (726), `test.csv` (182), `pred_test_*.csv`.
