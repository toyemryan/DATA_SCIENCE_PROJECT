# Risultati del clustering (prodotto da clustering_aria)


## Clustering delle giornate (coppie stazione-giorno)

Giornate usate: 32,310 (34 stazioni, 20/03/2023 - 26/10/2026). Scartate 5 giornate con PM10 > 1000 µg/m3 (strumento bloccato, cap. 1.4.5).


### Correlazione di Spearman tra le variabili candidate

| Inquinante | NO2 | PM10 | PM2.5 | rapp |
|---|---|---|---|---|
| NO2 | 1.00 | 0.43 | 0.49 | 0.21 |
| PM10 | 0.43 | 1.00 | 0.84 | -0.08 |
| PM2.5 | 0.49 | 0.84 | 1.00 | 0.40 |
| rapp | 0.21 | -0.08 | 0.40 | 1.00 |


### PCA

|  | varianza | cumulata |
|---|---|---|
| PC1 | 0.48 | 0.48 |
| PC2 | 0.35 | 0.83 |
| PC3 | 0.17 | 1.00 |


### K-means (k = 4)

Indici al variare di k (k scelto = partizione più stabile tra 3 e 6, salvo indicazione manuale):

| k | WCSS | silhouette | calinski_harabasz | davies_bouldin | stabilita |
|---|---|---|---|---|---|
| 2 | 68389.563 | 0.272 | 13483.120 | 1.372 | 0.984 |
| 3 | 54068.002 | 0.262 | 12805.681 | 1.196 | 0.944 |
| 4 | 45224.021 | 0.258 | 12312.221 | 1.180 | 0.978 |
| 5 | 40060.320 | 0.240 | 11465.180 | 1.177 | 0.959 |
| 6 | 36399.438 | 0.225 | 10744.189 | 1.205 | 0.855 |
| 7 | 33261.228 | 0.229 | 10305.919 | 1.146 | 0.860 |
| 8 | 30512.011 | 0.234 | 10044.945 | 1.107 | 0.924 |
| 9 | 28631.128 | 0.232 | 9631.762 | 1.151 | 0.694 |
| 10 | 26906.721 | 0.225 | 9339.982 | 1.129 | 0.706 |

Centroidi riportati alle unità originali (inversa di StandardScaler e log1p, µg/m3):

|  | NO2 | PM10 | PM2.5/PM10 |
|---|---|---|---|
| 1 | 5.62 | 14.96 | 0.44 |
| 2 | 17.34 | 13.72 | 0.63 |
| 3 | 22.95 | 31.16 | 0.42 |
| 4 | 36.00 | 33.34 | 0.71 |


#### Profili dei cluster K-means (mediane; O3, CO, C6H6, SO2 solo sulle giornate in cui sono misurati)

| cluster | n_giornate | n_stazioni | NO2 | PM10 | PM25 | rapporto | pm10_oltre_50 | weekend | inverno | estate | O3 | CO | C6H6 | SO2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 5203 | 32 | 6.61 | 15.32 | 6.71 | 0.45 | 0.01 | 0.31 | 0.12 | 0.33 | 68.42 | 0.31 | 0.36 | 1.89 |
| 2 | 10363 | 33 | 17.66 | 14.51 | 8.80 | 0.61 | 0.00 | 0.33 | 0.22 | 0.22 | 53.31 | 0.39 | 0.68 | 1.64 |
| 3 | 9614 | 34 | 23.08 | 29.32 | 12.73 | 0.43 | 0.12 | 0.23 | 0.10 | 0.40 | 55.94 | 0.42 | 0.70 | 2.33 |
| 4 | 7130 | 32 | 36.64 | 31.08 | 21.40 | 0.70 | 0.15 | 0.29 | 0.44 | 0.13 | 32.83 | 0.69 | 1.60 | 2.92 |

Stazioni escluse dal grafico per stazione perché con meno di 100 giornate complete: SA23 SCUOLA OSVALDO CONTI [IT1041A] (2).

Silhouette media (campione) = 0.26


### DBSCAN (eps = 0.427, minpts = 10)

Griglia dei parametri (eps scelti sui quantili del grafico delle k-distanze; silhouette senza rumore):

| minpts | eps | n_cluster | rumore_pct | silhouette |
|---|---|---|---|---|
| 4 | 0.139 | 225 | 14.649 | -0.481 |
| 4 | 0.158 | 184 | 10.755 | -0.439 |
| 4 | 0.190 | 112 | 6.967 | -0.347 |
| 4 | 0.219 | 87 | 4.615 | -0.219 |
| 4 | 0.247 | 67 | 3.228 | -0.266 |
| 4 | 0.295 | 28 | 1.851 | -0.009 |
| 4 | 0.340 | 21 | 1.207 | 0.005 |
| 4 | 0.444 | 7 | 0.656 | 0.480 |
| 6 | 0.166 | 85 | 13.900 | -0.406 |
| 6 | 0.189 | 52 | 10.232 | -0.308 |
| 6 | 0.225 | 26 | 6.651 | -0.088 |
| 6 | 0.259 | 22 | 4.420 | -0.052 |
| 6 | 0.294 | 23 | 2.835 | 0.044 |
| 6 | 0.350 | 8 | 1.674 | 0.347 |
| 6 | 0.403 | 7 | 1.099 | 0.315 |
| 6 | 0.525 | 2 | 0.582 | 0.489 |
| 8 | 0.186 | 36 | 13.692 | -0.295 |
| 8 | 0.212 | 24 | 9.988 | -0.196 |
| 8 | 0.253 | 12 | 6.382 | 0.110 |
| 8 | 0.290 | 8 | 4.203 | 0.103 |
| 8 | 0.332 | 10 | 2.683 | 0.193 |
| 8 | 0.391 | 4 | 1.541 | 0.351 |
| 8 | 0.454 | 4 | 1.012 | 0.408 |
| 8 | 0.582 | 1 | 0.535 | nan |
| 10 | 0.203 | 22 | 13.315 | -0.133 |
| 10 | 0.231 | 12 | 9.694 | 0.067 |
| 10 | 0.274 | 5 | 6.317 | 0.184 |
| 10 | 0.317 | 6 | 4.030 | 0.214 |
| 10 | 0.360 | 3 | 2.649 | 0.224 |
| 10 | 0.427 | 3 | 1.427 | 0.507 |
| 10 | 0.492 | 3 | 0.969 | 0.428 |
| 10 | 0.637 | 1 | 0.504 | nan |


#### Profili dei cluster DBSCAN (-1 = rumore)

| cluster | n_giornate | n_stazioni | NO2 | PM10 | PM25 | rapporto | pm10_oltre_50 | weekend | inverno | estate | O3 | CO | C6H6 | SO2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -1 | 461 | 30 | 6.15 | 9.80 | 5.20 | 0.50 | 0.25 | 0.29 | 0.27 | 0.18 | 68.67 | 0.38 | 0.61 | 2.06 |
| 1 | 14 | 2 | 2.04 | 6.95 | 0.00 | 0.00 | 0.00 | 0.29 | 0.29 | 0.00 | 69.06 | 0.23 | 0.17 | 3.17 |
| 2 | 15 | 9 | 8.38 | 162.90 | 47.00 | 0.28 | 1.00 | 0.53 | 0.00 | 0.00 | 70.97 | 0.21 | 0.50 | 1.67 |
| 3 | 31820 | 34 | 20.58 | 21.68 | 11.44 | 0.55 | 0.07 | 0.29 | 0.22 | 0.27 | 54.37 | 0.44 | 0.75 | 2.19 |


#### Giornate classificate come rumore da DBSCAN

461 giornate (1.4%). Caratteristiche (le categorie si sovrappongono):

|  | giornate |
|---|---|
| PM10 > 50 µg/m3 (episodi acuti) | 115 |
| NO2 < 3 µg/m3 (aria molto pulita) | 173 |
| PM10 < 5 µg/m3 | 152 |
| PM2.5 = 0 | 69 |
| PM2.5 > PM10 (incoerenza) | 96 |

Date con più stazioni coinvolte:

| Data | n_stazioni | PM10_max | NO2_max |
|---|---|---|---|
| 2025-01-01 00:00:00 | 16 | 351.57 | 64.41 |
| 2024-03-31 00:00:00 | 12 | 260.50 | 36.45 |
| 2024-04-01 00:00:00 | 9 | 183.05 | 20.67 |
| 2024-06-21 00:00:00 | 8 | 160.90 | 96.06 |
| 2025-01-12 00:00:00 | 8 | 6.90 | 8.26 |
| 2026-04-02 00:00:00 | 6 | 5.90 | 24.75 |
| 2026-03-31 00:00:00 | 5 | 5.34 | 19.12 |
| 2026-04-01 00:00:00 | 5 | 3.06 | 19.84 |
| 2024-06-20 00:00:00 | 4 | 120.20 | 111.91 |
| 2024-12-24 00:00:00 | 4 | 3.90 | 11.79 |
| 2026-01-19 00:00:00 | 4 | 11.50 | 27.46 |
| 2023-11-18 00:00:00 | 3 | 12.89 | 16.93 |
| 2023-10-20 00:00:00 | 3 | 105.20 | 23.37 |
| 2025-03-15 00:00:00 | 3 | 184.40 | 31.73 |
| 2025-11-22 00:00:00 | 3 | 15.80 | 54.00 |

Stazioni con più giornate di rumore:

| Stazione | giornate |
|---|---|
| IT2283A | 133 |
| IT2277A | 77 |
| IT2268A | 49 |
| IT2211A | 30 |
| IT1487A | 17 |
| IT0936A | 13 |
| IT2210A | 13 |
| IT0898A | 13 |
| IT2215A | 11 |
| IT2218A | 11 |

Accordo K-means / DBSCAN sulle giornate non di rumore: ARI = 0.00


# Risultati del clustering (prodotto da clustering_aria)


## Clustering delle stazioni

Finestra per le feature: 01/04/2023 - 31/03/2025 (uguale per tutte le stazioni).

Stazioni usate: 31. Scartate per meno del 50% di giorni validi (NO2, PM10, PM2.5): ['SA23 SCUOLA OSVALDO CONTI [IT1041A]', 'NA08 OSPEDALE NUOVO PELLEGRINI [IT1495A]', 'Torre Annunziata Scuola Media Pascoli [IT2217A]', 'Pozzuoli ex Villa Avellino [IT2272A]', 'Ariano Irpino Villa Comunale [IT2276A]']. Feature non calcolabili nella finestra (troppi NaN): nessuna.


### Feature candidate e rimozione delle ridondanze (|rho| > 0.8)

|  | no2_med | pm10_med | pm25_med | pm_rapp | pm10_sup | no2_inv_est | pm25_inv_est | no2_weekend | no2_notte | no2_mattina | no2_sera |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no2_med | 1.00 | 0.61 | 0.59 | 0.00 | 0.38 | -0.09 | 0.09 | 0.17 | 0.20 | -0.03 | -0.45 |
| pm10_med | 0.61 | 1.00 | 0.76 | -0.20 | 0.82 | 0.11 | 0.46 | -0.02 | 0.17 | -0.18 | -0.19 |
| pm25_med | 0.59 | 0.76 | 1.00 | 0.34 | 0.67 | 0.13 | 0.61 | 0.00 | 0.06 | -0.16 | -0.01 |
| pm_rapp | 0.00 | -0.20 | 0.34 | 1.00 | -0.11 | 0.19 | 0.30 | 0.09 | -0.16 | 0.02 | 0.40 |
| pm10_sup | 0.38 | 0.82 | 0.67 | -0.11 | 1.00 | 0.03 | 0.52 | -0.13 | 0.26 | -0.34 | -0.02 |
| no2_inv_est | -0.09 | 0.11 | 0.13 | 0.19 | 0.03 | 1.00 | 0.65 | 0.17 | 0.08 | 0.10 | 0.38 |
| pm25_inv_est | 0.09 | 0.46 | 0.61 | 0.30 | 0.52 | 0.65 | 1.00 | -0.21 | 0.02 | -0.10 | 0.47 |
| no2_weekend | 0.17 | -0.02 | 0.00 | 0.09 | -0.13 | 0.17 | -0.21 | 1.00 | 0.09 | 0.05 | -0.24 |
| no2_notte | 0.20 | 0.17 | 0.06 | -0.16 | 0.26 | 0.08 | 0.02 | 0.09 | 1.00 | 0.16 | -0.55 |
| no2_mattina | -0.03 | -0.18 | -0.16 | 0.02 | -0.34 | 0.10 | -0.10 | 0.05 | 0.16 | 1.00 | -0.18 |
| no2_sera | -0.45 | -0.19 | -0.01 | 0.40 | -0.02 | 0.38 | 0.47 | -0.24 | -0.55 | -0.18 | 1.00 |

Feature eliminate perché ridondanti: pm10_med (|rho| = 0.82 con pm10_sup). Feature finali (10): no2_med, pm25_med, pm_rapp, pm10_sup, no2_inv_est, pm25_inv_est, no2_weekend, no2_notte, no2_mattina, no2_sera.

PCA: 6 componenti spiegano 94% della varianza (31%, 21%, 14%, 11%, 9%, 7%).


### Ward e K-means (k = 4)

| k | WCSS | silhouette | calinski_harabasz | davies_bouldin | stabilita |
|---|---|---|---|---|---|
| 2 | 228.351 | 0.427 | 7.932 | 0.862 | 0.564 |
| 3 | 178.370 | 0.217 | 8.825 | 1.253 | 0.663 |
| 4 | 142.011 | 0.217 | 9.430 | 1.303 | 0.797 |
| 5 | 123.533 | 0.217 | 8.802 | 1.204 | 0.725 |
| 6 | 103.704 | 0.237 | 9.021 | 0.981 | 0.746 |
| 7 | 91.778 | 0.232 | 8.675 | 0.895 | 0.661 |
| 8 | 82.470 | 0.221 | 8.301 | 0.877 | 0.646 |

Accordo Ward / K-means: ARI = 0.89. Stabilità del K-means (ARI medio su 100 sottocampioni all'80%): 0.80. k scelto = partizione più stabile tra 3 e 6.


#### Profili dei cluster (mediane delle feature originali; O3, CO, C6H6, SO2 solo dove misurati)

| cluster | n_stazioni | no2_med | pm10_med | pm25_med | pm_rapp | pm10_sup | no2_inv_est | pm25_inv_est | no2_weekend | no2_notte | no2_mattina | no2_sera | O3 | CO | C6H6 | SO2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 5.04 | 18.07 | 6.47 | 0.34 | 0.06 | 1.06 | 0.62 | 0.97 | 0.94 | 1.17 | 1.02 | 77.74 | 0.35 | 0.49 | 1.94 |
| 2 | 9 | 14.67 | 19.01 | 11.37 | 0.59 | 0.04 | 1.67 | 1.51 | 0.91 | 0.63 | 1.14 | 1.43 | 53.63 | 0.43 | 0.68 | 1.75 |
| 3 | 12 | 22.09 | 21.32 | 11.14 | 0.54 | 0.05 | 1.30 | 1.12 | 0.92 | 0.78 | 1.17 | 1.23 | 54.39 | 0.44 | 0.73 | 2.45 |
| 4 | 8 | 26.55 | 28.05 | 14.50 | 0.56 | 0.13 | 1.74 | 1.83 | 0.91 | 0.92 | 1.14 | 1.28 | 48.14 | 0.43 | 1.03 | 1.97 |

- **cluster 1**: Napoli parco Virgiliano; OTTATI - ALBURNI

- **cluster 2**: BN32 Via Mustilli; AV41 SCUOLA V CIRCOLO; CE51 ISTITUTO MANZONI; SOLOFRA ZONA INDUSTRIALE; CAVA DEI TIRRENI - STADIO; BENEVENTO ZONA INDUSTRIALE; AVELLINO - SCUOLA ALIGHIERI; BENEVENTO CAMPO SPORTIVO; BATTIPAGLIA - PARCO FIUME

- **cluster 3**: NA06 MUSEO NAZIONALE; CE52 SCUOLA DE AMICIS; CE54 SCUOLA SETTEMBRINI; NA07 ENTE FERROVIE; NA02 OSPEDALE SANTOBONO; NA01 OSSERVATORIO ASTRONOMICO; SA22 Ospedale via Vernieri; Nocera Inferiore scuola Solimene; San Felice a Cancello Complesso scolastico; Napoli via Epomeo; Portici parco Reggia; Polla Area tritovagliatore

- **cluster 4**: NA09 I.T.I.S. ARGINE; ACERRA ZONA INDUSTRIALE; San Vitaliano Scuola Elementare Marconi; Casoria Scuola Palizzi; Acerra scuola Caporale; Volla via Filichito; Pomigliano d'Arco Area ASI; Aversa scuola Cirillo


#### Quota media di giornate di ciascun tipo (K-means sulle giornate) per cluster di stazioni

| cluster | tipo_1 | tipo_2 | tipo_3 | tipo_4 |
|---|---|---|---|---|
| 1 | 0.72 | 0.16 | 0.11 | 0.01 |
| 2 | 0.25 | 0.42 | 0.18 | 0.15 |
| 3 | 0.09 | 0.34 | 0.34 | 0.23 |
| 4 | 0.05 | 0.19 | 0.42 | 0.34 |
