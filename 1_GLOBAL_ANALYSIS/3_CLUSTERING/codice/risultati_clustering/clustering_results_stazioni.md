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
