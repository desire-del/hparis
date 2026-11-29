# MLAR-0 : diagnostics

*Généré par `make mlar0` le 28/11 14:04. Agrégats uniquement.*

## Poids estimés sur le train (corrélations entre familles, longueur retirée)

| Axe | Langue | corr F1-F2 / F1-F3 / F2-F3 | Saturations F1 / F2 / F3 | Poids F1 / F2 / F3 | Poids bootstrap (5e-95e pct) | % bootstrap sans facteur |
|---|---|---|---|---|---|---|
| V | en | 0.46 / 0.29 / 0.14 | 0.95 / 0.47 / 0.30 | 0.91 / 0.06 / 0.03 | 0.91-0.92 ; 0.05-0.06 ; 0.03-0.03 | 0 % |
| V | fr | 0.19 / 0.24 / 0.09 | 0.71 / 0.27 / 0.33 | 0.69 / 0.14 / 0.18 | 0.67-0.73 ; 0.12-0.14 ; 0.15-0.18 | 0 % |
| A | en | 0.19 / 0.10 / -0.02 | — | — | — | 100 % |
| A | fr | 0.35 / 0.06 / 0.10 | 0.47 / 0.76 / 0.14 | 0.24 / 0.70 / 0.06 | 0.13-0.25 ; 0.69-0.85 ; 0.02-0.06 | 0 % |

## Stabilité par parlement (estimation séparée)

| Axe | Parlement | corr F1-F2 / F1-F3 / F2-F3 | Poids F1 / F2 / F3 |
|---|---|---|---|
| V | assemblee | 0.22 / 0.27 / 0.12 | 0.61 / 0.17 / 0.22 |
| V | senat | 0.20 / 0.17 / 0.05 | 0.85 / 0.08 / 0.07 |
| V | uk_commons | 0.46 / 0.31 / 0.14 | 0.91 / 0.05 / 0.03 |
| V | us_congress | 0.53 / 0.29 / 0.19 | 0.77 / 0.17 / 0.06 |
| A | assemblee | 0.34 / 0.08 / 0.11 | 0.30 / 0.62 / 0.08 |
| A | senat | 0.36 / 0.05 / 0.08 | 0.26 / 0.70 / 0.04 |
| A | uk_commons | 0.13 / 0.09 / 0.03 | 0.75 / 0.15 / 0.10 |
| A | us_congress | 0.22 / 0.04 / -0.02 | — |

## Écart avec textlex sur le test

| Axe | Langue | corr(MLAR-0, textlex) |
|---|---|---|
| V | en | 0.998 |
| V | fr | 0.950 |
| A | en | 1.000 |
| A | fr | 0.552 |
