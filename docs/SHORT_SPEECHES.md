# Interventions courtes (N9) : diagnostic et post-traitement

## 1. Constat et diagnostic par tranche de longueur

Sur l'échantillon sans étiquette `data/raw/sample_x_test.csv` (10 000 interventions, modèle `ensemble_v6`), 44,5 % des textes comptent 25 mots ou moins, et 26,6 % comptent 10 mots ou moins.

| Tranche (mots) | n | Doublons exacts | V moy (écart-type) | A moy (écart-type) | Désaccord comp. (V / A) | Fiabilité sans étiquette EN (`r_SB` V / A) |
|---|---:|---:|---:|---:|---:|---:|
| 1-4 | 668 | 43,4 % | 0,500 (0,126) | 0,614 (0,148) | 0,741 / 0,922 | 0,746 / 0,201 |
| 5-10 | 1 993 | 32,2 % | 0,467 (0,085) | 0,499 (0,076) | 0,621 / 0,841 | 0,806 / 0,129 |
| 11-25 | 1 794 | 3,0 % | 0,491 (0,084) | 0,498 (0,040) | 0,713 / 0,775 | 0,671 / 0,258 |
| 26-50 | 1 345 | 0,0 % | 0,502 (0,087) | 0,497 (0,037) | 0,672 / 0,706 | 0,781 / 0,548 |
| 51+ | 4 200 | 0,0 % | 0,506 (0,077) | 0,509 (0,033) | 0,530 / 0,549 | 0,854 / 0,600 |

Deux anomalies principales ressortent :
1. **Sur-dispersion et biais en arousal sur les textes très courts** : la tranche `1-4` mots présente un écart-type en arousal 4,5 fois plus élevé que la tranche `51+` (`0,148` vs `0,033`), concentré sur le français (`A_mean = 0,639`, `A_std = 0,146` via le pont + `fr_nrc`), alors que la fiabilité inter-familles `r_SB` en arousal chute à `0,13-0,26` sous 25 mots (contre `0,60` pour `51+`).
2. **Formules procédurales répétées** : 43,4 % des lignes `1-4` et 32,2 % des lignes `5-10` sont des doublons exacts de texte.

## 2. Comparaison des variantes sur notes humaines et validité

Les variantes ont été évaluées sur les données humaines EmoBank (phrases `eb_te_s` + pseudo-discours `eb_te_p`, n = 1 176 ; et hors-pli `eb_tr_s + eb_tr_p`, n = 10 396) ainsi que sur la validité sans étiquette (`sample_x_test.csv`, 10 000 lignes) :

| Variante | EmoBank Test V CCC | EmoBank Test A CCC (1-4 mots) | EmoBank OOF A CCC (1-4 mots) | Validité ALL / EN / FR | AUC réactions |
|---|---:|---:|---:|---|---:|
| Base (`v6`) | 0,612 | 0,464 (0,641) | 0,463 (0,628) | 11/12 / 11/12 / 12/12 | 0,4901 |
| (b) Déduplication exacte seule | 0,612 | 0,464 (0,641) | 0,463 (0,628) | 11/12 / 11/12 / 12/12 | 0,4901 |
| (a1) Rétrécissement EB `nw/(nw+k)` (`k=1`) | 0,601 | 0,449 (0,668) | 0,445 (0,627) | 11/12 / 11/12 / 12/12 | 0,4832 |
| (a2) Rétrécissement EB par `r_SB` | 0,608 | 0,343 (0,529) | 0,315 (0,463) | 11/12 / 11/12 / 10/12 | 0,4050 |
| (a3) **Plafond EB `eb_cap` (`mult=1,25, pwr=0,5`)** | **0,612** | **0,462 (0,668)** | **0,460 (0,640)** | **11/12 / 11/12 / 12/12** | **0,4897** |
| (c) Règle de dispersion `mu + r * sigma * z` | 0,609 | 0,397 (0,537) | 0,385 (0,495) | 11/12 / 11/12 / 11/12 | 0,4054 |

## 3. Décision retenue

- **Rejeté par défaut** : le rétrécissement agressif (`r_SB`, `nw/(nw+k)`) et la règle de dispersion directe (`disp_cap`) écrasent la variance légitime des phrases courtes expressives sur EmoBank (`A CCC` chute de `0,464` à `0,343-0,397`) et dégradent l'AUC réactions (`0,490 -> 0,405`).
- **Retenu par défaut (`hparis.short_speech`)** :
  1. **Déduplication exacte (`short_dedup=True`)** : moyenne des prédictions par texte unique, garantissant une note identique pour chaque formule répétée.
  2. **Plafond de dispersion bayésien empirique (`short_speech_mode="eb_cap"`, `cap_mult=1.25`, `cap_power=0.5`)** : ne rétrécit vers la moyenne du parlement (`mu_source`) que les tranches dont l'écart-type dépasse `1,25 * sigma_ref` (ciblant les textes `1-4` mots sur-dispersés). Ce choix améliore le CCC arousal sur `1-4` mots (`0,641 -> 0,668` en test EmoBank, `0,628 -> 0,640` en OOF), préserve les tranches `5-10` à `51+`, maintient la validité FR à `12/12` et l'AUC réactions à `0,4897`.
