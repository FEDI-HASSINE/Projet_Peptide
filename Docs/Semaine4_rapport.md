# Semaine 4 · Données, masquage et provenance (S4)

Contribution de Yassine Achour au 30 novembre 2026. La partie mesurée couvre
la représentation des données, le masquage, le budget des blocs et l'audit de
mémorisation. Les briques D3PM (T73, T75, T76, T78) sont livrées avec leurs
tests et un run de contrôle CPU (graine 42) ; les campagnes complètes 3 graines
(T81), la comparaison AR/diffusion (T82/T86) et les mesures expérimentales de
mémorisation sur générations réelles ne sont pas disponibles à ce stade.

## Données et contrôles mesurés

Les SHA-256 et les effectifs de train (38 336) et validation (2 095)
correspondent à `splits_manifest.json`. Le contrôle ouvre uniquement ces deux
CSV. Le split test est resté fermé.

Les 38 336 lignes du train ont chacune passé l'aller-retour dans les deux
vocabulaires :

- **S3 (causal)** : `V = 23`, PAD/BOS/EOS aux indices 0/1/2.
- **S4 (diffusion)** : `V_diff = 24`, résidus 0-19, PAD/BOS/EOS aux indices
  20/21/22, `[MASK] = 23`.

### Decision BOS

Les séquences de diffusion ne contiennent **pas de BOS**. Chaque ligne du
`DiffusionDataset` vaut exactement
`[résidu_1, …, résidu_L, EOS, PAD, …, PAD]` (51 positions). `encode` retourne
résidus + EOS sans jamais émettre BOS, PAD ni MASK. `BOS_ID = 21` reste réservé
dans le vocabulaire mais n'est jamais produit. `mask_batch` conserve une garde
sur BOS en défense en profondeur.

`DiffusionDataset("train")` et `DiffusionDataset("val")` fournissent des lignes
`int64` de 51 positions. Le chargeur existant `peplib.datasets.make_loader` les
assemble.

### Masquage (T72)

`mask_batch(x0, t, generator)` retourne le lot, un masque booléen et un entier
`t` commun au lot. Si `t` est omis, il est tiré uniformément de 1 à 50.
`EOS` est éligible au masquage. `PAD` et `BOS` sont protégés (jamais masqués).

La probabilité de masquage à l'étape `t` est `1 − alpha_t` avec le schedule
linéaire du protocole T70 : `alpha_t = 1 − t/T`, donc `P(masque) = t/T`.

## Controle de frequence de masquage

Le tableau `results/week4/masking_control.csv` couvre 50 étapes et cinq
millions de positions synthétiques (graine 42, T = 50). À chaque étape, la
frequence mesurée de masquage est dans l'intervalle predictif binomial central
avec correction de Bonferroni (risque familial 5 %).

| Étape | Probabilité attendue | Fréquence mesurée |
|---:|---:|---:|
| 1 | 0,02 | 0,0196 |
| 10 | 0,20 | 0,2006 |
| 25 | 0,50 | 0,5008 |
| 50 | 1,00 | 1,0000 |

Sur 10 000 lots supplémentaires, aucun PAD ni BOS n'a été masqué.

## Budget des blocs (T79)

`count_block_passes(model, K)` entoure le traitement d'un lot et compte les
vraies entrées dans `model(...)`. L'interface consigne le `K` demandé, la
taille du lot et les appels observés. Le test sur un module identité vérifie
que trois appels restent comptés comme trois, même si `K = 50`. La méthode par
blocs est une approximation ; l'interface T78 et les mesures de qualité sont
non disponibles.

## Audit de mémorisation (T83)

`memorization_report(records, train, flags)` accepte les colonnes `sequence`,
`toxin_flag` et le registre v02 `sequence`, `toxicity_status`. Seuls les
enregistrements explicitement négatifs et annotés dans le registre entrent dans
la distribution. Un signalement sur un doublon exclut toutes ses occurrences.

**Metrique officielle : `best_min` de S3** (identité ET couverture sur la même
paire, prefiltre k-mers à 3-mers, puis Smith-Waterman uniquement sur les
paires candidates). L'identité brute sur fragments sans gaps n'est pas la
metrique officielle. Les agrégats comprennent :
- effectifs admissibles / exclus,
- histogramme des best_min par décile,
- proportion à 0,90 avec IC de Wilson à 95 %.

Si aucun enregistrement n'est admissible, la proportion et son intervalle sont
non disponibles (`None`). L'interface ne fournit aucun exemple individuel.

## Ce qui est livré et ce qui ne l'est pas

Livré dans cette PR :
- `peplib/tokenizer_diffusion.py` (V = 24, MASK, round-trip, non-regression V = 23)
- `peplib/diffusion_data.py` (DiffusionDataset, mask_batch, schedule lineaire)
- `peplib/block_budget.py` (compteur de passes du modele)
- `peplib/audit_week4.py` (memorization_report, agregats uniquement)
- `scripts/check_masking_s4.py` et `scripts/check_week4_artifacts.py`
- Tests unitaires correspondants
- `results/week4/masking_control.csv` + empreintes dans `PROVENANCE.md`
- Partie D3PM (Youssef) : `peplib/diffusion.py`, `peplib/diffusion_train.py`,
  `peplib/diffusion_sampling.py`, `peplib/models/bidirectional.py`,
  `scripts/train_diffusion.py`, `scripts/generate_diffusion.py`,
  `scripts/run_diffusion_seeds.py`, `scripts/run_ablation_T.py`,
  `configs/diffusion_*.yaml`, `notebooks/NB04_colab_diffusion.ipynb`,
  `tests/test_diffusion*.py`, `tests/test_bidirectional.py`
- Run de contrôle CPU graine 42 (`results/week4/control/runs.csv`), checkpoint
  époque 1 et ablation `T` multi-tirages (`results/week4/ablation_T.csv`)

Non livré à ce stade :
- T81 : 3 graines complètes 42/43/44 (bloqué : GPU requis, 30 époques)
- T79 complet : mesures de qualité a K = T (Yassine + Youssef)
- T82 : génération et métriques communes (Sofiene)
- T86 : test unique, `TEST_LOCK_S4.json` (coordinateur)
- T87/T88 : relecture croisée, tag v0.4 (tous)

## Reproduire les contrôles de données

Depuis la racine, avec le Python du venv :

```
python -m scripts.check_week4_artifacts
python -m scripts.check_masking_s4
```

Le SHA-256 publié porte sur les octets UTF-8 avec fins de ligne LF.

Le contrôle ciblé couvre les trois fichiers de tests S4. Aucun accès au split
test n'est effectué. Aucun chiffre non mesuré n'est publié.

---

## Modèle et processus D3PM (Youssef Jarraya — T73, T75, T76, T78)

### 1. Processus forward, matrices `Q_t` et posterior (T73)

Le module `peplib/diffusion.py` implémente le cadre D3PM (Austin et al., 2021)
avec le schedule linéaire $\alpha_t = 1 - t/T$ (`T = 50`, $\bar{\alpha}_0 = 1$,
$\bar{\alpha}_T = 0$) :

- **Variante absorbante (`transition: absorbing`, principale) :**
  $Q_t = \alpha_t I + (1 - \alpha_t) \mathbf{1} e_{\mathrm{MASK}}^\top$ sur les
  21 jetons masquables (20 acides aminés + `EOS`). `MASK` est absorbant
  ($Q_t[\mathrm{MASK}, \mathrm{MASK}] = 1$) et les lignes/colonnes `PAD` (20) et
  `BOS` (21) restent l'identité.
- **Variante uniforme (`transition: uniform`, ablation T89) :** masse uniforme
  répartie uniquement sur les 21 jetons masquables, avec zéro masse vers `PAD`,
  `BOS` ou `MASK`.
- **Produits cumulés $\bar{Q}_t$ et posterior :** `build_Qbar_matrices` calcule
  $\bar{Q}_t = Q_1 \cdots Q_t$ (vérifié à $10^{-12}$ en `float64` pour
  $t = 1, 2, 3$), `q_sample(x_0, 0)` renvoie $x_0$ strictement inchangé, et
  `q_posterior_matrix` coïncide à $10^{-12}$ avec la formule analytique
  `q_posterior_probs` pour le cas absorbant.
- **Justification du schedule et de `Q_t` :** le schedule linéaire assure un
  taux de masquage constant par pas ($1/T$) et $\bar{\alpha}_T = 0$ garantit un
  état initial 100 % masqué. La transition absorbante est retenue comme choix
  principal car les résidus révélés restent stables (sans bruitage uniforme
  détruisant la composition dès les premiers pas).

### 2. Transformer bidirectionnel et conditionnement temporel (T75)

`peplib/models/bidirectional.py` (`BidirectionalTransformer`) reprend la base du
Transformer de S3 **sans masque causal** (attention bidirectionnelle complète),
avec embeddings appris de tokens (`V_diff = 24`) et de positions (`max_len = 51`),
projection sinusoïdale du pas `t` (`Linear -> SiLU -> Linear`) et masque de
padding `src_key_padding_mask` (`PAD_ID = 20`).

- **Budget paramètres (T84) :** `839 192` paramètres (`max_len=52`) ou `839 064`
  (`max_len=51`), contre `802 967` pour le `CausalTransformer` S3, soit un écart
  de **+4,50 % à +4,51 %** ($\le 5\,\%$).

### 3. Perte hybride D3PM, reprise et traçabilité (T76)

`peplib/diffusion_train.py` réutilise `peplib/train.py` et
`peplib/tokenizer_diffusion.py` (longueur fixe 51 = 50 résidus + `EOS`, sans
`BOS`). La perte hybride vaut :

$$\mathcal{L} = \mathcal{L}_{\mathrm{NELBO}} + \lambda \cdot \mathcal{L}_{\mathrm{CE}}, \qquad
w_t = T \cdot \frac{\bar{\alpha}_{t-1} - \bar{\alpha}_t}{1 - \bar{\alpha}_t} = \frac{T}{t}$$

Le facteur $T$ dans $w_t$ compense le tirage uniforme $t \sim \mathcal{U}\{1,\dots,T\}$
afin que $\mathcal{L}_{\mathrm{NELBO}}$ (sommé sur les positions masquées et
divisé par le nombre de tokens valides, en nats/token) reste une borne supérieure
de la NLL. `PAD` et `BOS` sont exclus des deux termes. La reprise (`--resume`)
restaure désormais `best_epoch`, `no_improve`, l'état du scheduler et les états
RNG (`cpu_rng_state`, `loader_rng_state`), corrigeant le défaut S3 dans
`peplib/train.py` et `peplib/diffusion_train.py`.

Convention de poids (erratum de la spec S4, ligne 249) : la somme exhaustive sur
tous les pas `t = 1..T` utilise `w_t = 1/t`, tandis que l'estimateur
Monte-Carlo qui tire un seul `t ~ U{1..T}` par séquence utilise
`w_t = T * (ᾱ_{t-1} - ᾱ_t)/(1 - ᾱ_t) = T/t` (facteur `T`, soit 50 à `T = 50`).
Sans ce facteur, l'estimateur serait divisé par `T` : sur le run de contrôle,
`2,953233` deviendrait `0,059065`, sous les plafonds autorégressifs
(`ln 18,6461 = 2,925637`, `ln 15,5527 = 2,744234`, `ln 15,3473 = 2,730940`).
Le test `test_estimateur_mc_absorbant_predicteur_constant`
(`tests/test_diffusion.py`) verrouille cette espérance sur le cas jouet
`V = 24`, `T = 4` (`ce = ln 24 = 3,178054` : exact `3,178054`, estimateur
`T/t` `3,178054`, estimateur `1/t` `0,794513`). La spec
`Docs/Semaine4_peptides_peplib_4etudiants.md:249` doit recevoir cet erratum du
coordinateur pour distinguer les deux conventions.

### 4. Échantillonnage ancestral exact (T78)

`peplib/diffusion_sampling.py` part de `x_T = [MASK] * 51`, interdit `PAD`, `BOS`
et `MASK` (`-inf` sur les logits), tire $\hat{x}_0 \sim \mathrm{softmax}(\text{logits}/\text{temperature})$
avec `temperature = 1.0` par défaut (`peplib/diffusion_sampling.py:125`),
un `torch.Generator` seedé, révèle selon $r_t = (\bar{\alpha}_{t-1} - \bar{\alpha}_t)/(1 - \bar{\alpha}_t)$
($r_1 = 1$), ne re-masque jamais les tokens révélés, et tronque au premier `EOS`
(une séquence sans `EOS` est comptée invalide).

### 5. Résultats locaux CPU (contrôle, reproductibilité, ablation `T`)

Cette machine étant dépourvue de GPU (`cuda: False`), T81 (runs complets
42/43/44, 30 époques) est **bloqué** : il exige un lancement GPU par le
coordinateur (`notebooks/NB04_colab_diffusion.ipynb`,
`scripts/run_diffusion_seeds.py`). Aucune des 3 graines n'est livrée ici ;
seul le run de contrôle CPU graine 42 est mesuré.
Les vérifications locales mesurées sur CPU sont :

- **Run de contrôle CPU (`configs/diffusion_control.yaml`, graine 42, époque 1) :**
  `train_loss = 3,007166`, `train_nelbo = 3,004168`, `nelbo_val_per_token = 2,953233`,
  `nelbo_val = 65,457563`, `elapsed_s = 447,33 s` (`results/week4/control/runs.csv`).
- **Reproduction bit-à-bit CPU (`scripts/verify_cpu_repro.py`, 512 lignes, 2 époques, graine 42) :**
  pertes strictement identiques (`3,568119` et `3,361218` en train ; `3,345225` et
  `3,221035` en `nelbo_val_per_token`) et `max_weight_diff = 0.0` (`results/week4/cpu_repro_check.csv`).
- **Ablation `T` sur validation uniquement (`scripts/run_ablation_T.py`, checkpoint époque 1) :**

| `T` | `nelbo_val` (seq) | `nelbo_val_per_token` | Appels réseau / séq | Temps éval (s) |
|---:|---:|---:|---:|---:|
| 10 | 66,520129 | 3,007223 | 10 | 2,249 |
| 25 | 67,162181 | 3,035626 | 25 | 2,015 |
| 50 | 66,024895 | 2,985126 | 50 | 2,050 |
| 100 | 66,596119 | 3,010072 | 100 | 3,181 |

- **Manifeste et figures :** `results/week4/checkpoints_sha256.csv` vérifié par
  `scripts/verify_week4_runs.py` (3 fichiers du contrôle local), courbes dans
  `results/week4/visuals/nelbo_train_val.png` et `results/week4/visuals/ablation_T.png`.
- **Relance complète 3 graines sur GPU Colab :** exécuter `notebooks/NB04_colab_diffusion.ipynb`
  (ou `python -m scripts.run_diffusion_seeds --config configs/diffusion_masked.yaml --seeds 42 43 44`),
  puis `python -m scripts.verify_week4_runs --runs-csv results/week4/runs.csv --config configs/diffusion_masked.yaml --checkpoints-dir checkpoints/diffusion`.
