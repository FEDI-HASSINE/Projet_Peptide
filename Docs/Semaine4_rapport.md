# Semaine 4 · Données, masquage et provenance

## Données, mémorisation et provenance

### Données validées le 6 décembre 2026

Le train et la validation v02 correspondent au manifeste (38 336 et 2 095 lignes). Le round-trip a réussi sur tout le train. Les vingt identifiants historiques S3 occupent les positions 3 à 22 après PAD/BOS/EOS. La spécification T71 place les vingt symboles aux positions 0 à 19 du vocabulaire S4, puis PAD/BOS/EOS/MASK à 20/21/22/23. Une permutation commune des deux alphabets passerait un simple aller-retour. Le nouveau test fixe donc chaque correspondance indépendamment. Une entrée vide échoue dès l’encodage.

Sur les tenseurs synthétiques, le nouveau calcul donne respectivement **1,956 %, 19,853 %, 49,979 % et 100 %** de positions masquées aux pas 1, 10, 25 et 50. La mise à jour de novembre avait changé le tirage initial des identifiants et donc l’état du générateur avant masquage, sans remplacer le tableau versionné. Les 50 lignes régénérées entrent dans les intervalles prédictifs simultanés. Un lot est un tenseur int64 de forme (B, 51), EOS compris. Le modèle de la PR 29 accepte ce tenseur via `_extract_x0` et possède aussi son propre chargeur. T72 utilise un temps commun par lot. Cette convention ne prescrit pas le tirage des temps dans la perte de Youssef. [Tableau](../results/week4/masking_control.csv) · [Figure synthétique](../results/week4/visuals/1_schedule_masquage.png)

### Comparaison qualité/coût en attente des mesures T79

| Méthode | Réglage | Coût disponible | Validité brute | F à 0,7 et IC Wilson |
|---|---|---|---|---|
| Ancestrale absorbante, PR 29 | T = 50 | 50 étapes par trajectoire, compteur total `n_forward_calls` dans T78 | Non disponible | Non disponible |
| Blocs approximatifs | K = 5, 10, 25, 50 | Compteur par lot testé sur module identité, 3 appels imposés pour chaque K | Non disponible | Non disponible |

Pour chaque future ligne mesurée, consigner méthode, K ou T, graine, taille et nombre de lots, appels observés, demandées, valides et effectif évalué pour F. Le compteur de blocs fournit K et les appels par lot. La taille du lot doit être consignée par l’appelant. Le dictionnaire T78 contient aussi des champs individuels privés. Seuls les compteurs et agrégats entrent dans le rapport. La comparaison statistique à K = T reste ouverte.

### Référence de mémorisation

Au seuil de 0,90, **0 sur 297**, IC de Wilson à 95 % **[0 % ; 1,277 %]**, pour la validation admissible face aux 38 336 références train. Le registre exclut 1 798 des 2 095 lignes de validation, y compris les statuts sans annotation explicite négative. Le script vérifie les splits, les octets du train historique et la correspondance univoque des lignes de validation avant de joindre les scores S2. Le CSV détaillé de `3f40533` couvre le seuil 0,90. Le détail courant de S2 ne contient que le contrôle aléatoire. Les faibles scores préfiltrés du cliché historique ne justifient pas un histogramme exact de tous les maxima. [Référence agrégée](../results/week4/validation_reference.csv)

La PR 28 utilise `best_min`, le maximum sur les candidats du minimum entre identité et couverture de la même paire. La formule d’identité locale brute encore inscrite dans la spécification peut donner une autre valeur sur un fragment court. Fedi doit confirmer la convention avant toute comparaison. La référence décrit le sous-ensemble annoté. Une absence de signalement toxines ne démontre aucune innocuité. Les exports S4 livrés ici contiennent uniquement des agrégats. L’ancienne figure S3 d’exemples individuels reste hors de la présentation S4, faute de correspondance vérifiée entre exemples et registre. Les mesures homologues sur générations S4 restent indisponibles.

### Résultats S3 et limites de comparaison

| Famille | Meilleures PP disponibles, graines 42 / 43 / 44 | Moyenne ± écart-type d’échantillon | Paramètres entraînables | Temps moyen par époque conservée |
|---|---|---|---:|---:|
| LSTM | 15,3270 / 15,3190 / 15,3959 | 15,3473 ± 0,0423 | 930 455 | 6,524 s |
| Transformer | 15,6100 / 15,4480 / 15,6001 | 15,5527 ± 0,0908 | 802 967 | 10,131 s |

Les cinq dernières époques de chacun des six runs survivent dans le CSV. Sur ces fenêtres, la perte train finale est inférieure à l’initiale dans les six cas. La perte validation finale augmente dans cinq cas. Le LSTM présente une PP inférieure sur les trois graines. Le comptage depuis les configurations dont les hashes canoniques correspondent aux runs donne 13,70 % de paramètres en moins au Transformer. Le temps moyen porte uniquement sur les époques conservées, sur Tesla T4. Avec trois graines, des fenêtres tronquées et des budgets différents, ces résultats ne permettent ni d’attribuer l’écart à l’architecture seule ni de conclure à une différence statistiquement significative. [Runs S3](../results/week3/runs.csv)

Sur le split S2 par familles, les PP unigramme, bigramme et trigramme sont 19,4874, 19,2686 et 19,5253. Le seuil positionnel S3 consigné vaut 18,6461. Ces références situent les scores sans établir un plafond théorique. Les mesures S4 de contrôle portent sur une borne en nats/token. [Baselines S2](../results/week2/baseline_ngram_A7.csv) · [Provenance S3](../PROVENANCE.md)

### Protein Language Models

Un PLM apprend les régularités d’un corpus de séquences protéiques par auto-supervision. ESM-2 utilise un Transformer bidirectionnel pour prédire des résidus masqués à partir des positions visibles. ProtT5 adapte l’architecture encodeur-décodeur T5 aux séquences protéiques par débruitage. Le masked language modeling (MLM) et la diffusion absorbante partagent la reconstruction à partir d’un contexte incomplet. La diffusion introduit un temps, un processus de corruption et une pondération de la perte qui dépendent du pas. Le pré-entraînement apprend sur un grand corpus externe avant un éventuel transfert. Les modèles du projet initialisent leurs paramètres pour l’entraînement sur le seul train du projet. Les corpus, unités de tokenisation, contextes accessibles et objectifs diffèrent. Une pseudo-perplexité MLM ne mesure pas la même vraisemblance que la PP causale S3. [Lin et al., Science, 2023](https://doi.org/10.1126/science.ade2574) · [Elnaggar et al., IEEE TPAMI](https://pubmed.ncbi.nlm.nih.gov/34232869/)

### Descripteurs évoqués en réunion

| Propriété | Définition et unité | Limite principale |
|---|---|---|
| Charge nette | Somme des charges fractionnaires des groupes ionisables au pH choisi, en charges élémentaires e | Dépend des pKa et des extrémités |
| pI | pH théorique de charge nette nulle, sans unité | Dépend du modèle de titration |
| GRAVY | Moyenne des indices d’hydropathie de Kyte–Doolittle, échelle relative | Ignore l’ordre des résidus |
| Moment hydrophobe | Norme de la somme vectorielle des hydropathies divisée par la longueur, unités de l’échelle | Angle supposé de 100° pour une hélice idéale |
| Boman | Moyenne de contributions tabulées de transfert, kcal/mol | Échelle et signe conventionnels, affinité expérimentale inconnue |
| Indice aliphatique | Somme pondérée des pourcentages Ala, Val, Ile et Leu, indice sans unité | Proxy de composition dépendant des coefficients |
| Instabilité | Somme pondérée des dipeptides normalisée par la longueur, indice sans unité | Calibration empirique sur protéines |
| Aromaticité | Fraction de Phe, Tyr et Trp, entre 0 et 1 | Ignore leur exposition au solvant |
| Coefficient d’extinction | Absorption molaire estimée à 280 nm, L·mol⁻¹·cm⁻¹ | Dépend notamment de l’état des cystéines |
| Demi-vie estimée | Temps de diminution de moitié, minutes ou heures selon le système | Règle du résidu N-terminal, organisme et conditions déterminants |
| Densité de charge | Charge nette divisée par le nombre de résidus, e/résidu | Dépend du pH et de la longueur |

Les cinq premières fonctions figurent dans `peplib/descriptors.py`, qui calcule aussi la masse moléculaire. Le dépôt conserve la figure historique `results/descriptors_distribution_t21.png`. Aucun tableau S4 de mesures des onze propriétés par famille n’a été identifié. Ces descripteurs restent des proxys. Une mesure d’activité ou de sécurité exige une validation expérimentale qualifiée. [Documentation ProtParam](https://web.expasy.org/protparam/protparam-doc.html)

## Archive de la contribution fusionnée le 30 novembre

Les chiffres et les dépendances ci-dessous décrivent la PR 28 à sa date. Les résultats revérifiés le 6 décembre figurent ci-dessus.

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
Sans ce facteur, l'estimateur serait divisé par `T` : sur le run de contrôle
(époque 1, `2,954652`), il deviendrait `0,059093`, sous les plafonds autorégressifs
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

- **Run de contrôle CPU (`configs/diffusion_control.yaml`, graine 42, 2 époques, commit `f84e372`, arbre propre) :**
  époque 1 : `train_loss = 3,007380`, `train_nelbo = 3,004381`, `nelbo_val_per_token = 2,954652`,
  `nelbo_val = 65,488203`, `elapsed_s = 768,67 s` ; époque 2 : `train_loss = 2,917393`,
  `train_nelbo = 2,914477`, `nelbo_val_per_token = 2,801582`, `nelbo_val = 62,163852`,
  `elapsed_s = 777,93 s` (`results/week4/control/runs.csv`, `git_dirty = False`).
- **Reproduction bit-à-bit CPU (`scripts/verify_cpu_repro.py`, 512 lignes, 2 époques, graine 42) :**
  pertes strictement identiques (`3,568119` et `3,361218` en train ; `3,345225` et
  `3,221035` en `nelbo_val_per_token`) et `max_weight_diff = 0.0` (`results/week4/cpu_repro_check.csv`).
- **Ablation `T` sur validation uniquement (`scripts/run_ablation_T.py`, checkpoint époque 1 `seed_42/epoch_001.pt`, 3 répétitions par `T`, graines 42/43/44) :** modèle fixé, même split de validation.

| `T` | n | `nelbo_val_per_token` (moyenne ± écart-type) | `nelbo_val` (moyenne ± écart-type) | Appels réseau / séq |
|---:|---:|---:|---:|---:|
| 10 | 3 | 2,993570 ± 0,016739 | 66,250754 ± 0,386882 | 10 |
| 25 | 3 | 3,011991 ± 0,021589 | 66,660361 ± 0,465083 | 25 |
| 50 | 3 | 2,996456 ± 0,024869 | 66,281399 ± 0,541949 | 50 |
| 100 | 3 | 2,987782 ± 0,021574 | 66,112510 ± 0,498883 | 100 |

  Source : `results/week4/ablation_T.csv` et `results/week4/ablation_T_summary.csv` (écart-type `ddof = 1`). L'étendue des moyennes (`3,011991 - 2,987782 = 0,024209` nats/token) ne dépasse pas les écarts-types inter-tirages (`0,016739` à `0,024869`) : aucune conclusion sur un effet de `T` n'est tirée. Cette mesure porte sur la borne NELBO à modèle fixé (checkpoint époque 1), pas sur la qualité de génération.
- **Manifeste et figures :** `results/week4/checkpoints_sha256.csv` régénéré par
  `scripts/verify_week4_runs.py` (4 fichiers du contrôle local : `best.pt`, `epoch_001.pt`,
  `epoch_002.pt`, `last.pt`), courbes dans `results/week4/visuals/nelbo_train_val.png`
  et `results/week4/visuals/ablation_T.png`. Les checkpoints restent non distribués
  (`.gitignore`) ; seules leurs empreintes sont publiées. Détails et empreintes :
  `PROVENANCE.md`.
- **Relance complète 3 graines sur GPU Colab :** exécuter `notebooks/NB04_colab_diffusion.ipynb`
  (ou `python -m scripts.run_diffusion_seeds --config configs/diffusion_masked.yaml --seeds 42 43 44`),
  puis `python -m scripts.verify_week4_runs --runs-csv results/week4/runs.csv --config configs/diffusion_masked.yaml --checkpoints-dir checkpoints/diffusion`.
