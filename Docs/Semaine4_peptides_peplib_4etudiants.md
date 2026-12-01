# Semaine 4 — Diffusion discrète masquée : premier modèle non autorégressif (spécification adaptée 4 étudiants)

**Groupe : 4 étudiants (3 développeurs + 1 chef/coordinateur)**
**Encadrement : A. Ben Abdallah, ISIMS**
**Phase C du plan annuel (mois 4), version peptides — tâches T69–T89**

---

## 1. Objectif et livrables

La semaine 3 a produit deux modèles **autorégressifs** (LSTM et Transformer causal) qui prédisent le token suivant, avec une perplexité de validation de 15,35 ± 0,04 (LSTM) et 15,55 ± 0,09 (Transformer), sous le seuil de 18,6461.

La semaine 4 change de famille : un modèle **non autorégressif** qui ne prédit pas « la suite » mais **remplit des trous**. On masque une partie des acides aminés, on demande au réseau de reconstruire l'original, puis on génère en partant d'une séquence entièrement masquée et en démasquant progressivement.

**Résumé en une phrase :** on masque au hasard → le réseau apprend à reconstruire → on génère en démasquant étape par étape → on compare honnêtement à l'autorégressif, à budget égal.

### Qu'est-ce que la diffusion discrète masquée ?

Une séquence `x₀` (résidus + `EOS`) est progressivement dégradée par un processus **forward** : à chaque étape `t`, chaque position est remplacée par le token spécial `[MASK]` avec une probabilité qui augmente avec `t`. À `t = 0`, rien n'est masqué ; à `t = T`, tout est masqué.

Le réseau apprend la tâche inverse : à partir d'une version partiellement masquée `x_t` et de l'indice de temps `t`, il prédit **la séquence d'origine `x₀`** (et non l'étape précédente). La génération part de `x_T` (tout masqué) et applique le processus inverse `T` fois.

### Qu'est-ce qu'un état absorbant ?

Un état est **absorbant** si, une fois atteint, on ne peut plus en sortir. Ici `[MASK]` est absorbant : un token masqué à l'étape `t` reste masqué à `t+1` (il ne redevient jamais un acide aminé par le forward). Cette propriété est ce qui rend le processus inverse simple et vérifiable : on ne fait que **révéler**, jamais re-masquer.

### Qu'est-ce que le NELBO ?

`NELBO` (Negative Evidence Lower BOund) est la perte d'entraînement de la diffusion : une **borne supérieure** de la log-vraisemblance négative. Conséquence pratique et non négociable :

- on ne peut pas la transformer en perplexité ; `exp(NELBO)` n'a pas de sens comparable à la perplexité autorégressive ;
- en revanche `NLL ≤ NELBO` : si le NELBO de la diffusion est **inférieur** à l'entropie croisée de l'autorégressif, alors la diffusion est **au moins aussi bonne** en vraisemblance. L'inverse n'est pas concluant.

### Pourquoi un vocabulaire séparé ?

Le modèle de langue utilise `V = 23` (20 acides aminés + `PAD` + `BOS` + `EOS`). La diffusion a besoin d'un 24ᵉ token, `[MASK]`. On **ne modifie pas** `V = 23` : cela casserait les baselines et les modèles de la semaine 3. On crée `V_diff = 24` dans un module distinct, avec un test de non-régression sur le 23.

### Livrables

- `peplib/diffusion.py` : schedule `α_t`, matrices de transition `Q_t`, forward, posterior, poids `w_t`, NELBO
- `peplib/diffusion_data.py` : `mask_batch(x₀, t)`, tirage de `t`, règles de masquage (`PAD`/`BOS` jamais masqués)
- `peplib/tokenizer_diffusion.py` : `V_diff = 24`, `MASK_ID = 23`, round-trip
- `peplib/models/bidirectional.py` : Transformer bidirectionnel + embedding de temps
- `peplib/diffusion_sampling.py` : échantillonnage ancestral, démasquage par blocs, inpainting
- `peplib/diffusion_train.py` ou extension de `peplib/train.py` : boucle, early stopping, `runs.csv`
- `configs/diffusion_masked.yaml`
- `scripts/train_diffusion.py`, `scripts/generate_diffusion.py`, `scripts/benchmark_diffusion_vs_ar.py`
- `results/week4/` : `runs.csv`, `generation_summary.csv`, `nelbo_by_t.csv`, `inpainting_summary.csv`, `checkpoints_sha256.csv`, figures
- `Docs/Semaine4_rapport.md`, bloc `PROVENANCE.md`, tag Git `v0.4`

**Critère de réussite :** les quatre étudiants relancent la même config et obtiennent **le même NELBO** (tolérance CPU documentée), les mêmes générations à graine égale, et le tableau comparatif AR/diffusion est régénérable depuis les CSV.

---

## 2. Répartition des rôles (4 étudiants)

Chaque fonction et chaque test est relu par un autre étudiant que son auteur. Les rôles répartissent l'écriture, pas la connaissance : chacun doit pouvoir expliquer tout le pipeline.

| Rôle | Responsabilités | Tâches principales |
|------|----------------|--------------------|
| **Yassine Achour — Données** | Vocabulaire de diffusion, chargeur et masquage, démasquage par blocs, mémorisation, provenance | T71, T72, T79, T83, T87 |
| **Youssef Jarraya — Modèles** | Matrices `Q_t` (absorbante et uniforme), Transformer bidirectionnel, perte hybride, entraînement, échantillonnage ancestral, ablation `Q_t` | T73, T75, T76, T78, T81, T89 |
| **Sofiene Ouanes — Évaluation** | Référence ELBO indépendante, vérification de la borne, inpainting, métriques communes, inspection qualitative, lecture de l'ablation `Q_t` | T74, T77, T80, T82, T85, T89 |
| **Moi — Chef / Coordinateur** | Clôture S3, protocole gelé, audit d'équité du budget, test unique, rapport, tag | T69, T70, T84, T86, T87, T88 |

---

## 3. Structure du dépôt et des modules

```
data/splits/                   # INCHANGÉ : train_v02.csv (38 336), val_v02.csv (2 095),
                               # test_v02.csv (2 144) — aucune régénération cette semaine
peplib/tokenizer.py            # INCHANGÉ, V = 23 (test de non-régression obligatoire)
peplib/tokenizer_diffusion.py  # V_diff = 24, MASK_ID = 23, encode/decode round-trip
peplib/diffusion.py            # alpha_t, Q_t (absorbante + uniforme), Q_bar, forward, posterior, NELBO
peplib/diffusion_data.py       # mask_batch, tirage de t, masquage restreint
peplib/models/bidirectional.py # Transformer sans masque causal + embedding de temps
peplib/diffusion_sampling.py   # ancestral, blocs, inpainting
peplib/diffusion_train.py      # boucle d'entraînement, early stopping, runs.csv
peplib/metrics_diffusion.py    # NELBO par token, statistiques de masquage, bornes
configs/diffusion_masked.yaml
scripts/train_diffusion.py
scripts/generate_diffusion.py
scripts/benchmark_diffusion_vs_ar.py
tests/test_tokenizer_diffusion.py
tests/test_diffusion.py
tests/test_diffusion_data.py
tests/test_bidirectional.py
tests/test_diffusion_sampling.py
tests/test_metrics_diffusion.py
results/week4/                 # runs.csv, generation_summary.csv, figures, hashes
```

**Règle de réutilisation.** On ne réécrit pas un second framework : `peplib/train.py` (boucle, early stopping, checkpoints, logging), `peplib/metrics_lm.py` (entropie croisée), `peplib/generate.py` (re-filtrage, rejets), `peplib/filters.py`, `peplib/metrics_proximity.py`, `peplib/traceability.py` sont réutilisés tels quels ou étendus par paramètre. Toute duplication non justifiée est refusée en revue.

### Workflow Git et collaboration

**1.** Chaque personne crée sa branche depuis `main` : `feat/yassine-tokenizer-mask`, `feat/youssef-diffusion-core`, `feat/sofiene-elbo-reference`.
**2.** Chaque personne ouvre une PR vers `main`, relue par un autre étudiant que l'auteur.
**3.** Le coordinateur seul merge, `pytest` vert sur Python 3.11 **et** 3.14.
**4.** Une seule nouveauté à la fois : vocabulaire testé avant chargeur, chargeur testé avant modèle, ELBO jouet validée avant tout run long.

### Roadmap séquentielle des tâches T69–T89

1. **Moi — T69** : clôture S3 (artefacts commités, tag `v0.3`, seuil du rapport corrigé)
   → **Tous — T70** : protocole diffusion vs AR, gelé et signé
   → **Yassine — T71** : `V_diff = 24` + `[MASK]`, non-régression sur `V = 23`
   → **Youssef — T73** : `Q_t` D3PM (absorbante + uniforme), `Q̄_t`, forward, posterior
   → **Sofiene — T74** : référence ELBO indépendante sur cas jouet
   → **Yassine — T72** : chargeur `mask_batch`, règles de masquage
   → **Youssef — T75** : Transformer bidirectionnel + temps
   → **Youssef — T76** : perte hybride `NELBO + λ·CE` + boucle d'entraînement
   → **Sofiene — T77** : vérification `NELBO ≥ NLL` sur jouet
   → **Youssef — T78** : échantillonnage ancestral
   → **Yassine — T79** : démasquage par blocs
   → **Sofiene — T80** : inpainting
   → **Youssef — T81** : 3 graines
   → **Sofiene — T82** : génération et métriques communes
   → **Yassine — T83** : mémorisation et toxines
   → **Moi — T84** : audit d'équité du budget
   → **Sofiene — T85** : inspection qualitative
   → **Moi — T86** : test ouvert une seule fois
   → **Moi + Tous — T87** : rapport, figures, provenance, manifeste
   → **Tous — T88** : relance bit-à-bit, relectures, tag `v0.4`, répétition
   → **Youssef + Sofiene — T89** : ablation `Q_t` uniforme contre absorbante et réglage de `λ` (validation uniquement)

---

## 4. Liste des tâches (T69–T89) avec détails techniques

### A. Clôture de la semaine 3 et socle

**T69 — Clôturer la semaine 3 avant d'ouvrir la diffusion**
Trois vérifications, dans cet ordre :
1. les artefacts produits dans Colab sont **sur `main`** : `results/week3/runs.csv` (30 lignes), `generation_summary.csv`, `checkpoints_sha256.csv`, figures régénérées, section Semaine 3 de `PROVENANCE.md` ;
2. le tag `v0.3` pointe bien sur le commit de clôture, et une relance depuis `data/raw/` redonne les mêmes comptages (38 336 / 2 095 / 2 144) ;
3. le seuil réellement utilisé est écrit partout : **18,6461** (unigramme positionnel). Le seuil 19,49 encore présent dans `RAPPORT_SEMAINE3.md` est corrigé.

**Validation :** `git log` et `git tag` montrent la clôture ; `pytest` vert ; aucun fichier de résultat uniquement présent sur Drive.

**T70 — Protocole « diffusion vs autorégressif », écrit et gelé**
Document court, commité **avant** la première ligne de code de modèle. Il fixe :

| Point | Valeur imposée | Pourquoi |
|-------|----------------|----------|
| Données | `train_v02.csv`, `val_v02.csv`, `test_v02.csv` | mêmes données que S3, aucune régénération |
| Graines | 42, 43, 44 | même protocole que S3 |
| `T` | 50 | comparable à `L + 1 ≈ 51` appels de l'autorégressif |
| Schedule | `α_t = 1 − t/T` (linéaire) | un seul paramètre, coût constant par pas |
| Métriques communes | validité brute, copies exactes, `F_0.7`, propriétés physico-chimiques, mémorisation | identiques à S3, donc comparables |
| Métrique propre | NELBO en nats/token, jamais exponentielle | borne supérieure, pas une perplexité |
| Budget | paramètres, secondes/epoch, appels réseau par séquence | preuve d'équité |
| Critère de succès | NELBO < CE_AR **ou** aucune dégradation des métriques communes | comparaison honnête |
| Test | ouvert une fois, lundi midi, réglages gelés | anti-triche |

**Validation :** protocole relu et signé par un autre étudiant ; toute modification ultérieure est un nouveau commit visible, jamais un ajustement silencieux.

**T71 — Vocabulaire de diffusion `V = 24`**
Nouveau module `peplib/tokenizer_diffusion.py` :
- `MASK_ID = 23`, `V_DIFF = 24` ; ordre des tokens : 20 acides aminés puis `PAD`, `BOS`, `EOS`, `MASK` ;
- `encode`/`decode` aller-retour sur les 38 336 séquences du train ;
- test de non-régression : `len(peplib.tokenizer.VOCAB) == 23` et `decode(encode(s)) == s` avec l'ancien module ;
- `MASK` n'est **jamais** produit par `encode` sur une séquence réelle.

**Validation :** round-trip sur 100 % du train ; deux modules coexistent, aucun import croisé qui contaminerait `V = 23`.

**T72 — Chargeur de diffusion et règles de masquage**
`mask_batch(x0, t, generator)` :
- tire un `t` uniforme sur `{1, …, T}` par batch (ou par séquence, à documenter) ;
- pour chaque position **masquable**, remplace par `MASK_ID` avec probabilité `1 − α_t` ;
- **positions masquables** : les 20 acides aminés et `EOS`. `PAD` et `BOS` ne sont **jamais** masqués et ne participent jamais à la perte ;
- renvoie `x_t`, `mask` (booléen des positions effectivement masquées) et `t`.

**Décision de longueur, à écrire dans le protocole :** la diffusion travaille sur des séquences de longueur fixe `50 résidus + EOS` ; les positions au-delà de la longueur réelle restent `PAD`. À la génération, on part de 50 positions masquées + `EOS` masqué, on tronque au premier `EOS` prédit, et une séquence sans `EOS` est comptée **invalide**. Cette règle doit être identique pour toutes les graines et ne pas changer après le premier run.

**Validation :** fréquence empirique de masquage égale à `1 − α_t` à l'intérieur de l'IC binomial, pour chaque `t` (100 000 tirages) ; aucun `PAD`/`BOS` masqué sur 10 000 batches ; ajouter du padding ne change ni `x_t` ni `mask` sur les positions valides.

### B. Processus forward, modèle et perte

**T73 — Matrices de transition D3PM (absorbante et uniforme), forward, posterior**
`peplib/diffusion.py`, sans réseau de neurones, entièrement testable. Cadre de
référence : Austin et al., *Structured Denoising Diffusion Models in Discrete
State-Spaces* (D3PM), NeurIPS 2021. La diffusion masquée de la première version
de cette spec n'est que le **cas absorbant** de ce cadre.

- `alpha(t) = 1 − t/T`, `alpha(0) = 1`, `alpha(T) = 0` ;
- `Q_t` est une matrice `V_diff × V_diff`, produite par une fonction
  `transition_matrix(kind, alpha_t)` avec **deux variantes** :
  - `absorbing` : `Q_t = α_t I + (1 − α_t) · 1 · e_MASK^T` ;
  - `uniform` : `Q_t = α_t I + (1 − α_t) · (1/V_mask) · 1 · 1^T`, la masse étant
    répartie **uniquement sur les tokens masquables** (les 20 acides aminés et
    `EOS`), jamais sur `PAD` ni `BOS` ;
  - dans les deux cas, les lignes et colonnes `PAD` et `BOS` restent l'identité ;
- `q_sample(x0, t, kind)` : `x_t = x_0 · Q̄_t` avec `Q̄_t = Q_1 ⋯ Q_t`
  (produit cumulé, recalculé et testé, pas seulement `Q_t`) ;
- posterior **matriciel** `q(x_{t−1} | x_t, x_0) ∝ q(x_t | x_{t−1}) · q(x_{t−1} | x_0)`
  pour les positions masquées. Le scalaire `w_t = (α_{t−1} − α_t)/(1 − α_t)` de
  la version précédente n'est valable que pour `absorbing` : il reste exposé
  comme raccourci documenté et testé contre le calcul matriciel ;
- `q(x_t | x_0)` est lu sur `Q̄_t`, pas recalculé à la main dans la perte.

**Justification du schedule linéaire (à écrire dans le rapport) :** le taux de
masquage par pas est constant (`1/T`), l'espérance du nombre de positions encore
visibles décroît linéairement, donc le coût par pas est constant et `α_T = 0`
garantit un départ réellement 100 % masqué. La variante cosinus n'est testée
qu'en ablation, jamais dans la comparaison principale.

**Justification du choix de `Q_t` (à écrire dans le rapport) :** sur des
protéines, la littérature D3PM (Villegas-Morcillo et al., *J. Cheminform.* 18:1,
2025) rapporte que le schedule **absorbant** donne les meilleurs résultats,
devant l'uniforme. La variante gaussienne discrète et le voisinage d'embedding
n'ont pas de sens sur un alphabet non ordonné : elles sont écartées, avec cette
raison écrite, pas oubliées.

**Validation :** toutes les lignes de `Q_t` somment à 1 à `1e-12` pour les deux
variantes ; `Q_t[MASK, MASK] = 1` (absorbant) ; en `uniform`, aucune masse vers
`PAD`/`BOS` ; `Q_t[PAD]` et `Q_t[BOS]` sont des lignes de l'identité ; `Q̄_t`
vérifié par produit explicite pour `t = 1, 2, 3` ; `q_sample` à `t = 0` renvoie
`x0` **inchangé** (test d'égalité stricte).

**T74 — Référence ELBO indépendante sur cas jouet**
Sofiene écrit, **sans lire l'implémentation de Youssef**, le calcul du NELBO d'un cas jouet :
- vocabulaire `V = 3` (`A`, `B`, `MASK`), séquence `x0 = [A, B]`, `T = 2` ;
- distribution du modèle fixée à la main (uniforme, puis biaisée) ;
- calcul explicite des espérances : somme sur `t`, sur les masques possibles, sur les positions.

Le résultat est comparé à `peplib/diffusion.py` à `1e-12`. C'est un **juge indépendant** : deux implémentations qui tombent d'accord sur un cas calculé à la main valent mieux qu'un test qui compare le code à lui-même.

**Validation :** écart `≤ 1e-12` ; le calcul à la main est joint en commentaire dans le test, avec les valeurs intermédiaires.

**T75 — Transformer bidirectionnel avec conditionnement de temps**
`peplib/models/bidirectional.py` :
- même corps que le Transformer de S3 **sans masque causal** ;
- embedding de position appris + projection du temps `t/T` ajoutée aux embeddings de tokens ;
- tête de sortie `V_diff = 24` (le `MASK` peut être prédit mais n'est jamais échantillonné comme token final) ;
- aucun poids pré-entraîné, initialisation par défaut.

**Validation :** test de **bidirectionnalité** (l'inverse du test de causalité de S3) : modifier le token en position `j` doit modifier les logits en position `i < j`. Un test qui vérifierait la causalité ici serait le signe d'un masque oublié ou mal retiré. Test complémentaire : les logits changent quand `t` change (l'embedding de temps est actif).

**T76 — Perte hybride D3PM et boucle d'entraînement**
Perte sur un batch, exactement celle de D3PM (Austin et al. 2021) :

```
L = L_NELBO + λ · L_CE
L_NELBO = moyenne sur les séquences de [ w_t · Σ_{i ∈ masqués} −log p_θ(x0_i | x_t) ]
L_CE    = moyenne sur les séquences de [ Σ_{i ∈ positions valides} −log p_θ(x0_i | x_t) ]
```

- `w_t = 1/t` avec le schedule linéaire (cas particulier de la formule générale) ;
- le terme `L_CE` porte sur **toutes les positions valides** (résidus + `EOS`),
  pas seulement les masquées : c'est la définition du papier. Le restreindre aux
  positions masquées est une variante, à traiter en ablation si elle est testée ;
- `λ` est un hyperparamètre **réglé sur validation uniquement**, consigné dans
  `runs.csv` et dans la config. Valeur de départ : `λ = 0,001` (celle du papier
  pour le texte), puis recherche grossière sur `{0 ; 0,001 ; 0,01}` **avant** le
  gel de dimanche soir ;
- `λ = 0` doit reproduire exactement le NELBO pur : c'est un test ;
- `PAD` et `BOS` exclus des deux termes par `ignore_index` ;
- gradient clipping à 1,0 ; early stopping sur le **NELBO de validation**,
  patience 5 ; meilleur checkpoint restauré ;
- `runs.csv` étendu : `T`, `transition`, `lambda_ce`, `schedule`, `nelbo_val`,
  `nelbo_val_per_token`, `n_params`, `elapsed_s`, `git_commit`, `config_sha256` ;
- correction du défaut connu de S3 : `best_epoch` n'était pas restauré en reprise
  (il restait à 0 dans les logs).

**Validation :** `λ = 0` redonne le NELBO à `1e-12` près ; `λ > 0` fait baisser la
CE d'entraînement sans faire exploser le NELBO ; sur-apprentissage d'un
mini-batch (NELBO → proche de 0) ; invariance au padding ; deux runs CPU
identiques donnent les mêmes pertes ; reprise d'un run interrompu redonne la même
trajectoire.

### C. Échantillonnage

**T78 — Échantillonnage ancestral exact**
```
x_T = MASK sur toutes les positions masquables
pour t = T … 1 :
    p = modèle(x_t, t)
    pour chaque position encore masquée i :
        révéler x̂0_i ~ p(· | x_t) avec probabilité r_t = (α_{t−1} − α_t) / (1 − α_t)
        sinon laisser MASK
```
À `t = 1`, `r_1 = 1` : tout est révélé, aucune position ne reste masquée en sortie. Une position révélée n'est **jamais** re-masquée (état absorbant).

**Validation :** aucune séquence en sortie ne contient `MASK` ; `PAD`/`BOS` jamais tirés ; même graine ⇒ CSV identique octet pour octet ; à `T = 1` le modèle dégénère en prédiction en une passe (comportement documenté, pas un bug).

**T79 — Démasquage par blocs**
Variante de calcul réduit : au lieu de `T` passes, on révèle en `K` vagues (par exemple `K ∈ {5, 10, 25, 50}`), en révélant à chaque vague la fraction correspondante des positions encore masquées.

**Point critique :** le démasquage par blocs **n'est pas** l'échantillonnage exact ; c'est une approximation. Elle est donc évaluée **à part**, avec le même protocole, et jamais mélangée avec les résultats de T78 dans le tableau principal. On rapporte la qualité en fonction de `K` **et** le coût (nombre de passes).

**Validation :** à `K = T`, les deux implémentations donnent des statistiques compatibles ; le nombre de passes réellement effectuées est consigné.

**T80 — Inpainting d'un motif fixé**
On fige un motif (par exemple les 4 premiers résidus, ou un motif `RXXR` à positions imposées), on masque le reste, et on génère. Mesures :
- **taux de conservation du motif** : doit être **100 %** (toute violation est un bug, pas une statistique) ;
- qualité du reste : validité, `F_0.7` contre le train, propriétés physico-chimiques ;
- comparaison à la même expérience avec l'autorégressif (préfixe imposé), à budget consigné.

**Validation :** conservation stricte sur 200 générations ; le motif ne transite jamais par le réseau en tant que `MASK`.

### D. Entraînement complet et évaluation

**T81 — Trois graines, configs versionnées**
`configs/diffusion_masked.yaml` (clés validées par `peplib/config.py`) et trois runs 42/43/44. Le fichier de config est copié dans le dossier du run ; toute clé inconnue provoque une erreur.

**Validation :** 3 runs complets, `runs.csv` avec toutes les colonnes, checkpoints et hashes, moyennes ± écart-type (`ddof = 1`).

**T82 — Génération et métriques communes**
1000 séquences par run, réglages d'échantillonnage gelés, puis exactement les métriques de S3 :
- validité brute (via `peplib/filters.py`, causes de rejet détaillées) ;
- copies exactes et préfixes ;
- proximité `F_0.7` sur le sous-échantillon documenté de 200 séquences, avec IC 95 % de Wilson ;
- propriétés : charge, pI, GRAVY, moment hydrophobe, indice de Boman.

**Validation :** `generation_summary.csv` régénérable ; les colonnes sont identiques à S3, ce qui rend le tableau comparatif mécanique.

**T83 — Contrôle de mémorisation et biosécurité**
Plus proche voisin par **alignement local** (mois 2, `peplib/align.py`) contre le train : identité maximale par séquence générée, distribution, part `≥ 0,90`. Référence obligatoire : validation contre train (doit rester `< 0,90`). Drapeau toxines appliqué à chaque génération.

**Validation :** une copie exacte donne une identité de 1,0 ; aucune séquence `toxin_flag` dans les CSV exportés, les figures et les exemples.

**T84 — Audit d'équité du budget**
Tableau signé par le coordinateur : paramètres, secondes par epoch, temps total, nombre d'appels réseau par séquence générée (`T` pour la diffusion, `L + 1` pour l'autorégressif), mémoire. Si un écart dépasse 5 % sur les paramètres, il est justifié par écrit **avant** la comparaison.

**Validation :** le tableau est reproduit dans le rapport, avec la phrase qui dit lequel des deux modèles est avantagé.

**T85 — Inspection qualitative et modes d'échec**
20 séquences par famille, hors toxines. On note : répétitions, effondrement de composition (richesse en Leu/Lys), séquences sans `EOS`, motifs absurdes. Ces notes vont dans le rapport, **y compris quand elles sont défavorables à la diffusion**.

### E. Comparaison, test et clôture

**T86 — Test ouvert une seule fois**
`scripts/eval_test.py` refuse une deuxième exécution et un hash de test différent de `test_frozen_sha256`. Les deux familles sont évaluées avec les réglages gelés dimanche soir, dans le même commit. Résultat écrit dans `TEST_LOCK_S4.json` (date, commit, hash, résultats, version de config).

**T87 — Rapport, figures, provenance, manifeste**
- `Docs/Semaine4_rapport.md` : objectif, méthode, formules, résultats, comparaison AR/diffusion, limites, échecs ;
- figures régénérées **depuis les CSV** par script, jamais retouchées à la main ;
- `PROVENANCE.md` : bloc « Diffusion masquée » (config, `T`, schedule, hashes des checkpoints, commit, date, statut de redistribution) ;
- `checkpoints_sha256.csv`.

**T88 — Reproductibilité et tag**
Relance bit-à-bit CPU d'une config courte, relectures croisées de toutes les PR, tag `v0.4` poussé, répétition de la réunion.

### F. Ablations D3PM (ajoutées le 1er décembre 2026)

**T89 — Ablation `Q_t` uniforme contre absorbante, et réglage de `λ`**
Décision de la réunion du 1er décembre : D3PM est le cadre de référence, donc le
choix de `Q_t` et le poids de la perte auxiliaire deviennent des résultats à
mesurer, pas des détails d'implémentation.

- **Qui :** Youssef (implémentation et runs), Sofiene (lecture des métriques).
- **Quoi :**
  1. entraîner la même architecture avec `transition = absorbing` puis
     `transition = uniform`, à graine, `T`, budget et nombre d'époques égaux ;
  2. faire une recherche grossière de `λ ∈ {0 ; 0,001 ; 0,01}` avec la variante
     absorbante ;
  3. comparer sur **validation uniquement** : NELBO par token, validité brute,
     copies exactes, `F_0.7` (200 séquences, Wilson), mémorisation.
- **Livrable :** `results/week4/ablation_qt.csv` (une ligne par variante et par
  graine) + une figure `8_ablation_qt.png`.
- **Règle :** la variante retenue est choisie **avant** le gel de dimanche soir
  et ne bouge plus. Le choix par défaut, si l'ablation est ambiguë, est
  `absorbing` — la littérature protéines le donne gagnant.
- **Coût :** 4 runs courts (2 variantes × 2 graines) + 3 runs de réglage `λ`,
  soit environ une demi-journée de GPU Colab.
- **Validation :** chaque ligne de `ablation_qt.csv` porte `transition`,
  `lambda_ce`, `seed`, `nelbo_val_per_token`, `n_params`, `elapsed_s`,
  `git_commit` ; la figure est régénérée depuis le CSV.

**Pourquoi cette tâche n'existait pas avant :** la spec initiale ne décrivait que
le cas absorbant, qui était alors une hypothèse de départ et non un choix à
justifier. Avec D3PM comme cadre, `Q_t` devient un paramètre du modèle : il doit
donc être mesuré et tracé.

---

## 5. Formules à implémenter

| Quantité | Définition exacte |
|----------|-------------------|
| Schedule linéaire | `α_t = 1 − t/T`, `t ∈ {0, …, T}`, `α_0 = 1`, `α_T = 0` |
| Masquage forward | `q(x_t^i = MASK \| x_0^i) = 1 − α_t` ; `q(x_t^i = x_0^i \| x_0^i) = α_t` |
| Matrice de transition | `Q_t = α_t I + (1 − α_t) 1 e_MASK^T` ; lignes `PAD` et `BOS` = identité |
| État absorbant | `Q_t[MASK, MASK] = 1` ; un token masqué reste masqué |
| Posterior (révélation) | `q(x_{t−1} = x_0 \| x_t = MASK) = (α_{t−1} − α_t) / (1 − α_t)` ; `q(MASK \| MASK) = (1 − α_{t−1}) / (1 − α_t)` |
| Poids ELBO | `w_t = (α_{t−1} − α_t) / (1 − α_t)` ; avec le schedule linéaire, `w_t = 1/t` |
| NELBO | `L = E_{t∼U{1..T}} E_{q(x_t \| x_0)} [ w_t · Σ_{i ∈ masqués} −log p_θ(x_0^i \| x_t) ]` |
| NELBO par token | `L_tok = L_tot / N_tokens_valides` (résidus + `EOS`), en nats/token |
| Borne de comparaison | `NLL ≤ NELBO` ; si `NELBO_diff < CE_AR` alors la diffusion est au moins aussi bonne |
| Règle de révélation | `r_t = (α_{t−1} − α_t) / (1 − α_t)` ; `r_1 = 1` |
| Sortie d'échantillonnage | aucune position `MASK`, aucun `PAD`/`BOS` tiré, troncature au premier `EOS` |
| Coût de génération | diffusion : `T` passes ; autorégressif : `L + 1` passes |
| Complexité par passe | `O(B · L² · d)` (attention bidirectionnelle) |
| Taux de conservation du motif | `nb positions du motif inchangées / nb positions du motif` = 1 par construction |
| Identité (mémorisation) | `1 − d_Lev(a, b) / max(\|a\|, \|b\|)` sur le meilleur alignement local |
| IC 95 % (proportion) | intervalle de Wilson, `n = 200`, jamais l'intervalle normal sans justification |
| Moyenne ± écart-type | écart-type d'échantillon, `ddof = 1`, sur 3 graines |

---

## 6. Tests obligatoires

| Test | Résultat attendu |
|------|------------------|
| Non-régression vocabulaire | `len(VOCAB) == 23` inchangé ; `V_DIFF == 24` ; round-trip des deux |
| Matrice `Q_t` | lignes somment à 1 à `1e-12` ; valeurs dans `[0, 1]` ; `Q_t[PAD]` et `Q_t[BOS]` = identité |
| `Q_t` uniforme (T89) | lignes somment à 1 ; aucune masse vers `PAD`/`BOS` ; `Q̄_t` = produit explicite pour `t = 1, 2, 3` |
| Perte hybride | `λ = 0` redonne le NELBO à `1e-12` ; `λ > 0` fait baisser la CE sans faire diverger le NELBO |
| État absorbant | `Q_t[MASK, MASK] = 1` ; sur 10 000 tirages, aucun token masqué ne redevient un acide aminé par le forward |
| `t = 0` | `q_sample(x0, 0) == x0` exactement ; contribution du pas `t = 0` au NELBO nulle |
| Fréquences de masquage | `P(masqué) = 1 − α_t` pour chaque `t`, à l'intérieur de l'IC binomial (100 000 tirages) |
| Positions protégées | `PAD` et `BOS` jamais masqués sur 10 000 batches ; `EOS` masquable |
| ELBO jouet | implémentation et calcul manuel indépendant coïncident à `1e-12` (V=3, L=2, T=2) |
| Borne | `NELBO ≥ NLL` sur un jouet à NLL calculable exactement |
| Poids `w_t` | `w_t = 1/t` vérifié pour tout `t`, y compris `t = 1` (`w_1 = 1`) |
| Perte et padding | ajouter du padding ne change pas la perte ; `PAD`/`BOS` jamais dans la somme |
| Bidirectionnalité | modifier le token en `j` change les logits en `i < j` |
| Conditionnement de temps | les logits changent quand `t` change, à entrée identique |
| Sur-apprentissage | NELBO d'un mini-batch → proche de 0 en quelques centaines de pas |
| Entraînement bit-à-bit | 2 runs CPU, même config et graine ⇒ pertes identiques |
| Reprise | run interrompu puis repris ⇒ même trajectoire, `best_epoch` correctement restauré |
| Échantillonnage | aucune `MASK` en sortie ; `PAD`/`BOS` jamais tirés ; même graine ⇒ CSV identique octet pour octet |
| Blocs | `K = T` reproduit les statistiques de l'ancestral ; nombre de passes consigné |
| Inpainting | motif conservé à 100 % sur 200 générations ; violation ⇒ échec du test |
| Longueur | séquence sans `EOS` comptée invalide ; troncature au premier `EOS` |
| Mémorisation | copie exacte ⇒ 1,0 ; val vs train `< 0,90` |
| Biosécurité | aucune séquence `toxin_flag` dans les exports, figures et exemples |
| Test verrouillé | `train` refuse `test_v02.csv` ; `eval_test` refuse une 2ᵉ exécution et un hash différent |
| Manifeste | régénération ⇒ hashes identiques ; hash différent ⇒ échec sans bump de version |

---

## 7. Pièges à éviter

- **Ajouter `[MASK]` au vocabulaire 23.** Casse immédiatement les baselines et les modèles S3. `V_diff = 24` est un module séparé, avec test de non-régression.
- **Prédire `x_{t−1}` au lieu de `x_0`.** C'est une autre paramétrisation, plus bruitée et plus difficile à tester. On garde **une seule** paramétrisation (`x_0`) et on ne mélange pas les deux dans le code.
- **Oublier le poids `w_t`.** Sans lui, la perte n'est plus un ELBO : les pas peu bruités dominent et la comparaison avec l'autorégressif devient invalide. C'est l'erreur n° 1 de la semaine.
- **Traiter `exp(NELBO)` comme une perplexité.** Interdit. `NELBO` est une borne supérieure, pas une vraisemblance ; seul l'encadrement `NLL ≤ NELBO` est utilisable, et dans un seul sens.
- **Masquer `PAD` ou `BOS`.** Le modèle apprend à prédire du padding et la perte devient artificiellement bonne. Le test d'invariance au padding est obligatoire.
- **Longueur de génération non définie.** Sans règle explicite (`EOS` masquable, `PAD` figé, troncature au premier `EOS`), la comparaison avec l'autorégressif est fausse et non reproductible.
- **Re-masquer pendant l'échantillonnage.** Le processus n'est plus absorbant ; l'implémentation devient un autre algorithme, non testé dans la littérature.
- **Présenter `t = 0` comme une preuve de qualité.** À `t = 0` il n'y a rien à reconstruire : ce test valide le **processus**, pas le modèle. Le dire explicitement dans le rapport.
- **Démasquage en une seule vague.** Qualité effondrée ; si `K` est réduit, c'est une approximation assumée, évaluée à part, avec son coût.
- **Changer `T` après avoir vu les résultats.** `T` est fixé dans le protocole (T70). Toute ablation est faite **sur validation**, avant le gel, et présentée comme telle.
- **Budget inégal sans le dire.** `T` passes contre `L + 1` passes, ce n'est pas la même chose : le tableau T84 existe pour ça.
- **Comparer à une seule graine.** Un écart inférieur à l'écart-type de 3 graines n'est pas un résultat.
- **Mémorisation prise pour du succès.** Une diffusion qui recopie le train a un beau NELBO : T83 est obligatoire, pas optionnel.
- **Réutiliser un checkpoint autorégressif.** Les embeddings n'ont pas la même taille (`23` contre `24`) : initialisation from scratch, aucun transfert.
- **Notebook contre module.** La logique vit dans `peplib` et ses tests ; le notebook ne fait qu'appeler. Aucune formule dans une cellule.
- **Réglage sur le test.** Y compris indirectement (choisir `K` ou `T` « qui marche mieux sur test »). Tout sur validation ; test ouvert une fois (T86).
- **Reproductibilité GPU.** Les noyaux d'attention et certains reduce ne sont pas déterministes : la preuve bit-à-bit se fait sur CPU, avec une tolérance documentée en GPU.
- **Oublier le drapeau toxines.** Un générateur entraîné sur des AMP peut produire des séquences proches de toxines : filtre appliqué à chaque génération, sans exception.
- **Chiffres inventés ou figures retouchées.** Toute valeur vient d'un CSV ; toute figure est régénérée par script depuis les résultats.
- **UTF-8.** Fichiers sans BOM, sans mojibake ; vérifier chaque écriture comme en S1–S3.

---

## 8. Biosécurité, provenance et licences

- Les séquences générées **ne sont pas distribuées**. `data/generated/` reste local ou sur le Drive du projet ; toute diffusion hors du groupe exige une décision écrite du coordinateur et de l'encadrant, consignée dans `PROVENANCE.md`.
- Le drapeau toxines de S3 est appliqué à **chaque** génération, y compris les exemples d'inpainting. Une séquence signalée ne figure ni dans une figure, ni dans un exemple, ni dans un export.
- **Aucune affirmation d'activité biologique.** Charge, pI, GRAVY, moment hydrophobe et indice de Boman sont des **proxys physico-chimiques**. Une séquence générée n'est pas un antimicrobien : c'est une hypothèse à tester en laboratoire qualifié. Cette limite est écrite dans le rapport, pas en note de bas de page.
- **Licences.** Le corpus d'entraînement reste soumis aux décisions de la semaine 2 (APD3, AMPChallenge, 13 bases amont). Un modèle entraîné sur un corpus à redistribution restreinte n'est pas automatiquement redistribuable : les checkpoints restent hors du dépôt, seuls leurs hashes sont versionnés.
- **Provenance.** Chaque run consigne : commit Git, hash de config, `T`, schedule, graine, version de PyTorch, device, date UTC, hashes des checkpoints. Un résultat sans ces champs n'entre pas dans le rapport.
- **Modèles pré-entraînés, GNN, prédicteurs de structure, BLAST/MMseqs2/cd-hit** restent interdits (AGENTS.md). La diffusion est écrite intégralement, sans bibliothèque générative.

---

## 9. Critères de réussite de la semaine

1. `V = 23` intact, `V_diff = 24` testé, aucun import croisé.
2. Les lignes de `Q_t` somment à 1 pour les deux variantes, `MASK` est absorbant, et `Q̄_t` est vérifié par produit explicite, prouvés par test.
3. Le NELBO jouet est validé par **deux implémentations indépendantes** à `1e-12`.
4. `t = 0` renvoie la séquence inchangée, et le rapport dit que cela ne prouve rien sur la qualité.
5. Trois graines entraînées, NELBO de validation et courbes disponibles.
6. Génération sans `MASK`, longueur définie, traçabilité complète.
7. Tableau AR vs diffusion avec métriques communes, paramètres, temps et appels réseau.
8. Taux de mémorisation rapporté, avec la référence validation/train.
9. Test ouvert une seule fois, hash vérifié, réglages gelés.
10. Tag `v0.4` poussé, relance reproductible, rapport écrit y compris avec les résultats défavorables.

---

## 10. Ce que le chef doit présenter à M. Abdallah

### Visuels à présenter

1. **`1_schedule_masquage.png`** : `α_t` et taux de masquage théorique, superposés aux fréquences empiriques mesurées.
2. **`2_reconstruction_par_t.png`** : grille `x_t` / `x̂_0` pour `t ∈ {0, 10, 25, 40, 50}` — montre ce que le modèle sait reconstruire selon le bruit.
3. **`3_nelbo_par_t.png`** : contribution au NELBO par pas de temps (le poids `1/t` doit être visible).
4. **`4_echantillonnage_blocs.png`** : validité et `F_0.7` en fonction du nombre de vagues `K`, avec le coût en passes.
5. **`5_inpainting.png`** : motif conservé et complétion, avec le taux de conservation affiché.
6. **`6_benchmark_ar_vs_diffusion.png`** : validité, copies exactes, `F_0.7`, propriétés, paramètres, temps — un seul tableau lisible.
7. **`7_memorisation.png`** : distribution de l'identité maximale au train, diffusion contre autorégressif, avec la référence validation/train.

### Documents à présenter

- Protocole gelé (T70) et décision de longueur.
- `TEST_LOCK_S4.json`.
- Tableau d'équité du budget (T84).
- Rapport avec la section « ce qui n'a pas marché ».

### Preuve de reproductibilité à montrer

Relance d'une config courte sur CPU : mêmes pertes, mêmes hashes de checkpoints, même CSV de génération à graine égale.

---

## 11. Commandes de démarrage rapide (interface cible)

```powershell
# 1. Environnement (déjà créé en S1–S3)
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Tests (suite complète, deux interpréteurs)
pytest -q

# 3. Non-régression du vocabulaire avant tout
python -m peplib.tokenizer_diffusion --self-test

# 4. Contrôle du processus (aucun réseau de neurones)
python -m peplib.diffusion --self-test

# 5. Entraînement, une graine
python -m scripts.train_diffusion --config configs/diffusion_masked.yaml --seed 42

# 6. Génération et évaluation sur validation
python -m scripts.generate_diffusion --config configs/diffusion_masked.yaml --seed 42 --n 1000
python -m scripts.benchmark_diffusion_vs_ar --runs results/week4/runs.csv

# 7. Test final — UNE SEULE FOIS, par le coordinateur
python -m scripts.eval_test --lock results/week4/TEST_LOCK_S4.json
```

---

## 12. Gabarits

### `configs/diffusion_masked.yaml`

```yaml
# Diffusion discrète D3PM, variante masquée (absorbante) — points de départ, à justifier
model: diffusion_masked
vocab: 24                # 20 AA + PAD + BOS + EOS + MASK (V = 23 reste intact)
T: 50                    # fixé par le protocole T70, ne pas modifier après le premier run
schedule: linear         # alpha_t = 1 - t/T
transition: absorbing    # absorbing | uniform  (l'ablation T89 utilise une copie avec uniform)
lambda_ce: 0.001         # poids de la perte auxiliaire, réglé sur validation (T89)
embed_dim: 128
n_heads: 4
n_layers: 4
ffn_dim: 256
dropout: 0.1
max_len: 51              # 50 résidus + EOS
batch_size: 128
lr: 0.001
weight_decay: 0.01
epochs: 40
patience: 5
grad_clip: 1.0
seed: 42
loss: nelbo_plus_ce      # NELBO + lambda_ce * CE(x0)
mask_pad: false
mask_bos: false
mask_eos: true
```

### `results/week4/runs.csv` (colonnes minimales)

`run_id, model, seed, epoch, nelbo_val, nelbo_val_per_token, train_loss, elapsed_s, T, schedule, n_params, batch_size, lr, git_commit, config_sha256, device, utc_time`

### Bloc `PROVENANCE.md` — Diffusion masquée

```
## Semaine 4 — Diffusion discrète masquée (v0.4)

Source des données : data/splits/{train,val,test}_v02.csv (inchangés depuis S2)
Commit : <sha>
Date (UTC) : <date>
Config : configs/diffusion_masked.yaml — sha256 <hash>
T : 50 | schedule : lineaire (alpha_t = 1 - t/T)
Seeds : 42, 43, 44
Parametres : <n> par run
Checkpoints : results/week4/checkpoints_sha256.csv (<n> fichiers)
Materiel : <device> | PyTorch <version> | Python <version>
Redistribution : checkpoints non distribues ; sequences generees non distribuees
Limite : proxys physico-chimiques, aucune mesure d'activite
```

---

## 13. Passerelle vers la suite (hors périmètre S4)

Le mois 5 généralise ce qui aura été construit ici. Deux décisions de cette semaine préparent ce passage :

- **`Q_t` est écrite comme une matrice** et non comme une probabilité codée en dur. Les variantes `absorbing` et `uniform` sont déjà implémentées et comparées en S4 (T89) ; le mois 5 ajoutera la variante **guidée par BLOSUM**, sans réécrire le processus.
- **Le posterior et le poids `w_t` sont génériques**, dérivés de `α_t`. Le mois 5 introduira le posterior `q(x_{t−1} | x_t, x_0)` complet pour une corruption catégorielle, et la borne variationnelle correspondante.

Le mois 5 ajoutera également Sinkhorn/IPFP discret (potentiels, marges prescrites, domaine logarithmique) et l'étude de convergence. Rien de cela n'est ouvert cette semaine.

**Non couvert en S4, à ne pas laisser croire dans le rapport :** génération conditionnelle, optimisation Pareto, contraintes structurales (interdites par AGENTS.md), comparaison à quatre familles (mois 8), validation biologique (mois 11).
