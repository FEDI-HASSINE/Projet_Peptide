# Protocole T70 — Diffusion discrète (D3PM) contre autorégressif (Semaine 4)

**Statut :** à signer. Ce document est gelé **avant** la première ligne de code
de modèle de diffusion et avant tout entraînement. Toute modification
ultérieure est un nouveau commit visible, relu par un autre étudiant — jamais
un ajustement silencieux.

**Portée :** fixe les règles de la comparaison unique de la Semaine 4 entre les
deux familles de modèles. Il ne décrit pas l'implémentation (voir
`Docs/Semaine4_peptides_peplib_4etudiants.md`, T69–T89).

**Version 2 (1er décembre 2026) :** la diffusion est traitée dans le cadre
**D3PM** (Austin et al., NeurIPS 2021). La version 1 ne décrivait que le cas
absorbant ; elle reste lisible dans l'historique Git. Les changements sont
consignés dans le journal des versions, en fin de document.

---

## 1. Données

| Élément | Valeur gelée |
|---|---|
| Splits | `data/splits/train_v02.csv`, `val_v02.csv`, `test_v02.csv` (version v0.2, verrouillés) |
| Effectifs | train 38 336 · val 2 095 · test 2 144 |
| SHA-256 | train `f9016bc0…9e736` · val `f0a17569…bb3a5` · test `b3c82a07…62cc5` (voir `splits_manifest.json`) |
| Régénération | **aucune** : les splits de la Semaine 2 sont réutilisés tels quels |
| Accès au test | interdit jusqu'au test unique (section 8) |

Aucune séquence du split test n'est lue, ni par l'entraînement, ni par la
sélection de modèle, ni par un réglage d'hyperparamètre.

## 2. Modèles comparés

| Famille | Modèle | Vocabulaire | Initialisation |
|---|---|---|---|
| Autorégressif (référence S3) | LSTM causal, Transformer causal | `V = 23` | from scratch, graine 42/43/44 |
| Diffusion discrète (S4, D3PM) | Transformer bidirectionnel, conditionné par `t` | `V_diff = 24` (`MASK = 23`) | from scratch, aucun poids repris de S3 |

Le vocabulaire de diffusion est un module séparé (`peplib/tokenizer_diffusion.py`) ;
`len(peplib.tokenizer.VOCAB) == 23` reste un test de non-régression.

## 3. Décisions gelées

| Point | Valeur | Justification |
|---|---|---|
| Graines d'entraînement | **42, 43, 44** | identique à S3, donc comparable |
| Graine d'échantillonnage | une par run, consignée dans le CSV | reproductibilité |
| Pas de diffusion `T` | **50** | coût comparable à `L + 1 ≈ 51` appels de l'autorégressif |
| Schedule | `alpha_t = 1 − t/T`, linéaire | un seul paramètre, coût constant par pas, `alpha_T = 0` |
| Longueur de travail | **50 résidus + `EOS`**, positions restantes en `PAD` | longueur maximale du corpus, règle unique pour toutes les graines |
| Positions masquables | 20 acides aminés + `EOS` | `PAD` et `BOS` ne sont jamais masqués ni dans la perte |
| Paramétrisation | prédire `x_0`, jamais `x_{t−1}` | une seule paramétrisation, testable |
| Transition `Q_t` | **absorbante** (masquage) pour la comparaison principale ; `uniform` en ablation (T89) | le choix de `Q_t` est un paramètre du modèle D3PM ; sur protéines, l'absorbant est rapporté le plus efficace (Villegas-Morcillo et al. 2025) |
| Perte | `NELBO + λ·CE(x_0)`, `λ = 0,001` comme point de départ | perte hybride de D3PM ; `λ` est réglé **sur validation**, avant le gel, jamais sur le test |
| Démasquage | une position à la fois (`K = T`) pour la comparaison principale | aucune approximation cachée ; `K < T` seulement en ablation |

**Règle de génération (gelée) :** on part de 50 positions masquées et d'un
`EOS` masqué ; on démasque `T` fois ; on tronque au premier `EOS` prédit ; une
séquence sans `EOS` est comptée **invalide**. Aucune position `MASK` ne peut
subsister en sortie.

## 4. Budget (preuve d'équité, T84)

| Indicateur | Mesure |
|---|---|
| Paramètres | écart maximal **5 %** entre les deux familles ; au-delà, justifié par écrit |
| Appels réseau par séquence générée | diffusion `T = 50` ; autorégressif `L + 1` (longueur réelle + `BOS`/`EOS`) |
| Secondes par époque | consignées dans `runs.csv` pour chaque run |
| Budget d'entraînement | même nombre d'époques maximales et même patience d'early stopping |

Le compteur d'appels est un compteur réel (`peplib/block_budget.py`), pas une
estimation théorique. Le tableau de budget est publié avec les résultats.

## 5. Métriques communes (identiques à S3)

- Taux de validité **brut** : séquences valides / tentatives, rejets par cause.
- Copies exactes du train, copies en préfixe.
- Unicité des séquences générées.
- Proximité Smith-Waterman au train : `F_0.5`, `F_0.7`, `F_0.9`, sur un
  sous-échantillon documenté de **200 séquences**, avec **intervalle de Wilson
  à 95 %**.
- Propriétés physico-chimiques moyennes : charge nette à pH 7, pI, GRAVY,
  moment hydrophobe, indice de Boman — **proxys, pas des mesures d'activité**.
- Mémorisation : identité `1 − d_Lev/max(|a|,|b|)` sur le meilleur alignement
  local contre le train ; une copie exacte vaut 1,0.

## 6. Métrique propre à la diffusion

- **NELBO en nats par token valide** (résidus + `EOS`), moyenne sur le split de
  validation, `ddof = 1` sur 3 graines.
- `NELBO` n'est **jamais** exponentielle : ce n'est pas une perplexité, c'est
  une borne supérieure. Seul l'encadrement `NLL <= NELBO` est utilisable.
- Comparaison autorisée : `NELBO_diffusion` contre l'entropie croisée par token
  de l'autorégressif sur le même split de validation.

## 7. Critère de succès (fixé à l'avance)

La diffusion est déclarée **au moins aussi bonne** si l'une des deux conditions
est vraie sur validation, à budget égal :

1. `NELBO_diffusion < CE_autorégressif` (nats/token) ; **ou**
2. aucune dégradation des métriques communes au-delà de l'écart-type des
   3 graines, et mémorisation (`F_0.9`) non supérieure à celle de S3.

Un écart inférieur à l'écart-type inter-graines n'est **pas** un résultat. Les
échecs sont rapportés, pas seulement le meilleur chiffre.

## 8. Test unique (T86)

- Ouvert **une seule fois**, lundi midi, par le coordinateur, sur `test_v02.csv`.
- Réglages, `T`, `K` et critères gelés la veille au soir, commit signé.
- Toute exécution ultérieure sur le test est refusée par le code (`eval_test`).
- Aucun choix de modèle, d'hyperparamètre ou de variante n'est fait après
  l'ouverture du test, directement ou indirectement.

## 9. Ce qui reste modifiable (et comment)

- Ablations (`K < T`, schedule cosinus, taille du Transformer) : **sur
  validation uniquement**, avant le gel, présentées comme des ablations.
- Correction d'un bug : commit séparé, message explicite, résultats antérieurs
  marqués comme invalides s'ils sont affectés.
- Toute modification de ce protocole : nouveau commit, relecture par un autre
  étudiant, mention dans le rapport final.

## 10. Limites déclarées

Sans prédicteur de structure, les contraintes structurales restent des
**proxys** (hélicité, amphipathicité, treillis HP) et les scores ne sont pas des
mesures d'activité. Aucune affirmation biologique sans validation en
laboratoire qualifié. Aucune séquence de type toxine n'est distribuée.

---

## Signatures

Je m'engage à respecter ce protocole tel qu'il est écrit, sans réglage sur le
split test.

| Rôle | Nom | Signature | Date |
|---|---|---|---|
| Données / corpus | Youssef Jarraya | | |
| Modèles | Yassine Achour | | |
| Évaluation | Sofiene Ouanes | | |
| Coordinateur | Fedi Hassine | | |

**Relecture croisée :** le protocole est signé par au moins un étudiant autre
que son auteur avant le premier run de diffusion.

---

## Journal des versions

| Version | Date | Changement | Auteur |
|---|---|---|---|
| v1 | 30/11/2026 | Première version : diffusion masquée (cas absorbant), `T = 50`, graines 42/43/44, NELBO seul | Fedi Hassine |
| v2 | 01/12/2026 | Cadre **D3PM** : `Q_t` absorbante (principale) et uniforme (ablation T89), perte hybride `NELBO + λ·CE(x_0)`, `λ` réglé sur validation | Fedi Hassine, décision de réunion avec M. Abdallah |

**Conséquence de la v2 :** la signature porte sur la v2. Aucun run de diffusion
n'a été lancé sous la v1, donc aucune donnée n'est invalidée par ce changement.
