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
mémorisation. Le NELBO, la comparaison AR/diffusion et les mesures
expérimentales de mémorisation sur générations réelles sont non disponibles
(T73, T75, T76, T78, T81, T82, T86 = périmètre d'autres contributeurs).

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

Non livré (hors périmètre Yassine, autres PR) :
- T73 : schedule generique, matrices Qt, forward, posterior (Youssef)
- T75 : Transformer bidirectionnel (Youssef)
- T76 : NELBO ponderee et boucle d'entrainement (Youssef)
- T78 : echantillonnage ancestral (Youssef)
- T79 complet : mesures de qualité a K = T (Yassine + Youssef)
- T81 : metadata des runs, configs S4, script d'entrainement (Youssef)
- T82 : generation et métriques communes (Sofiene)
- T86 : test unique, TEST_LOCK_S4.json (coordinateur)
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
