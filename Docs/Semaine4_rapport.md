# Semaine 4 · Données, masquage et provenance (S4)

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

## Évaluation de semaine 4 · Sofiene Ouanes

### Base de travail et répartition

La branche `feat/sofiene-week4-evaluation` part de `ca65e70`, tête distante de
`main` vérifiée le 6 décembre 2026. Les deux fichiers « (1) » fournis
correspondent au [planning](Planning_Semaine4.md) et à la
[spécification](Semaine4_peptides_peplib_4etudiants.md) du dépôt après
normalisation des fins de ligne. La décision du 1ᵉʳ décembre remplace la
restriction initiale au cadre absorbant. D3PM inclut les transitions absorbante
et uniforme et la perte hybride. Le [protocole T70](protocole_T70_semaine4.md)
v2 est marqué « à signer ». Son tableau de signatures inverse les rôles
« Données » et « Modèles » par rapport au planning. La répartition retenue est
celle du planning et de la spécification. La branche personnelle demandée
prime sur le nom historique indiqué dans la spécification.

Le corpus v0.2 rassemble les sources documentées dans la
[provenance](../PROVENANCE.md). Le filtre retient les 20 résidus canoniques et
les longueurs 10–50. Le pipeline déduplique et relie par composantes connexes
les séquences proches selon l'identité et la couverture de Smith-Waterman.
Le split affecte les familles entières. Les effectifs documentés sont 38 336
pour le train et 2 095 pour la validation. Les modèles S3 prédisent le prochain
token avec un LSTM ou un Transformer causal, avec un vocabulaire de 23 tokens.
En S4, le chargeur de Yassine encode une ligne en 51 positions avec `EOS`,
`PAD` et sans `BOS` dans les données. Le vocabulaire de diffusion conserve
`BOS` comme ID réservé et ajoute `MASK` (24 tokens). Le test verrouillé est
resté fermé.

| Tâche | État et preuve | Dépendance restante |
|---|---|---|
| T74 et relecture T73/T76 | Oracle exact indépendant livré. Matrices, postérieurs et poids vérifiés sur le commit de Youssef. Perte absorbante conforme sur le jouet. Écart de convention observé pour l'uniforme. | Intégration du code de Youssef et accord sur le décodeur uniforme. |
| T77 | NLL marginale calculée sur les mêmes chaînes inverses que le NELBO. Borne vérifiée pour deux têtes et deux transitions. | Relecture croisée avant les runs longs. |
| T80 | Contrôles de trace sur 200 cas synthétiques et figure de contrôle. Les tests négatifs couvrent les écritures intermédiaires, les masques résiduels et la troncature. | Traces T78 et agrégats autorisés pour mesurer la qualité du complément et comparer au préfixe AR. |
| T82 | Référence S3 recalculée. Lecture des futurs agrégats S4 avec rapprochement des configurations et intervalles de Wilson. | Youssef T78/T81 pour les runs et agrégats de génération, Yassine T83 pour la traçabilité des filtres, coordinateur pour les réglages gelés. |
| T85 | Rejets et répétitions observables dans les agrégats S3 documentés ci-dessous. | Inspection des 20 exemples autorisés par famille et comptage des absences d'`EOS` sur un lot traçable. |
| T89 | Analyse des contrôles distants disponibles, lecteur des lignes d'ablation, différences appariées et code de figure testé sur données factices. | Agrégats de Youssef pour les 4 runs de comparaison et les 3 points de la recherche de `λ`. |
| T70, gel collectif, T87/T88 | Relecture documentaire, note de passage, résultats reproductibles et éléments de soutenance. | Signature et décisions collectives. Fedi rapproche val et test après l'évaluation T86 et prend en charge la clôture officielle. |

Les commits S3 `811ebeb` et `b2deba9` ont établi T51
(`metrics_lm.py`, NLL par token hors PAD et BOS), T57 (`sampling.py`,
échantillonnage causal), T59 (`metrics_generation.py`, validité, unicité,
longueurs, JS et KS), T60 (`metrics_proximity.py`, appuyé sur `fuite.py`
et la convention d'`identite.py`) et T61 (`baselines_generation.py`,
références aléatoire, n-grammes, val réelle et val mélangée). Les nouvelles
statistiques relisent les artefacts issus de ces interfaces. Le benchmark
réutilise directement `wilson_interval` de la S3 et lit l'entropie croisée
token-pondérée dans `runs.csv`. Les mécanismes de génération et d'alignement
de S3 gardent, dans ce travail, leur rôle de producteurs des agrégats.

### T74/T77 · Conventions, calcul manuel et relecture croisée

On pose `ᾱ_t = 1 − t/T` (rétention cumulée) et
`a_t = ᾱ_t / ᾱ_(t−1)` (rétention sur un pas). La notation `α_t` de la
spécification est utilisée pour les deux. Avec `T=3`, multiplier directement
les rétentions cumulées du pas 1 et du pas 2 donne `2/9` au lieu de `1/3`.
Pour un état absorbant, `Q_t = a_t I + (1−a_t) 1 e_MASKᵀ`. En uniforme, le
second terme redistribue la masse uniformément sur les symboles actifs
`A/B` dans le jouet ou résidus+`EOS` dans le vocabulaire diffusion. Dans le
jouet, `MASK` est absorbant pour la première variante et inerte pour la
seconde. À `t=0`, `Q̄_0=I`. L'identité du processus à cet instant est un
contrôle de l'indexation. [Austin et al., §3.1–3.2](https://proceedings.neurips.cc/paper_files/paper/2021/file/958c530554f78bcd8e97125b70e6973d-Paper.pdf)

Soit `q` le forward et `p` la chaîne inverse avec le prior terminal
exact du jouet. Pour chaque symbole d'origine `i` et observation `j`,
`q(x_(t−1)=k | x_t=j, x₀=i) = Q̄_(t−1)[i,k] Q_t[k,j] / Q̄_t[i,j]`
sur le support. L'oracle énumère les 81 trajectoires pour `V=3, L=2, T=2`.
Il calcule `p(x₀) = Σ_(x₁,x₂) p(x₂)p(x₁|x₂)p(x₀|x₁)`, donc
`NLL = −ln p(x₀)`, puis
`NELBO = E_q[ln q(x₁,x₂|x₀) − ln p(x₀,x₁,x₂)]`. Ainsi
`NELBO − NLL = KL(q(x₁,x₂|x₀) || p(x₁,x₂|x₀)) ≥ 0` et `ELBO = −NELBO`.
Le prior terminal est exactement le forward terminal dans le jouet, donc
sa contribution KL est nulle. Les probabilités sont rationnelles et les
logarithmes sont évalués en double précision. Une cible de masse nulle
produit une perte infinie.

En absorbant, la contribution du pas est
`E_q[(1/t) Σ_(i masqué) −ln p̂(x₀ⁱ|x_t)]`. Au premier pas du jouet, les
quatre masques ont chacun une probabilité `1/4`. Au second pas, les deux
positions sont masquées et le poids vaut `1/2`. Si les deux symboles reçoivent
une masse `1/2`, chaque pas contribue `ln 2`. La somme vaut `ln 4`, comme
la NLL. La moyenne sur les pas vaut `ln 2 < ln 4`. Pour estimer la somme
avec un seul pas tiré uniformément, il faut donc multiplier le terme
par `T`. Le poids du terme est `1/t`, celui de l'estimateur est `T/t`.
La CE auxiliaire moyenne sur les temps s'applique à toutes les positions
valides. Sur ce jouet, `L_hybride = NELBO + λ·CE` et `λ=0) redonne
exactement le NELBO. Le score par token divise les valeurs de séquence par 2.

| Transition | Tête | `p(x₀)` | NLL, nats/séq. | NELBO, nats/séq. | Objectif moyen en `t` | CE auxiliaire, nats/séq. |
|---|---|---:|---:|---:|---:|---:|
| Absorbante | Uniforme | 1/4 | 1,386294361120 | 1,386294361120 | 0,693147180560 | 1,386294361120 |
| Absorbante | Biaisée | 187/576 | 1,124999043841 | 1,242453324894 | 0,621226662447 | 1,242453324894 |
| Uniforme | Uniforme | 1/4 | 1,386294361120 | 1,386294361120 | 0,693147180560 | 1,386294361120 |
| Uniforme | Biaisée | 44/105 | 0,869770716239 | 0,948559992443 | 0,474279996221 | 1,242453324894 |

La tête biaisée donne aux deux symboles corrects les masses `3/4` et `2/3`
à `t=1`, puis `2/3` et `1/4` à `t=2`. Dans le cas absorbant, le
premier symbole peut être révélé tôt ou tard avec probabilité `1/2`
chacun, donc sa probabilité marginale est `(3/4 + 2/3)/2`. Celle du
second est `(2/3 + 1/4)/2`. Le produit vaut `187/576`.

Pour l'uniforme, la référence mélange les masses jointes
`q(x_(t−1), x_t | x̃₀)` pondérées par la tête, puis normalise. Elle
applique cette convention à tous les pas du jouet. La branche distante
`feat/S4-youssef-d3pm` à `be4684d` utilise la CE directe au dernier pas
inverse et mélange des postérieurs déjà normalisés aux autres pas. Ces
paramétrisations définissent des chaînes inverses différentes en général.
L'écart mesuré est `0,048077153739` nat/token sur le jouet biaisé. Au
pas 2 du jouet, la réinitialisation uniforme annule la différence entre les
deux normalisations sur les symboles actifs. L'écart se situe au décodeur du
pas 1 dans ce cas précis. [Austin et al., équations (3) à (5)](https://proceedings.neurips.cc/paper_files/paper/2021/file/958c530554f78bcd8e97125b70e6973d-Paper.pdf)

| Tête biaisée | NELBO/token distant | NELBO/token référence | Hybride/token distant, λ=0,001 | Hybride/token référence |
|---|---:|---:|---:|---:|
| Absorbante | 0,621226662447 | 0,621226662447 | 0,621847889109 | 0,621847889109 |
| Uniforme | 0,522357149960 | 0,474279996221 | 0,522978376622 | 0,474901222884 |

Pour cette relecture, seuls `peplib/diffusion.py` et la fonction
`compute_hybrid_loss` de la branche distante ont été exécutés sur des
tenseurs abstraits. Chaque observation `x_t` a été imposée, pondérée par sa
masse forward exacte et moyennée sur les deux pas. Les trois tests T73 et
le test T76 absorbant passent à `1e-12`. Le test T76 uniforme échoue sur
ce commit pour l'écart indiqué. Le code distant utilise aussi des planchers
de probabilité dans le posterior et la perte. La relecture doit fixer le traitement des
probabilités nulles, l'API du décodeur et sa cohérence avec le sampler
avant de comparer les variantes sur validation.

### T80 · Invariants de conservation

Chaque trace de contrôle part d'un canevas avec deux positions fixées,
traverse une étape intermédiaire et se termine à la première occurrence
d'`EOS`. La conservation vaut `positions conformes / positions fixées`.
L'audit lève une erreur dès qu'une position est changée ou masquée à une
étape, même si elle est ensuite rétablie. Un `EOS` avant la dernière
position fixée échoue aussi, car la troncature la ferait disparaître.
Résultat synthétique mesuré sur 200 traces distinctes, 400/400 positions
conservées à chacune des trois phases. [CSV](../results/week4/inpainting_synthetique.csv) · [Figure](../results/week4/inpainting_synthetique.png)

### T82/T85 · Références et anomalies observables

Les chiffres sont les moyennes ± écart-type d'échantillon des graines
42, 43 et 44. On prend le minimum de la CE de validation par run. Les taux
de validité utilisent les tentatives brutes comme dénominateur. Les
copies, les préfixes et l'unicité utilisent les sorties valides.
`F_θ` mesure la fraction du sous-échantillon dont le meilleur
`min(identité_SW, couverture_SW)` contre le train atteint `θ`. Les
intervalles de Wilson sont calculés séparément par graine. [Runs S3](../results/week3/runs.csv) · [Résumé S3](../results/week3/generation_summary.csv)

| Mesure | LSTM | Transformer causal |
|---|---:|---:|
| CE de validation, nats/token | 2,73094 ± 0,00275 | 2,74422 ± 0,00585 |
| Perplexité de validation | 15,3473 ± 0,0423 | 15,5527 ± 0,0908 |
| Validité brute (%) | 98,36 ± 0,59 | 98,23 ± 0,29 |
| Copies exactes (%) | 1,63 ± 1,19 | 4,30 ± 0,95 |
| Copies en préfixe (%) | 1,77 ± 1,27 | 4,47 ± 0,90 |
| Unicité (%) | 99,67 ± 0,23 | 98,53 ± 0,31 |
| Longueur moyenne | 22,25 ± 1,00 | 21,40 ± 0,61 |
| JS des 3-mers vs val, nats | 0,005275 ± 0,001594 | 0,004855 ± 0,000987 |
| `F_0.5` (%) | 11,33 ± 2,52 | 12,83 ± 1,89 |
| `F_0.7` (%) | 4,50 ± 1,00 | 6,17 ± 1,61 |
| `F_0.9` (%) | 0,00 ± 0,00 | 0,00 ± 0,00 |
| Temps de génération CPU, s par run | 34,65 ± 0,94 | 55,57 ± 2,56 |

| Modèle | Graine 42, `F_0.7` et IC 95 % | Graine 43 | Graine 44 |
|---|---|---|---|
| LSTM | 11/200 [3,10 % ; 9,58 %] | 7/200 [1,71 % ; 7,05 %] | 9/200 [2,39 % ; 8,33 %] |
| Transformer | 11/200 [3,10 % ; 9,58 %] | 10/200 [2,74 % ; 8,96 %] | 16/200 [4,98 % ; 12,60 %] |

Pour `F_0.9`, chaque zéro sur 200 donne un intervalle de Wilson à 95 %
d'environ [0 % ; 1,88 %]. Les copies exactes sont comptées sur 1 000
valides par run. Ces dénominateurs différents empêchent d'assimiler les
deux taux. La provenance décrit les 200 premières séquences pour les runs
archivés, tandis que le chemin courant de `proximity_analysis` décrit un
tirage déterministe. Le CSV archivé ne conserve pas les indices du
sous-échantillon. Les 20 exemples par famille, les descripteurs détaillés
et les réglages de génération gelés de S4 attendent leurs entrées
traçables. Les cinq baselines S3 fournissent une référence indépendante
pour marges de longueur et composition globale. Le JS de composition
monorésidu de ces baselines utilise une unité d'observation différente du
JS des 3-mers ci-dessus. [Baselines S3](../results/week3/baselines_metrics.csv)

Sur trois runs LSTM, on compte 46 rejets « trop courte » et 4 « vide ».
Pour le Transformer, les comptes sont 53 et 1. Sur les 3 000 sorties
valides de chaque modèle, le LSTM compte 10 occurrences en excès par
rapport aux séquences distinctes de chaque run et le Transformer 44.
Le CSV agrégé permet ces deux constats. L'absence d'`EOS`, les répétitions
intra-séquence, la concentration de composition et les sorties atypiques
restent à examiner sur les exemples privés passés par les contrôles T83.
Les propriétés physico-chimiques servent de proxys. Aucune activité
biologique n'est établie par ces mesures.

### T89 · Données disponibles et comparabilité

Dans la branche distante de Youssef, `control/runs.csv` donne une époque
absorbante, graine 42, `T=50`, `λ=0,001`, 839 064 paramètres, 447,33 s
sur CPU et NELBO de validation de 2,953233 nats/token. Le run porte
`git_dirty=True` et un commit de base `5a728a9`. `ablation_T.csv` donne
3,007223, 3,035626, 2,985126 et 3,010072 nats/token pour
`T=10,25,50,100`, respectivement, avec `n=1` et une transition absorbante.
Le contrôle CPU distant rapporte deux expériences identiques jusqu'à
l'époque 2 (écart maximal de poids nul, 512 lignes), NELBO/token
3,345225 puis 3,221035. Ces chiffres constituent des contrôles publiés par
Youssef. Le run d'une époque a un budget différent des expériences S3
et ses conclusions se limitent à ce contrôle. [Agrégats de Youssef](https://github.com/FEDI-HASSINE/Projet_Peptide/tree/be4684db46477cbb9dd3706b6990eacc10985871/results/week4)

La référence distante de Yassine rapporte `0/297` avec
`best_min ≥ 0,9` et Wilson 95 % [0 % ; 1,28 %], pour 1 798 lignes
exclues. Cet intervalle décrit les 297 lignes admissibles. [Référence validation/train de Yassine](https://github.com/FEDI-HASSINE/Projet_Peptide/blob/c370320a2de15b5f420bc3085a98ff119f67597a/results/week4/validation_reference.csv)

Les arborescences distantes vérifiées ne publient ni `ablation_qt.csv` ni
`generation_summary.csv` S4. Le script lit `nelbo_val_per_token` et
les autres agrégats dès leur arrivée. Il exige `split=val`, la même
graine, le même `T`, schedule, nombre de paramètres et nombre d'époques
avant de calculer une différence. Pour l'effet de la transition il
apparie à `λ` identique. Pour l'effet de `λ`, il compare à la ligne
absorbante `λ=0` de la même graine. Le temps observé figure comme
mesure de coût. Le tableau conserve les appariements manquants et
affiche les moyennes ± écart-type des écarts pour les graines utilisables.
Pour une seule graine, l'écart-type est indisponible. La vérification
de l'équité complète (architecture, budgets, matériel et provenance)
requiert les configurations et l'audit T84.

La lecture NELBO/CE n'est valable que sur des cibles et unités
compatibles. Si `NELBO_diff < CE_AR` à budget comparable sur la
même validation, la NLL de diffusion est aussi inférieure à la CE AR.
Une borne plus grande ne permet aucun classement de vraisemblance.
L'exponentielle de la CE AR est sa perplexité. Le benchmark conserve
le NELBO en nats/token.

### Reproduction sous PowerShell

```powershell
.\.venv\Scripts\python.exe -X utf8 tests/reference_elbo.py
.\.venv\Scripts\python.exe -X utf8 -m scripts.check_inpainting_week4 --write
.\.venv\Scripts\python.exe -X utf8 -m scripts.benchmark_diffusion_vs_ar
```

Le benchmark ne charge que `runs.csv` et `generation_summary.csv` archivés
en S3 et leurs équivalents S4 si présents, ainsi que l'éventuel
`ablation_qt.csv`. Pour la figure expérimentale T89, l'option `--figure`
lit ce dernier et exige au moins une comparaison appariée exploitable.
L'effectif `n_prox=200` doit être présent pour comparer les résultats de
proximité S4 sur le protocole complet. En cas d'effectif inférieur, le
lecteur garde l'intervalle par run.

L'environnement local fournit Python 3.12.1, pytest 9.1.1 et
PyTorch 2.14.1+cpu. Le README demande Python ≥3.10 et la validation
collective demande précisément 3.11 et 3.14. Les deux interpréteurs
collectifs sont indisponibles dans l'environnement examiné.

| Vérification | Réussis | Échoués | Ignorés | Désélectionnés |
|---|---:|---:|---:|---:|
| Premier passage avec garde, avant modification | 743 | 1 | 0 | 6 |
| Référence initiale après correction de la sélection | 743 | 0 | 0 | 7 |
| Suite locale finale gardée | 774 | 0 | 1 | 7 |
| Relecture ciblée contre les modules de `be4684d` | 4 | 1 | 0 | 0 |

L'échec du premier passage provient de la garde, qui a refusé l'ouverture
du corpus v0.2 complet demandée par `test_dataset_on_real_corpus`. La suite
reproductible l'écarte avec six autres tests qui ouvrent un corpus complet.
Trois fichiers de tests sont exclus avant collecte, dont A9 qui réécrit
un artefact existant. La désélection concerne les entrées de test locales
et aucun fichier de test S1–S3 n'a été édité. L'unique module ignoré dans
la suite finale est la comparaison d'intégration, en l'attente des
modules de production dans le dépôt local.

```powershell
$excluded = 'not test_kmer_coverage_real_sample and not test_sample_clustering_anchor_v01 and not test_artifact_clusters_v01 and not test_kmer_rappel_echantillon and not test_round_trip_on_real_corpus and not test_ngram_on_real_corpus and not test_dataset_on_real_corpus'
@'
import os
import sys
from pathlib import Path
import pytest

root = Path.cwd().resolve()
data = root / "data"
permitted = {data / "splits" / f"{split}_v02.csv" for split in ("train", "val")}
write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC

def audit(event, args):
    if event == "open" and isinstance(args[0], (bytes, str)):
        path = Path(os.path.abspath(os.fsdecode(args[0])))
        if path.is_relative_to(data) and (path not in permitted or args[2] & write_flags):
            raise PermissionError(f"Acces interdit : {path.name}")
        if path == root / "splits_manifest.json" and args[2] & write_flags:
            raise PermissionError("Manifeste protege")

sys.addaudithook(audit)
raise SystemExit(pytest.main(sys.argv[1:]))
'@ | .\.venv\Scripts\python.exe - -q -p no:cacheprovider --ignore=tests/test_align_exhaustive.py --ignore=tests/test_artefacts_v02.py --ignore=tests/test_artefacts_clusters_v02.py -k $excluded
```

Après intégration de T73/T76, la commande suivante vérifie la concordance
avec la convention de l'oracle. Les tests remplacent le tirage (x_t)
par l'énumération de son support et utilisent une tête fixée à la main.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_diffusion_reference_integration.py
```

### Préparation de la soutenance

- **T74.** Avec deux symboles et deux pas, on peut tout compter à la main.
  Expliquer le quart de masse de chacun des quatre masques au pas 1.
  Faire varier `T` dans l'exemple de rétention pour montrer l'erreur
  d'indexation révélée à `T=3`.
- **T77.** La NLL additionne d'abord les probabilités des chemins inverses,
  puis prend le logarithme. Le NELBO prend la moyenne d'un rapport de
  log-probabilités sous les chemins forward. L'écart est une KL. L'égalité
  du jouet uniforme et l'écart du jouet biaisé illustrent les deux cas.
- **T80.** Un cercle imposé à la sixième position doit être visible à
  chaque pas. Une fin de séquence à la quatrième position invalide la
  sortie même si le cercle est encore présent dans le tenseur brut.
- **T82/T85.** Une copie exacte du train peut être parfaitement valide.
  On doit donc lire le taux de copies et les intervalles de proximité
  à côté de la validité. Le tableau des rejets montre quels échecs ont
  effectivement été comptés. L'inspection individuelle doit encore
  documenter ceux que les agrégats ne capturent pas.
- **T89.** Comparer à graine, configuration et budget appariés. Deux
  écarts de la même direction renseignent sur ces deux graines. Les
  résultats d'un run de contrôle à une époque et d'une ablation du nombre
  de pas ne permettent pas de choisir entre uniforme et absorbante.
