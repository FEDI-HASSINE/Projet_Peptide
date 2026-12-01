# Planning Semaine 4 — 4 jours (vendredi 27/11 – lundi 30/11/2026), réunion mardi 01/12

**Groupe :** Moi (Chef/Coordinateur), Yassine Achour (Données), Youssef Jarraya (Modèles), Sofiene Ouanes (Évaluation)
**Objectif :** une première famille **non autorégressive** (diffusion discrète masquée) entraînée from scratch, échantillonnée et **comparée à armes égales** au LSTM/Transformer de la semaine 3 ; tag `v0.4`.
**Portée :** mois 4 du plan annuel uniquement. Aucune ouverture sur D3PM, Sinkhorn/IPFP ou le pont de Schrödinger (mois 5).
**Détails techniques de chaque tâche :** `Semaine4_peptides_peplib_4etudiants.md` (T69–T88).

---

## Points critiques de la semaine (à ne pas rater)

1. **Le vocabulaire `V = 23` ne change pas.** `[MASK]` vit dans un vocabulaire **séparé** `V_diff = 24`. Un test de non-régression doit échouer si quelqu'un touche au 23.
2. **`T` (nombre d'étapes de diffusion) est fixé dans le protocole avant le premier run.** Le changer après avoir vu les résultats invalide la comparaison. Valeur retenue : `T = 50`.
3. **Le NELBO n'est pas une perplexité.** On ne publie jamais `exp(NELBO)` comme « perplexité ». On rapporte des nats/token, en sachant que `NELBO ≥ NLL` (borne supérieure).
4. **Budget identique :** mêmes splits (`v02`), mêmes graines (42/43/44), même ordre de grandeur de paramètres, et le coût réel (paramètres, secondes, appels réseau) consigné dans `runs.csv`.
5. **Le test est ouvert une seule fois**, lundi midi, après gel des réglages. Aucun choix sur le test, même indirectement.
6. **`t = 0` sans erreur ne prouve rien sur le modèle.** Cela teste le processus (aucun masquage à `α₀ = 1`). Ne pas le présenter comme un résultat de qualité.
7. **Longueur de génération définie d'avance** (`EOS` masquable, `PAD`/`BOS` jamais masqués), sinon la comparaison avec l'autorégressif est fausse.

---

## Vendredi 27/11 — Socle : clôture S3, protocole, vocabulaire diffusion

| Moment | Qui | Tâche | Livrable |
|--------|-----|-------|----------|
| Matin (avant 11:00) | **Moi** | T69 — Clôture S3 : artefacts Colab commités, tag `v0.3` vérifié, relance depuis `data/raw/`, correction du seuil affiché dans `RAPPORT_SEMAINE3.md` (18,6461 et non 19,49) | `main` propre, rapport S3 cohérent |
| Matin (Meet 20 min) | **Tous** | T70 — Lecture et signature du **protocole diffusion vs AR** : métriques communes, `T = 50`, graines, budget, critère de succès, règles du test | Protocole commité, relu par un autre étudiant |
| Matin | **Yassine** | T71 — `peplib/tokenizer_diffusion.py` : `V_diff = 24`, `MASK_ID = 23`, round-trip, test de non-régression sur `V = 23` | Module + tests verts |
| Matin | **Youssef** | T73 — Schedule `α_t` linéaire, matrices `Q_t` D3PM (absorbante et uniforme), `Q̄_t`, forward, posterior | `peplib/diffusion.py`, tests de normalisation |
| Matin | **Sofiene** | T74 — Implémentation de **référence indépendante** du NELBO sur cas jouet (V=3, L=2, T=2), calculée à la main | `tests/reference_elbo.py` (juge de T75) |
| Après-midi (avant 15:00) | **Yassine** | T72 — Chargeur de diffusion : `mask_batch(x0, t)`, tirage de `t`, `PAD`/`BOS` jamais masqués, `EOS` masquable | `peplib/diffusion_data.py` + tests |
| Après-midi | **Youssef** | T75 — Transformer **bidirectionnel** + embedding de temps `t`, sans masque causal | `peplib/models/bidirectional.py`, test de bidirectionnalité |
| Après-midi | **Sofiene** | Relecture croisée de T73 et T74 : la référence et l'implémentation doivent coïncider à 1e-12 | Note de relecture dans la PR |
| Après-midi | **Moi** | Merge des PR T69–T74 ; vérification que `pytest` passe sur Python 3.11 **et** 3.14 | `main` à jour |
| Soir | **Youssef** | T76 — Perte hybride `NELBO + λ·CE(x_0)` + boucle d'entraînement (réutilise `train.py`) ; correction du défaut S3 `best_epoch` non restauré en reprise | Entraînement sur 2 epochs de contrôle |
| Soir | **Sofiene** | Préparation du banc d'évaluation : réutilisation stricte des métriques S3 (validité, copies, `F_0.7`, propriétés) | Script d'évaluation prêt, non lancé |
| Soir | **Yassine** | Note de passage : ce qui reste, comment lancer un run de diffusion | Note dans la PR |

**Ce soir :** vocabulaire de diffusion et chargeur testés, `Q_t` normalisées, modèle bidirectionnel écrit, un entraînement de contrôle tourne.

---

## Samedi 28/11 — Entraînement, vérification de l'ELBO, premier échantillonnage

| Moment | Qui | Tâche | Livrable |
|--------|-----|-------|----------|
| Matin (Meet 15 min) | **Tous** | Point blocages : le test jouet de l'ELBO passe-t-il ? Tant que non, **aucun run long n'est lancé** | GO / NO-GO écrit |
| Matin | **Youssef** | Fin T76 : `runs.csv` (schéma étendu : `T`, `schedule`, `nelbo_val`, `n_params`, `elapsed_s`), checkpoints, reprise | Run graine 42 lancé |
| Matin | **Sofiene** | T77 — Vérification de la borne `NELBO ≥ NLL` sur un modèle jouet à NLL calculable exactement | Test vert ou écart expliqué |
| Matin | **Yassine** | Contrôle des fréquences empiriques de masquage : `P(masqué) ≈ 1 − α_t` pour tout `t` (100 000 tirages, IC binomial) | Tableau de contrôle |
| Après-midi | **Youssef** | T78 — Échantillonnage ancestral exact : `x_T` tout masqué, règle de révélation `r_t`, reproductibilité par graine | `peplib/diffusion_sampling.py` + tests |
| Après-midi | **Yassine** | T79 — Démasquage **par blocs** (`K` vagues) : implémentation + comparaison qualité/coût | Tableau `K` vs validité/`F_0.7` |
| Après-midi | **Sofiene** | T80 — Inpainting : motif fixé, taux de conservation, qualité du reste | Module + figure |
| Après-midi | **Moi** | Relecture T75/T76 : la perte est-elle bien pondérée par `w_t` ? (erreur classique) | Validation ou correction |
| Soir | **Youssef** | Lecture du run 42 : NELBO val descend-il ? Instabilité (`NaN`) ? | Courbe NELBO train/val |
| Soir | **Yassine / Youssef** | Lancement des graines 43 et 44 (script commun), checkpoints sur Drive | 2 runs en cours |
| Soir | **Moi** | Squelette du rapport et des figures (`results/week4/visuals/`) | Plan du rapport |

**Ce soir :** 3 graines en cours ou terminées, échantillonnage et inpainting testés, ELBO jouet validée par deux implémentations indépendantes.

---

## Dimanche 29/11 — Évaluation, mémoire, équité du budget

| Moment | Qui | Tâche | Livrable |
|--------|-----|-------|----------|
| Matin | **Sofiene** | T82 — Génération de 1000 séquences par run (3 graines) : validité brute, copies exactes, `F_0.7` sur 200 séquences | `generation_summary.csv` |
| Matin | **Yassine** | T83 — Contrôle de mémorisation : plus proche voisin par alignement local contre le train, IC 95 % de Wilson ; drapeau toxines appliqué | Tableau de mémorisation |
| Matin | **Youssef** | Ablation `T ∈ {10 ; 25 ; 100}` **sur validation uniquement**, budget consigné | Courbe qualité vs `T` |
| Matin | **Moi** | T84 — Audit d'équité : paramètres, secondes/epoch, appels réseau par séquence, comparaison au run AR de S3 | Tableau d'équité signé |
| Après-midi | **Sofiene** | T85 — Inspection qualitative de 20 séquences par famille (hors toxines) ; liste des modes d'échec observés | Notes qualitatives |
| Après-midi | **Yassine** | `PROVENANCE.md` : bloc « Diffusion masquée » (config, hash, `T`, commit, date) | Section S4 |
| Après-midi | **Moi** | T87 (début) — Tableau comparatif AR vs diffusion, figures 1 à 7 | `results/week4/` |
| Après-midi | **Youssef** | Reproduction bit-à-bit CPU sur 1 config courte | 2 pertes identiques |
| Soir (Meet 20 min) | **Tous** | **Gel des réglages** : `T`, `K`, schedule, seuils. Commit « réglages gelés », relu par un autre étudiant | Décision signée |

> **Règle :** après le gel de dimanche soir, **aucun réglage ne change**. Le test est ouvert lundi, sans retouche.

---

## Lundi 30/11 — Test unique, benchmark, rapport, tag

| Moment | Qui | Tâche | Livrable |
|--------|-----|-------|----------|
| Matin | **Youssef** | Vérification des 3 runs, NELBO finales, checkpoints complets, manifeste de hashes | `checkpoints_sha256.csv` |
| Matin | **Sofiene** | Métriques finales sur validation avec les réglages gelés, pour les deux familles | Moyennes ± σ |
| Matin | **Yassine** | Générations finales : re-filtrage, toxines, hashes ; relance depuis `data/raw/` | Mêmes comptages |
| Matin | **Moi** | Dernières PR mergées, `main` à jour, figures régénérées depuis les CSV réels uniquement | `main` prêt |
| Midi (~12:00) | **Moi** | T86 — **Test ouvert UNE SEULE FOIS** pour AR et diffusion, avec les réglages gelés | `TEST_LOCK_S4.json` |
| Après-midi | **Sofiene** | Section « évaluation » du rapport ; écart val/test commenté | Texte relu |
| Après-midi | **Youssef** | Section « modèle et processus » du rapport | Texte relu |
| Après-midi | **Yassine** | Section « données, mémoire, provenance » | Texte relu |
| Après-midi | **Moi** | T87 — Rapport final, T88 — **tag `v0.4`**, merge vers `main` | `Docs/Semaine4_rapport.md`, tag poussé |
| Soir | **Tous** | Répétition de la réunion (30 min) | Support prêt avant minuit |

---

## Mardi 01/12 — Réunion M. Abdallah uniquement

| Moment | Qui | Tâche | Livrable |
|--------|-----|-------|----------|
| Réunion | **Tous + M. Abdallah** | Présentation des visuels et des chiffres, pas du code | Schedule, reconstruction par `t`, NELBO, blocs, inpainting, benchmark AR vs diffusion, mémorisation |
| Ordre de passage | **Yassine** → **Youssef** → **Sofiene** → **Moi** | Vocabulaire et données → processus et modèle → échantillonnage et évaluation → synthèse, test verrouillé et limites | Chacun explique sa partie sans ouvrir le code |

**Aucune autre tâche n'est planifiée le mardi.**

---

## Priorités (MoSCoW)

| Niveau | Contenu |
|--------|---------|
| **Must** | T69–T73, T75, T76, T78, T81, T82, T83, T86, T87, tag `v0.4` |
| **Should** | T74, T77, T79, T80, T84, T85, **T89** (ablation `Q_t` uniforme vs absorbante + réglage de `λ`) |
| **Could** | Ablation `T`, variante de schedule cosinus, variante « blocs gauche→droite », descripteurs T89 |
| **Won't (cette semaine)** | `Q_t` guidée BLOSUM, Sinkhorn/IPFP, pont de Schrödinger, flow matching, VAE, génération conditionnelle, poids pré-entraînés |

---

## Plan de repli

| Situation | Décision |
|-----------|----------|
| Test jouet de l'ELBO non vert samedi matin | Aucun run long ; on décale l'entraînement à samedi soir et on réduit l'ablation `T` |
| Instabilité (`NaN`) de la perte | Baisser le taux d'apprentissage, gradient clipping à 1,0, réduire `T` **avant** le gel et le consigner |
| 3 graines non terminées lundi midi | Test avec les graines terminées ; écrire `n = 1` ou `n = 2` dans le rapport |
| Diffusion nettement moins bonne que l'AR | Résultat légitime : le rapporter, expliquer (budget, `T`, schedule) et ne pas ajuster le test |
| `K` vagues dégrade trop la qualité | Revenir à l'échantillonnage ancestral exact (`K = T`) et le dire |
| Temps manquant sur l'inpainting | Le retirer du périmètre, le noter comme suite ; ne pas le simuler |
| GPU indisponible | Runs courts sur CPU avec `T` réduit **documenté**, comparaison interne uniquement |

---

## Règles du planning

- **Personne ne travaille sur `main` directement.** Branche `feat/nom-tâche`, PR, relecture par un autre étudiant, `pytest` vert (Python 3.11 et 3.14), merge par le coordinateur uniquement.
- **Une seule nouveauté à la fois** : vocabulaire testé avant chargeur, chargeur testé avant modèle, ELBO jouet validée avant entraînement, entraînement validé avant échantillonnage.
- **Aucun chiffre inventé.** Toute valeur publiée vient d'un CSV ou d'un JSON produit par le code du dépôt.
- **Aucune figure dessinée à la main** : les figures sont régénérées depuis les résultats, jamais retouchées.
- **Si une tâche bloque**, on le dit au meet suivant (vendredi matin, samedi matin, dimanche soir), pas mardi.

---

## Compréhension commune — ce que chaque membre doit pouvoir expliquer

Cette section existe pour une raison précise : à la réunion, **personne ne lit du
code**. Chacun explique sa partie en mots simples. Si un mot ci-dessous n'est pas
clair, la tâche correspondante n'est pas comprise.

**Autorégressif** — le modèle écrit la séquence token par token, de gauche à
droite, et ne voit que ce qui précède. Conséquence : `L + 1` appels au réseau
pour une séquence de `L` résidus.

**Diffusion** — le modèle part d'une séquence abîmée et la répare en `T` étapes ;
à chaque étape il voit toute la séquence. Conséquence : `T` appels, indépendants
de la longueur.

**État absorbant (masquage)** — un token masqué le reste : le bruit ne fait que
masquer, c'est le modèle qui restaure. Conséquence : c'est exactement le cas qui
relie diffusion et *masked language model*.

**Matrice de transition `Q_t`** — le tableau qui dit, à l'étape `t`, avec quelle
probabilité un token devient autre chose ou devient `MASK`. Choisir `Q_t`, c'est
choisir le type de diffusion ; c'est le résultat central de D3PM.

**NELBO** — une borne **supérieure** de la perte, en nats par token. Ce n'est pas
une perplexité : on ne l'exponentie jamais et on ne la compare qu'à une entropie
croisée.

**Budget** — le nombre d'appels au réseau par séquence : `T` en diffusion, `L + 1`
en autorégressif. Sans ce chiffre, il n'y a pas de comparaison, seulement deux
modèles côte à côte.

**PLM** — un gros Transformer pré-entraîné sur des millions de protéines
(ESM-2, ProtT5). Interdit ici à cause des poids pré-entraînés, mais son objectif
d'entraînement (MLM) est le même que notre cas absorbant.

**Proxy** — un nombre calculé uniquement depuis la séquence (charge, GRAVY,
moment hydrophobe) qui ressemble à une propriété biologique sans en être une
mesure. On écrit « proxy » à chaque fois, sans exception.

**Mémorisation** — le modèle recopie le train au lieu d'inventer. Un bon NELBO
avec 80 % de copies est un échec, pas un résultat.

**Fuite et test verrouillé** — le test ne sert qu'une fois, à la fin. S'il sert
plusieurs fois, on choisit indirectement sur lui et tous les chiffres sont faux.

**IC de Wilson** — l'intervalle de confiance d'une proportion sur un petit
échantillon (200 séquences). On ne compare pas deux pourcentages sans lui.

---

## Justification des choix (à savoir défendre, pas à réciter)

| Choix | Pourquoi | Si on y touche | Qui décide |
|---|---|---|---|
| `V_diff = 24`, `MASK = 23` | `V = 23` est utilisé par toutes les baselines S3 ; y ajouter `MASK` casse la comparaison | tous les modèles S3 à réentraîner | Yassine, avec test de non-régression |
| `T = 50` | coût comparable à `L + 1 ≈ 51` appels de l'autorégressif | la comparaison n'est plus à budget égal | coordinateur, avant le gel |
| Schedule linéaire | un seul paramètre, coût constant par pas, `alpha_T = 0` garantit un départ 100 % masqué | le cosinus devient une ablation, jamais la comparaison principale | Youssef |
| Transition absorbante plutôt qu'uniforme | un token masqué reste masqué, donc reconstruction progressive ; sur protéines, le schedule absorbant est le plus efficace (Villegas-Morcillo et al. 2025) | l'uniforme détruit la composition dès les premiers pas | Youssef, ablation à l'appui |
| `EOS` masquable, `PAD`/`BOS` figés | sinon le modèle apprend du padding et la perte devient artificiellement bonne | perte non comparable, résultats invalides | Yassine |
| Graines 42 / 43 / 44 | même protocole que la Semaine 3, donc comparable | un écart inférieur à l'écart-type n'est pas un résultat | tous |
| `F_0.7` sur 200 séquences + Wilson | Smith-Waterman sur tout le train coûte des heures ; 200 est documenté et suffit pour un IC | les chiffres ne sont plus comparables entre runs | Sofiene |
| NELBO en nats/token | seule quantité qui se compare honnêtement à une entropie croisée | `exp(NELBO)` présenté comme une perplexité est une faute | Sofiene |
| Écart de paramètres ≤ 5 % | preuve minimale d'équité entre familles | la comparaison est refusée | coordinateur (T84) |
| Test ouvert une seule fois | anti-triche, y compris involontaire | résultats invalides | coordinateur |

---

## Décisions de la réunion du 1er décembre 2026

Quatre décisions, avec leur justification et leur effet sur le planning.

**1. D3PM (Austin et al., NeurIPS 2021) devient le cadre de référence.**
La spec décrivait déjà le cas particulier « état absorbant » ; D3PM ajoute le
choix de `Q_t`, la perte hybride `NELBO + λ·CE(x_0)` et la comparaison
uniforme/absorbante. Effet : T73 réécrit, T76 modifié, **T89 ajouté**, protocole
T70 rouvert et re-signé. Coût ≈ 2,5 jours.

**2. Les PLM sont un sujet de culture, pas de code.**
Aucun poids pré-entraîné n'entre dans le dépôt. Livrable : un état de l'art écrit
et l'explication du lien MLM ↔ diffusion absorbante. Leurs perplexités ne sont
pas comparables aux nôtres (vocabulaire et corpus différents).

**3. Ajout de propriétés biologiques.**
D'abord celles calculables sans modèle (indice aliphatique, instabilité,
aromaticité, coefficient d'extinction, demi-vie, densité de charge). Ensuite,
séparément, une annotation externe ponctuelle (toxicité, hémolyse,
allergénicité), jamais dans le pipeline. Toute valeur reste un proxy.

**4. Écart LSTM / Transformer à expliquer, pas à supposer.**
Mesuré : LSTM 15,3473 ± 0,0423 contre Transformer 15,5527 ± 0,0908, soit
0,2054 d'écart = 2,9 écarts-types, LSTM meilleur sur 3 graines sur 3. Le
Transformer a aussi 13,7 % de paramètres en moins. Trois diagnostics à lancer :
courbe d'apprentissage, budget égal réel, plafond n-gram.

---

## Questions de contrôle (avant la réunion)

Chaque membre doit répondre sans notes. Une question sans réponse = une partie
non comprise, à retravailler avant mardi.

1. Pourquoi `V_diff = 24` et pas 23 ?
2. Pourquoi `T = 50` et pas 1000 comme dans le papier D3PM ?
3. Que se passe-t-il si on masque `PAD` ou `BOS` ?
4. Pourquoi le NELBO n'est-il pas une perplexité ?
5. Combien d'appels réseau pour une séquence de 30 résidus, dans chaque famille ?
6. Qu'est-ce qu'un proxy ? Donne trois exemples et un contre-exemple.
7. Pourquoi le split test ne s'ouvre-t-il qu'une fois ?
8. La diffusion peut perdre contre le LSTM : est-ce forcément un bug ? Justifie.
