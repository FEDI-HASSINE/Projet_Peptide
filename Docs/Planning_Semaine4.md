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
| Matin | **Youssef** | T73 — Schedule `α_t` linéaire, matrices `Q_t` (V×V), forward, posterior, poids `w_t` | `peplib/diffusion.py`, tests de normalisation |
| Matin | **Sofiene** | T74 — Implémentation de **référence indépendante** du NELBO sur cas jouet (V=3, L=2, T=2), calculée à la main | `tests/reference_elbo.py` (juge de T75) |
| Après-midi (avant 15:00) | **Yassine** | T72 — Chargeur de diffusion : `mask_batch(x0, t)`, tirage de `t`, `PAD`/`BOS` jamais masqués, `EOS` masquable | `peplib/diffusion_data.py` + tests |
| Après-midi | **Youssef** | T75 — Transformer **bidirectionnel** + embedding de temps `t`, sans masque causal | `peplib/models/bidirectional.py`, test de bidirectionnalité |
| Après-midi | **Sofiene** | Relecture croisée de T73 et T74 : la référence et l'implémentation doivent coïncider à 1e-12 | Note de relecture dans la PR |
| Après-midi | **Moi** | Merge des PR T69–T74 ; vérification que `pytest` passe sur Python 3.11 **et** 3.14 | `main` à jour |
| Soir | **Youssef** | T76 — Perte NELBO pondérée + boucle d'entraînement (réutilise `train.py`) ; correction du défaut S3 `best_epoch` non restauré en reprise | Entraînement sur 2 epochs de contrôle |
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
| **Should** | T74, T77, T79, T80, T84, T85 |
| **Could** | Ablation `T`, variante de schedule cosinus, variante « blocs gauche→droite » |
| **Won't (cette semaine)** | D3PM catégoriel, `Q_t` guidée BLOSUM, Sinkhorn/IPFP, pont de Schrödinger, flow matching, VAE, génération conditionnelle |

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
