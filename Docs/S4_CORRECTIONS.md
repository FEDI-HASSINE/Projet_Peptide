# Corrections apportées à la PR #29 (revue « demander des changements »)

Date : 25 décembre 2026. Branche de correction : `feat/S4-youssef-d3pm-fix`, poussée sur `feat/S4-youssef-d3pm`.
Base de départ : `be4684d` (PR #29 initiale) sur `ca65e70`. `main` (#30 fusionnée, `a170d4d`) a été fusionnée dans la branche par `94125e1` (aucun rebase, aucun `--amend`, aucun `--force`).

## B1 - T81 : 3 graines non livrées — BLOQUÉ (revendication retirée)

- **Statut :** BLOQUÉ : aucun GPU n'est disponible sur ce poste ; T81 exige 3 graines × 30 époques sur GPU (coordinateur).
- **Commit :** `4c8ffff` (`fix(s4): B1 - retirer la revendication T81 et marquer le blocage GPU`).
- **Fichiers :** `Docs/Semaine4_rapport.md`.
- **Correction :** T81 retiré du titre de section (`(T76, T81)` → `(T76)`) et marqué « bloqué : GPU requis, 30 époques » dans la section 5 et dans l'état des tâches ; le run de contrôle graine 42 n'est pas présenté comme un run complet.
- **Revendication restante dans le corps de la PR :** retirée par mise à jour du corps GitHub (titre de la section « T76 / T81 » supprimé).
- **Acceptation :** `git grep -n "T81" Docs/Semaine4_rapport.md` ne trouve que les mentions « non disponibles / bloqué » ; aucune revendication de 3 graines livrées.

## B2 - Provenance invalide — CORRIGÉ

- **Commits :** `f84e372` (retrait de l'ancien run sale), `142ac34` (run régénéré, manifeste, figure), `2bb1b54` (provenance, rapport, CSV LF), `94125e1` (fusion de `main` #30 sans conflit).
- **Fichiers :** `results/week4/control/runs.csv`, `results/week4/checkpoints_sha256.csv`, `results/week4/visuals/nelbo_train_val.png`, `PROVENANCE.md`, `Docs/Semaine4_rapport.md`, `.gitattributes`.
- **Commandes :**
  - `python -m scripts.train_diffusion --config configs/diffusion_control.yaml --seed 42 --max-epochs 2` exécutée à `f84e37241fbd790acc20c10e91a4b074e078d63f` sur arbre propre.
  - `python -m scripts.verify_week4_runs --runs-csv results/week4/control/runs.csv --config configs/diffusion_control.yaml --checkpoints-dir checkpoints/diffusion_control --manifest-out results/week4/checkpoints_sha256.csv` → code 0, 4 fichiers.
- **Mesures :** époque 1 `nelbo_val_per_token = 2.954652`, `nelbo_val = 65.488203`, `elapsed_s = 768.67` ; époque 2 `nelbo_val_per_token = 2.801582`, `nelbo_val = 62.163852`, `elapsed_s = 777.93` ; `git_dirty = False`, `git_commit = f84e37241fbd`, Python 3.14.3, PyTorch 2.12.0+cpu, CPU.
- **Provenance :** `PROVENANCE.md` section « Correction PR 29 — run de contrôle propre du 25 décembre 2026 » (config canonique `d5a04474...`, hashes du run, manifeste, checkpoints, ablation, figures, normalisation LF). Les empreintes de Yassine (#30) sont conservées ; l'ancienne section `be4684d` / `5a728a9` reste comme historique explicitement supersédé.
- **Acceptation :**
  - `python -c "import pandas as pd; r=pd.read_csv('results/week4/control/runs.csv').iloc[0]; print(r.git_dirty, r.git_commit)"` → `False f84e37241fbd`
  - `git merge-base --is-ancestor f84e37241fbd790acc20c10e91a4b074e078d63f HEAD` → code 0
  - `verify_week4_runs` → code 0, `Manifeste verifie (4 fichiers)`.

## B3 - `w_t` : `T/t` contre `1/t` — CORRIGÉ (erratum spec à porter par le coordinateur)

- **Commit :** `d98c71e` (`fix(s4): B3 - verrouiller l'estimateur MC de w_t et documenter l'erratum`).
- **Fichiers :** `tests/test_diffusion.py`, `Docs/Semaine4_rapport.md`.
- **Correction :** aucun changement de poids ; ajout du test `test_estimateur_mc_absorbant_predicteur_constant` (V = 24, T = 4, ce = ln 24 = 3.178054 : exact 3.178054, `E[T/t]` 3.178054, `E[1/t]` 0.794513) ; paragraphe de convention dans le rapport avec les valeurs `2.954652 / 50 = 0.059093` et les plafonds autorégressifs.
- **Spec :** `Docs/Semaine4_peptides_peplib_4etudiants.md:249` non modifiée (hors périmètre) ; erratum demandé au coordinateur.
- **Acceptation :** `python -m pytest tests/test_diffusion.py -q -k weight` → `4 passed in 10.90s` (avant fusion) ; le test reste vert dans la suite complète.

## B4 - « Ablation T » invalide — CORRIGÉ

- **Commits :** `17c0aa4` (API/script/figure multi-répétitions), `39a84fc` (résultats), `2bb1b54` (rapport, CSV LF).
- **Fichiers :** `peplib/diffusion_sampling.py`, `scripts/run_ablation_T.py`, `scripts/plot_week4_youssef.py`, `tests/test_diffusion_sampling.py`, `results/week4/ablation_T.csv`, `results/week4/ablation_T_summary.csv`, `results/week4/visuals/ablation_T.png`, `Docs/Semaine4_rapport.md`.
- **Commande :** `python -m scripts.run_ablation_T --checkpoint checkpoints/diffusion_control/seed_42/epoch_001.pt --T-values 10 25 50 100 --seeds 42 43 44 --out results/week4/ablation_T.csv --summary-out results/week4/ablation_T_summary.csv`.
- **Mesures (même checkpoint époque 1, même split validation, 3 répétitions par T, `ddof = 1`) :**

| T | n | `nelbo_val_per_token` moyenne ± écart-type | `nelbo_val` moyenne ± écart-type |
|---:|---:|---:|---:|
| 10 | 3 | 2.993570 ± 0.016739 | 66.250754 ± 0.386882 |
| 25 | 3 | 3.011991 ± 0.021589 | 66.660361 ± 0.465083 |
| 50 | 3 | 2.996456 ± 0.024869 | 66.281399 ± 0.541949 |
| 100 | 3 | 2.987782 ± 0.021574 | 66.112510 ± 0.498883 |

- **Conclusion :** l'étendue des moyennes (`0.024209`) ne dépasse pas les écarts-types inter-tirages (`0.016739` à `0.024869`) ; aucune conclusion sur un effet de `T` n'est tirée. Le rapport précise que la mesure porte sur la borne NELBO à modèle fixé, pas sur la qualité de génération.
- **Acceptation :** `python -c "import pandas as pd; d=pd.read_csv('results/week4/ablation_T.csv'); print(d.groupby('T').size().to_dict())"` → `{10: 3, 25: 3, 50: 3, 100: 3}` ; test ajouté `test_ablation_T_detailed_repetitions_par_T` ; suite complète verte.

## B5 - Rapport contradictoire et formule de tirage fausse — CORRIGÉ

- **Commits :** `94bfad2` (correction initiale), `94125e1` (fusion #30), `2bb1b54` (chiffres finaux et rapport fusionné).
- **Fichiers :** `Docs/Semaine4_rapport.md`.
- **Correction :** contradictions T73/T75/T76/T78/T81 mises à jour ; T81 retiré du titre ; formule `softmax(logits/temperature)` avec `temperature = 1.0` (`peplib/diffusion_sampling.py:125`) ; chiffres du run contrôle et de l'ablation remplacés par les mesures régénérées.
- **Après fusion #30 :** le rapport conserve les sections de Yassine (`a170d4d`) et la section D3PM de Youssef.
- **Acceptation :** `git grep -n "softmax" Docs/Semaine4_rapport.md` → `softmax(logits/temperature)` ; plus aucune mention de T73/T75/T76/T78 « non disponibles » ; chaque chiffre du rapport provient d'un CSV de la branche.

## Vérification finale (après fusion de `main` #30)

- `python -m pytest -q` dans le worktree → **834 passed in 199.17s (0:03:19)** (Python 3.14.3, PyTorch 2.12.0+cpu).
- `git merge origin/main` (commit `94125e1`) sans conflit ; `main` non modifiée par cette branche.
- Aucune modification de `data/`, `peplib/tokenizer.py`, aucun checkpoint volumineux commité ; CSV `results/week4` en LF ; `git diff --check` propre.
- Commits à pousser sur `feat/S4-youssef-d3pm` (pas de force, pas de rebase) ; merge final réservé au coordinateur après relecture.
