# Bilan semaine 4 de Yassine Achour

**6 décembre 2026.** T71 et T72 sont validées. La référence de mémorisation de validation est disponible. La clôture collective attend les agrégats comparables des générations, les mesures qualité/coût par blocs et la décision de Fedi sur le protocole. La PR 28 de Yassine a été fusionnée le 30 novembre. Cette livraison part de `ca65e70`. La PR 29 de Youssef, examinée à `be4684d`, est ouverte. [Rapport scientifique](Semaine4_rapport.md) · [Provenance](../PROVENANCE.md)

## Responsabilités de Yassine

| Tâche | État | Preuve | Action restante |
|---|---|---|---|
| T71 | DONE | 38 336 allers-retours S3/S4, indices des vingt symboles figés, entrée vide rejetée | Relecture de la PR |
| T72 | DONE | 50 × 100 000 positions synthétiques dans les intervalles prédictifs, 10 000 lots avec tokens protégés, test de répétabilité et adaptateur (B, 51) vérifié | Relecture de la figure |
| T79 | PARTIAL | Compteur réel sur module identité, interface et décodeur T78 vérifiés, tableau qualité/coût préparé | Obtenir les agrégats par K et la comparaison à K = T |
| T83 | PARTIAL | Référence val/train à 0,90, 0/297, IC 95 % [0 % ; 1,277 %]. Doublons signalés et statuts inconnus exclus dans les tests | Recevoir les agrégats AR et diffusion filtrés avec la même convention et documenter les exclusions |
| T87 | PARTIAL | Section données, figures régénérées, revue S3, rapprochement des configurations et des manifestes | Intégrer les résultats définitifs, vérifier les poids privés et faire relire |

## Vérification des décisions et dépendances de l’équipe

| Tâche | Responsable | Éléments vérifiés et validation restante |
|---|---|---|
| T69 | Fedi | Les trois CSV S3 sont sur main. Le tag disponible est `v0.3-semaine3` sur `7ee2040`. Le rapport S3 affiche encore 19,49 comme barre à battre. Réconcilier avec la référence positionnelle 18,6461. |
| T70 | Fedi et tous | Protocole v2 du 01/12, quatre cases de signature vides. Le tableau inverse Données et Modèles. Corriger les rôles et documenter la date réelle de relecture par rapport au run du 04/12. |
| T73 | Youssef | Ancienne branche `5a728a9`, version D3PM sur `be4684d`. Tests matriciels des transitions absorbante et uniforme, normalisation, produits cumulés et posterior vérifiés. Relecture de la PR 29. |
| T74, T77 | Sofiene | Aucun artefact indépendant identifié pour le calcul manuel ELBO et la borne NELBO ≥ NLL sur jouet. Les tests internes de la PR 29 ne constituent pas cette double validation. |
| T75 | Youssef | Modèle bidirectionnel et tests présents dans la PR 29. Aucun entraînement relancé pendant cet audit. |
| T76 | Youssef | Perte hybride et boucle présentes. Tests ciblés de λ = 0, padding et finitude de la variante uniforme réussis. Une époque de contrôle tracée. |
| T78 | Youssef | Interfaces ancestrales et validation du décodage présentes. Les tests de format du décodeur passent. Aucun échantillonnage exécuté par Yassine. |
| T80 | Sofiene | Aucun module ou agrégat S4 de conservation de motif identifié dans les branches S4 récupérées. |
| T81 | Youssef | Contrôle graine 42. Manifeste de trois checkpoints. Les runs principaux 42/43/44 et leurs poids vérifiables restent à fournir. |
| T82, T85 | Sofiene | Le résumé S3 décrit six runs. Aucun résumé S4 homologue ni inspection qualitative S4 documentée dans les références examinées. |
| T84 | Fedi | Budgets S3 recomptés. Un run de contrôle S4 ne suffit pas au tableau d’équité signé. |
| T86 | Fedi | Verrou S4 absent des artefacts examinés. Test réservé au coordinateur. |
| T88 | Fedi et tous | Le CSV de Youssef consigne deux trajectoires CPU identiques sur 512 lignes, deux époques, graine 42. Relecture, matrice de versions de Python et tag v0.4 restent ouverts. |
| T89 | Youssef et Sofiene | `ablation_T.csv` comporte quatre lignes absorbantes à graine 42. `ablation_qt.csv` et sa figure sont absents. Le schéma attendu associe transition, lambda_ce, seed, nelbo_val_per_token, n_params, elapsed_s et git_commit à chaque variante. Aucun résultat uniforme ou balayage de λ déduit de l’ablation T. |

Le [rapport](Semaine4_rapport.md) traite les trois autres décisions du 1er décembre. Il documente les PLM, les onze proxys et l’écart S3 de 0,2054 de perplexité. Les nombres de paramètres recalculés et les temps observés permettent de situer cet écart. La différence de budget demeure une hypothèse explicative.

## Vérifications et fichiers livrés

| Chemins | Modification |
|---|---|
| `peplib/tokenizer_diffusion.py`, `peplib/diffusion_data.py` | Rejet des entrées vides et erreur explicite sur un T invalide |
| `tests/test_tokenizer_diffusion.py`, `tests/test_diffusion_data.py`, `tests/test_audit_week4.py` | Correspondances historiques, entrées invalides, exclusion et sortie agrégée vide |
| `scripts/check_masking_s4.py`, `.gitattributes` | Export UTF-8/LF reproductible sous Windows |
| `scripts/report_week4_data.py` | Jointure auditée depuis le cliché S2 et figures issues des CSV |
| `results/week4/masking_control.csv`, `results/week4/validation_reference.csv` | Tableau synthétique corrigé et référence de validation |
| `results/week4/visuals/1_schedule_masquage.png`, `results/week4/visuals/courbes_s3_validation.png` | Fréquences synthétiques et cinq dernières époques S3 par graine |
| `PROVENANCE.md`, `Docs/Semaine4_rapport.md`, `Docs/YASSINE_BILAN_SEMAINE4.md` | Origines, limites, résultats et transmission |

Les deux documents S4 fournis dans Téléchargements, la spécification et le planning du dépôt, README, PROVENANCE et le protocole v2 ont été examinés. AGENTS.md a été retiré du suivi et sa version historique est disponible dans le parent de `64f4180`. Aucun DECISIONS.md courant ni compte rendu autonome daté du 1er décembre identifié. Le planning et le journal du protocole consignent les décisions. Le fichier local non suivi `peplib/test_download_challenge.py` est resté en dehors de cette livraison.

**397 tests réussis, 0 échec, 0 ignoré sur les sélections finales**, dont 353 sur la branche de livraison et 44 sur le code de la PR 29 (41 processus/config/perte, 3 formats du décodeur). Les essais initiaux ont produit cinq erreurs de création de fichiers temporaires sur la branche et une sur la PR 29. Les sélections ont été relancées dans des répertoires accessibles. Les reprises ne sont pas additionnées. Interpréteur local Python 3.13.14, PyTorch 2.14.1+cpu. Python 3.11 et 3.14 absents des installations locales identifiées. La version 3.14.2 mentionnée dans le run distant ne valide pas la suite sous 3.14.

Commandes exécutées depuis la racine avec le Python du venv, les commandes pytest distantes depuis une extraction isolée des modules, configs et tests de `be4684d` :

~~~powershell
python -m pip check
python -m scripts.check_week4_artifacts
python -m scripts.check_masking_s4 --output results/week4/masking_control.csv
python -m scripts.report_week4_data
python -m pytest --basetemp=.venv/tmp-s4-final-91303 -q -p no:cacheprovider tests/test_tokenizer_diffusion.py tests/test_diffusion_data.py tests/test_audit_week4.py tests/test_tokenizer.py tests/test_biosafety.py tests/test_metrics_proximity.py tests/test_descriptors_spec.py tests/test_filters.py tests/test_align.py tests/test_traceability.py
python -m pytest --basetemp=tmp-final -q -p no:cacheprovider tests/test_diffusion.py tests/test_diffusion_train.py::TestDiffusionConfig tests/test_diffusion_train.py::TestHybridLoss::test_lambda_zero_egal_nelbo_pur_1e12 tests/test_diffusion_train.py::TestHybridLoss::test_padding_invariance_et_pad_bos_exclus tests/test_diffusion_train.py::TestHybridLoss::test_uniform_hybrid_loss_fini
python -m pytest -q -p no:cacheprovider tests/test_diffusion_sampling.py::TestDecodeDiffusionTokens
git diff --check
~~~

**Artefacts vérifiés.** Les SHA des splits train/val correspondent au manifeste v02. Les six SHA de checkpoints S3 concordent entre les deux tableaux S3. Les fichiers de poids privés restent indisponibles. Sur la PR 29, la configuration canonique de contrôle concorde avec l’unique ligne de run, dont l’arbre Git était modifié. Le manifeste distant a trois entrées et la preuve de reproductibilité CPU concerne uniquement le petit contrôle. La figure de pertes S3 reconstruite mesure 2 400 × 880 pixels, contre 1 200 × 900 pour la figure historique. La nouvelle figure utilise uniquement les cinq époques conservées par run. [Courbes reconstruites](../results/week4/visuals/courbes_s3_validation.png)

**Exports.** Les tableaux et figures ajoutés ne contiennent aucun exemple individuel. L’OCR de l’ancienne image S3 d’exemples a reconnu quatre chaînes de longueur admissible sans correspondance exacte signalée. Une telle lecture ne certifie ni la transcription ni l’annotation de tous les exemples. Cette image n’entre pas dans le support S4.

## Transmission

- **Fedi** peut relire la livraison, corriger les rôles et le seuil S3, consigner les signatures réelles et arbitrer la définition de T83. Le gel, T86, la fusion et le tag lui reviennent.
- **Youssef** peut rattacher les runs définitifs à un état Git reproductible, fournir les métadonnées et la vérification privée des checkpoints, puis livrer les agrégats T79 et T89 avec Sofiene.
- **Sofiene** peut fournir la référence indépendante T74/T77 et les tableaux agrégés T79/T82/T83, avec méthode, graines, effectifs, exclusions et intervalles. La distribution de validation et celles des générations doivent porter sur le même critère.

### Présentation orale en 30 secondes

« J’ai vérifié que les données restent lisibles par les modèles de semaine 3 et par la diffusion. Sur cinq millions de positions synthétiques, le masquage suit la fréquence prévue aux cinquante étapes. J’ai ensuite retrouvé la référence de validation face au train. Parmi les 297 séquences admissibles, aucune n’atteint le seuil de proximité de 0,90. Pour conclure sur la mémorisation du modèle, il nous manque la même mesure sur ses sorties. »

### Dix questions de M. Abdallah

1. **Pourquoi deux vocabulaires ?** Le modèle causal garde ses 23 identifiants historiques. La diffusion dispose d’une table séparée de 24 symboles, avec MASK à 23.
2. **Pourquoi 51 positions ?** Le format accepte jusqu’à 50 résidus suivis de EOS. PAD complète le lot et BOS reste réservé.
3. **Que prouve le contrôle de masquage ?** Sur des entiers jouets, les fréquences suivent t/50 avec la tolérance binomiale convenue. La reconstruction par un modèle demande une mesure distincte.
4. **Pourquoi compter les appels ?** K donne le nombre de vagues demandé. Le compteur enregistre le travail réellement effectué par le modèle sur le lot.
5. **Que signifie 0 sur 297 ?** Aucun cas admissible de validation n’atteint le seuil face au train. La borne supérieure de Wilson est de 1,277 %.
6. **Pourquoi exclure 1 798 lignes ?** Le registre exige une annotation explicitement négative et cohérente. L’absence d’annotation ne suffit pas.
7. **Peut-on conclure à l’innocuité ?** Un filtre documentaire peut manquer un risque. La conclusion biologique demanderait une validation expérimentale qualifiée.
8. **Que change D3PM ?** Le protocole demande deux transitions et une perte hybride. Les tests du code et la comparaison mesurée sur validation sont deux preuves distinctes.
9. **Pourquoi écarter les PP des PLM externes ?** Les objectifs, contextes conditionnels, corpus et vocabulaires diffèrent de ceux du modèle causal S3.
10. **Le LSTM est-il supérieur en général ?** Il obtient la plus faible PP sur chacune des trois graines disponibles. Les budgets diffèrent et l’historique des époques est tronqué.
