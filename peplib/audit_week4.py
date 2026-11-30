"""Audit T83 local. Seuls les agregats du groupe admissible sont retournes.

La memoire est mesuree avec la metrique officielle S3 ``best_min``
(identite ET couverture sur la meme paire, prefiltre k-mers), jamais
avec l'identite brute sur fragments sans gaps.
"""
from collections import Counter

from scipy.stats import binomtest

from peplib.fuite import candidats_val_train, meilleures_paires
from peplib.tokenizer_diffusion import encode


def memorization_report(records, train, flags):
    """Joint le registre v02 par sequence. Toute absence ou ambiguite exclut.

    Calcule le meilleur best_min par sequence generee contre le train :
    prefiltre k-mers (T23), puis Smith-Waterman uniquement sur les paires
    candidates. Les sequences copiees exactement dans le train obtiennent
    best_min = 1.0 sans appel a Smith-Waterman.

    Retourne uniquement des agregats, jamais de sequence individuelle.
    """
    # Statut par sequence dans le registre v02 ; un signale prevaut.
    statuses = {}
    for sequence, status in flags[["sequence", "toxicity_status"]].itertuples(index=False, name=None):
        eligible = isinstance(status, str) and status == "not_flagged_by_uniprot"
        statuses[sequence] = statuses.get(sequence, True) and eligible

    # Premiere passe : toute sequence signalee dans records exclut toutes ses occurrences.
    flagged_sequences = set()
    for sequence, flag in records[["sequence", "toxin_flag"]].itertuples(index=False, name=None):
        if flag is not False:
            flagged_sequences.add(sequence)

    # Deuxieme passe : construire la liste admissible.
    admissible = []
    excluded = 0
    for sequence, flag in records[["sequence", "toxin_flag"]].itertuples(index=False, name=None):
        if sequence in flagged_sequences:
            excluded += 1
            continue
        if not statuses.get(sequence, False):
            excluded += 1
            continue
        if not sequence:
            raise ValueError("Sequence vide")
        encode(sequence)  # valide l'alphabet S4
        admissible.append(sequence)

    n_eligible = len(admissible)
    references = list(dict.fromkeys(train))  # deduplique, garde l'ordre
    if not references:
        raise ValueError("Referencestrain non vides requises")
    ref_set = set(references)
    for reference in references:
        encode(reference)  # valide l'alphabet S4

    if n_eligible == 0:
        return {"n_eligible": 0, "n_excluded": excluded, "n_ge_90": 0,
                "fraction_ge_90": None, "wilson_95": None,
                "identity_deciles": [0] * 11}

    # Prefiltre k-mers sur toutes les sequences d'un coup (borne sonore S3).
    candidates = candidats_val_train(admissible, references, tau=0.70, k=3)
    # Sequences courtes (< 3 residus) : pas de 3-mer, comparer a tout le train.
    for i, seq_gen in enumerate(admissible):
        if len(seq_gen) < 3:
            candidates.update((i, j) for j in range(len(references)))
    for j, seq_train in enumerate(references):
        if len(seq_train) < 3:
            candidates.update((i, j) for i in range(len(admissible)))

    if candidates:
        details = meilleures_paires(admissible, references, candidates)
        best_by_index = dict(zip(details.index, details["best_min"].astype(float)))
    else:
        best_by_index = {}

    # Aggregats : jamais de sequence individuelle exposee.
    histogram = Counter()
    n = hits = 0
    for i, seq_gen in enumerate(admissible):
        if seq_gen in ref_set:
            best_min = 1.0
        elif i in best_by_index:
            best_min = float(best_by_index[i])
        else:
            best_min = 0.0
        histogram[int(best_min * 10)] += 1
        hits += int(best_min >= 0.90)
        n += 1

    interval = binomtest(hits, n).proportion_ci(method="wilson") if n else None
    return {"n_eligible": n_eligible, "n_excluded": excluded, "n_ge_90": hits,
            "fraction_ge_90": hits / n if n else None,
            "wilson_95": tuple(interval) if interval else None,
            "identity_deciles": [histogram[i] for i in range(11)]}
