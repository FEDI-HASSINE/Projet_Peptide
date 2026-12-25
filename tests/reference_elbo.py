"""T74/T77. Référence indépendante par énumération sur deux symboles abstraits."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import fsum, inf, log, prod

A, B, MASK = range(3)
TOKENS = (A, B, MASK)
SEQUENCE = (A, B)
STATES = tuple(product(TOKENS, repeat=len(SEQUENCE)))
T = 2
UNIFORM = ((F(1, 2), F(1, 2)), (F(1, 2), F(1, 2)))
BIASED = ((F(3, 4), F(2, 3)), (F(2, 3), F(1, 4)))


def negative_log_probability(probability):
    """Retourne −ln(p), avec +∞ sur un événement impossible."""
    if not 0 <= probability <= 1:
        raise ValueError("La probabilité doit être dans [0, 1].")
    return -log(probability) if probability else inf


def transition_matrix(kind, keep):
    """Q_t avec conservation locale keep et ordre (A, B, MASK)."""
    if not 0 <= keep <= 1:
        raise ValueError("La conservation locale doit être dans [0, 1].")
    keep = F(keep)
    if kind == "absorbing":
        return ((keep, 0, 1 - keep), (0, keep, 1 - keep), (0, 0, 1))
    if kind == "uniform":
        redraw = (1 - keep) / 2
        return ((keep + redraw, redraw, 0), (redraw, keep + redraw, 0), (0, 0, 1))
    raise ValueError("Transition inconnue.")


def forward_matrices(kind, steps=T):
    """Avec α_t = 1 − t/T en marginal, Q_t conserve avec α_t / α_{t−1}."""
    if steps < 1:
        raise ValueError("T doit être positif.")
    return tuple(transition_matrix(kind, F(steps - t, steps - t + 1))
                 for t in range(1, steps + 1))


def cumulative_matrices(matrices):
    """Produit explicite I, Q_1, Q_1 Q_2, … dans la convention des vecteurs lignes."""
    cumulative = [tuple(tuple(int(i == j) for j in TOKENS) for i in TOKENS)]
    for matrix in matrices:
        previous = cumulative[-1]
        cumulative.append(tuple(
            tuple(sum(previous[i][k] * matrix[k][j] for k in TOKENS) for j in TOKENS)
            for i in TOKENS
        ))
    return tuple(cumulative)


def posterior(cumulative_previous, matrix, original, observed):
    """Posterior exact sur le support, via la règle de Bayes."""
    joint = tuple(cumulative_previous[original][i] * matrix[i][observed] for i in TOKENS)
    mass = sum(joint)
    if not mass:
        raise ValueError("Observation de probabilité nulle.")
    return tuple(F(p) / mass for p in joint)


def _reverse_row(cumulative_previous, matrix, observed, target, confidence):
    # Équation (4) de D3PM : moyenne des postérieurs q(x_{t-1} | x_t, x_0=a)
    # pondérée par la tête p_theta(x_0=a | x_t), puis normalisée.
    prediction = {target: confidence, 1 - target: 1 - confidence}
    mass_by_origin = {
        a: sum(cumulative_previous[a][k] * matrix[k][observed] for k in TOKENS)
        for a in (A, B)
    }
    joint = tuple(
        sum(
            matrix[i][observed] * prediction[a] * cumulative_previous[a][i] / mass_by_origin[a]
            for a in (A, B)
            if mass_by_origin[a]
        )
        for i in TOKENS
    )
    mass = sum(joint)
    return tuple(p / mass for p in joint) if mass else (0, 0, 0)


def _sequence_transition(matrix, source, target):
    return prod(matrix[a][b] for a, b in zip(source, target, strict=True))


def _forward_path(matrices, path):
    return prod(_sequence_transition(matrix, source, target)
                for matrix, source, target in zip(matrices, path[:-1], path[1:], strict=True))


@dataclass(frozen=True)
class ToyResult:
    nll: float
    nelbo: float
    step_terms: tuple[float, ...]
    auxiliary_ce: float
    likelihood: F

    @property
    def timestep_mean(self):
        """Objectif moyen du planning, hors prior terminal nul pour ce jouet."""
        return fsum(self.step_terms) / T

    def hybrid(self, lambda_ce):
        """NELBO exact + λ fois la CE auxiliaire moyenne sur les pas."""
        if not 0 <= lambda_ce < inf:
            raise ValueError("λ doit être fini et positif ou nul.")
        return self.nelbo if lambda_ce == 0 else self.nelbo + lambda_ce * self.auxiliary_ce


def evaluate_toy(kind, confidence):
    """Somme q et p sur les 3^(L·T) trajectoires, sans échantillonnage.

    confidence[t-1][i] fixe la masse de la tête x₀ sur le symbole correct.
    Les probabilités sont rationnelles. Seuls les logarithmes sont flottants.
    """
    if len(confidence) != T or any(len(row) != len(SEQUENCE) for row in confidence):
        raise ValueError("Il faut une confiance par pas et par position.")
    if any(not 0 <= p <= 1 for row in confidence for p in row):
        raise ValueError("Confiance hors de [0, 1].")
    confidence = tuple(tuple(F(p) for p in row) for row in confidence)
    matrices = forward_matrices(kind)
    cumulative = cumulative_matrices(matrices)
    # À T, la loi terminale ne dépend plus de x₀. On la prend pour prior.
    prior = cumulative[-1]
    assert prior[A] == prior[B]
    reverse = [
        {
            observed: tuple(
                _reverse_row(previous, matrix, token, SEQUENCE[i], probabilities[i])
                for i, token in enumerate(observed)
            )
            for observed in STATES
        }
        for previous, matrix, probabilities in zip(cumulative[:-1], matrices, confidence, strict=True)
    ]

    likelihood = F(0)
    forward_total = F(0)
    path_nelbo = []
    terms = [[] for _ in matrices]
    for tail in product(STATES, repeat=T):
        path = (SEQUENCE, *tail)
        q_path = _forward_path(matrices, path)
        p_steps = tuple(
            prod(row[token] for row, token in zip(table[observed], previous, strict=True))
            for table, previous, observed in zip(reverse, path[:-1], path[1:], strict=True)
        )
        p_path = _sequence_transition(prior, SEQUENCE, path[-1]) * prod(p_steps)
        likelihood += p_path
        if not q_path:
            continue
        forward_total += q_path
        path_nelbo.append(float(q_path) * (log(q_path) - log(p_path) if p_path else inf))
        for t, (previous, observed, p_step) in enumerate(
            zip(path[:-1], path[1:], p_steps, strict=True)
        ):
            q_step = prod(
                posterior(cumulative[t], matrices[t], x0, xt)[xt_prev]
                for x0, xt, xt_prev in zip(SEQUENCE, observed, previous, strict=True)
            )
            terms[t].append(float(q_path) * (log(q_step) - log(p_step) if p_step else inf))
    assert forward_total == 1

    # La tête jouet est indépendante de x_t. Sa CE porte sur les deux positions,
    # même quand les deux symboles sont visibles.
    auxiliary_ce = fsum(negative_log_probability(p) for row in confidence for p in row) / T
    return ToyResult(negative_log_probability(likelihood), fsum(path_nelbo),
                     tuple(fsum(term) for term in terms), auxiliary_ce, likelihood)


def absorbing_mask_expectation(confidence):
    """Deuxième calcul pour l'absorbant, par somme sur les seuls masques possibles."""
    terms = []
    for t, probabilities in enumerate(confidence, start=1):
        masked = F(t, len(confidence))
        losses = []
        for mask in product((False, True), repeat=len(SEQUENCE)):
            mass = prod(masked if hidden else 1 - masked for hidden in mask)
            if mass:
                loss = fsum(negative_log_probability(p)
                            for p, hidden in zip(probabilities, mask, strict=True) if hidden)
                losses.append(float(mass / t) * loss)
        terms.append(fsum(losses))
    return tuple(terms)


def main():
    for kind in ("absorbing", "uniform"):
        for label, confidence in (("uniforme", UNIFORM), ("biaisée", BIASED)):
            result = evaluate_toy(kind, confidence)
            print(f"{kind} / tête {label} : p(x0)={result.likelihood}, "
                  f"NLL={result.nll:.12f}, NELBO={result.nelbo:.12f}, "
                  f"moyenne_t={result.timestep_mean:.12f}, CE={result.auxiliary_ce:.12f}, "
                  f"hybride(0.001)={result.hybrid(0.001):.12f}")


if __name__ == "__main__":
    main()
