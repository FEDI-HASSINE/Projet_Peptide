from fractions import Fraction as F
from math import inf, log

import pytest

from reference_elbo import (
    A, B, BIASED, MASK, TOKENS, UNIFORM, absorbing_mask_expectation,
    cumulative_matrices, evaluate_toy, forward_matrices, posterior, transition_matrix,
)

TOL = 1e-12


@pytest.mark.parametrize("kind", ["absorbing", "uniform"])
def test_linearity_is_cumulative_and_rows_are_stochastic(kind):
    steps = 3
    matrices = forward_matrices(kind, steps)
    cumulative = cumulative_matrices(matrices)
    assert cumulative[0] == transition_matrix(kind, F(1))
    for t, matrix in enumerate(matrices, start=1):
        assert all(sum(row) == 1 and all(0 <= p <= 1 for p in row) for row in matrix)
        assert matrix[MASK] == (0, 0, 1)
        assert cumulative[t] == transition_matrix(kind, F(steps - t, steps))
        if kind == "uniform":
            assert all(matrix[a][MASK] == 0 for a in (A, B))
    # Multiplier Q_2 par 1/3 au lieu de (1/3)/(2/3) donnerait 2/9 au pas 2.
    assert cumulative[2] != transition_matrix(kind, F(2, 9))


def test_absorbing_posterior_and_reveal_weight_at_every_step():
    matrices = forward_matrices("absorbing", 50)
    cumulative = cumulative_matrices(matrices)
    for t, matrix in enumerate(matrices, start=1):
        assert posterior(cumulative[t - 1], matrix, A, MASK) == (F(1, t), 0, 1 - F(1, t))
    assert posterior(cumulative[0], matrices[0], A, A) == (1, 0, 0)
    with pytest.raises(ValueError, match="nulle"):
        posterior(cumulative[0], matrices[0], A, B)


def test_uniform_posterior_on_replaced_and_unchanged_symbols():
    first, second = forward_matrices("uniform")
    identity, first_marginal, _ = cumulative_matrices((first, second))
    assert posterior(identity, first, A, B) == (1, 0, 0)
    for observed in (A, B):
        assert posterior(first_marginal, second, A, observed) == (F(3, 4), F(1, 4), 0)


@pytest.mark.parametrize("confidence", [UNIFORM, BIASED])
def test_absorbing_reference_matches_manual_mask_sum(confidence):
    result = evaluate_toy("absorbing", confidence)
    # t=1 : ∅, 1, 2 et 1+2 ont chacun probabilité 1/4. w_1=1.
    # t=2 : le masque double a probabilité 1. w_2=1/2.
    expected = tuple(-log(p_a * p_b) / 2 for p_a, p_b in confidence)
    assert absorbing_mask_expectation(confidence) == pytest.approx(expected, abs=TOL, rel=0)
    assert result.step_terms == pytest.approx(expected, abs=TOL, rel=0)
    assert result.nelbo == pytest.approx(sum(expected), abs=TOL, rel=0)


@pytest.mark.parametrize("kind, confidence, likelihood", [
    ("absorbing", UNIFORM, F(1, 4)),
    ("absorbing", BIASED, (F(3, 4) + F(2, 3)) / 2 * (F(2, 3) + F(1, 4)) / 2),
    ("uniform", UNIFORM, F(1, 4)),
    # x_1=A ou B. Pour la première position, probabilité 7/12 de A,
    # puis 9/10 de A si A était visible, 1/2 sinon. Pour la seconde,
    # probabilité 3/8 de B, puis 6/7 ou 2/5 selon le symbole visible.
    ("uniform", BIASED, (F(7, 12) * F(9, 10) + F(5, 12) * F(1, 2))
                       * (F(3, 8) * F(6, 7) + F(5, 8) * F(2, 5))),
])
def test_bound_on_same_reverse_model(kind, confidence, likelihood):
    result = evaluate_toy(kind, confidence)
    assert result.likelihood == likelihood
    assert result.nll == pytest.approx(-log(likelihood), abs=TOL, rel=0)
    assert sum(result.step_terms) == pytest.approx(result.nelbo, abs=TOL, rel=0)
    assert result.nelbo + TOL >= result.nll
    if confidence == UNIFORM:
        assert result.nelbo == pytest.approx(result.nll, abs=TOL, rel=0)
        assert result.timestep_mean < result.nll
    else:
        assert result.nelbo > result.nll


def test_uniform_loss_counts_replaced_symbols_even_without_masks():
    result = evaluate_toy("uniform", UNIFORM)
    assert result.step_terms[0] == pytest.approx(-2 * (0.75 * log(0.75) + 0.25 * log(0.25)),
                                                abs=TOL, rel=0)
    assert result.step_terms[1] > 0


@pytest.mark.parametrize("kind", ["absorbing", "uniform"])
def test_auxiliary_ce_contains_visible_positions_and_lambda_is_separate(kind):
    result = evaluate_toy(kind, BIASED)
    expected = -log(F(3, 4) * F(2, 3) * F(2, 3) * F(1, 4)) / 2
    assert result.auxiliary_ce == pytest.approx(expected, abs=TOL, rel=0)
    assert result.hybrid(0) == result.nelbo
    assert result.hybrid(0.001) == pytest.approx(result.nelbo + 0.001 * expected, abs=TOL, rel=0)
    with pytest.raises(ValueError):
        result.hybrid(-0.001)


def test_zero_probability_yields_infinite_loss_without_smoothing():
    result = evaluate_toy("absorbing", ((0, 1), (0, 1)))
    assert result.likelihood == 0
    assert result.nll == result.nelbo == result.hybrid(0) == inf


def test_perfect_absorbing_head_has_zero_loss():
    result = evaluate_toy("absorbing", ((1, 1), (1, 1)))
    assert result.likelihood == 1
    assert result.nll == result.nelbo == result.auxiliary_ce == 0
