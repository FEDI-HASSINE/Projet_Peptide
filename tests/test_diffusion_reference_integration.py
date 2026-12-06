"""Vérification croisée T73/T76. L'oracle reste indépendant de la production."""

from itertools import product
from math import fsum, prod

import pytest
import torch

from reference_elbo import (
    BIASED, MASK, SEQUENCE, TOKENS, cumulative_matrices, evaluate_toy, forward_matrices, posterior,
)

d3pm = pytest.importorskip("peplib.diffusion", reason="T73 n'est pas intégré sur cette branche")
TOL = 1e-12


@pytest.mark.parametrize("kind", ["absorbing", "uniform"])
def test_t73_matrices_and_all_reachable_toy_posteriors(kind):
    steps = 3
    exact_steps = forward_matrices(kind, steps)
    exact_cumulative = cumulative_matrices(exact_steps)
    alpha_bar = d3pm.linear_schedule(steps, dtype=torch.float64)
    matrices = torch.stack([
        d3pm.transition_matrix(kind, float(keep), V=len(TOKENS), mask_id=MASK, protected_ids=())
        for keep in alpha_bar[1:] / alpha_bar[:-1]
    ])
    cumulative = d3pm.build_Qbar_matrices(steps, Qt=matrices)
    torch.testing.assert_close(matrices, torch.tensor(exact_steps, dtype=torch.float64), rtol=0, atol=TOL)
    torch.testing.assert_close(
        cumulative, torch.tensor(exact_cumulative, dtype=torch.float64), rtol=0, atol=TOL,
    )
    cases = [(t, x0, xt) for t in range(1, steps + 1) for x0 in TOKENS for xt in TOKENS
             if exact_cumulative[t][x0][xt]]
    times, original, observed = (torch.tensor(column) for column in zip(*cases, strict=True))
    actual = d3pm.q_posterior_matrix(observed[:, None], original[:, None], times, matrices, cumulative)
    expected = [posterior(exact_cumulative[t - 1], exact_steps[t - 1], x0, xt)
                for t, x0, xt in cases]
    torch.testing.assert_close(actual[:, 0], torch.tensor(expected, dtype=torch.float64), rtol=0, atol=TOL)


def test_t73_absorbing_weights_include_uniform_timestep_correction():
    steps = 50
    expected = 1 / torch.arange(1, steps + 1, dtype=torch.float64)
    torch.testing.assert_close(d3pm.step_weights(steps, dtype=torch.float64), expected, rtol=0, atol=TOL)
    torch.testing.assert_close(
        d3pm.compute_weights(steps, dtype=torch.float64), steps * expected, rtol=0, atol=TOL,
    )


@pytest.mark.parametrize("kind", ["absorbing", "uniform"])
def test_t76_expected_loss_matches_reference_decoder(kind, monkeypatch):
    train = pytest.importorskip("peplib.diffusion_train", reason="T76 n'est pas intégré")
    steps = 2
    matrices = forward_matrices(kind)
    marginals = cumulative_matrices(matrices)
    qt = torch.tensor(matrices, dtype=torch.float64)
    qbar = torch.tensor(marginals, dtype=torch.float64)
    expected = evaluate_toy(kind, BIASED)
    alpha = d3pm.linear_schedule(steps, dtype=torch.float64)
    weights = d3pm.compute_weights(steps, dtype=torch.float64)
    x0 = torch.tensor([SEQUENCE])
    cpu = torch.device("cpu")
    nelbo_terms, ce_terms, hybrid_terms = [], [], []
    for t, confidences in enumerate(BIASED, start=1):
        rows = [[p, 1 - p] if token == 0 else [1 - p, p]
                for p, token in zip(confidences, SEQUENCE, strict=True)]
        if kind == "uniform":
            rows = [row + [0] for row in rows]
        logits = torch.tensor([rows], dtype=torch.float64).log()

        def fixed_head(_x_t, _time):
            return logits

        for state in product(TOKENS, repeat=len(SEQUENCE)):
            mass = prod(marginals[t][original][observed]
                        for original, observed in zip(SEQUENCE, state, strict=True))
            if not mass:
                continue
            noisy = torch.tensor([[d3pm.MASK_ID if kind == "absorbing" and token == MASK else token
                                   for token in state]])

            def fixed_forward(*_args, **_kwargs):
                return noisy

            sampler = "q_forward" if kind == "absorbing" else "q_sample"
            monkeypatch.setattr(train, sampler, fixed_forward)
            options = dict(transition=kind, Qt=qt, Qbar=qbar, t_override=torch.tensor([t]))
            loss, nelbo, _, ce = train.compute_hybrid_loss(fixed_head, x0, steps, alpha, weights, cpu,
                                                          lambda_ce=0, **options)
            hybrid, *_ = train.compute_hybrid_loss(fixed_head, x0, steps, alpha, weights, cpu,
                                                    lambda_ce=0.001, **options)
            assert loss.item() == nelbo.item()
            nelbo_terms.append(float(mass) * nelbo.item() / steps)
            ce_terms.append(float(mass) * ce.item() / steps)
            hybrid_terms.append(float(mass) * hybrid.item() / steps)

    width = len(SEQUENCE)
    assert fsum(ce_terms) == pytest.approx(expected.auxiliary_ce / width, abs=TOL, rel=0)
    assert fsum(nelbo_terms) == pytest.approx(expected.nelbo / width, abs=TOL, rel=0)
    assert fsum(hybrid_terms) == pytest.approx(expected.hybrid(0.001) / width, abs=TOL, rel=0)
