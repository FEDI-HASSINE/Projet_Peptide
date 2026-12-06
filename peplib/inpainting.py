"""Contrôles de conservation pour des traces d'inpainting discrètes."""

from collections.abc import Mapping, Sequence


def validate_fixed_positions(
    trace: Sequence[Sequence[str]],
    fixed: Mapping[int, str],
    *,
    mask_token: str,
    eos_token: str,
) -> None:
    """Vérifie chaque étape, puis la conservation après troncature au premier EOS.

    La trace contient le canevas initial, les entrées successives du modèle
    et la sortie finale de même largeur, avant décodage. Une violation lève
    une erreur qui indique l'étape et la position.
    """
    if len(trace) < 2 or not fixed or mask_token == eos_token:
        raise ValueError("Le contrôle exige un début, une sortie et des positions fixées.")
    width = len(trace[0])
    for position, token in fixed.items():
        if not 0 <= position < width or token in (mask_token, eos_token):
            raise ValueError(f"Position fixée invalide : {position}.")
    for step, state in enumerate(trace):
        if len(state) != width:
            raise ValueError(f"Largeur incohérente à l'étape {step}.")
        for position, token in fixed.items():
            if state[position] != token:
                raise ValueError(f"Position {position} altérée à l'étape {step}.")
    for position, token in enumerate(trace[0]):
        if position not in fixed and token != mask_token:
            raise ValueError(f"Position libre {position} visible au départ.")

    final = trace[-1]
    if mask_token in final:
        raise ValueError("Masque résiduel dans la sortie finale.")
    if eos_token not in final:
        raise ValueError("EOS absent de la sortie finale.")
    if max(fixed) >= final.index(eos_token):
        raise ValueError("EOS final tronque au moins une position fixée.")
