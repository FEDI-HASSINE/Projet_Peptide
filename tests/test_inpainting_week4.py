import pytest

from peplib.inpainting import validate_fixed_positions
from scripts.check_inpainting_week4 import EOS, FIXED, MASK, synthetic_traces


def test_conservation_for_200_abstract_traces():
    traces = list(synthetic_traces())
    assert len({tuple(trace[-1]) for trace in traces}) == 200
    for trace in traces:
        validate_fixed_positions(trace, FIXED, mask_token=MASK, eos_token=EOS)


@pytest.mark.parametrize("trace, message", [
    ([("carré", "?", "?"), ("?", "bleu", "?"), ("carré", "bleu", "|")], "étape 1"),
    ([("carré", "?", "?"), ("rouge", "bleu", "|")], "étape 1"),
    ([("carré", "?", "?"), ("carré", "bleu")], "Largeur"),
    ([("carré", "bleu", "?"), ("carré", "bleu", "|")], "visible au départ"),
    ([("carré", "?", "?"), ("carré", "?", "|")], "Masque résiduel"),
    ([("carré", "?", "?"), ("carré", "bleu", "rouge")], "EOS absent"),
])
def test_rejects_defective_traces(trace, message):
    with pytest.raises(ValueError, match=message):
        validate_fixed_positions(trace, {0: "carré"}, mask_token="?", eos_token="|")


def test_eos_before_fixed_position_does_not_count_as_conserved():
    trace = [("?", "?", "cercle", "?"), ("|", "rouge", "cercle", "|")]
    with pytest.raises(ValueError, match="tronque"):
        validate_fixed_positions(trace, {2: "cercle"}, mask_token="?", eos_token="|")
