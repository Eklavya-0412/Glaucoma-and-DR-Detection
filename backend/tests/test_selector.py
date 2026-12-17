"""Branch order and calibration boundaries for the research-only selector."""
import pytest

from scripts.evaluate_selector import choose


@pytest.mark.parametrize("light,contrast,expected", [
    (0.061, 0.005, "clahe"),
    (0.061, 0.025, "clahe"),
    (0.060, 0.010, "he"),
    (0.060, 0.020, "none"),
    (0.050, 0.015, "clahe"),
])
def test_selector_boundaries(light, contrast, expected):
    method, reason = choose(
        {"illumination": light, "local_contrast": contrast},
        {"median_light": 0.060, "q25": 0.010, "q75": 0.020},
    )
    assert method == expected
    assert reason
