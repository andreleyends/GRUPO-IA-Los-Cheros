import pytest

from src.validation import cohen_kappa


def test_cohen_kappa_perfect_agreement():
    assert cohen_kappa([1, 0, 1, 1], [1, 0, 1, 1]) == 1.0


def test_cohen_kappa_known_value():
    # po = 3/4, pe = 8/16 = 0.5  ->  kappa = (0.75 - 0.5) / 0.5 = 0.5
    assert cohen_kappa([1, 0, 1, 1], [1, 0, 1, 0]) == pytest.approx(0.5)


def test_cohen_kappa_rejects_bad_input():
    with pytest.raises(ValueError):
        cohen_kappa([], [])
    with pytest.raises(ValueError):
        cohen_kappa([1, 0], [1])
