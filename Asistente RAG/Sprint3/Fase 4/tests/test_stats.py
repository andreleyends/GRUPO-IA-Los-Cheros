import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from stats_utils import better, bootstrap_ci, compare_binary, compare_continuous, mcnemar_exact  # noqa: E402


def test_mcnemar_counts_only_discordant_pairs():
    r = mcnemar_exact([1, 1, 1, 0, 1], [1, 0, 0, 0, 1])
    assert (r["solo_a"], r["solo_b"]) == (2, 0)
    assert r["p"] == 0.5  # binomial exacta: 2 de 2 → p = 2·0.5² = 0.5


def test_identical_systems_are_not_different():
    r = compare_binary([1, 0, 1, 0], [1, 0, 1, 0])
    assert r["p"] == 1.0 and r["dif"] == 0 and not better(r)


def test_clear_improvement_is_significant():
    a, b = [1] * 30 + [0] * 5, [0] * 30 + [0] * 5
    assert better(compare_binary(a, b))
    assert better(compare_continuous([0.9] * 20, [0.1] * 20))


def test_bootstrap_ci_contains_mean():
    mean, lo, hi = bootstrap_ci([0, 1] * 50)
    assert lo <= mean <= hi and abs(mean - 0.5) < 1e-12
