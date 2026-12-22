import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ukbgwas.simulate import SimConfig, simulate  # noqa: E402


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    """A very small cohort, simulated once and shared by the fast tests."""
    out = tmp_path_factory.mktemp("tiny")
    cfg = SimConfig(n_samples=400, n_variants=2000, n_causal=8, pca_thin=2,
                    frac_sib_pairs=0.10, seed=99)
    meta = simulate(cfg, out)
    return {"dir": out, "prefix": out / "cohort", "cfg": cfg, "meta": meta}
