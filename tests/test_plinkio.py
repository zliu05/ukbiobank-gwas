"""The .bed writer must agree with an independent reader, including the missing code."""
import numpy as np
from bed_reader import open_bed

from ukbgwas.plinkio import BedWriter, pack_variant, write_bim, write_fam


def test_roundtrip_against_bed_reader(tmp_path):
    rng = np.random.default_rng(0)
    n, m = 37, 11                       # 37 is not a multiple of 4, so the last byte is padded
    G = rng.integers(0, 3, (m, n))
    G[2, 5] = G[7, 0] = G[10, 36] = -1
    p = tmp_path / "t"
    with BedWriter(f"{p}.bed", n) as w:
        for v in G:
            w.write(v)
    ids = [f"s{i}" for i in range(n)]
    write_fam(f"{p}.fam", ids, ids, [1] * n)
    write_bim(f"{p}.bim", [1] * m, [f"v{j}" for j in range(m)], range(1, m + 1), ["A"] * m, ["G"] * m)
    back = open_bed(f"{p}.bed").read().T       # bed_reader counts the .bim column-5 allele
    assert np.allclose(np.where(G < 0, np.nan, G), back, equal_nan=True)


def test_pack_sizes_and_codes():
    assert len(pack_variant(np.zeros(4, int))) == 1
    assert len(pack_variant(np.zeros(5, int))) == 2
    assert pack_variant(np.array([2, 1, 0, -1])) == bytes([0b01_11_10_00])


def test_write_rejects_wrong_length(tmp_path):
    import pytest
    with BedWriter(tmp_path / "x.bed", 10) as w:
        with pytest.raises(ValueError):
            w.write(np.zeros(9, int))
