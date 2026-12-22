"""Minimal PLINK 1 binary (.bed/.bim/.fam) writer.

The demo writes its own genotypes because plink2 is not needed to *create* data, only
to QC real data. regenie reads .bed directly. Codes follow the PLINK 1 spec: genotypes
are stored SNP-major, two bits per sample, four samples per byte, lowest sample in the
lowest bits. With A1 taken as the effect (alternate) allele and dosage = copies of A1:

    dosage 2 -> 0b00,  missing -> 0b01,  dosage 1 -> 0b10,  dosage 0 -> 0b11
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

MAGIC = bytes([0x6C, 0x1B, 0x01])
_CODE = np.array([0b11, 0b10, 0b00, 0b01], dtype=np.uint8)  # index 3 == missing (-1 mapped to 3)


def pack_variant(dosages: np.ndarray) -> bytes:
    """Pack one variant's dosages (0/1/2, or -1 for missing) into PLINK 1 bytes."""
    d = np.asarray(dosages)
    idx = np.where(d < 0, 3, d).astype(np.uint8)
    codes = _CODE[idx]
    pad = (-codes.size) % 4
    if pad:
        codes = np.concatenate([codes, np.full(pad, _CODE[3], dtype=np.uint8)])
    q = codes.reshape(-1, 4)
    return (q[:, 0] | (q[:, 1] << 2) | (q[:, 2] << 4) | (q[:, 3] << 6)).tobytes()


class BedWriter:
    """Stream variants to a .bed file, one at a time, in SNP-major order."""

    def __init__(self, path: str | Path, n_samples: int):
        self.path, self.n_samples, self.n_written = Path(path), int(n_samples), 0
        self._fh = open(self.path, "wb")
        self._fh.write(MAGIC)

    def write(self, dosages: np.ndarray) -> None:
        if len(dosages) != self.n_samples:
            raise ValueError(f"expected {self.n_samples} dosages, got {len(dosages)}")
        self._fh.write(pack_variant(dosages))
        self.n_written += 1

    def close(self) -> None:
        self._fh.close()

    def __enter__(self): return self
    def __exit__(self, *exc): self.close()


def write_fam(path: str | Path, fid: Iterable, iid: Iterable, sex: Iterable) -> None:
    """FID IID PAT MAT SEX PHENO; sex 1=male, 2=female; phenotype -9 (held in the pheno file)."""
    pd.DataFrame({"FID": list(fid), "IID": list(iid), "PAT": 0, "MAT": 0,
                  "SEX": list(sex), "PHENO": -9}).to_csv(path, sep=" ", header=False, index=False)


def write_bim(path: str | Path, chrom, snp_id, pos, a1, a2) -> None:
    """CHR SNP CM BP A1 A2, with A1 the effect allele."""
    pd.DataFrame({"CHR": list(chrom), "SNP": list(snp_id), "CM": 0, "BP": list(pos),
                  "A1": list(a1), "A2": list(a2)}).to_csv(path, sep="\t", header=False, index=False)


def read_blocks(prefix: str | Path, block: int = 2000):
    """Yield (start_index, dosage_block) from a .bed, as variants x samples float32 with NaN missing."""
    from bed_reader import open_bed

    with open_bed(f"{prefix}.bed") as bed:
        for start in range(0, bed.sid_count, block):
            stop = min(start + block, bed.sid_count)
            yield start, bed.read(index=np.s_[:, start:stop], dtype="float32").T
