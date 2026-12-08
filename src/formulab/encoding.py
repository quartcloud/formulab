"""Mixed-type predictor encoding: continuous + one-hot/ordinal categoricals."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from formulab.spec import CategoricalSpec, StudySpec

if TYPE_CHECKING:
    import pandas as pd


class Encoding:
    """Deterministic numeric layout for a study's predictors.

    Column order: continuous predictors (spec order), then for each categorical
    in spec order — one column per level (``{name}_{level}``) when unordered, or
    a single ``{name}_ordinal`` column (0..k-1) when ordered.
    """

    def __init__(self, spec: StudySpec):
        self.spec = spec
        self.columns: list[str] = []
        self._cont_idx: dict[str, int] = {}
        self._onehot_blocks: dict[str, tuple[int, ...]] = {}  # name -> column indices
        self._ordinal_cols: dict[str, int] = {}

        for p in spec.predictors:
            if isinstance(p, CategoricalSpec):
                if p.ordered:
                    col = len(self.columns)
                    self.columns.append(f"{p.name}_ordinal")
                    self._ordinal_cols[p.name] = col
                else:
                    start = len(self.columns)
                    for level in p.levels:
                        self.columns.append(f"{p.name}_{level}")
                    self._onehot_blocks[p.name] = tuple(range(start, len(self.columns)))
            else:
                idx = len(self.columns)
                self.columns.append(p.name)
                self._cont_idx[p.name] = idx

    def encode(self, values: dict[str, float | str]) -> np.ndarray:
        """Encode one predictor row into the numeric layout."""
        out = np.zeros(len(self.columns))
        for name, i in self._cont_idx.items():
            out[i] = float(values[name])
        for name, block in self._onehot_blocks.items():
            level = values[name]
            p: CategoricalSpec = self.spec.predictor(name)  # type: ignore[assignment]
            if not (isinstance(level, str) and level in p.levels):
                raise ValueError(
                    f"predictor {name!r}: invalid level {level!r} (expected one of {list(p.levels)})"
                )
            out[block[p.levels.index(level)]] = 1.0
        for name, i in self._ordinal_cols.items():
            p: CategoricalSpec = self.spec.predictor(name)  # type: ignore[assignment]
            level = values[name]
            if not (isinstance(level, str) and level in p.levels):
                raise ValueError(
                    f"predictor {name!r}: invalid level {level!r} (expected one of {list(p.levels)})"
                )
            out[i] = float(p.levels.index(level))
        return out

    def encode_batch(self, rows: list[dict[str, float | str]]) -> np.ndarray:
        if not rows:
            return np.zeros((0, len(self.columns)))
        return np.vstack([self.encode(r) for r in rows])

    def encode_frame(self, df: pd.DataFrame) -> np.ndarray:
        """Vectorized encoding of a whole frame — identical layout to ``encode_batch``.

        The rowwise ``encode_batch(df.to_dict("records"))`` path boxes every
        cell into a Python object: at benchmark scale (rf2: 7679 x 584) that
        is ~300 MB of churn per call, and ``knn_oracle`` re-encodes the full
        frame every round — enough to OOM-kill a 4 GB box twice. Column
        extraction allocates one contiguous array instead.
        """
        out = np.zeros((len(df), len(self.columns)))
        for name, i in self._cont_idx.items():
            out[:, i] = df[name].to_numpy(dtype=float)
        for name, block in self._onehot_blocks.items():
            levels = self.spec.predictor(name).levels  # type: ignore[assignment]
            col = df[name].to_numpy()
            self._check_levels(name, col, levels)
            for j, level in enumerate(levels):
                out[np.asarray(col == level, dtype=bool), block[j]] = 1.0
        for name, i in self._ordinal_cols.items():
            levels = self.spec.predictor(name).levels  # type: ignore[assignment]
            col = df[name].to_numpy()
            self._check_levels(name, col, levels)
            index = {level: j for j, level in enumerate(levels)}
            out[:, i] = [index[v] for v in col]
        return out

    @staticmethod
    def _check_levels(name: str, col: np.ndarray, levels: tuple[str, ...]) -> None:
        """Same validation contract as :meth:`encode`: reject unknown levels."""
        known = set(levels)
        for v in set(col.tolist()):
            if not (isinstance(v, str) and v in known):
                raise ValueError(
                    f"predictor {name!r}: invalid level {v!r} (expected one of {list(levels)})"
                )

    def decode(self, row: np.ndarray) -> dict[str, float | str]:
        """Invert one encoded row back to predictor values."""
        out: dict[str, float | str] = {}
        for name, i in self._cont_idx.items():
            out[name] = float(row[i])
        for name, block in self._onehot_blocks.items():
            p: CategoricalSpec = self.spec.predictor(name)  # type: ignore[assignment]
            j = int(np.argmax([row[i] for i in block]))
            out[name] = p.levels[j]
        for name, i in self._ordinal_cols.items():
            p: CategoricalSpec = self.spec.predictor(name)  # type: ignore[assignment]
            k = min(max(round(float(row[i])), 0), len(p.levels) - 1)
            out[name] = p.levels[k]
        return out
