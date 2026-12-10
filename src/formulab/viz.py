"""M5 visualization math — pure computation over study data.

Rendering (Streamlit pages, matplotlib figures) lives in webapp.py; everything
here is headless and testable without a UI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from formulab.spec import CategoricalSpec, StudySpec


def correlation_matrix(spec: StudySpec, frame: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """Pearson r matrix for the study's correlatable variables.

    Returns ``(names, R)``: ``names`` lists included variables in order
    (predictors in spec order, then responses) and ``R`` is the symmetric
    Pearson correlation matrix aligned to ``names``.

    Unordered categorical predictors are excluded entirely (Chris,
    2026-12-09); ordinal levels encode 0..k-1 and stay in the matrix.
    """
    names = [
        p.name
        for p in spec.predictors
        if not (isinstance(p, CategoricalSpec) and not p.ordered)
    ]
    names += list(spec.response_names)
    X = frame[names].to_numpy(dtype=float)
    return names, np.corrcoef(X, rowvar=False)