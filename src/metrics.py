"""Métriques de segmentation binaire (Dice, IoU, exactitude).

Les masques peuvent être :
- booléens,
- entiers (0 / 255 par exemple) : tout pixel non nul est considéré comme objet,
- flottants dans [0, 1] : le seuil 0,5 est appliqué.

Toutes les fonctions renvoient un nombre flottant entre 0 et 1.
"""

from __future__ import annotations

import numpy as np


def _as_binary(mask: np.ndarray) -> np.ndarray:
    """Convertit un masque quelconque en tableau booléen."""
    arr = np.asarray(mask)
    if arr.ndim < 2:
        raise ValueError("Un masque doit avoir au moins deux dimensions.")
    if arr.dtype == bool:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        return arr >= 0.5
    # Entiers : 0 = fond, toute autre valeur = objet (utile pour les PNG 0/255).
    return arr > 0


def _check_shapes(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Vérifie que les deux masques ont exactement la même forme."""
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Les masques doivent avoir la même forme : {y_true.shape} != {y_pred.shape}"
        )


def dice(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Indice de Dice (coefficient de similarité).

    Dice = 2 * |Vrai ∩ Prédit| / (|Vrai| + |Prédit|)

    Convention : si les deux masques sont vides, Dice = 1 (accord parfait).
    Si un seul est vide, Dice = 0.
    """
    true = _as_binary(y_true)
    pred = _as_binary(y_pred)
    _check_shapes(true, pred)

    n_true = int(true.sum())
    n_pred = int(pred.sum())
    if n_true + n_pred == 0:
        return 1.0
    intersection = int(np.logical_and(true, pred).sum())
    return 2.0 * intersection / (n_true + n_pred)


def iou(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Intersection over Union (Jaccard).

    IoU = |Vrai ∩ Prédit| / |Vrai ∪ Prédit|

    Convention : si l'union est vide, IoU = 1.
    """
    true = _as_binary(y_true)
    pred = _as_binary(y_pred)
    _check_shapes(true, pred)

    union = int(np.logical_or(true, pred).sum())
    if union == 0:
        return 1.0
    intersection = int(np.logical_and(true, pred).sum())
    return intersection / union


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exactitude pixel par pixel : proportion de pixels correctement classés.

    Attention : sur une image où l'objet est très petit, l'exactitude est
    trompeuse (voir le test dédié dans tests/test_metrics.py).
    """
    true = _as_binary(y_true)
    pred = _as_binary(y_pred)
    _check_shapes(true, pred)
    return float(np.mean(true == pred))
