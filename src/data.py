"""Chargement du jeu de données Montgomery (radiographies + masques de poumons).

Structure attendue (téléchargement officiel NLM) :

    MontgomerySet/
    ├── CXR_png/                 # 138 radiographies PNG
    ├── ClinicalReadings/
    └── ManualMask/
        ├── leftMask/            # masque du poumon gauche
        └── rightMask/           # masque du poumon droit

Les images d'origine font environ 4020 x 4892 pixels. Elles sont
redimensionnées dès la lecture pour limiter la mémoire utilisée.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

# Tailles recommandées : 256 pour le baseline classique, 128 pour le petit U-Net.
DEFAULT_SIZE = 128


@dataclass(frozen=True)
class Case:
    """Chemins des fichiers d'un cas (une radiographie et ses deux masques)."""

    name: str
    image: Path
    left_mask: Path
    right_mask: Path


def find_dataset_root(data_dir: str | Path) -> Path:
    """Trouve le dossier contenant CXR_png/ et ManualMask/.

    Accepte indifféremment le dossier parent (data/) ou le dossier
    MontgomerySet/ lui-même.
    """
    root = Path(data_dir)
    candidates = [root, root / "MontgomerySet"]
    for candidate in candidates:
        if (candidate / "CXR_png").is_dir() and (candidate / "ManualMask").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Impossible de trouver CXR_png/ et ManualMask/ dans {root} "
        "ni dans {root}/MontgomerySet. Vérifiez le téléchargement du dataset."
    )


def discover_cases(data_dir: str | Path) -> list[Case]:
    """Liste les cas complets (image + masque gauche + masque droit).

    Les fichiers sans masque correspondant sont ignorés avec un message.
    """
    root = find_dataset_root(data_dir)
    image_dir = root / "CXR_png"
    left_dir = root / "ManualMask" / "leftMask"
    right_dir = root / "ManualMask" / "rightMask"

    cases: list[Case] = []
    missing: list[str] = []
    for image_path in sorted(image_dir.glob("*.png")):
        name = image_path.name
        left = left_dir / name
        right = right_dir / name
        if left.is_file() and right.is_file():
            cases.append(Case(name=name, image=image_path, left_mask=left, right_mask=right))
        else:
            missing.append(name)

    if missing:
        print(f"Attention : {len(missing)} image(s) sans masque ignorée(s) : {missing[:5]}")
    if not cases:
        raise RuntimeError(f"Aucun cas complet trouvé dans {root}.")
    return cases


def load_image(path: str | Path, size: int = DEFAULT_SIZE) -> np.ndarray:
    """Charge une radiographie en niveaux de gris, redimensionnée et normalisée.

    Retour : tableau float32 de forme (size, size), valeurs dans [0, 1].
    """
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Image illisible : {path}")
    if image.shape != (size, size):
        # INTER_AREA est adapté à la réduction (images ~4000x4000 -> 128x128).
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return image.astype(np.float32) / 255.0


def load_mask(path: str | Path, size: int = DEFAULT_SIZE) -> np.ndarray:
    """Charge un masque, le redimensionne et le rend binaire.

    INTER_NEAREST conserve des valeurs 0/255 nettes après redimensionnement.
    Retour : tableau float32 de forme (size, size), valeurs 0.0 ou 1.0.
    """
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Masque illisible : {path}")
    if mask.shape != (size, size):
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.float32)


def load_case(case: Case, size: int = DEFAULT_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Charge un cas et fusionne les masques gauche et droit.

    Retour : (image, masque) avec image dans [0, 1] et masque binaire {0, 1}.
    """
    image = load_image(case.image, size=size)
    left = load_mask(case.left_mask, size=size)
    right = load_mask(case.right_mask, size=size)
    # Fusion : un pixel appartient aux poumons s'il appartient à gauche OU à droite.
    mask = np.maximum(left, right)
    return image, mask


def load_dataset(
    cases: Sequence[Case],
    size: int = DEFAULT_SIZE,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Charge une liste de cas en mémoire (petites tailles uniquement).

    Retour : images (N, size, size) float32 et masques (N, size, size) float32.
    À 128x128, 138 cas occupent environ 9 Mo : c'est raisonnable.
    """
    images = np.empty((len(cases), size, size), dtype=np.float32)
    masks = np.empty((len(cases), size, size), dtype=np.float32)
    for i, case in enumerate(cases):
        images[i], masks[i] = load_case(case, size=size)
        if verbose and (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(cases)} cas chargés")
    if verbose:
        print(f"Terminé : {len(cases)} cas en {size}x{size}.")
    return images, masks


def split_cases(
    cases: Sequence[Case],
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, list[Case]]:
    """Découpe les cas en train / validation / test (70/15/15 par défaut).

    La graine est fixe pour que le découpage soit reproductible.
    Les trois ensembles sont disjoints.
    """
    if not 0 < val_frac < 1 or not 0 < test_frac < 1:
        raise ValueError("val_frac et test_frac doivent être dans ]0, 1[.")
    if val_frac + test_frac >= 1:
        raise ValueError("val_frac + test_frac doit être inférieur à 1.")

    n = len(cases)
    indices = np.random.default_rng(seed).permutation(n)
    n_test = int(round(test_frac * n))
    n_val = int(round(val_frac * n))
    test_idx = indices[:n_test]
    val_idx = indices[n_test : n_test + n_val]
    train_idx = indices[n_test + n_val :]

    return {
        "train": [cases[i] for i in train_idx],
        "val": [cases[i] for i in val_idx],
        "test": [cases[i] for i in test_idx],
    }


def summarize_split(split: dict[str, Iterable[Case]]) -> str:
    """Retourne un résumé lisible du découpage."""
    return " | ".join(f"{name} : {len(items)}" for name, items in split.items())
