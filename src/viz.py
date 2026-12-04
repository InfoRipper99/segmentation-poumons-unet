"""Visualisation des résultats de segmentation.

Code couleur de la superposition des erreurs :
- vert  : vrai positif  (poumon prédit et présent dans la référence),
- rouge : faux positif  (poumon prédit mais absent de la référence),
- bleu  : faux négatif  (poumon présent dans la référence mais non prédit).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas besoin d'écran (notebooks exécutés en batch)
import matplotlib.pyplot as plt
import numpy as np


def error_overlay(
    image: np.ndarray,
    mask_true: np.ndarray,
    mask_pred: np.ndarray,
) -> np.ndarray:
    """Construit une image RGB avec les erreurs colorées.

    Le fond est la radiographie grisée pour faire ressortir les couleurs.
    """
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 2:
        rgb = np.repeat(img[..., None], 3, axis=-1)
    else:
        rgb = img[..., :3].copy()

    # Fond légèrement éclairci pour que le vert/rouge/bleu reste visible.
    rgb = 0.65 * rgb + 0.35

    true = np.asarray(mask_true) > 0.5
    pred = np.asarray(mask_pred) > 0.5
    if true.shape != pred.shape:
        raise ValueError("Les masques doivent avoir la même forme.")

    tp = pred & true
    fp = pred & ~true
    fn = ~pred & true

    rgb[tp] = (0.0, 0.65, 0.0)   # vert
    rgb[fp] = (0.85, 0.0, 0.0)   # rouge
    rgb[fn] = (0.0, 0.0, 0.85)   # bleu
    return np.clip(rgb, 0, 1)


def plot_segmentation(
    image: np.ndarray,
    mask_true: np.ndarray,
    mask_pred: np.ndarray,
    title: str = "",
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Figure 2x2 : image, référence, prédiction, superposition des erreurs."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 9))
    axes = axes.ravel()

    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Radiographie")

    axes[1].imshow(mask_true, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Masque de référence")

    axes[2].imshow(mask_pred, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Masque prédit")

    axes[3].imshow(error_overlay(image, mask_true, mask_pred))
    axes[3].set_title("Erreurs (vert=VP, rouge=FP, bleu=FN)")

    for ax in axes:
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_training_curves(
    history: dict[str, list[float]],
    title: str = "Entraînement du U-Net",
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Trace les courbes de perte et de Dice (train et validation)."""
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="validation")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Perte (BCE + Dice)")
    axes[0].set_title("Perte")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["train_dice"], label="train")
    axes[1].plot(epochs, history["val_dice"], label="validation")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Dice")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Dice")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.suptitle(title)
    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
