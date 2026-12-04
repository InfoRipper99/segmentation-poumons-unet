"""Tests du chargement des données et du découpage train/validation/test."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.data import (
    Case,
    load_case,
    load_image,
    load_mask,
    split_cases,
)


class TestChargement(unittest.TestCase):
    def test_image_redimensionnee_et_normalisee(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.png"
            # Image synthétique 40x60 avec un dégradé 0..255.
            image = np.tile(np.linspace(0, 255, 60, dtype=np.uint8), (40, 1))
            cv2.imwrite(str(path), image)

            loaded = load_image(path, size=32)
            self.assertEqual(loaded.shape, (32, 32))
            self.assertEqual(loaded.dtype, np.float32)
            self.assertGreaterEqual(float(loaded.min()), 0.0)
            self.assertLessEqual(float(loaded.max()), 1.0)

    def test_masque_binaire_et_fusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            image_path = tmp / "image.png"
            left_path = tmp / "left.png"
            right_path = tmp / "right.png"

            cv2.imwrite(str(image_path), np.full((20, 20), 128, dtype=np.uint8))
            left = np.zeros((20, 20), dtype=np.uint8)
            left[:, :10] = 255  # moitié gauche
            right = np.zeros((20, 20), dtype=np.uint8)
            right[:, 10:] = 255  # moitié droite
            cv2.imwrite(str(left_path), left)
            cv2.imwrite(str(right_path), right)

            case = Case("test.png", image_path, left_path, right_path)
            img, mask = load_case(case, size=10)

            self.assertEqual(img.shape, (10, 10))
            self.assertEqual(mask.shape, (10, 10))
            # Les deux moitiés fusionnées couvrent toute l'image.
            self.assertAlmostEqual(float(mask.mean()), 1.0)
            self.assertTrue(set(np.unique(mask)).issubset({0.0, 1.0}))

    def test_masque_redimensionne_en_plus_grand(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mask.png"
            mask = np.zeros((20, 20), dtype=np.uint8)
            mask[5:15, 5:15] = 255
            cv2.imwrite(str(path), mask)
            loaded = load_mask(path, size=40)
            self.assertEqual(loaded.shape, (40, 40))
            self.assertEqual(float(loaded.sum()), 400.0)  # 20x20 pixels à 1


class TestDecoupage(unittest.TestCase):
    def _faux_cas(self, n=138):
        return [Case(f"cas_{i}", Path(f"i{i}"), Path(f"l{i}"), Path(f"r{i}")) for i in range(n)]

    def test_proportions_70_15_15(self):
        split = split_cases(self._faux_cas(138), seed=42)
        self.assertEqual(len(split["train"]), 96)
        self.assertEqual(len(split["val"]), 21)
        self.assertEqual(len(split["test"]), 21)
        self.assertEqual(sum(len(v) for v in split.values()), 138)

    def test_ensembles_disjoints(self):
        split = split_cases(self._faux_cas(138), seed=42)
        noms = [c.name for ensemble in split.values() for c in ensemble]
        self.assertEqual(len(noms), len(set(noms)))

    def test_graine_reproductible(self):
        cases = self._faux_cas(50)
        split_a = split_cases(cases, seed=7)
        split_b = split_cases(cases, seed=7)
        split_c = split_cases(cases, seed=8)
        self.assertEqual(
            [c.name for c in split_a["test"]], [c.name for c in split_b["test"]]
        )
        self.assertNotEqual(
            [c.name for c in split_a["test"]], [c.name for c in split_c["test"]]
        )


if __name__ == "__main__":
    unittest.main()
