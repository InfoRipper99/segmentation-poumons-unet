"""Tests de la superposition des erreurs (couleurs et dimensions)."""

import unittest

import numpy as np

from src.viz import error_overlay


class TestSuperpositionErreurs(unittest.TestCase):
    def test_couleurs_vp_fp_fn(self):
        image = np.zeros((5, 5), dtype=np.float32)
        verite = np.zeros((5, 5), dtype=np.uint8)
        prediction = np.zeros((5, 5), dtype=np.uint8)

        verite[1, 1] = 1
        prediction[1, 1] = 1      # vrai positif
        prediction[2, 2] = 1      # faux positif
        verite[3, 3] = 1          # faux négatif

        overlay = error_overlay(image, verite, prediction)

        self.assertEqual(overlay.shape, (5, 5, 3))
        # Vert = vrai positif.
        np.testing.assert_allclose(overlay[1, 1], (0.0, 0.65, 0.0), atol=1e-6)
        # Rouge = faux positif.
        np.testing.assert_allclose(overlay[2, 2], (0.85, 0.0, 0.0), atol=1e-6)
        # Bleu = faux négatif.
        np.testing.assert_allclose(overlay[3, 3], (0.0, 0.0, 0.85), atol=1e-6)

    def test_formes_differentes_levent_une_erreur(self):
        image = np.zeros((5, 5), dtype=np.float32)
        with self.assertRaises(ValueError):
            error_overlay(image, np.zeros((5, 5)), np.zeros((4, 4)))


if __name__ == "__main__":
    unittest.main()
