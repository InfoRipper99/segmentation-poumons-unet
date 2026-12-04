"""Tests des métriques sur de petits masques 5x5 calculés à la main.

Lancement depuis la racine du projet :
    python -m unittest discover -s tests -v
"""

import unittest

import numpy as np

from src.metrics import accuracy, dice, iou


class TestMetriques5x5(unittest.TestCase):
    def setUp(self):
        # Masque de référence : un carré 2x2 en (lignes 1-2, colonnes 1-2).
        #   0 0 0 0 0
        #   0 1 1 0 0
        #   0 1 1 0 0
        #   0 0 0 0 0
        #   0 0 0 0 0
        self.verite = np.array(
            [
                [0, 0, 0, 0, 0],
                [0, 1, 1, 0, 0],
                [0, 1, 1, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=np.uint8,
        )
        # Prédiction : 3 vrais positifs, 1 faux positif en (3,3),
        # 1 faux négatif en (2,2).
        #   0 0 0 0 0
        #   0 1 1 0 0
        #   0 1 0 0 0
        #   0 0 0 1 0
        #   0 0 0 0 0
        self.prediction = np.array(
            [
                [0, 0, 0, 0, 0],
                [0, 1, 1, 0, 0],
                [0, 1, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=np.uint8,
        )

    def test_dice(self):
        # TP = 3, |vérité| = 4, |prédiction| = 4
        # Dice = 2*3 / (4+4) = 6/8 = 0,75
        self.assertAlmostEqual(dice(self.verite, self.prediction), 0.75)

    def test_iou(self):
        # Union = TP + FP + FN = 3 + 1 + 1 = 5
        # IoU = 3 / 5 = 0,6
        self.assertAlmostEqual(iou(self.verite, self.prediction), 0.6)

    def test_accuracy(self):
        # 23 pixels corrects sur 25 (2 erreurs) -> 23/25 = 0,92
        self.assertAlmostEqual(accuracy(self.verite, self.prediction), 0.92)

    def test_masques_identiques(self):
        self.assertAlmostEqual(dice(self.verite, self.verite), 1.0)
        self.assertAlmostEqual(iou(self.verite, self.verite), 1.0)
        self.assertAlmostEqual(accuracy(self.verite, self.verite), 1.0)

    def test_masques_vides(self):
        # Deux masques vides : accord parfait par convention.
        vide = np.zeros((5, 5), dtype=np.uint8)
        self.assertAlmostEqual(dice(vide, vide), 1.0)
        self.assertAlmostEqual(iou(vide, vide), 1.0)
        self.assertAlmostEqual(accuracy(vide, vide), 1.0)

    def test_desaccord_total(self):
        # 4 pixels de vérité et 2 pixels prédits, sans intersection :
        # 6 pixels erronés -> exactitude = (25-6)/25 = 19/25 = 0,76.
        # Dice = 0 et IoU = 0.
        pred = np.zeros((5, 5), dtype=np.uint8)
        pred[4, 3] = 1
        pred[4, 4] = 1
        self.assertAlmostEqual(dice(self.verite, pred), 0.0)
        self.assertAlmostEqual(iou(self.verite, pred), 0.0)
        self.assertAlmostEqual(accuracy(self.verite, pred), 19 / 25)

    def test_dice_est_symetrique(self):
        self.assertAlmostEqual(
            dice(self.verite, self.prediction), dice(self.prediction, self.verite)
        )

    def test_formes_differentes_levent_une_erreur(self):
        with self.assertRaises(ValueError):
            dice(self.verite, np.zeros((4, 4), dtype=np.uint8))


class TestExactitudeTrompeuse(unittest.TestCase):
    def test_grande_image_petit_objet(self):
        """Exactitude très élevée mais Dice nul.

        Image 100x100 = 10 000 pixels. L'objet est un carré 3x3 (9 pixels)
        en haut à gauche ; la prédiction place le même carré en bas à droite.
        - pixels erronés : 9 (faux négatifs) + 9 (faux positifs) = 18
        - exactitude = (10 000 - 18) / 10 000 = 0,9982
        - intersection = 0 donc Dice = 0 et IoU = 0
        """
        verite = np.zeros((100, 100), dtype=np.uint8)
        verite[0:3, 0:3] = 1

        prediction = np.zeros((100, 100), dtype=np.uint8)
        prediction[97:100, 97:100] = 1

        self.assertAlmostEqual(accuracy(verite, prediction), 0.9982)
        self.assertAlmostEqual(dice(verite, prediction), 0.0)
        self.assertAlmostEqual(iou(verite, prediction), 0.0)
        self.assertGreater(accuracy(verite, prediction), 0.99)
        self.assertLess(dice(verite, prediction), 0.01)


if __name__ == "__main__":
    unittest.main()
