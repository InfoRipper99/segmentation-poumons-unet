# Segmentation des poumons sur radiographies thoraciques

Projet de traitement numérique d'images : segmentation des poumons sur le jeu **Montgomery
County CXR Set**, avec un baseline classique (**Otsu + morphologie**) puis un petit
**U-Net** (PyTorch). Évaluation par **Dice** et **IoU**.

**Membres (à compléter)** : Nom Prénom 1 · Nom Prénom 2  
**Cours / groupe** : à compléter · **Date** : à compléter

## Résultats (test, 21 images)

| Méthode | Dice | IoU | Exactitude |
|---|---:|---:|---:|
| Baseline Otsu (noyau 3) | 0,7719 | 0,6372 | 0,8770 |
| **U-Net (sans augmentation)** | **0,9716** | **0,9451** | **0,9863** |

U-Net : 482 449 paramètres, 20 époques, ~36 s d'entraînement sur CPU. Détails et
interprétation dans [`results/analyse.md`](results/analyse.md).

<p>
  <img src="results/baseline_exemple_median.png" width="48%" alt="Baseline Otsu">
  <img src="results/unet_exemple_median.png" width="48%" alt="U-Net">
</p>

*À gauche : baseline Otsu. À droite : U-Net. Vert = vrai positif, rouge = faux positif,
bleu = faux négatif. Autres figures dans [`results/`](results/).*

## Installation

Prérequis : Python 3.11+, pip, git.

```bash
git clone https://github.com/VOTRE_COMPTE/lung-segmentation.git   # à compléter
cd lung-segmentation
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Sur une machine **sans GPU**, installer les roues CPU de PyTorch (plus légères) :

```bash
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
```

## Données

Le jeu n'est **pas versionné** (dossier `data/` dans `.gitignore`). Téléchargement
officiel, sans compte :

```bash
mkdir -p data && cd data
wget https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip
unzip NLM-MontgomeryCXRSet.zip
cd ..
```

Le ZIP contient `MontgomerySet/CXR_png/` (138 radiographies), `ManualMask/leftMask/` et
`ManualMask/rightMask/` (138 masques chacun). Images originales : 4020×4892 ou
4892×4020 pixels.

**Source et conditions d'usage** : National Library of Medicine (NLM), Lister Hill
National Center for Biomedical Communications. La notice du jeu demande de ne pas
rediffuser les données en dehors du groupe/organisation de recherche, de signaler les
erreurs et de citer les publications originales :

- S. Candemir *et al.*, *Lung segmentation in chest radiographs using anatomical atlases
  with nonrigid registration*, IEEE TMI, 2014, doi:10.1109/TMI.2013.2290491.
- S. Jaeger *et al.*, *Two public chest X-ray datasets for computer-aided screening of
  pulmonary diseases*, Quant. Imaging Med. Surg., 2014, doi:10.3978/j.issn.2223-4292.2014.11.20.

## Exécution

```bash
# Tests unitaires (métriques et chargement des données)
python -m unittest discover -s tests -v

# Notebooks (exécution complète, résultats écrits dans results/)
jupyter nbconvert --to notebook --execute --inplace notebooks/01_baseline_classique.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_unet.ipynb

# Ou interface interactive
jupyter lab
```

Exécuter `01` avant `02` : le notebook U-Net lit `results/baseline_results.json` pour le
tableau comparatif.

### Google Colab

Ouvrir le notebook sur [Colab](https://colab.research.google.com/drive/1_ySwrPiVoD4hDjyD-EPOXkawFOOi4D9_),
puis :

1. exécuter la première cellule (installation des dépendances) ;
2. remplacer `REPO_URL` par l'URL GitHub du dépôt et exécuter la cellule de clonage ;
3. exécuter les cellules suivantes : les données sont téléchargées automatiquement si
   `data/MontgomerySet` est absent.

Sur Colab, PyTorch est déjà installé ; le notebook détecte automatiquement GPU ou CPU.

## Bibliothèques

`numpy`, `opencv-python-headless`, `matplotlib`, `scikit-image`, `scikit-learn`, `torch`,
`torchvision`, `pandas`, `jupyter` (versions exactes dans `requirements.txt`).

## Structure du dépôt

```text
lung-segmentation/
├── notebooks/
│   ├── 01_baseline_classique.ipynb   # Otsu + morphologie, noyaux 3/7/11
│   └── 02_unet.ipynb                 # 3 expériences, courbes, test, modèle sauvegardé
├── src/
│   ├── data.py                       # chargement, fusion des masques, split 70/15/15
│   ├── metrics.py                    # Dice, IoU, exactitude
│   └── viz.py                        # figures et superposition des erreurs
├── tests/                            # tests unitaires (unittest)
├── samples/                          # quelques images légères
├── results/                          # figures, JSON/CSV, analyse.md, unet_best.pt
├── requirements.txt
├── .gitignore
└── README.md
```

## Sources

- Jeu de données : <https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/>
- Téléchargement utilisé : <https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip>
- Dépôt GitHub : `https://github.com/VOTRE_COMPTE/lung-segmentation` *(à compléter)*
- Notebook Colab : <https://colab.research.google.com/drive/1_ySwrPiVoD4hDjyD-EPOXkawFOOi4D9_>

## Remarque

Ce projet est pédagogique. Les scores obtenus ne constituent pas une validation
clinique et ne doivent pas être utilisés pour une décision médicale.
