# Analyse des résultats

Tous les chiffres de ce document proviennent des exécutions réelles des notebooks
`01_baseline_classique.ipynb` et `02_unet.ipynb` (fichiers `results/baseline_results.json`
et `results/unet_results.json`). Aucune valeur n'a été saisie manuellement.

## 1. Données et protocole

- Jeu **Montgomery County CXR Set** : 138 radiographies thoraciques, avec un masque
  manuel pour le poumon gauche et un pour le poumon droit.
- Images originales : 4020 × 4892 ou 4892 × 4020 pixels, 8 bits en niveaux de gris.
- Découpage reproductible (graine 42) : **96 entraînement / 21 validation / 21 test**.
- Baseline : images redimensionnées à **256 × 256**.
- U-Net : images redimensionnées à **128 × 128** (choix CPU), 20 époques, batch de 8.
- Métriques calculées par image puis moyennées :
  - **Dice** = 2·|Vrai ∩ Prédit| / (|Vrai| + |Prédit|)
  - **IoU** = |Vrai ∩ Prédit| / |Vrai ∪ Prédit|
  - **Exactitude** = proportion de pixels correctement classés.

Le noyau morphologique du baseline et les poids du U-Net sont choisis sur la
**validation**. Le test n'est utilisé qu'une seule fois, à la fin.

## 2. Baseline classique (Otsu + morphologie)

Le pipeline est détaillé dans le notebook 01 : Otsu global → plus grande région claire
(corps) → enveloppe convexe (ROI thoracique) → second Otsu dans la ROI → ouverture /
fermeture → deux plus grandes régions → remplissage des trous.

### Validation (choix du noyau)

| Noyau | Dice moyen | Écart-type | IoU moyen | Temps (s) |
|---:|---:|---:|---:|---:|
| **3** | **0,7418** | 0,0949 | 0,5983 | 0,039 |
| 7 | 0,7322 | 0,0895 | 0,5851 | 0,037 |
| 11 | 0,7354 | 0,1014 | 0,5910 | 0,038 |

Le noyau **3** est retenu (meilleur Dice de validation). Les trois noyaux donnent des
scores très proches : la taille du noyau n'est pas le facteur limitant principal.

### Test (tous les noyaux, pour information)

| Noyau | Dice moyen | Écart-type | IoU moyen | Exactitude |
|---:|---:|---:|---:|---:|
| **3** | **0,7719** | 0,0968 | **0,6372** | **0,8770** |
| 7 | 0,7651 | 0,0992 | 0,6286 | — |
| 11 | 0,7715 | 0,0983 | 0,6370 | — |

Avec le noyau retenu : Dice test = **0,7719**, IoU test = **0,6372**, exactitude
moyenne = **0,8770**. Le Dice par cas varie de **0,4116** à **0,8812**, ce qui traduit
une forte variabilité selon les images. Le baseline est très rapide : environ
**0,04 s pour les 21 images de test** (hors chargement).

### Où le baseline réussit et échoue

- **Réussites** : poumons bien contrastés, contours nets, deux régions sombres séparées
  par le médiastin (meilleur cas : `MCUCXR_0038_0.png`, Dice = 0,8812).
- **Échecs** : le seuillage global est sensible au fond et aux tissus mous. Sur
  `MCUCXR_0080_0.png` (Dice = 0,4116), l'enveloppe convexe inclut des zones sombres
  extérieures au thorax ; les deux plus grandes composantes sélectionnées ne sont alors
  plus exactement les poumons. `MCUCXR_0309_1.png` (Dice = 0,6488) et
  `MCUCXR_0042_0.png` (Dice = 0,6984) montrent aussi des fuites vers le fond ou les
  régions opaques. Le baseline suppose implicitement un fond sombre homogène et des
  poumons plus sombres que les tissus, hypothèses fragiles en pathologie.

## 3. Petit U-Net

Modèle : U-Net compact à 3 niveaux d'encodeur, **482 449 paramètres** (~1,93 Mo en
float32), perte **BCE + Dice**, optimiseur Adam. Matériel détecté : **CPU**.
Temps total des trois expériences : **113,6 s** (environ 36 à 41 s par expérience).

| Expérience | Augmentation | Learning rate | Meilleur Dice val | Dice test | IoU test | Exactitude test | Temps (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **(a)** | non | 1e-3 | **0,9719** | **0,9716** | **0,9451** | **0,9863** | 35,8 |
| (b) | oui | 1e-3 | 0,9595 | 0,9653 | 0,9334 | 0,9838 | 35,6 |
| (c) | oui | 3e-4 | 0,9611 | 0,9657 | 0,9346 | 0,9841 | 41,1 |

### Lecture des trois expériences

- **(a) sans augmentation** est la meilleure sur la validation (0,9719) et sur le test
  (Dice 0,9716, IoU 0,9451). À la dernière époque, le Dice d'entraînement est 0,9760 et
  le Dice de validation 0,9707 : l'écart est faible, il n'y a pas de surapprentissage
  marqué sur ce petit jeu.
- **(b) avec augmentation** obtient un Dice test de 0,9653, soit **0,0063 point de moins**
  que (a). L'augmentation ralentit la convergence : à l'époque 20, le Dice
  d'entraînement n'est que de 0,9663 (contre 0,9760 sans augmentation). Les rotations
  et les bords noirs introduits compliquent la tâche, et 20 époques ne suffisent pas à
  compenser. Sur un jeu plus grand ou avec plus d'époques, l'augmentation pourrait
  améliorer la généralisation ; ici, elle n'apporte pas de gain mesurable.
- **(c) learning rate 3e-4** converge plus lentement : la perte d'entraînement finale
  est 0,5673, contre 0,2313 en (b) à 1e-3. Le Dice de validation progresse encore à la
  dernière époque (0,9611, meilleur à l'époque 20), donc le modèle n'a pas terminé sa
  convergence. Son Dice test (0,9657) est presque identique à celui de (b) (0,9653) :
  un learning rate plus faible ne dégrade pas les performances à court terme, mais il
  faudrait davantage d'époques pour conclure.

### Où le U-Net réussit et échoue

- Meilleur cas : `MCUCXR_0099_0.png`, Dice = **0,987**.
- Cas médian : `MCUCXR_0294_1.png`, Dice = **0,977**.
- Pire cas : `MCUCXR_0309_1.png`, Dice = **0,917**. Les erreurs se concentrent aux
  bases pulmonaires, au niveau du diaphragme et le long du médiastin, là où le contour
  est ambigu même pour un annotateur. Le U-Net reste néanmoins très au-dessus du
  baseline sur ce cas (0,6488 pour Otsu).

## 4. Baseline vs U-Net

| Méthode | Dice test | IoU test | Exactitude test |
|---|---:|---:|---:|
| Baseline Otsu (noyau 3) | 0,7719 | 0,6372 | 0,8770 |
| **U-Net (a)** | **0,9716** | **0,9451** | **0,9863** |
| Gain absolu | **+0,1996** | **+0,3079** | **+0,1093** |

Le U-Net réduit l'erreur de Dice de `1 − 0,7719 = 0,2281` à `1 − 0,9716 = 0,0284`,
soit une réduction d'environ **87,5 %** de l'erreur de recouvrement. L'IoU, plus strict
que le Dice, progresse encore davantage en valeur absolue (+0,3079), car il pénalise
plus fortement les faux positifs.

Le compromis est le coût de calcul : le baseline ne demande aucun entraînement et
environ 0,04 s pour le test, tandis que le U-Net demande environ 36 s d'entraînement sur ce CPU
et 1,96 Mo de poids. Ce coût reste modeste et justifié par le gain de qualité.

## 5. Pourquoi préférer le Dice à l'exactitude ?

L'exactitude est dominée par les pixels de fond. Sur le test, les poumons représentent
en moyenne **25,0 %** des pixels (à 128×128 comme à 256×256). Un modèle qui prédirait
« tout fond » obtiendrait donc une exactitude d'environ **0,7497** avec un Dice de
**0** : il serait jugé correct par l'exactitude alors qu'il ne segmente rien.

Le test unitaire `tests/test_metrics.py::TestExactitudeTrompeuse` illustre le même
phénomène sur une image 100×100 : un objet 3×3 prédit au mauvais endroit donne une
exactitude de **0,9982** et un Dice de **0**. Sur les radiographies, le U-Net a une
exactitude de 0,9863 mais un Dice de 0,9716 : l'écart de 1,5 point correspond
essentiellement à des erreurs de contour, invisibles dans l'exactitude mais importantes
pour délimiter les poumons. Le Dice (et l'IoU) mesurent directement le recouvrement,
ce qui en fait les métriques adaptées à une segmentation de petite région.

## 6. Limites

- **Petit jeu de données** : 138 images seulement, dont 21 pour le test. Les moyennes
  ont une variabilité importante (écart-type du Dice baseline ~0,097) et il n'y a pas
  de validation croisée ni d'intervalle de confiance.
- **Résolution de travail** : 256×256 pour le baseline et 128×128 pour le U-Net. Les
  masques sont redimensionnés, ce qui lisse les contours et peut modifier légèrement
  les scores par rapport à une évaluation en pleine résolution.
- **Choix uniques** : un seul découpage, un seul petit modèle, 20 époques, pas de
  recherche systématique d'hyperparamètres ni de test-time augmentation. Les temps et
  scores sont ceux de cette machine (CPU, 8 threads).
- **Baseline non optimisé** : le prétraitement (flou 5×5, enveloppe convexe, seuil
  Otsu) est fixé a priori ; seules les tailles de noyau 3/7/11 sont comparées.
- **Pas de post-traitement** du U-Net (pas de composantes connexes ni de lissage), et
  pas de contrôle explicite de la séparation par patient (une image = un cas ici).
- **Usage des données** : le jeu Montgomery est public mais sa notice demande de ne pas
  le rediffuser en dehors du groupe de recherche et de citer les publications
  originales (voir README). Il n'est donc pas versionné dans ce dépôt.

## 7. Conclusion

Sur ce jeu, le **U-Net compact** est nettement meilleur que le baseline classique :
Dice test **0,9716** contre **0,7719**, IoU **0,9451** contre **0,6372**. Le baseline
reste utile comme référence rapide et interprétable, mais il échoue dès que le fond ou
les tissus brouillent le seuillage global. L'expérience (a), sans augmentation, est la
meilleure des trois dans les conditions testées ; l'augmentation et un learning rate
plus faible ralentissent la convergence sans apporter de gain en 20 époques. Ces
conclusions sont valables pour ce protocole précis et devraient être confirmées par une
validation croisée sur davantage de données.
