# DeepWeeds : reconnaissance des mauvaises herbes

Pipeline complet de reconnaissance de formes, des images brutes jusqu'à l'application Django.

**UMBB, Master 2 I2A, module Reconnaissance de formes, 2026-2027**

**Groupe :** Hassaine MOUNI G4, Hamdi AMIRA G4, Sabrina BENKAMACHE G1


## Vue d'ensemble

```text
Données DeepWeeds
   ↓
Nettoyage, split et analyse exploratoire
   ↓
Baseline (couleur + LBP + HOG)
   ↓
Représentations apprises (Autoencodeur, SimCLR, ResNet50, DINO)
   ↓
Fine-tuning ResNet50
   ↓
Méthodes d'ensemble
   ↓
Recherche d'images (CBIR)
   ↓
Visualisation, évaluation et analyse des erreurs
   ↓
Export app_assets.zip
   ↓
Application Django
```

## 1. Données

- **DeepWeeds** (Olsen et al., 2019) : 17 509 images couleur de 256×256.
- 9 classes : Chinee apple, Lantana, Parkinsonia, Parthenium, Prickly acacia, Rubber vine, Siam weed, Snake weed et Negative.
- Classe `Negative` majoritaire (environ 52 %).

## 2. Préparation

- Contrôle des doublons exacts par MD5 (aucun trouvé).
- Split stratifié 70/15/15 avec la graine 42 : 12 256 train, 2 626 validation, 2 627 test.
- Analyse exploratoire : distribution des classes et exemples d'images.
- Métriques : accuracy, balanced accuracy et F1 macro. Les choix se font sur la validation.

## 3. Baseline classique

- Descripteurs : histogrammes HSV et statistiques RGB, LBP (texture), HOG (forme), soit 1830 dimensions.
- Classifieurs : régression logistique, SVM RBF, Random Forest.
- Ablation pour mesurer l'apport de chaque famille de descripteurs.
- Meilleur F1 macro de test : **0,462** (régression logistique).

## 4. Représentations apprises

Chaque encodeur est gelé, puis évalué par linear probing et k-NN.

| Encodeur | Apprentissage | Meilleur F1 macro (test) |
|---|---|---|
| Autoencodeur convolutif (128 d) | Non supervisé, entraîné par nous | 0,226 |
| SimCLR ResNet18 (512 d) | Auto-supervisé, entraîné par nous | 0,530 |
| ResNet50 (2048 d) | Pré-entraîné ImageNet | 0,787 |
| DINO ViT-B/16 (768 d) | Auto-supervisé, pré-entraîné | 0,899 |

## 5. Fine-tuning ResNet50

- Ré-entraînement de tout le réseau sur 8 epochs.
- Augmentations, label smoothing, AdamW + OneCycle, précision mixte.
- Meilleur epoch choisi sur la validation.
- **F1 macro : 0,953, accuracy : 96,5 %** (meilleur modèle).

## 6. Méthodes d'ensemble

- Features DINO + ResNet50 gelés, réduites par PCA à 256 dimensions.
- Bagging et Random Forest avec estimation OOB.
- Boosting : AdaBoost, HistGradientBoosting, XGBoost.
- Stacking out-of-fold (LR, SVM, k-NN, ExtraTrees) : F1 macro **0,912**.

## 7. Recherche d'images par le contenu (CBIR)

- Classement des images du train par similarité cosinus avec la requête.
- Métriques : P@1, P@5, P@10, mAP et mAP macro.
- Meilleur descripteur : ResNet50 fine-tuné (P@1 = 0,967, mAP macro = 0,854).

## 8. Visualisation et évaluation

- Projections PCA 2D et UMAP des représentations.
- Rapport par classe, matrice de confusion et exemples d'erreurs.
- Intervalle de confiance bootstrap à 95 % : [0,943 ; 0,962].
- Grad-CAM pour voir les zones utilisées par le modèle.

## 9. Export vers l'application Django

Le notebook produit `app_assets.zip`, utilisé par l'application web :

| Fichier | Contenu |
|---|---|
| `resnet50_ft_fp16.pt` | ResNet50 fine-tuné (float16) |
| `db_features.npy` | Features de la base CBIR (400 images par classe au maximum) |
| `db_labels.npy` | Classes des images de la base |
| `db_thumbs/` | Miniatures des images |
| `db_files.json` | Noms des miniatures |
| `class_names.json` | Noms des 9 classes |

```text
Image envoyée
   ↓
ResNet50 fine-tuné
   ├── Classification → espèce prédite
   └── Features + similarité cosinus → images similaires
```
