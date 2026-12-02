# TP7 — Représentations contrastives

## Exercice 0 — Mise en place

### 1. Environnement logiciel

L'environnement Conda `deeplearning` a été activé avec succès sur le cluster Arcadia.

Les versions des bibliothèques utilisées sont les suivantes :

| Composant | Version |
|---|---|
| Python | 3.10.21 |
| PyTorch | 2.14.0+cu130 |
| Torchvision | 0.28.0 |
| TensorBoard | 2.20.0 |
| CUDA | 13.0 |

### 2. Matériel utilisé

Les expériences sont exécutées sur une instance GPU NVIDIA H100 NVL.

- **GPU :** NVIDIA H100 NVL
- **Mémoire GPU :** 100 Go
- **Prise en charge de bf16 :** Oui
- **Nombre de CPU alloués :** 4

La prise en charge du format bfloat16 (bf16) permettra d'utiliser la précision mixte lors des entraînements afin d'améliorer les performances de calcul.

### 3. Préparation des données

Les deux jeux de données nécessaires au TP ont été localisés et copiés avec succès dans le stockage local du nœud de calcul :

- CIFAR-10 : `/tmp/mboukraa/tp7/cifar10`
- CUB-200 : `/tmp/mboukraa/tp7/cub_256`

Les checkpoints de référence fournis par l'enseignant sont également accessibles :

- Checkpoints SimCLR : `/mnt/hdd/homes/jromero/tp7/checkpoints`

La copie locale des données permet de limiter les accès au stockage partagé pendant les expériences.

### 4. Vérification des poids pré-entraînés

Les poids ImageNet `ResNet18_Weights.IMAGENET1K_V1` ont été téléchargés avec succès et mis en cache dans l'environnement utilisateur.

Ils seront utilisés ultérieurement pour initialiser l'encodeur ResNet-18 dans les expériences sur CUB-200.

### 5. Exécution du job SLURM

Le script `ex0.sh` a été soumis avec succès sur le cluster Arcadia.

- **Identifiant du job :** 57590
- **Partition :** gpu
- **GPU demandé :** NVIDIA H100 NVL
- **Statut :** Terminé avec succès

Le script `check_env.py` a confirmé la disponibilité de toutes les ressources et dépendances nécessaires.

**Conclusion :** L'environnement de travail est correctement configuré. Les bibliothèques, le GPU, les jeux de données et les poids pré-entraînés sont accessibles. Nous pouvons passer aux expériences de pré-entraînement contrastif SimCLR.
