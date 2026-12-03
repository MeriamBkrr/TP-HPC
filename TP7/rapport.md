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

## Exercice 1 — Pré-entraînement SimCLR

### 1. Test de la fonction de perte NT-Xent

Les tests de la fonction NT-Xent permettent de vérifier son comportement selon les représentations utilisées.

- Vues indépendantes : 6.3559.
- Vues identiques : 1.5690.
- Embeddings identiques : 6.2364.

Lorsque les deux vues sont identiques, leur similarité est plus élevée, ce qui facilite leur rapprochement et diminue la perte.

Lorsque tous les embeddings sont identiques, le modèle ne distingue plus la vue positive des autres candidats. La perte théorique est alors égale à ln(511), soit environ 6,236 pour un batch de 256 images.

Lors de la première itération de l'entraînement, la perte mesurée est de 6,8997, proche de la valeur théorique ln(1023) ≈ 6,930. Cela indique qu'au début, les représentations ne sont pas encore suffisamment discriminantes.

### 2. Dimensions des logits et consommation mémoire

Avec un batch de 512 images et deux vues par image, le modèle traite 1024 représentations.

La matrice des logits possède donc les dimensions 1024 × 1024.

Pour chaque ancre, on retrouve :
- 1 vue positive ;
- 1022 négatifs ;
- 1 élément correspondant à elle-même, masqué dans la matrice.

En float32, chaque élément occupe 4 octets. La matrice nécessite donc :

1024 × 1024 × 4 = 4 194 304 octets, soit environ 4 Mio.

Le pic mémoire GPU mesuré pendant l'entraînement est de 2,64 Go. Cette différence s'explique par la mémoire utilisée par ResNet-18, les activations intermédiaires nécessaires à la rétropropagation, les gradients, les paramètres de l'optimiseur ainsi que les espaces de travail CUDA et cuDNN.

### 3. Évolution de la perte et de la précision k-NN

L'entraînement a été réalisé sur 30 époques avec un batch de 512 images, une température τ = 0,2 et les augmentations SimCLR complètes.

Résultats obtenus :
- Perte initiale : 6,8997.
- Perte finale : 3,0804.
- Précision k-NN finale : 78,04 %.
- Durée totale : 9,7 minutes.
- Durée moyenne par époque : 14,1 secondes.

Les courbes TensorBoard de la perte d'entraînement et de la précision k-NN seront insérées ci-dessous.

![Courbe de la perte d'entraînement](courbe_loss.png)

![Courbe de la précision k-NN](courbe_knn.png)

La perte continue de diminuer durant les dernières époques. La précision k-NN progresse encore lors de la dernière évaluation.

### 4. Présence de faux négatifs

CIFAR-10 contient 10 classes. En supposant une répartition équilibrée des classes dans le batch, environ 10 % des négatifs d'une ancre appartiennent en réalité à la même classe.

Avec 1022 négatifs par ancre, cela représente approximativement 102 faux négatifs.

Cette situation est problématique, car SimCLR considère ces images comme des exemples négatifs et cherche à les éloigner, alors qu'elles représentent la même catégorie sémantique. Cela peut limiter la qualité des représentations apprises.

### 5. Importance du masquage de la diagonale

La diagonale de la matrice des logits correspond à la similarité entre chaque représentation et elle-même.

Après normalisation L2, cette similarité vaut exactement 1, ce qui correspond à la similarité maximale possible.

Si la diagonale n'était pas masquée, chaque représentation serait considérée comme un négatif particulièrement similaire à l'ancre elle-même.

Le gradient de cette similarité par rapport à la représentation est nul, puisque le produit scalaire normalisé d'un vecteur avec lui-même reste égal à 1. Cependant, cette valeur contribuerait au dénominateur de la fonction softmax, augmentant artificiellement la difficulté de la tâche sans fournir de signal d'apprentissage utile.

Il est donc indispensable de masquer la diagonale avec une valeur négative infinie avant le calcul de la perte.

