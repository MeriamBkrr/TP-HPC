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


## Exercice 2 — Évaluation des représentations

### 1. Méthodologie

L'objectif de cet exercice est d'évaluer la qualité des représentations apprises par SimCLR et de les comparer à celles d'un encodeur aléatoire et d'un modèle entraîné de manière supervisée.

Deux méthodes d'évaluation sont utilisées sur CIFAR-10 :

- **k-NN (k = 20)** : les représentations des images de test sont comparées à celles des images d'entraînement à l'aide de la similarité cosinus. La classe prédite correspond à la majorité parmi les 20 voisins les plus proches.
- **Linear probe** : un classifieur linéaire est entraîné sur les représentations extraites par l'encodeur gelé. Les paramètres de l'encodeur ne sont pas modifiés pendant cette étape.

Les évaluations sont réalisées dans l'espace de représentation `h` et, lorsque demandé, dans l'espace de projection `z`.

Des sous-ensembles stratifiés contenant 100 %, 10 % ou 1 % des données étiquetées sont également utilisés afin d'étudier l'efficacité des représentations lorsque les labels sont limités.

### 2. Comparaison des checkpoints SimCLR de l'enseignant

Les checkpoints fournis par l'enseignant sont évalués dans l'espace `h`, en utilisant toutes les données étiquetées.

| Époques | k-NN | Linear probe |
|---:|---:|---:|
| 10 | 66,87 % | 73,15 % |
| 25 | 70,34 % | 75,93 % |
| 50 | 72,64 % | 77,00 % |
| 100 | 71,40 % | 77,51 % |
| 200 | 75,03 % | 79,57 % |
| 500 | 87,53 % | 88,87 % |

![Évolution de la précision k-NN des checkpoints enseignant](courbe_knn_teacher.png)

![Évolution de la précision du linear probe des checkpoints enseignant](courbe_probe_teacher.png)

Les deux métriques présentent une tendance générale à l'amélioration avec l'entraînement. Une légère baisse de la précision k-NN est toutefois observée entre 50 et 100 époques. Le meilleur résultat est obtenu à 500 époques, avec 87,53 % en k-NN et 88,87 % en linear probe.

Cette évolution montre que l'apprentissage contrastif continue d'améliorer la qualité des représentations sur une durée d'entraînement plus importante.

### 3. Comparaison avec notre SimCLR

Notre modèle SimCLR, entraîné pendant 30 époques, obtient les résultats suivants :

| Espace | Labels utilisés | k-NN | Linear probe |
|---|---:|---:|---:|
| h | 100 % | 78,00 % | 81,10 % |
| h | 10 % | 74,05 % | 77,44 % |
| h | 1 % | 67,91 % | 68,90 % |
| z | 100 % | 76,93 % | 76,12 % |
| z | 10 % | 73,67 % | 74,23 % |
| z | 1 % | 68,76 % | 65,31 % |

Avec toutes les données étiquetées, notre modèle atteint 78,00 % en k-NN et 81,10 % en linear probe dans l'espace `h`.

Ces résultats sont supérieurs à ceux du checkpoint enseignant à 25 époques (70,34 % et 75,93 %) et à 50 époques (72,64 % et 77,00 %). Cependant, le checkpoint enseignant à 500 époques reste nettement meilleur.

Cette comparaison est intéressante, mais le nombre d'époques ne suffit pas à lui seul pour garantir un budget de calcul identique. Notre entraînement a duré 9,7 minutes ; nous ne disposons pas ici de la durée d'entraînement des checkpoints enseignants.

### 4. Comparaison des espaces h et z

L'espace `h` correspond à la représentation extraite par l'encodeur ResNet-18, tandis que `z` correspond à la projection produite par la tête de projection utilisée pendant l'apprentissage contrastif.

Les résultats montrent que :

- Dans l'espace `h`, le linear probe obtient de meilleurs résultats pour les trois fractions de labels.
- En k-NN, `h` est légèrement meilleur avec 100 % et 10 % des labels.
- Avec seulement 1 % des labels, `z` obtient un k-NN légèrement supérieur à `h` (68,76 % contre 67,91 %).
- En revanche, le linear probe dans `h` atteint 68,90 %, contre 65,31 % dans `z`.

Globalement, l'espace `h` fournit les représentations les plus adaptées à la classification sur notre expérience. La tête de projection `z`, optimisée pour la perte contrastive, ne produit pas nécessairement les caractéristiques les plus pertinentes pour une tâche de classification.

### 5. Effet de la quantité de labels

Les résultats de notre SimCLR montrent que les performances diminuent lorsque la quantité de labels disponibles diminue. Cette baisse reste toutefois limitée par rapport à la réduction importante du nombre d'exemples étiquetés.

Dans l'espace `h`, le linear probe passe de 81,10 % avec 100 % des labels à 77,44 % avec 10 %, puis à 68,90 % avec seulement 1 %.

Le checkpoint enseignant à 500 époques conserve également de très bonnes performances avec peu de labels :

| Espace | Labels utilisés | k-NN | Linear probe |
|---|---:|---:|---:|
| h | 100 % | 87,53 % | 88,87 % |
| h | 10 % | 85,76 % | 87,33 % |
| h | 1 % | 80,88 % | 80,70 % |
| z | 10 % | 85,81 % | 86,38 % |
| z | 1 % | 81,09 % | 79,57 % |

Ces résultats illustrent l'intérêt de l'apprentissage contrastif : un encodeur pré-entraîné peut fournir des représentations utiles même lorsque peu de labels sont disponibles pour entraîner le classifieur.

### 6. Comparaison avec l'encodeur aléatoire

L'encodeur aléatoire obtient les résultats suivants dans l'espace `h` :

| Labels utilisés | k-NN | Linear probe |
|---:|---:|---:|
| 100 % | 39,01 % | 42,64 % |
| 10 % | 32,27 % | 37,74 % |
| 1 % | 24,89 % | 26,45 % |

Ces résultats dépassent parfois les 10 % correspondant à une classification aléatoire sur CIFAR-10. Cela s'explique par le fait que les filtres convolutifs d'un ResNet-18 initialisé aléatoirement peuvent déjà extraire certaines caractéristiques visuelles de bas niveau, comme les contours, les textures et les motifs.

L'encodeur n'a cependant pas appris de représentations sémantiques pertinentes comparables à celles obtenues après le pré-entraînement SimCLR.

### 7. Comparaison avec l'apprentissage supervisé

Deux modèles ResNet-18 ont été entraînés directement avec les labels de CIFAR-10 pendant 30 époques.

| Modèle | Labels utilisés | Accuracy du classifieur |
|---|---:|---:|
| ResNet-18 supervisé | 100 % | 92,60 % |
| ResNet-18 supervisé | 10 % | 64,56 % |

Les évaluations des encodeurs supervisés gelés donnent également les résultats suivants :

| Modèle | Labels utilisés | k-NN | Linear probe |
|---|---:|---:|---:|
| Supervisé, 100 % | 100 % | 92,71 % | 92,70 % |
| Supervisé, 10 % | 10 % | 63,82 % | 65,26 % |

Avec 100 % des labels, l'apprentissage supervisé obtient les meilleures performances. Avec seulement 10 % des labels, ses résultats diminuent fortement, alors que le checkpoint SimCLR de l'enseignant à 500 époques conserve de bonnes performances.

Cette comparaison met en évidence l'intérêt du pré-entraînement auto-supervisé lorsque les annotations sont limitées. Il faut néanmoins distinguer l'accuracy du classifieur supervisé de l'évaluation k-NN et linear probe des encodeurs gelés.

### 8. Discussion sur les budgets d'entraînement

Plusieurs critères peuvent être utilisés pour comparer les budgets :

- **Nombre d'époques** : notre SimCLR a été entraîné pendant 30 époques, contre 10 à 500 pour les checkpoints enseignants.
- **Nombre d'images traitées** : il dépend du nombre d'époques et de la taille du jeu de données.
- **Temps de calcul** : notre entraînement SimCLR a duré 9,7 minutes sur le GPU H100 NVL.

Le nombre d'époques ne constitue donc pas, à lui seul, une mesure parfaite du coût de calcul. Une comparaison rigoureuse nécessiterait également de connaître les configurations d'entraînement et les temps de calcul des checkpoints enseignants.

### 9. Conclusion

Cet exercice montre que le pré-entraînement contrastif SimCLR permet d'apprendre des représentations visuelles utiles pour la classification, même lorsque peu de labels sont disponibles.

Notre modèle entraîné pendant 30 époques obtient 81,10 % en linear probe dans l'espace `h`. Le checkpoint enseignant à 500 époques atteint 88,87 %, tandis que le modèle supervisé entraîné avec toutes les étiquettes atteint 92,70 % en linear probe.

L'espace `h` est globalement plus performant que l'espace `z` pour notre modèle. Enfin, les expériences avec 1 % et 10 % des labels montrent que les représentations apprises par SimCLR réduisent la dépendance à une grande quantité de données annotées.
