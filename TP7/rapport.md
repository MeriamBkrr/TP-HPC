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

# Exercice 3 — Température et augmentations

## 3.1 Résultats des six expériences

Les six expériences sont réalisées pendant 10 époques, avec une taille de batch de 256 et une graine identique. Chaque expérience modifie un seul paramètre par rapport à la référence.

| Expérience | Température | Augmentations | k-NN | Alignement | Uniformité | Perte finale |
|---|---:|---|---:|---:|---:|---:|
| abl-ref | 0,2 | Complètes | 70,19 % | 0,3566 | -3,6965 | 2,6971 |
| abl-tau005 | 0,05 | Complètes | 67,63 % | 0,3767 | -3,4433 | 0,7130 |
| abl-tau05 | 0,5 | Complètes | 66,97 % | 0,2796 | -3,2921 | 4,6796 |
| abl-tau1 | 1,0 | Complètes | 62,25 % | 0,2391 | -2,7925 | 5,4327 |
| abl-nocolor | 0,2 | Sans couleur | 45,90 % | 0,1596 | -3,8430 | 2,0166 |
| abl-nocrop | 0,2 | Sans recadrage | 43,32 % | 0,0202 | -3,9248 | 1,6042 |

Les métriques d'alignement et d'uniformité sont calculées dans l'espace de projection z. Selon les critères de Wang et Isola, des valeurs plus faibles indiquent un meilleur alignement des vues positives et une meilleure uniformité des représentations sur la sphère.

## 3.2 Effet de la température

La température contrôle la concentration de la distribution softmax dans la perte InfoNCE.

Une température faible, comme 0,05, accentue les différences de similarité et donne davantage de poids aux négatifs difficiles. Cela peut rendre l'apprentissage plus sensible aux faux négatifs : deux images appartenant à la même classe peuvent être considérées comme négatives.

Dans nos expériences, la température 0,2 obtient la meilleure précision k-NN (70,19 %). Avec 0,5, elle descend à 66,97 %, puis à 62,25 % avec 1,0. Une température trop élevée semble donc réduire la qualité des représentations apprises dans cette expérience.

La perte finale ne permet pas de comparer directement les températures. En effet, la température intervient dans la division des similarités avant le softmax et modifie l'échelle des logits ainsi que la valeur de l'objectif. La perte de 0,713 obtenue avec 0,05 ne signifie donc pas que cette représentation est meilleure que celle obtenue avec 0,2.

## 3.3 Effet des augmentations

La suppression de la distorsion de couleur fait passer la précision k-NN de 70,19 % à 45,90 %. Sans cette transformation, le réseau peut exploiter les couleurs dominantes et les corrélations entre couleurs et classes comme raccourci, plutôt que d'apprendre des caractéristiques visuelles robustes.

La suppression du recadrage entraîne une baisse encore plus importante, avec une précision de 43,32 %. Les deux vues conservent alors le même cadrage global. Le réseau peut s'appuyer sur la position des objets, l'arrière-plan et la structure globale de l'image, sans apprendre suffisamment à reconnaître les objets à différentes échelles ou à partir de leurs différentes parties.

Les valeurs d'alignement et d'uniformité sont pourtant plus faibles dans ces deux expériences. Cela montre que ces métriques ne suffisent pas à évaluer la qualité sémantique des représentations : un meilleur alignement et une meilleure uniformité ne garantissent pas une meilleure classification.

## 3.4 Limites d'une expérience de 10 époques

Ces conclusions doivent être nuancées, car les expériences ne durent que 10 époques. Les effets observés peuvent évoluer avec un entraînement plus long. Certaines configurations pourraient notamment apprendre plus lentement et rattraper leur retard.

Pour vérifier la stabilité des conclusions, il faudrait répéter les six expériences sur 500 époques, avec les mêmes configurations et plusieurs graines, puis comparer les courbes d'apprentissage et les performances finales.

Une extrapolation linéaire à partir des durées observées donne un coût d'environ 15 heures de GPU pour les six entraînements de 500 époques. Cette expérience serait donc nettement plus coûteuse.

## 3.5 Durée des époques et goulot d'étranglement

| Expérience | Durée moyenne d'une époque |
|---|---:|
| abl-ref | 21,1 s |
| abl-tau005 | 18,0 s |
| abl-tau05 | 14,0 s |
| abl-tau1 | 15,7 s |
| abl-nocolor | 10,6 s |
| abl-nocrop | 17,6 s |

Les expériences sans distorsion de couleur et sans recadrage sont plus rapides que la référence. La suppression de transformations réduit le coût du prétraitement des images, notamment sur les CPU.

Cela indique que les performances ne dépendent pas uniquement de la puissance du GPU. Le chargement et les transformations des données peuvent également limiter le débit d'entraînement. Le pipeline de données constitue donc un goulot d'étranglement potentiel, conformément aux notions étudiées en séance 6.

## 3.6 Conclusion

La température et les augmentations influencent fortement la qualité des représentations contrastives. Dans nos expériences courtes, la température 0,2 offre la meilleure précision k-NN parmi les températures testées. La distorsion de couleur et surtout le recadrage jouent également un rôle important : leur suppression dégrade fortement les performances de classification.

Enfin, les métriques géométriques doivent être interprétées avec la précision k-NN et non isolément. La durée des expériences montre aussi l'importance du prétraitement et du chargement des données dans les performances globales.

## 3.7 Pour aller plus loin : taille du batch et accumulation des gradients

Trois configurations sont comparées pendant 10 époques, avec une température de 0,2 et les mêmes augmentations.

| Configuration | Batch physique | Accumulation | k-NN | Alignement | Uniformité | Perte finale | Temps/époque |
|---|---:|---:|---:|---:|---:|---:|---:|
| abl-b64 | 64 | 1 | 69,74 % | 0,3501 | -3,6699 | 1,4962 | 16,8 s |
| abl-b64-acc4 | 64 | 4 | 69,40 % | 0,3523 | -3,6556 | 1,5188 | 14,3 s |
| abl-ref | 256 | 1 | 70,19 % | 0,3566 | -3,6965 | 2,6971 | 21,1 s |

Les précisions k-NN sont proches pour les trois configurations. Le vrai batch de 256 obtient le meilleur résultat, avec 70,19 %, contre 69,74 % pour le batch de 64 et 69,40 % pour le batch de 64 avec accumulation.

### L'accumulation remplace-t-elle un vrai grand batch ?

Non, pas dans notre implémentation de la perte InfoNCE.

L'accumulation des gradients permet de calculer plusieurs gradients sur des micro-batchs de 64 exemples, puis de mettre à jour les poids après quatre micro-batchs. Le batch effectif pour l'optimisation est donc de 256 exemples.

Cependant, la perte contrastive est calculée séparément sur chaque micro-batch. Les exemples des autres micro-batchs ne sont pas utilisés comme négatifs. Chaque vue dispose donc d'un ensemble de négatifs plus petit que dans un vrai batch de 256.

Avec un vrai batch de 256, la perte InfoNCE bénéficie de davantage de négatifs simultanément, ce qui modifie le signal contrastif et peut améliorer la qualité des représentations.

L'accumulation ne reproduit donc pas exactement un grand batch pour InfoNCE, même si elle permet d'obtenir un batch effectif comparable pour la mise à jour des paramètres.

### Comparaison des durées

Le vrai batch de 256 est le plus lent avec 21,1 secondes par époque. Le batch de 64 prend 16,8 secondes et l'accumulation de quatre micro-batchs 14,3 secondes.

L'accumulation peut réduire les besoins en mémoire, mais elle implique plusieurs passages avant et arrière. Les durées observées dépendent également des coûts de calcul et de synchronisation. Elles ne constituent donc pas une règle générale de performance.

Enfin, les pertes finales ne doivent pas être comparées directement entre les tailles de batch : le nombre de négatifs présents dans le dénominateur d'InfoNCE change avec la taille du batch.

### Conclusion

L'accumulation des gradients est une technique utile pour limiter la mémoire nécessaire à l'entraînement. Toutefois, elle ne remplace pas un vrai grand batch dans l'apprentissage contrastif, car elle ne permet pas d'utiliser simultanément tous les exemples comme négatifs dans la même perte InfoNCE.

## Exercice 4 — Apprentissage métrique sur CUB-200

### Protocole expérimental

Le jeu CUB-200-2011 est séparé par classes :
- Entraînement : classes 1 à 80, soit 4 672 images.
- Validation : classes 81 à 100, soit 1 192 images.
- Test : classes 101 à 200, soit 5 924 images.

Le modèle utilisé est un ResNet-18 pré-entraîné sur ImageNet, suivi d'une projection linéaire de dimension 512 vers 128.

Trois approches sont comparées :
1. ImageNet : utilisation directe des représentations de 512 dimensions, sans entraînement sur CUB.
2. Triplet : apprentissage avec batch-hard triplet loss, marge 0,2 et échantillonnage P×K = 16×4.
3. ArcFace : apprentissage avec une marge angulaire m = 0,3 et un facteur d'échelle s = 30.

Les deux méthodes entraînées utilisent AdamW et un scheduler Cosine Annealing pendant 15 époques. Le meilleur checkpoint est sélectionné selon le Recall@1 de validation. Le jeu de test est évalué une seule fois après cette sélection.

### Résultats

| Méthode | Meilleure époque | Validation R@1 | Train R@1 | Test R@1 | Test R@2 | Test R@4 | Test R@8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ImageNet | 0 | 86,41 % | 60,98 % | 47,84 % | 60,55 % | 73,26 % | 83,85 % |
| Triplet | 15 | 86,66 % | 82,94 % | 49,78 % | 62,37 % | 73,73 % | 83,51 % |
| ArcFace | 11 | 87,50 % | 96,53 % | 47,59 % | 61,34 % | 72,91 % | 82,93 % |

### Analyse

La référence ImageNet obtient déjà un Recall@1 de 47,84 % sur les classes de test, ce qui montre que les représentations visuelles pré-entraînées sont utiles même sans adaptation à CUB-200.

Triplet améliore légèrement les performances sur le test : son Recall@1 atteint 49,78 %, le meilleur résultat des trois méthodes. L'apprentissage métrique permet donc une amélioration, mais celle-ci reste modeste.

ArcFace obtient le meilleur Recall@1 en validation (87,50 %) et un Recall@1 d'entraînement très élevé (96,53 %). Cependant, cette performance ne se retrouve pas sur les classes de test, où son Recall@1 est de 47,59 %. Cela suggère une adaptation importante aux classes d'entraînement sans amélioration équivalente de la généralisation.

L'écart entre les résultats de validation et de test doit être interprété avec prudence : les deux ensembles contiennent des classes différentes et leur difficulté peut varier. La validation ne contient que 20 classes, tandis que le test en contient 100.

Le Recall@k augmente avec k pour les trois méthodes : en considérant davantage de voisins, on retrouve plus facilement au moins une image de la même classe. À R@8, les trois approches dépassent 82 % sur le test.

Enfin, le Recall@1 d'entraînement est calculé sur les images d'entraînement elles-mêmes, utilisées comme requêtes et comme galerie (en excluant chaque image elle-même). Il s'agit donc d'une mesure sur les données vues, potentiellement optimiste, et non d'une mesure de généralisation.

### Conclusion

Sur cette expérience, Triplet obtient le meilleur résultat de test, tandis qu'ArcFace obtient le meilleur résultat de validation. La référence ImageNet reste compétitive et montre l'intérêt du pré-entraînement. Les résultats soulignent l'importance d'évaluer les méthodes sur des classes jamais vues pendant l'apprentissage.

### Expériences complémentaires (Ex4bis)

Cinq expériences supplémentaires ont été réalisées pour étudier la sensibilité des méthodes à la graine aléatoire, à la marge ArcFace et au taux d'apprentissage.

| Expérience | Graine | Paramètre modifié | Validation R@1 | Train R@1 | Test R@1 |
|---|---:|---|---:|---:|---:|
| Triplet | 0 | Configuration initiale | 86,66 % | 82,94 % | 49,78 % |
| Triplet | 1 | Graine | 87,25 % | 76,63 % | 49,54 % |
| ArcFace | 0 | Configuration initiale | 87,50 % | 96,53 % | 47,59 % |
| ArcFace | 1 | Graine | 87,42 % | 83,33 % | 47,89 % |
| ArcFace | 0 | Marge m = 0,5 | 86,83 % | 90,73 % | 49,56 % |
| Triplet | 0 | Learning rate = 3e-5 | 86,24 % | 72,92 % | 51,50 % |
| ArcFace | 0 | Learning rate = 3e-5 | 86,58 % | 82,04 % | 49,58 % |

#### Analyse des expériences complémentaires

**Influence de la graine aléatoire :** les résultats de Triplet sont proches entre les deux graines (49,78 % et 49,54 % de Recall@1 test). ArcFace présente également des résultats proches (47,59 % et 47,89 %). Cela indique une certaine stabilité des performances sur ces deux exécutions, sans toutefois suffire à caractériser leur variabilité statistique.

**Influence de la marge ArcFace :** augmenter la marge angulaire de 0,3 à 0,5 améliore le Recall@1 test de 47,59 % à 49,56 %. Le score de validation diminue légèrement, ce qui rappelle que le meilleur réglage sur validation n'est pas nécessairement celui qui donne le meilleur résultat sur un test indépendant.

**Influence du learning rate :** diminuer le learning rate de 1e-4 à 3e-5 améliore le Recall@1 test de Triplet de 49,78 % à 51,50 %. Cette configuration obtient le meilleur résultat de l'ensemble des expériences. Pour ArcFace, le même changement améliore également le Recall@1 test, de 47,59 % à 49,58 %.

#### Conclusion finale de l'exercice 4

La comparaison montre que le pré-entraînement ImageNet fournit déjà des représentations pertinentes pour la recherche d'images d'oiseaux. L'apprentissage métrique permet d'améliorer ces représentations, mais les gains restent modérés et dépendent des hyperparamètres.

La meilleure configuration observée est Batch-hard Triplet avec un learning rate de 3e-5, qui atteint 51,50 % de Recall@1 sur les classes de test. ArcFace obtient de bons résultats en validation, mais ne dépasse pas Triplet sur le test.

Ces résultats illustrent l'importance du choix des hyperparamètres et de l'évaluation sur des classes jamais vues pendant l'entraînement. Le meilleur score observé sur ce jeu de test ne constitue pas une garantie de performance sur d'autres ensembles de données.

# Exercice 5 — Visualisation et analyse des échecs

## 5.1. Visualisation des représentations CIFAR-10

Le Projector TensorBoard permet de visualiser les représentations apprises par les quatre encodeurs : aléatoire, SimCLR entraîné pendant 30 époques, SimCLR enseignant entraîné pendant 500 époques et modèle supervisé.

Les projections t-SNE et UMAP permettent d'observer l'organisation des représentations et les mélanges entre classes. Elles complètent les mesures quantitatives de l'exercice 2 : le k-NN et la sonde linéaire évaluent les performances, tandis que le Projector permet d'examiner visuellement les voisinages et les confusions.

Les résultats quantitatifs montrent une progression nette entre l'encodeur aléatoire et les encodeurs entraînés. Pour le modèle aléatoire, le k-NN atteint 39,01 % et la sonde linéaire 42,64 %. Notre SimCLR atteint respectivement 78,00 % et 81,10 %. Le SimCLR enseignant à 500 époques atteint 87,53 % et 88,87 %, tandis que le modèle supervisé atteint environ 92,7 %.

Ces résultats indiquent que l'apprentissage des représentations améliore nettement la séparation des classes. Le modèle supervisé reste le meilleur sur CIFAR-10, mais le pré-entraînement auto-supervisé permet déjà d'obtenir des représentations très informatives sans utiliser les étiquettes pendant son entraînement.

Les captures du Projector permettent de compléter cette comparaison en identifiant les classes visuellement proches et les zones de mélange entre catégories.

## 5.2. Visualisation des représentations CUB-200

Les représentations des 20 premières espèces du jeu de test ont été visualisées avec les modèles Triplet et ArcFace.

Les deux méthodes apprennent des représentations utiles, mais leurs résultats quantitatifs sur l'ensemble du test montrent un léger avantage du Triplet dans notre expérience initiale :

- Triplet : Recall@1 = 49,78 %.
- ArcFace : Recall@1 = 47,59 %.

Les expériences complémentaires montrent toutefois que les hyperparamètres influencent les résultats. Avec un taux d'apprentissage de 3e-5, le Triplet atteint 51,50 % de Recall@1, contre 49,58 % pour ArcFace.

Les projections doivent être interprétées à partir des voisinages et des mélanges entre espèces, et non uniquement à partir de la taille apparente des amas.

## 5.3. Analyse des échecs CUB

Les grilles failures_triplet.png et failures_arcface.png présentent les requêtes mal classées en Recall@1 et leurs cinq plus proches voisins.

Le cadre bleu désigne la requête, le vert un voisin de la même espèce et le rouge un voisin d'une autre espèce.

Résultats sur les 5 924 images de test :

| Méthode | Échecs Recall@1 | Recall@1 |
|---|---:|---:|
| Triplet | 2 983 | 49,65 % |
| ArcFace | 3 097 | 47,72 % |

Les journaux montrent plusieurs confusions entre espèces visuellement proches :

- **Espèces proches :** les vireos, les warblers, les sparrows et les différentes espèces de sternes apparaissent régulièrement parmi les voisins. Des espèces partageant des couleurs et des formes similaires peuvent produire des représentations proches. Une solution serait d'utiliser davantage d'exemples difficiles et des données plus nombreuses pour ces espèces.
- **Ressemblance entre espèces apparentées :** les confusions entre Common Raven et White-necked Raven illustrent la difficulté de distinguer des espèces présentant une apparence générale similaire. Des caractéristiques visuelles plus fines pourraient améliorer la distinction.
- **Variabilité des images :** les différences de pose, de cadrage et d'arrière-plan peuvent modifier fortement l'apparence d'un oiseau. Des augmentations adaptées, un recadrage plus pertinent et une attention portée à la région de l'oiseau pourraient limiter cet effet.
- **Variabilité au sein d'une espèce :** les différences d'âge, de plumage ou de sexe peuvent rendre deux individus d'une même espèce très différents. Il faudrait enrichir les données d'entraînement avec cette diversité.

Ces catégories constituent des hypothèses explicatives à partir des confusions observées dans les journaux et les grilles. Elles ne permettent pas d'attribuer avec certitude chaque erreur à une cause visuelle unique.

Le Triplet obtient moins d'échecs que l'ArcFace dans notre expérience initiale. Il constitue donc un choix légèrement plus performant pour la recherche de voisins similaires sur ce jeu de test.

## 5.4. Limites de t-SNE et UMAP

t-SNE et UMAP projettent des représentations de grande dimension dans un espace en deux dimensions. Cette réduction facilite la visualisation, mais entraîne une perte d'information.

Les distances entre groupes et leur taille apparente ne reflètent pas nécessairement les distances réelles dans l'espace initial. Les résultats dépendent également des paramètres de projection et, selon la méthode, de l'initialisation.

Une séparation visuelle en deux dimensions ne garantit donc pas une bonne performance de classification. Il faut compléter l'analyse par des métriques quantitatives telles que le k-NN, la sonde linéaire et Recall@k.

# Conclusion générale et recommandation

## Pré-entraînement auto-supervisé : un million d'images non annotées et 5 000 images annotées

Je recommanderais un pré-entraînement auto-supervisé lorsque l'entreprise possède un grand volume d'images non annotées et peu de données annotées.

Le million d'images permet d'apprendre des représentations générales sans mobiliser de ressources humaines pour annoter chaque image. Les 5 000 images annotées peuvent ensuite servir à entraîner une sonde linéaire, à ajuster le modèle ou à réaliser une spécialisation sur la tâche cible.

Cette approche est particulièrement intéressante lorsque l'annotation est coûteuse et que les images non annotées sont représentatives des données utilisées en production. Elle nécessite toutefois un coût initial de calcul pour le pré-entraînement et une validation sur la tâche réelle.

Nos expériences CIFAR-10 illustrent cet intérêt : notre SimCLR entraîné pendant 30 époques obtient 81,10 % avec la sonde linéaire, contre 42,64 % pour l'encodeur aléatoire.

## Choix d'une perte pour un moteur de recherche de produits similaires

Pour construire un moteur de recherche de produits similaires, je privilégierais une perte de type Triplet.

L'objectif est de rapprocher les représentations de produits similaires et d'éloigner celles de produits différents. Cette approche correspond directement à la recherche par voisinage dans un espace d'embeddings.

Dans nos expériences CUB, le Triplet obtient le meilleur Recall@1 observé : 51,50 % avec un taux d'apprentissage de 3e-5, contre 49,58 % pour ArcFace avec le même taux d'apprentissage.

ArcFace reste intéressant lorsque les catégories sont connues et relativement fixes, car il apprend à distinguer explicitement les classes. Le Triplet est plus directement adapté à une recherche par similarité, notamment lorsque de nouveaux produits peuvent être ajoutés à la base sans réentraîner un classifieur pour chaque nouvelle catégorie.

En termes de calcul, les expériences CUB ont été relativement rapides sur GPU H100 : environ 1 à 2 minutes par entraînement dans notre configuration. Le pré-entraînement SimCLR CIFAR-10 de 30 époques a pris environ 9,7 minutes sur H100. Ces durées donnent un ordre de grandeur pour nos petits jeux de données, mais ne peuvent pas être extrapolées directement à un million d'images.

Pour une application réelle, je commencerais par un pré-entraînement auto-supervisé, puis un entraînement Triplet avec des exemples positifs et négatifs représentatifs. Je mesurerais ensuite Recall@k, la latence de recherche et le coût mémoire de l'indexation avant le déploiement.
