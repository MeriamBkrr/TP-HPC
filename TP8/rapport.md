# CI8 – Systèmes de recommandation de films

## Exercice 0 – Mise en place de l'environnement

### 1. Environnement logiciel

L'environnement de travail utilisé est l'environnement Conda `deeplearning`, sur le cluster HPC de Télécom SudParis.

Les dépendances nécessaires, notamment FAISS CPU, ont été installées sans modification des versions de PyTorch et NumPy.

| Composant | Version |
|---|---|
| Python | 3.10.21 |
| PyTorch | 2.14.0+cu130 |
| CUDA | 13.0 |
| NumPy | 2.2.6 |
| FAISS | 1.14.3 |
| TensorBoard | 2.20.0 |

### 2. Matériel utilisé

Le test a été exécuté sur un GPU NVIDIA L4.

- GPU : NVIDIA L4
- Mémoire GPU : 23,7 Go
- CPU alloués : 4
- Threads OpenMP : 4

### 3. Vérification des données

Les trois fichiers bruts de MovieLens-1M ont été détectés sur le cluster :

- `ratings.dat` : accessible
- `movies.dat` : accessible
- `users.dat` : accessible

Les données sont conservées sur le cluster et ne sont pas incluses dans le dépôt Git.

### 4. Test de compatibilité FAISS et PyTorch

Un test de recherche des plus proches voisins a été réalisé afin de vérifier la compatibilité entre FAISS et PyTorch.

Le test utilise 5 000 vecteurs de films et 1 000 vecteurs utilisateurs, avec une dimension de 64. Les 10 plus proches voisins obtenus avec FAISS sont comparés aux résultats de `torch.topk()`.

**Résultats obtenus :**

- Identité des résultats Top-10 : 100 % des requêtes.
- Temps de recherche pour 1 000 requêtes : 12,2 ms.

Les résultats confirment que FAISS et PyTorch fonctionnent correctement dans un même processus et produisent des résultats identiques sur l'ensemble des requêtes testées.

### 5. Exécution SLURM

Le script `ex0.sh` a été soumis sur la partition GPU.

- Identifiant du job : 63131
- État final : COMPLETED
- Code de sortie : 0:0

### 6. Conclusion

La configuration de l'environnement est terminée avec succès. FAISS est installé et compatible avec PyTorch, les données MovieLens-1M sont accessibles et le GPU NVIDIA L4 est correctement détecté.

L'environnement est désormais prêt pour la préparation des données et les expériences de recommandation.



## Exercice 1 – Préparation des données

### 1.1 Statistiques du jeu de données

Le jeu de données contient 6 040 utilisateurs, 3 706 films et 1 000 209 interactions. Sa densité est de 0,0447. Le nombre d'interactions par utilisateur varie de 20 à 2 314, avec une médiane de 96.

Les 20 % de films les plus populaires concentrent 65,2 % des interactions. Cette forte concentration montre qu'il sera difficile de dépasser une recommandation basée uniquement sur la popularité.

### 1.2 Ex æquo temporels

53,2 % des interactions consécutives d'un même utilisateur ont exactement le même timestamp. Pour 42,1 % des utilisateurs, les deux derniers films ont également la même date.

Le dernier film vu ne peut donc pas toujours être déterminé précisément. Nous utilisons un départage déterministe basé sur l'identifiant du film afin de garantir la reproductibilité. Cependant, cet ordre ne correspond pas nécessairement à l'ordre réel de visionnage et peut introduire des transitions artificielles dans le modèle séquentiel de l'exercice 5.

### 1.3 Influence du seuil de note

| Statistique | Toutes les notes (≥ 1) | Notes ≥ 4 |
|---|---:|---:|
| Utilisateurs | 6 040 | 6 038 |
| Films | 3 706 | 3 533 |
| Interactions | 1 000 209 | 575 281 |
| Densité | 0,0447 | 0,0270 |
| Médiane des interactions par utilisateur | 96 | 58 |
| Part des interactions des 20 % de films les plus populaires | 65,2 % | 72,8 % |

Le nombre maximal d'interactions par utilisateur passe également de 2 314 à 1 435, tandis que le minimum passe de 20 à 1. Le seuil réduit donc les historiques disponibles et peut rendre certaines recommandations plus difficiles.

Avec toutes les notes, le modèle considère toute interaction comme positive, même si le film a reçu une seule étoile. Avec un seuil de 4, seules les interactions associées à une note élevée sont considérées comme positives. Les métriques d'évaluation ne mesurent donc pas exactement la même chose : dans le premier cas, la capacité à retrouver les films évalués ; dans le second, la capacité à retrouver les films appréciés.




## Exercice 2 – Évaluation et baseline popularité

### 2.1 Évaluation sur tout le catalogue

La baseline popularité recommande à chaque utilisateur les films les plus vus dans les données d'entraînement, après avoir retiré les films déjà visionnés.

Les résultats obtenus sur l'ensemble du catalogue sont :

| Métrique | Résultat |
|---|---:|
| Recall@10 | 0,0353 |
| NDCG@10 | 0,0173 |
| Recall@20 | 0,0636 |
| NDCG@20 | 0,0244 |

Ces résultats montrent que la popularité constitue une baseline simple, mais limitée. Elle ne tient pas compte des préférences individuelles des utilisateurs.

### 2.2 Comparaison avec 100 négatifs échantillonnés

Le HR@10 obtenu avec 100 négatifs échantillonnés est de 0,4363 (43,63 %), alors que le Recall@10 sur tout le catalogue est seulement de 0,0353 (3,53 %).

Cette différence importante illustre le piège des négatifs échantillonnés. Lorsque le film cible est comparé à seulement 100 films non vus tirés au hasard, il est souvent plus facile de le classer parmi les dix premiers. Les films tirés au hasard peuvent notamment être peu populaires.

L'évaluation sur tout le catalogue est donc plus exigeante et donne une vision plus réaliste de la capacité du modèle à retrouver le film cible parmi tous les films disponibles.

### 2.3 Influence du filtrage des films déjà vus

| Métrique | Avec filtrage | Sans filtrage |
|---|---:|---:|
| Recall@10 | 0,0353 | 0,0164 |
| NDCG@10 | 0,0173 | 0,0085 |
| Recall@20 | 0,0636 | 0,0363 |
| NDCG@20 | 0,0244 | 0,0135 |

Sans filtrage, les performances diminuent. En effet, les films déjà vus restent dans le classement et peuvent occuper les premières positions, empêchant les films cibles d'obtenir un rang élevé.

Le filtrage des films déjà visionnés est donc indispensable pour évaluer correctement un système qui doit proposer de nouvelles recommandations.

### 2.4 Gestion des ex æquo

Le modèle constant attribue exactement le même score à tous les films. Les résultats dépendent fortement de la règle utilisée pour traiter les ex æquo.

| Métrique | Ex æquo pessimistes | Ex æquo optimistes |
|---|---:|---:|
| Recall@10 | 0 | 1 |
| NDCG@10 | 0 | 1 |
| Recall@20 | 0 | 1 |
| NDCG@20 | 0 | 1 |

Avec la règle pessimiste, tous les films ayant le même score que la cible sont comptés avant celle-ci. Le rang obtenu est donc trop élevé pour atteindre les seuils de 10 ou 20.

Avec la règle optimiste, les ex æquo sont ignorés. La cible obtient alors artificiellement le rang 0, ce qui donne des métriques parfaites.

Ces résultats ne signifient pas que le modèle constant est performant. Ils montrent que le traitement des ex æquo influence fortement les métriques. Des modèles produisant des scores discrets ou arrondis peuvent également générer de nombreux ex æquo.

### 2.5 Métriques de popularité et d'équité

Les métriques obtenues pour la baseline popularité sont :

| Métrique | Résultat |
|---|---:|
| Popularité moyenne | 0,4163 |
| Couverture du catalogue | 0,0534 (5,34 %) |
| Part de films populaires | 1,0000 (100 %) |
| ΔGAP – Niche | 2,8355 |
| ΔGAP – Divers | 1,6637 |
| ΔGAP – Blockbuster | 1,0338 |

La couverture de 5,34 % indique que le système recommande seulement une petite partie du catalogue. De plus, 100 % des recommandations appartiennent aux 20 % de films les plus populaires.

Les valeurs positives de ΔGAP indiquent une exposition accrue aux films populaires par rapport à la popularité moyenne des profils d'entraînement des groupes concernés. Cet effet est particulièrement marqué pour le groupe niche, dont le ΔGAP atteint 2,8355.

La baseline popularité favorise donc fortement les films déjà populaires et offre une faible diversité de recommandations. Ces métriques serviront de référence pour comparer les modèles appris dans les exercices suivants.




## Exercice 3 — Two-Tower, négatifs in-batch et FAISS

### 3.1. Vérification de la fonction de perte InfoNCE

Nous avons testé la fonction `softmax_in_batch` avec cinq configurations différentes.

| Test | Perte obtenue | Interprétation |
|---|---:|---|
| Utilisateur = film | 0.0492 | Les vecteurs sont alignés et le score positif est élevé. |
| Vecteurs indépendants | 6.9315 | Les vecteurs ne présentent aucun alignement particulier. |
| Tous les vecteurs égaux | 6.2383 | La perte est égale à log(512). |
| Même film deux fois | 0.0000 | Le faux négatif est correctement masqué. |
| Correction logQ uniforme | 0.0492 | Une constante soustraite à toutes les colonnes ne modifie pas le softmax. |

Lorsque tous les vecteurs sont égaux, les 512 candidats ont le même score. La probabilité attribuée au positif est donc de 1/512, ce qui donne une perte égale à log(512), soit environ 6.2383.

Avec des vecteurs indépendants, les scores varient aléatoirement. Certains négatifs peuvent obtenir un score supérieur à celui du positif, ce qui explique pourquoi la perte (6.9315) est supérieure à log(512).


### 3.2. Comparaison des quatre entraînements Two-Tower

Nous avons réalisé quatre entraînements en faisant varier successivement la correction logQ, l'utilisation des caractéristiques et la température.

| Modèle | Recall@10 | NDCG@10 | HR@10_s100 | Popularité moyenne | Couverture | GAP N | GAP D | GAP B | Meilleure époque | Durée (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity | 0.0353 | 0.0173 | 0.4363 | 0.4163 | 0.0534 | 2.8355 | 1.6637 | 1.0338 | — | — |
| sm | 0.0434 | 0.0204 | 0.5205 | 0.0493 | 0.9957 | -0.8794 | -0.7393 | -0.4652 | 5 | 0.48 |
| sm-logq | 0.0790 | 0.0394 | 0.7008 | 0.1948 | 0.5626 | 0.1339 | 0.2549 | 0.2732 | 16 | 0.46 |
| sm-logq-feat | **0.0823** | **0.0409** | 0.6944 | 0.1927 | 0.5820 | 0.1411 | 0.2396 | 0.2523 | 20 | 0.75 |
| sm-logq-t05 | 0.0775 | 0.0375 | 0.6656 | 0.1814 | 0.6603 | 0.0470 | 0.1658 | 0.1964 | 18 | 0.48 |

Les quatre modèles Two-Tower obtiennent de meilleurs résultats que le baseline Popularity en termes de Recall@10 et de NDCG@10.

Le modèle `sm-logq-feat` obtient les meilleures performances en précision, avec un Recall@10 de 0.0823 et un NDCG@10 de 0.0409. Le modèle `sm` possède toutefois la couverture la plus élevée (0.9957), ce qui signifie qu'il propose une plus grande diversité de films.

#### Évolution du NDCG@10 sur l'ensemble de validation

La figure suivante présente l'évolution du NDCG@10 sur l'ensemble de validation au cours des entraînements pour les quatre configurations.

![Évolution du NDCG@10 sur l'ensemble de validation pour les quatre entraînements](tensorboard_ndcg10.png)

Les courbes permettent de suivre la progression des performances au fil des époques et de comparer la convergence des différentes configurations.

Les meilleures époques sélectionnées sont :
- `sm` : époque 5.
- `sm-logq` : époque 16.
- `sm-logq-feat` : époque 20.
- `sm-logq-t05` : époque 18.

Le modèle `sm-logq-feat` atteint le meilleur NDCG@10 de validation (0.0463), suivi de `sm-logq` (0.0444), `sm-logq-t05` (0.0426) et `sm` (0.0265).


### 3.3. Effet de la correction logQ

La comparaison entre les modèles `sm` et `sm-logq` permet d'étudier l'effet de la correction logQ.

L'ajout de cette correction améliore fortement la précision :

- Recall@10 : de 0.0434 à 0.0790.
- NDCG@10 : de 0.0204 à 0.0394.
- HR@10_s100 : de 0.5205 à 0.7008.

Cependant, la popularité moyenne des recommandations augmente également, passant de 0.0493 à 0.1948. La proportion de films populaires recommandés passe de 23.25 % à 86.16 %.

La correction logQ tient compte de la fréquence d'échantillonnage des films dans les batches. Dans notre expérience, elle améliore nettement la qualité des recommandations, mais s'accompagne d'une plus forte concentration sur les films populaires.

### 3.4. Effet des caractéristiques et lien avec le cold-start

Nous comparons les résultats de `sm-logq` et `sm-logq-feat`, notamment à travers la métrique Recall@20_tail.

| Modèle | Recall@20_tail |
|---|---:|
| sm | 0.1050 |
| sm-logq | 0.0533 |
| sm-logq-feat | 0.0570 |
| sm-logq-t05 | 0.0562 |

L'ajout des caractéristiques améliore légèrement le Recall@20_tail, qui passe de 0.0533 à 0.0570 par rapport au modèle `sm-logq`.

Il améliore également les performances globales : le Recall@10 passe de 0.0790 à 0.0823 et le NDCG@10 de 0.0394 à 0.0409.

Les caractéristiques peuvent être utiles dans les situations de cold-start, car elles permettent de représenter les films à partir de leurs informations descriptives, même lorsque peu d'interactions sont disponibles.

Cependant, il faut distinguer les films peu populaires du véritable cold-start : notre expérience mesure ici les recommandations de films moins populaires, et non directement les performances sur des films totalement nouveaux ou des utilisateurs sans historique.

### 3.5. Recherche de candidats avec FAISS

Nous avons utilisé FAISS pour effectuer une recherche exacte des films à recommander à partir des embeddings du modèle `sm-logq`.

Les résultats obtenus sont les suivants :

- Nombre de films : 3 706.
- Nombre de requêtes : 6 040.
- Nombre maximal de films déjà vus par utilisateur : 2 313.
- Proportion de listes identiques à PyTorch : 100 %.
- Recall@10 : 0.0790.
- Latence pour les 6 040 requêtes en un lot : 536.2 ms, soit 88.8 µs par requête.
- Latence pour une requête individuelle : 0.290 ms.

Les listes obtenues avec FAISS sont parfaitement identiques à celles calculées avec `torch.topk`.

Le nombre de voisins recherchés est de 2 323 :

`k_search = 10 + 2313 = 2323`

Cette sur-sélection est nécessaire car certains films retournés par l'index ont déjà été vus par l'utilisateur. Il faut donc rechercher suffisamment de candidats pour qu'il reste au moins 10 films après le filtrage.

Pour notre catalogue de 3 706 films, la recherche exacte reste suffisamment rapide. En revanche, pour un catalogue de dix millions d'articles, une recherche exhaustive nécessiterait beaucoup plus de calculs et de ressources. Un index approximatif devient alors plus intéressant.

### 3.6. Bonus — Comparaison avec l'index IVF

Nous avons également testé un index approximatif `IndexIVFFlat` avec 64 cellules. Le paramètre `nprobe` définit le nombre de cellules explorées pendant chaque recherche.

| nprobe | Rappel par rapport à l'index exact | Latence par requête |
|---:|---:|---:|
| 1 | 0.4183 | 7.7 µs |
| 2 | 0.6316 | 2.7 µs |
| 4 | 0.8217 | 2.7 µs |
| 8 | 0.9315 | 2.5 µs |
| 16 | 0.9835 | 2.5 µs |
| 64 | 1.0000 | 6.8 µs |

Le rappel augmente avec le nombre de cellules explorées. Avec `nprobe = 1`, seuls 41.83 % des voisins exacts sont retrouvés, tandis qu'avec `nprobe = 16`, le rappel atteint 98.35 %.

Lorsque `nprobe = 64`, toutes les cellules sont explorées et le rappel atteint 100 %, mais la recherche devient plus coûteuse.

Nous choisirions `nprobe = 16`, car il offre un bon compromis entre précision et rapidité : il retrouve 98.35 % des voisins de l'index exact, avec une latence mesurée de 2.5 µs par requête.

### 3.7. Conclusion

Cette expérience montre l'intérêt de l'architecture Two-Tower pour la recommandation de films. La correction logQ améliore fortement la précision, tandis que l'ajout de caractéristiques apporte un gain supplémentaire, notamment pour les films moins populaires.

La recherche exacte avec FAISS reproduit parfaitement les résultats de PyTorch sur notre catalogue. Enfin, l'index IVF montre qu'il est possible de réduire le coût de recherche en acceptant une légère approximation. Le choix de l'index dépend donc de la taille du catalogue et du compromis souhaité entre précision et rapidité.



## Exercice 4 — Comparaison des fonctions de coût

### 4.1. Comparaison des performances sur trois graines

Nous avons comparé quatre fonctions de coût : BCE (pointwise), BPR (pairwise), softmax in-batch (listwise) et softmax in-batch avec correction logQ.

Les expériences utilisent la même architecture Two-Tower, les mêmes dimensions d'embedding et les mêmes paramètres d'entraînement. Chaque configuration a été exécutée avec trois graines aléatoires (0, 1 et 2).

Les résultats sont présentés sous la forme moyenne ± écart-type :

| Méthode | Recall@10 | NDCG@10 | HR@10_s100 | avg_pop |
|---|---:|---:|---:|---:|
| BCE | 0.0662 ± 0.0035 | 0.0317 ± 0.0017 | 0.6654 ± 0.0088 | 0.2227 ± 0.0014 |
| BPR | 0.0630 ± 0.0008 | 0.0312 ± 0.0006 | 0.6518 ± 0.0023 | 0.1697 ± 0.0003 |
| Softmax | 0.0437 ± 0.0020 | 0.0206 ± 0.0002 | 0.5257 ± 0.0048 | 0.0480 ± 0.0012 |
| Softmax + logQ | 0.0810 ± 0.0017 | 0.0396 ± 0.0002 | 0.6987 ± 0.0021 | 0.1949 ± 0.0002 |

La configuration softmax + logQ obtient les meilleures performances en Recall@10 et NDCG@10. La correction logQ améliore donc nettement les performances de la softmax in-batch dans notre expérience.

BCE et BPR présentent des résultats proches. Leur différence de NDCG@10 est faible par rapport à la variabilité observée entre les graines. En revanche, les écarts entre softmax sans correction et les autres méthodes sont plus importants.

Enfin, les valeurs de avg_pop montrent que les fonctions de coût influencent également la popularité des recommandations. BCE et BPR favorisent davantage les films populaires que la softmax sans correction logQ.

### 4.2. Nombre de négatifs utilisés

Les méthodes ne disposent pas du même nombre de négatifs par interaction positive :

- **BCE** : un négatif tiré uniformément au hasard pour chaque positif.
- **BPR** : un négatif tiré uniformément au hasard pour chaque positif, utilisé pour construire une comparaison pairwise.
- **Softmax in-batch** : jusqu'à B-1 négatifs par positif, où B est la taille du batch. Les films identiques sont exclus des négatifs afin d'éviter les faux négatifs.
- **Softmax + logQ** : utilise le même nombre de négatifs que la softmax in-batch. La correction logQ modifie les logits, mais pas le nombre de négatifs.

La softmax in-batch exploite donc davantage de comparaisons par exemple d'entraînement que BCE et BPR. Cela rejoint les notions abordées en séance 7 sur l'utilisation des négatifs pour apprendre des représentations discriminantes.

### 4.3. Évolution des paires faciles avec BPR

La fraction de paires faciles augmente au cours de l'entraînement BPR. Pour les trois graines, elle passe d'environ 0.67 à environ 0.905 en 20 époques.

Une paire est considérée comme facile lorsque le score attribué au film positif est supérieur à celui du film négatif échantillonné.

Cette augmentation signifie que le modèle apprend progressivement à distinguer les films observés des négatifs tirés uniformément au hasard. Cependant, une grande partie des négatifs devient alors peu informative pour l'apprentissage.

Ce phénomène rejoint la notion d'easy negatives abordée en séance 7. Une piste d'amélioration serait d'utiliser du hard negative mining ou du semi-hard negative mining, afin de sélectionner des négatifs plus difficiles et plus informatifs.

### 4.4. HR@10_s100 et métriques de classement complet

HR@10_s100 mesure la capacité du modèle à retrouver le film pertinent parmi une liste composée du film cible et de 100 négatifs échantillonnés.

Dans notre expérience, le classement obtenu avec HR@10_s100 est identique à celui observé avec Recall@10 et NDCG@10 :

1. Softmax + logQ
2. BCE
3. BPR
4. Softmax

Les valeurs absolues diffèrent toutefois, car HR@10_s100 repose sur un ensemble limité de négatifs, tandis que Recall@10 et NDCG@10 évaluent le classement sur le catalogue complet.

Comme le soulignent Krichene et Rendle (2020), les métriques calculées sur des négatifs échantillonnés peuvent donner une vision différente de la qualité réelle d'un système de recommandation. Il est donc important de préciser le protocole d'évaluation utilisé et de privilégier le classement complet lorsqu'il est réalisable.

Voici une capture du résulatet reçu dans TensorBoard:

![Évolution de la fraction de paires faciles pour les trois entraînements BPR](tensorboard_easy_frac.png)


## Exercice 5 - SASRec
### 5.1. Comparaison de SASRec avec Two-Tower et la popularité

SASRec exploite l'ordre chronologique des films regardés par un utilisateur afin de prédire ses prochaines interactions. Ses performances sont évaluées sur le même découpage que les modèles précédents.

Les résultats obtenus pour SASRec sont les suivants :

- **Recall@10 :** 0.3267
- **NDCG@10 :** 0.1899
- **Recall@20 :** 0.4315
- **NDCG@20 :** 0.2164
- **Popularité moyenne :** 0.1293
- **Couverture :** 68.40 %

Le meilleur NDCG@10 de validation est de **0.2024**, obtenu à l'époque 190.

La courbe suivante présente l'évolution du NDCG@10 sur l'ensemble de validation pendant l'entraînement.

![Évolution du NDCG@10 de validation](images/figure_5_1_sasrec_ndcg10.png)


### 5.2. Ablation : importance de l'ordre chronologique (`shuffled`)

Pour mesurer l'importance de l'ordre chronologique, une expérience a été réalisée en mélangeant les séquences d'entraînement à chaque époque. Les films restent identiques, mais leur ordre est modifié.

Les résultats obtenus sont :

| Métrique | SASRec | SASRec shuffled |
|---|---:|---:|
| Recall@10 | 0.3267 | 0.0702 |
| NDCG@10 | 0.1899 | 0.0347 |
| Recall@20 | 0.4315 | 0.1237 |
| Popularité moyenne | 0.1293 | 0.1936 |
| Couverture | 68.40 % | 68.67 % |

Le mélange des séquences entraîne une diminution de **78.5 % du Recall@10** et de **81.7 % du NDCG@10**.

Ces résultats montrent que l'ordre chronologique joue un rôle essentiel dans les performances de SASRec. Le modèle ne se contente pas d'apprendre quels films un utilisateur a regardés : il apprend également les relations entre les films successifs.

Cela rejoint la question 1.2 : même lorsque les dates sont identiques, l'ordre des interactions dans les séquences apporte une information importante pour prédire le prochain film.


### 5.3. Ablation : masque de padding (`padmask`)

L'expérience `padmask` consiste à ajouter `src_key_padding_mask` afin de masquer les positions de remplissage dans l'encodeur Transformer.

Les résultats sont très différents de ceux du modèle standard :

| Métrique | SASRec (`ce`) | SASRec (`padmask`) |
|---|---:|---:|
| NDCG@10 validation | 0.2024 | 0.0049 |
| Recall@10 test | 0.3267 | 0.0091 |
| NDCG@10 test | 0.1899 | 0.0045 |
| Recall@20 test | 0.4315 | 0.0157 |
| Popularité moyenne | 0.1293 | 0.1660 |
| Couverture | 68.40 % | 5.45 % |

La perte du run `padmask` à la première époque est de 0.01. Malgré cette faible perte, ses performances de test sont très mauvaises.

La sortie de `test_padmask.py` permet d'expliquer ce problème. Les séquences étant complétées à gauche, la première position correspond à du padding. Avec le masque causal et le masque de padding, cette position ne peut accéder à aucune clé valide : les positions précédentes sont masquées par le padding et les positions suivantes par le masque causal.

En mode entraînement, aucune valeur NaN n'est observée dans la sortie de l'encodeur pour l'exemple testé. En mode évaluation, des valeurs NaN apparaissent aux positions de padding initiales. Ce comportement est observé sur CPU et GPU.

Ces valeurs NaN perturbent les scores produits par le modèle et expliquent les très mauvaises métriques du run `padmask`.

Enfin, la fonction `rank_of_target` dans `common.py` contient une dernière ligne qui vérifie si le score de la cible est fini. Si ce score est NaN ou infini, son rang est remplacé par une valeur très défavorable.

Sans cette vérification, les comparaisons avec un score NaN pourraient conduire à un rang égal à -1. Le modèle pourrait alors sembler artificiellement très performant, alors que ses prédictions sont invalides.


### 5.4. Vérification de la recherche avec FAISS

Le script `retrieve_faiss.py` permet de vérifier que FAISS retrouve les mêmes recommandations que la recherche effectuée avec PyTorch.

L'expérience utilise 3706 films, des représentations de dimension 64 et 6040 requêtes.

Les résultats montrent que :

- **100 % des listes** obtenues avec FAISS sont identiques à celles obtenues avec `torch.topk`.
- Le Recall@10 obtenu avec FAISS est de **0.3267**.
- Le traitement des 6040 requêtes prend 715.4 ms, soit environ 118.4 µs par requête.
- Une requête individuelle prend 0.476 ms avec 4 threads.

Cette vérification confirme que FAISS reproduit correctement les recommandations de SASRec.

Le modèle calcule ses scores à partir du produit scalaire entre la représentation de l'utilisateur et l'embedding du film :

\[
s(u,i) = \phi(u)^\top e_i
\]

L'index `IndexFlatIP` de FAISS utilise précisément le produit scalaire (*Inner Product*). Il n'est donc pas nécessaire de normaliser les vecteurs.

La normalisation modifierait la fonction de score en utilisant la similarité cosinus au lieu du produit scalaire original. En conservant les vecteurs non normalisés, FAISS reproduit exactement le calcul de SASRec.



## Exercice 6 - (Rapport final) - Analyse globale des résultats et discussion

### 6.1. Comparaison générale des modèles

Les expériences ont été réalisées principalement avec le protocole leave-last-out (LL0), dans lequel les dernières interactions de chaque utilisateur sont réservées à la validation et au test.

Le tableau suivant présente les performances des différentes approches évaluées. Les résultats correspondent aux configurations retenues après les expériences sur les fonctions de perte, la correction de popularité, les caractéristiques des films et les graines aléatoires.

| Modèle | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | HR@10_s100 | Popularité moyenne | Couverture |
|---|---:|---:|---:|---:|---:|---:|---:|
| Popularity | 0.0353 | 0.0173 | 0.0636 | 0.0244 | 0.4363 | 0.4163 | 0.0534 |
| Two-Tower Softmax | 0.0434 | 0.0204 | 0.0808 | 0.0297 | 0.5205 | 0.0493 | 0.9957 |
| Two-Tower Softmax + logQ | 0.0790 | 0.0394 | 0.1387 | 0.0544 | 0.7008 | 0.1948 | 0.5626 |
| Two-Tower Softmax + logQ + features | 0.0823 | 0.0409 | 0.1386 | 0.0551 | 0.6944 | 0.1927 | 0.5820 |
| Two-Tower Softmax + logQ, tau=0.05 | 0.0775 | 0.0375 | 0.1358 | 0.0521 | 0.6656 | 0.1814 | 0.6603 |
| Two-Tower BCE | 0.0695 | 0.0334 | 0.1174 | 0.0453 | 0.6753 | 0.2222 | 0.4895 |
| Two-Tower BPR | 0.0632 | 0.0307 | 0.1132 | 0.0432 | 0.6543 | 0.1696 | 0.5861 |
| SASRec | 0.3267 | 0.1899 | 0.4315 | 0.2164 | 0.8291 | 0.1293 | 0.6840 |
| EASE | 0.0972 | 0.0476 | 0.1642 | 0.0644 | 0.6882 | 0.2314 | 0.3748 |

Les variantes BCE et BPR ont également été testées avec plusieurs graines aléatoires. Leurs performances restent proches des résultats principaux, ce qui permet d'observer une certaine stabilité, même si des variations existent selon la graine.

Concernant les écarts entre groupes d'utilisateurs, les valeurs suivantes sont obtenues :

| Modèle | dGAP_N | dGAP_D | dGAP_B |
|---|---:|---:|---:|
| Popularity | 2.8355 | 1.6637 | 1.0338 |
| Two-Tower Softmax | -0.8794 | -0.7393 | -0.4652 |
| Two-Tower Softmax + logQ | 0.1339 | 0.2549 | 0.2732 |
| Two-Tower Softmax + logQ + features | 0.1411 | 0.2396 | 0.2523 |
| Two-Tower BCE | 0.4518 | 0.4247 | 0.3854 |
| Two-Tower BPR | -0.0544 | 0.0789 | 0.1603 |
| SASRec | -0.1951 | -0.1708 | -0.1725 |
| EASE | 0.5938 | 0.5040 | 0.3558 |

Les durées d'entraînement sont très variables selon les architectures. Les modèles Two-Tower nécessitent généralement moins d'une minute pour les configurations testées, tandis que SASRec demande davantage de temps d'entraînement. EASE est particulièrement rapide dans cette expérience : son exécution complète a pris environ 2,2 secondes.

### 6.2. Analyse du biais de popularité

Le modèle de popularité présente un biais très important en faveur des films populaires. Sa popularité moyenne est de 0.4163 et sa couverture du catalogue est seulement de 5.34 %. Il recommande donc un ensemble très restreint de films, principalement les plus populaires.

Les valeurs de GAP confirment également des écarts importants entre les groupes d'utilisateurs. Le modèle de popularité présente notamment un dGAP_N de 2.8355, un dGAP_D de 1.6637 et un dGAP_B de 1.0338.

Le Two-Tower avec Softmax sans correction logQ présente un comportement différent : sa couverture atteint 99.57 %, mais sa popularité moyenne est très faible (0.0493). Il explore ainsi une grande partie du catalogue, même si ses performances de recommandation restent limitées.

L'introduction de la correction logQ améliore les performances de recommandation et réduit la couverture à 56.26 %. L'ajout des caractéristiques des films améliore légèrement le NDCG@10, qui passe de 0.0394 à 0.0409, et conserve une couverture relativement élevée de 58.20 %.

BCE et BPR présentent des compromis différents entre précision, popularité et couverture. BCE obtient une popularité moyenne plus élevée (0.2222), tandis que BPR atteint une couverture de 58.61 % avec une popularité moyenne de 0.1696.

SASRec obtient les meilleures performances de recommandation dans le protocole leave-last-out. Sa popularité moyenne est de 0.1293 et sa couverture atteint 68.40 %. Il parvient donc à obtenir une très bonne précision sans se limiter aux films les plus populaires.

EASE présente une popularité moyenne de 0.2314 et une couverture de 37.48 %. Ses valeurs de GAP montrent néanmoins des écarts entre les groupes d'utilisateurs.

Le meilleur modèle en NDCG n'est donc pas nécessairement celui qui présente le plus faible biais de popularité. SASRec obtient les meilleures performances de classement, mais il faut également prendre en compte la couverture et les écarts entre groupes pour évaluer la qualité globale d'un système de recommandation.

Enfin, les valeurs de GAP doivent être interprétées en fonction de la définition des groupes et de la convention de signe utilisée dans le code. Elles permettent de comparer les écarts entre groupes, mais ne suffisent pas à elles seules à déterminer si un modèle favorise systématiquement les utilisateurs ayant des goûts de niche ou ceux préférant les blockbusters.

### 6.3. Évaluation avec une coupure temporelle globale

En complément du protocole leave-last-out, une coupure temporelle globale a été réalisée afin de simuler une situation plus proche d'un déploiement réel.

Les interactions ont été séparées chronologiquement en fonction de deux seuils temporels correspondant aux quantiles 0.8 et 0.9 des dates.

Les statistiques obtenues sont les suivantes :

- Nombre d'utilisateurs dans le jeu de validation : 523.
- Nombre d'utilisateurs dans le jeu de test : 1180.
- Nombre d'utilisateurs de test sans historique d'entraînement : 171.
- Proportion d'utilisateurs de test sans historique : environ 14.49 %.

Cette proportion de cold-start est importante : certains utilisateurs apparaissent uniquement après la période d'entraînement.

Les résultats des trois modèles sont présentés ci-dessous.

| Modèle | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | HR@10_s100 |
|---|---:|---:|---:|---:|---:|
| Popularity | 0.0568 | 0.0309 | 0.0949 | 0.0405 | 0.4805 |
| Two-Tower + logQ | 0.0398 | 0.0193 | 0.0746 | 0.0280 | 0.4559 |
| SASRec | 0.0576 | 0.0279 | 0.1025 | 0.0392 | 0.5636 |

Le classement obtenu est différent de celui observé avec le protocole leave-last-out.

Avec la coupure temporelle globale, SASRec obtient le meilleur Recall@10 et Recall@20, tandis que le modèle de popularité obtient les meilleurs NDCG@10 et NDCG@20. Le Two-Tower arrive derrière les deux autres modèles sur ces métriques.

Dans le protocole leave-last-out, SASRec domine largement les autres approches en précision. Cette différence montre que les performances dépendent fortement de la manière dont les données sont séparées.

La coupure temporelle globale reflète mieux un déploiement réel, car elle respecte l'ordre chronologique des interactions : le modèle apprend sur le passé et doit prédire les comportements futurs. Elle permet également de mesurer les difficultés liées à l'évolution des préférences et au cold-start.

Le Two-Tower basé uniquement sur les identifiants apprend des représentations d'utilisateurs et de films à partir des interactions d'entraînement. Pour un utilisateur absent de l'entraînement, il ne dispose pas d'une représentation utilisateur correctement apprise. Il ne peut donc pas produire une recommandation personnalisée fiable pour cet utilisateur sans mécanisme supplémentaire.

SASRec rencontre une difficulté similaire : il s'appuie sur la séquence historique de l'utilisateur. En l'absence d'historique, il ne dispose pas de séquence exploitable pour personnaliser ses recommandations. Il faut alors prévoir une stratégie de secours, par exemple un modèle de popularité ou un système reposant sur les caractéristiques des films et les informations disponibles sur l'utilisateur.

### 6.4. Comparaison des métriques échantillonnées et du catalogue complet

La métrique HR@10_s100 est calculée en évaluant les recommandations sur un ensemble échantillonné de candidats, tandis que Recall@10 et NDCG@10 sont évalués sur le catalogue complet.

Le classement obtenu avec HR@10_s100 ne correspond pas nécessairement à celui obtenu avec les métriques calculées sur l'ensemble du catalogue.

Par exemple, dans le protocole leave-last-out :

- SASRec obtient un HR@10_s100 de 0.8291 et un NDCG@10 de 0.1899.
- EASE obtient un HR@10_s100 de 0.6882 et un NDCG@10 de 0.0476.
- Le Two-Tower avec logQ et caractéristiques obtient un HR@10_s100 de 0.6944 et un NDCG@10 de 0.0409.
- Le modèle de popularité obtient un HR@10_s100 de 0.4363 et un NDCG@10 de 0.0173.

EASE et le Two-Tower avec logQ et caractéristiques obtiennent des HR@10_s100 relativement proches, alors que leurs performances sur le catalogue complet sont différentes.

Cela montre que l'évaluation échantillonnée peut modifier la perception des performances d'un modèle. Le résultat dépend notamment de la sélection des candidats négatifs : certains modèles peuvent facilement distinguer le film pertinent d'un petit ensemble de films négatifs, mais rencontrer davantage de difficultés lorsqu'ils doivent classer des milliers de films.

Par conséquent, HR@10_s100 est utile pour comparer rapidement les modèles, mais ne doit pas remplacer l'évaluation sur le catalogue complet lorsque celle-ci est réalisable.

### 6.5. Proposition d'architecture pour une plateforme de vidéo à la demande

Pour une plateforme de vidéo à la demande contenant 10 millions d'articles et imposant un temps de réponse inférieur à 50 ms, une architecture de recommandation en plusieurs étapes serait nécessaire.

**1. Génération de candidats**

La première étape consiste à récupérer rapidement quelques centaines ou milliers de films parmi les 10 millions disponibles.

Plusieurs sources de candidats peuvent être combinées :

- Un modèle Two-Tower entraîné avec une fonction de perte contrastive ou Softmax avec correction logQ.
- Un modèle de popularité pour les nouveaux utilisateurs et les recommandations générales.
- Un modèle basé sur les contenus, utilisant les genres, descriptions, acteurs et autres caractéristiques des films.
- Un modèle de similarité entre films pour proposer des contenus proches de ceux déjà regardés.

Les représentations des films sont calculées à l'avance et stockées dans un index vectoriel. À chaque requête, la représentation de l'utilisateur est calculée et une recherche de voisins proches permet de récupérer rapidement les candidats.

**2. Classement des candidats**

Les candidats récupérés sont ensuite classés par un modèle plus précis.

Un modèle de ranking peut utiliser :

- Les interactions passées de l'utilisateur.
- Les caractéristiques des films.
- Les préférences par genre.
- La popularité des contenus.
- Le contexte de consultation.
- Les informations temporelles.

SASRec peut être utilisé pour exploiter les séquences de consommation et modéliser l'évolution des préférences. Un modèle de ranking supervisé peut ensuite combiner les représentations séquentielles et les caractéristiques contextuelles.

**3. Réordonnancement et diversification**

La dernière étape ajuste la liste finale pour éviter de recommander uniquement des films très populaires ou trop similaires.

Elle peut prendre en compte :

- La diversité des genres.
- La nouveauté des contenus.
- La disponibilité des films.
- Les préférences de l'utilisateur.
- La diversité entre les producteurs et catégories.
- Les contraintes commerciales et éditoriales.

**Fonctions de perte et négatifs**

Pour entraîner le modèle de génération de candidats, une perte Softmax ou contrastive peut être utilisée. La correction logQ permet de limiter certains effets liés à la fréquence d'apparition des négatifs.

Pour le classement, une perte pairwise comme BPR peut être utilisée afin d'apprendre à placer les films pertinents au-dessus des films non pertinents. Une perte BCE peut également être utilisée pour prédire la probabilité d'une interaction.

Les négatifs doivent être sélectionnés avec soin. Il est intéressant de combiner des négatifs aléatoires, des négatifs populaires et des négatifs difficiles obtenus à partir des recommandations du modèle. Il faut toutefois distinguer les véritables contenus non pertinents des films qui n'ont simplement pas encore été consommés.

**Protocole d'évaluation hors ligne**

L'évaluation doit utiliser une séparation temporelle stricte :

- Entraînement sur les interactions les plus anciennes.
- Validation sur une période ultérieure.
- Test sur une période encore plus récente.

Cette approche évite d'utiliser des informations futures pour entraîner le modèle.

Les expériences doivent également être répétées avec plusieurs graines aléatoires et inclure des évaluations distinctes pour les utilisateurs ayant un historique et les utilisateurs cold-start.

Les métriques suivies devraient inclure :

- Recall@K et NDCG@K pour mesurer la pertinence et le classement.
- HR@K pour mesurer la capacité à retrouver un élément pertinent.
- Coverage pour mesurer la diversité du catalogue recommandé.
- Popularité moyenne pour surveiller le biais de popularité.
- Diversité intra-liste pour mesurer la variété des recommandations.
- Nouveauté pour évaluer la capacité à proposer des contenus moins connus.
- Taux de découverte des contenus de niche.
- Mesures d'équité entre les différents groupes d'utilisateurs.
- Temps de réponse moyen et latence au 95e et au 99e percentile.
- Taux de disponibilité et coût de calcul.

Enfin, pour respecter la contrainte de 50 ms, il est important de pré-calculer les embeddings des films, de maintenir un index de recherche vectorielle, de mettre en cache les informations fréquemment utilisées et de limiter le nombre de candidats transmis au modèle de ranking.

L'architecture proposée combine ainsi rapidité, personnalisation, diversité et contrôle du biais de popularité.

### 6.6. Bonus : évaluation de la baseline EASE

EASE (Embarrassingly Shallow Autoencoders) est une méthode de recommandation linéaire basée sur une solution analytique exacte.

Contrairement aux modèles neuronaux, EASE ne nécessite pas d'apprentissage itératif par descente de gradient. Il construit une matrice de co-occurrence à partir des interactions utilisateur-film, puis calcule directement une matrice de poids à l'aide d'une inversion de matrice régularisée.

Plusieurs valeurs de lambda ont été testées sur le jeu de validation :

| Lambda | NDCG@10 validation |
|---:|---:|
| 100 | 0.0478 |
| 300 | 0.0492 |
| 1000 | 0.0471 |
| 3000 | 0.0442 |

La meilleure valeur est lambda = 300, avec un NDCG@10 de validation de 0.0492.

Sur le jeu de test, EASE obtient les résultats suivants :

| Métrique | Résultat |
|---|---:|
| Recall@10 | 0.0972 |
| NDCG@10 | 0.0476 |
| Recall@20 | 0.1642 |
| NDCG@20 | 0.0644 |
| HR@10_s100 | 0.6882 |
| Popularité moyenne | 0.2314 |
| Couverture | 0.3748 |
| dGAP_N | 0.5938 |
| dGAP_D | 0.5040 |
| dGAP_B | 0.3558 |
| R@20_tail | 0.0383 |

L'exécution complète a pris environ 2,2 secondes dans notre environnement.

EASE se place devant les variantes Two-Tower testées en leave-last-out sur les métriques de classement principales, mais reste derrière SASRec.

Ce résultat est intéressant car il montre qu'une méthode linéaire relativement simple peut obtenir de très bonnes performances sans utiliser de réseau neuronal profond.

Cette observation rejoint une leçon importante de NCF (Neural Collaborative Filtering) : la complexité d'un modèle neuronal ne garantit pas automatiquement de meilleures performances que des méthodes plus simples. Il est essentiel de comparer les architectures neuronales à des baselines solides et de vérifier que leur complexité supplémentaire apporte un réel bénéfice.

EASE constitue donc une baseline particulièrement intéressante : elle est rapide dans cette expérience, compétitive en précision et permet de mesurer la valeur ajoutée réelle des modèles plus complexes.

