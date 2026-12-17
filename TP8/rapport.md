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
