# ModSim : application web de prétraitement et de classification des données

Projet final du module **Data Mining**, USTHB, Faculté d'Informatique, Master 1 Calcul Haute Performance (HPC), année 2026/2027.

**Encadré par :** Mme Sadjia BABA ALI (chargée de cours) et Mme Yasmine BOULAHIA (chargée de TP).

**Réalisé par :**

| Membre | Partie réalisée |
| --- | --- |
| DACHE Yassine Abderrezak (chef d'équipe) | interface, serveur Flask, import et visualisations, prétraitement simple, valeurs manquantes, suggestions, intégration et tests |
| AICHOUNE Akram | découpage train / test, valeurs aberrantes, normalisation, encodage, prédiction |
| MERAD Salim | KNN, évaluation commune (métriques, matrice de confusion, ROC), tests unitaires |
| BOUKHEMKHEM Lina | Naïve Bayes, réseau de neurones (rétropropagation) |
| SI SALEM Lina | C4.5 codé à la main (GainRatio) |
| AMIR Maria | CART |

Le rapport du projet est dans [`rapport/Rapport_ModSim.pdf`](rapport/Rapport_ModSim.pdf).

## Description

ModSim fait tout le chemin de la fouille de données, des données brutes jusqu'à la prédiction, sur **n'importe quel dataset de classification** :

1. **Données** : importer un fichier CSV, Excel ou ARFF, puis le visualiser (10 premières lignes, types, doublons et valeurs manquantes par colonne, distributions, valeurs uniques, matrice de corrélation, boxplots). Choisir la classe cible, et la discrétiser si elle est numérique (même effectif ou même largeur).
2. **Prétraitement** : 10 étapes dans l'ordre qui évite la **fuite de données**. D'abord les traitements simples (types, attributs non significatifs, doublons, catégories), puis le découpage train / test stratifié, puis les traitements appris **sur le train seulement** et appliqués au test (valeurs manquantes, valeurs aberrantes IQR, normalisation Min-Max ou Z-score, encodage Label ou One-Hot). Pour chaque étape, l'application calcule une **suggestion expliquée** avec les notions du cours (khi-deux, skewness, IQR, corrélation).
3. **Classification** : entraîner 5 modèles en réglant leurs paramètres. Pour chaque modèle : accuracy, précision, rappel, F1, AUC, accuracy du train, matrice de confusion, courbe ROC et un détail propre au modèle.
4. **Évaluation** : tableau comparatif, meilleur modèle selon le F1, graphiques et courbes ROC moyennes.
5. **Prédiction** : remplir une nouvelle ligne ou importer un fichier. Chaque ligne passe par le même prétraitement que le train, puis le modèle donne la classe et ses probabilités (résultat téléchargeable en CSV).

## Les modèles

| Modèle | Fichier | Ce qu'il fait | Détail affiché |
| --- | --- | --- | --- |
| KNN | `modeles/knn.py` | k plus proches voisins (k, distance euclidienne ou manhattan, poids des voisins) | accuracy en fonction de k (validation croisée sur le train) |
| Naïve Bayes | `modeles/naive_bayes.py` | GaussianNB, ou CategoricalNB avec des intervalles appris sur le train | probabilités a priori des classes |
| C4.5 | `modeles/c45.py` | codé à la main : entropie, gain, SplitInfo, GainRatio, seuils pour les attributs continus, règle de Quinlan | dessin de l'arbre et règles SI ... ALORS ... |
| CART | `modeles/cart.py` | arbre binaire avec l'indice de Gini, profondeur, élagage `ccp_alpha` | dessin de l'arbre et règles SI ... ALORS ... |
| Réseau de neurones | `modeles/reseau_neurones.py` | perceptron multicouche codé à la main avec numpy (propagation avant, softmax, entropie croisée, rétropropagation, mini-lots), ou version scikit-learn pour comparer | courbe de l'erreur en fonction des époques |

## Résultats sur le dataset d'exemple

Dataset `housing_data2` (549 maisons, utilisé pendant les TP), cible `furnishingstatus` (3 classes), 30 % de test, graine 42, paramètres par défaut :

| Modèle | Accuracy | Précision | Rappel | F1 | AUC | Accuracy train |
| --- | --- | --- | --- | --- | --- | --- |
| KNN (k = 5) | **0,497** | **0,502** | **0,486** | **0,486** | 0,609 | 0,624 |
| Naïve Bayes (gaussien) | 0,436 | 0,431 | 0,431 | 0,423 | 0,631 | 0,489 |
| C4.5 (à la main) | 0,472 | 0,448 | 0,440 | 0,437 | 0,606 | 0,645 |
| CART | 0,454 | 0,422 | 0,404 | 0,385 | 0,556 | 0,690 |
| Réseau de neurones | 0,491 | 0,473 | 0,458 | 0,454 | **0,632** | 0,555 |
| *Classe majoritaire* | *0,417* | | | | *0,5* | |

La cible `furnishingstatus` est peu liée aux autres attributs, donc tous les modèles restent modestes. Avec le prix discrétisé en 3 classes, les résultats montent : Naïve Bayes atteint 0,809 d'accuracy et le réseau de neurones 0,728. L'analyse complète est dans le rapport.

## Lancer l'application

Il faut Python 3.8 ou plus récent.

- **Windows** : double-cliquer sur `lancer.bat`. Il installe les bibliothèques qui manquent, lance le serveur et ouvre le navigateur sur http://127.0.0.1:5000.
- **Mac / Linux** : `./lancer.sh`.
- **À la main** :

```bash
pip install -r requirements.txt
python app.py
```

Puis ouvrir http://127.0.0.1:5000. Le bouton « Utiliser le dataset d'exemple » de la page Données charge `housing_data2.csv`, et le fichier `data/exemple/maisons_a_predire.csv` sert à tester la prédiction d'un fichier. N'importe quel autre dataset de classification peut aussi être importé.

## Tests

```bash
pip install pytest
python -m pytest tests
```

9 tests : le KNN, et le réseau de neurones (apprentissage du XOR, probabilités, vérification du gradient de la rétropropagation par différences finies, version scikit-learn). Nous avons aussi vérifié les métriques de l'application avec scikit-learn, et notre C4.5 retrouve les valeurs de l'exemple « weather » du cours (gain 0,247, SplitInfo 1,577, GainRatio 0,156).

## Structure du projet

```text
projet-data-mining/
├── app.py                  serveur Flask et routes de l'API
├── lancer.bat / lancer.sh  installation et lancement
├── requirements.txt
├── utils/
│   ├── chargement.py       import CSV / Excel / ARFF et résumé des données
│   ├── pretraitement.py    les 10 étapes du prétraitement et le découpage train / test
│   ├── suggestions.py      la suggestion expliquée de chaque étape
│   ├── evaluation.py       métriques, matrice de confusion, courbes ROC
│   ├── prediction.py       prédiction d'une nouvelle ligne
│   └── dessin_arbre.py     dessin des arbres et règles SI ... ALORS ...
├── modeles/                knn.py, naive_bayes.py, c45.py, cart.py, reseau_neurones.py
├── tests/                  test_knn.py, test_reseau_neurones.py
├── web/                    l'interface (HTML, CSS, JavaScript, Chart.js)
├── data/exemple/           housing_data2.csv et maisons_a_predire.csv
└── rapport/                Rapport_ModSim.pdf
```

**Technologies :** Python, Flask, pandas, numpy, scikit-learn, scipy, matplotlib, HTML / CSS / JavaScript, Chart.js.
