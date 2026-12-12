# ModSim : application web de prétraitement et de classification des données

Projet final du module **Data Mining**, USTHB, Faculté d'Informatique, Master 1 Calcul Haute Performance (HPC), année 2026/2027.

Encadré par **Mme Sadjia BABA ALI** (chargée de cours) et **Mme Yasmine BOULAHIA** (chargée de TP).

Le rapport du projet : [`rapport/Rapport_ModSim.pdf`](rapport/Rapport_ModSim.pdf).

## Le projet

ModSim est une application web (Python, Flask, pandas, scikit-learn) qui fait tout le chemin de la fouille de données, des données brutes jusqu'à la prédiction, sur n'importe quel dataset de classification.

1. **Données** : importer un fichier CSV, Excel ou ARFF et le visualiser (premières lignes, types, doublons, valeurs manquantes, distributions, valeurs uniques, matrice de corrélation, boxplots). Choisir la classe cible, et la discrétiser si elle est numérique.
2. **Prétraitement** : 10 étapes dans l'ordre qui évite la fuite de données. D'abord les traitements simples (types, attributs non significatifs, doublons, valeurs catégorielles), puis le découpage train / test, puis les traitements appris sur le train seulement et appliqués au test (valeurs manquantes, valeurs aberrantes, normalisation, encodage). Chaque étape propose une suggestion expliquée avec les notions du cours.
3. **Classification** : entraîner 5 modèles en réglant leurs paramètres : KNN, Naïve Bayes, C4.5 (codé à la main avec le GainRatio), CART et un réseau de neurones (perceptron multicouche codé à la main, entraîné par rétropropagation). Pour chaque modèle : accuracy, précision, rappel, F1, AUC, matrice de confusion, courbe ROC et un détail propre au modèle (courbe de k, arbre et règles, courbe de l'erreur).
4. **Évaluation** : comparer les modèles entraînés dans un tableau et des graphiques, avec le meilleur modèle selon le F1.
5. **Prédiction** : prédire la classe d'une nouvelle ligne ou d'un fichier entier, avec le même prétraitement que le train.

## L'équipe et les tâches

| Membre | Tâches |
| --- | --- |
| **DACHE Yassine Abderrezak** (chef d'équipe) | interface web, serveur Flask, import et visualisation des données, prétraitement simple et valeurs manquantes, suggestions, intégration et tests |
| **AICHOUNE Akram** | découpage train / test, valeurs aberrantes, normalisation, encodage, prédiction |
| **MERAD Salim** | KNN, évaluation commune des modèles (métriques, matrice de confusion, courbes ROC), tests unitaires |
| **BOUKHEMKHEM Lina** | Naïve Bayes, réseau de neurones |
| **SI SALEM Lina** | C4.5 |
| **AMIR Maria** | CART |

## Lancer l'application

Il faut Python 3.8 ou plus récent.

- **Windows** : double-cliquer sur `lancer.bat`. Il installe les bibliothèques qui manquent, lance le serveur et ouvre le navigateur sur http://127.0.0.1:5000.
- **Mac / Linux** : `./lancer.sh`.
- **À la main** :

```bash
pip install -r requirements.txt
python app.py
```

Puis ouvrir http://127.0.0.1:5000 et laisser la fenêtre du serveur ouverte pendant l'utilisation. Le bouton « Utiliser le dataset d'exemple » de la page Données charge `housing_data2.csv`, et le fichier `data/exemple/maisons_a_predire.csv` sert à tester la prédiction d'un fichier. N'importe quel autre dataset de classification peut aussi être importé.

Lancer les tests :

```bash
pip install pytest
python -m pytest tests
```

## Structure du projet

```text
projet-data-mining/
├── app.py                  serveur Flask et routes de l'API
├── lancer.bat / lancer.sh  installation et lancement
├── requirements.txt        bibliothèques Python
├── utils/
│   ├── chargement.py       import CSV / Excel / ARFF et résumé des données
│   ├── pretraitement.py    les 10 étapes du prétraitement et le découpage train / test
│   ├── suggestions.py      la suggestion expliquée de chaque étape
│   ├── evaluation.py       métriques, matrice de confusion, courbes ROC
│   ├── prediction.py       prédiction d'une nouvelle ligne ou d'un fichier
│   ├── dessin_arbre.py     dessin des arbres et règles SI ... ALORS ...
│   └── exemples.py         résultats d'exemple quand une fonction n'est pas encore codée
├── modeles/
│   ├── knn.py              KNN
│   ├── naive_bayes.py      Naïve Bayes
│   ├── c45.py              C4.5 codé à la main
│   ├── cart.py             CART
│   └── reseau_neurones.py  réseau de neurones (rétropropagation)
├── tests/                  test_knn.py, test_reseau_neurones.py
├── web/                    l'interface : index.html, css/, js/, assets/, vendor/ (Chart.js)
├── data/exemple/           housing_data2.csv et maisons_a_predire.csv
└── rapport/                Rapport_ModSim.pdf
```
