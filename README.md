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
