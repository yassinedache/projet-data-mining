# DataMiner – Projet Data Mining

Application web (Flask) pour importer un dataset, le visualiser, le prétraiter sans fuite de données,
entraîner 4 classifieurs (KNN, Naïve Bayes, C4.5, CART), les évaluer, les comparer et faire des prédictions.

USTHB · Master 1 HPC · Module Data Mining
Équipe : Yacine (chef de projet), Akram, Salim, Lina, Lina2, Maria

## Lancer l'application

**Windows : double-cliquer sur `lancer.bat`.** Il fait tout seul :
1. `git pull` (récupère la dernière version du groupe) ;
2. installe les bibliothèques qui manquent (`requirements.txt`, Python 3.8 ou plus récent) ;
3. lance le serveur et ouvre le navigateur sur http://127.0.0.1:5000.

Mac / Linux : `./lancer.sh`. À la main : `pip install -r requirements.txt` puis `python app.py`.

- Laissez la fenêtre noire ouverte pendant que vous utilisez l'appli (c'est le serveur). Pour arrêter : fermez-la.
- Après un `git pull` ou une modification du code, il suffit de recharger la page : le serveur redémarre tout seul.
- ⚠️ Ne pas ouvrir `web/index.html` en double-cliquant : l'interface a besoin du serveur Flask
  (un bandeau rouge le rappelle).

### Une seule fois : si vous aviez cloné le projet avant le 30/11

L'historique du dépôt a été réécrit le 30/11 : `git pull` affiche « divergent branches » ou
« unrelated histories ». Tapez une seule fois dans le dossier du projet, puis tout remarche avec `lancer.bat` :

```bash
git fetch origin
git reset --hard origin/main
```

(`reset --hard` efface les modifications locales non poussées : copiez-les ailleurs avant si vous en avez.)
Si `lancer.bat` affiche une erreur, envoyez la capture au groupe.

## Utiliser l'application

Chaque page a un bouton **« Continuer »** en bas, qui se débloque quand l'étape est finie.

1. **Données** : importer un fichier CSV, Excel (une seule feuille) ou ARFF, ou cliquer sur
   « Utiliser le dataset d'exemple » (housing du TP1), puis choisir la **classe cible**.
2. **Visualisations** (même page, dans l'ordre donné par la prof) : les 10 premières lignes, les types,
   les doublons et les valeurs manquantes par colonne, la distribution des valeurs numériques et catégorielles,
   les valeurs uniques, la matrice de corrélation et les boxplots.
3. **Prétraitement**, une étape à la fois (on peut appliquer ou passer chaque étape) :
   - **Traitement simple, sans fuite** : corriger les types → supprimer les attributs non significatifs
     → supprimer les doublons → standardiser les valeurs catégorielles ;
   - **Découpage train / test** (stratifié, part du test et graine réglables) ;
   - **Après le découpage, appris sur le train et appliqué au test** : valeurs manquantes
     → doublons après le remplacement → valeurs aberrantes (IQR) → normalisation → encodage.

   Les colonnes à traiter sont cochées automatiquement selon la méthode choisie.
4. **Classification** : choisir un modèle, régler ses paramètres, l'entraîner. On voit l'accuracy, la précision,
   le rappel, le F1, l'AUC, l'accuracy sur le train, la matrice de confusion, la courbe ROC et les détails du modèle.
5. **Évaluation** : tableau comparatif des modèles entraînés, meilleur modèle (F1) et courbes ROC superposées.
6. **Prédiction** : saisir une ligne ou importer un fichier ; l'appli applique le même prétraitement que le train
   et affiche la classe prédite avec ses probabilités (téléchargement CSV pour un fichier).

## Les modèles

| Modèle | Fichier | Ce qu'il fait | Détails affichés |
| --- | --- | --- | --- |
| KNN | `modeles/knn.py` | k plus proches voisins (k, distance euclidienne ou manhattan, poids des voisins) | Courbe accuracy en fonction de k (validation croisée sur le train) |
| Naïve Bayes | `modeles/naive_bayes.py` | GaussianNB, ou CategoricalNB avec découpage en intervalles appris sur le train | Probabilités a priori des classes |
| C4.5 | `modeles/c45.py` | Version codée à la main (entropie, Gain, SplitInfo, GainRatio, règle de Quinlan) ou version sklearn (entropie) | Règles SI … ALORS … (à la main) ou image de l'arbre (sklearn) |
| CART | `modeles/cart.py` | Arbre binaire avec l'indice de Gini (profondeur, min. lignes par feuille, élagage) | Image de l'arbre (3 premiers niveaux) |

Résultats sur le dataset d'exemple (housing, cible `furnishingstatus`, 3 classes, 30 % de test) :
accuracy entre 0,45 et 0,50 selon le modèle et le prétraitement, comme au TP2.

## Structure du projet

```text
projet-data-mining/
├── lancer.bat / lancer.sh  # double-clic : mise à jour + installation + lancement
├── app.py                  # serveur Flask + routes de l'API
├── utils/
│   ├── chargement.py       # import CSV / Excel / ARFF + résumé pour la page Données
│   ├── pretraitement.py    # étapes du prétraitement (TP1) + découpage train/test
│   ├── evaluation.py       # métriques, matrice de confusion, courbes ROC
│   ├── prediction.py       # prédiction d'une nouvelle ligne
│   └── exemples.py         # résultats d'exemple si une fonction n'est pas encore codée
├── modeles/                # knn.py, naive_bayes.py, c45.py, cart.py
├── tests/test_knn.py       # tests du KNN
├── web/                    # l'interface (index.html, css/app.css, js/app.js, assets/, vendor/chart.umd.min.js)
├── data/                   # le dataset choisi (.csv, .xlsx, .arff) ; data/exemple/ = housing du TP pour tester
├── rapport/                # le rapport final
└── requirements.txt
```

## Qui a fait quoi

| Partie | Fichiers | Qui | État |
| --- | --- | --- | --- |
| Interface, import, visualisations, serveur | `web/`, `app.py`, `utils/chargement.py` | Yacine | ✅ |
| Prétraitement : traitement simple, valeurs manquantes | `utils/pretraitement.py` | Yacine | ✅ |
| Prétraitement : découpage, outliers, normalisation, encodage | `utils/pretraitement.py` | Akram | ✅ |
| Prédiction | `utils/prediction.py` | Akram | ✅ |
| KNN + évaluation commune | `modeles/knn.py`, `utils/evaluation.py`, `tests/test_knn.py` | Salim | ✅ |
| Naïve Bayes | `modeles/naive_bayes.py` | Lina | ✅ |
| C4.5 | `modeles/c45.py` | Lina2 | ✅ |
| CART | `modeles/cart.py` | Maria | ✅ |
| Rapport | `rapport/` | tous | ⏳ |

## Pour modifier le code

Vous n'avez pas besoin de toucher au HTML ou au JavaScript : l'interface affiche directement ce que les fonctions
Python renvoient. Ce que chaque fonction reçoit et doit renvoyer est écrit dans sa docstring.

- **Étapes du traitement simple** : `fonction(df, methode, colonnes)` → `(nouveau_df, message)`.
- **Étapes après le découpage** : `fonction(X_train, X_test, methode, colonnes)` → `(X_train, X_test, appliquer, message)` ;
  `appliquer(df)` refait la même transformation sur une nouvelle ligne (page Prédiction).
- **Modèles** : `entrainer(X_train, y_train, **params)` renvoie un objet avec `.predict()`, `.predict_proba()`
  et `.classes_` ; `details(modele, split)` renvoie une courbe, un tableau, une image ou un texte.
- Les méthodes et colonnes de chaque étape sont dans la liste `ETAPES` de `utils/pretraitement.py`,
  les paramètres d'un modèle (curseurs et listes) dans la liste `PARAMETRES` de son fichier.
- Si une fonction lève `NotImplementedError`, l'interface affiche un **bandeau jaune** qui dit quel fichier compléter.
  Si elle plante, la page affiche l'erreur et la fenêtre de `lancer.bat` donne le détail complet.

Lancer les tests : `pip install pytest` puis `python -m pytest tests`.

## Règles GitHub

- Une branche par personne ou par sujet (ex. `salim/knn`, `akram/prediction`), puis une Pull Request vers `main`.
- Personne ne pousse directement sur `main` : Yacine teste la Pull Request et la fusionne.
- Des commits clairs en français, par exemple : `KNN : ajout de la courbe accuracy en fonction de k`.
- Avant de commencer à travailler : `git pull` (ou `lancer.bat`) pour partir de la dernière version.
