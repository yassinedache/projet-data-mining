# DataMiner – Projet Data Mining

Application web (Flask) pour importer un dataset, le prétraiter, entraîner 4 classifieurs
(KNN, Naïve Bayes, C4.5, CART), les évaluer et faire des prédictions.

USTHB · Master 1 HPC · Module Data Mining
Équipe : Yacine (chef de projet), Akram, Salim, Lina, Lina2, Maria

## Lancer l'application

**Windows : double-cliquer sur `lancer.bat`.** Il fait tout seul :
1. `git pull` (récupère la dernière version du groupe) ;
2. installe les bibliothèques qui manquent (`requirements.txt`) ;
3. lance le serveur et ouvre le navigateur sur http://127.0.0.1:5000.

Mac / Linux : `./lancer.sh`. À la main : `pip install -r requirements.txt` puis `python app.py`.

Pendant que l'application tourne, un `git pull` ou une modification de code est pris en compte tout seul :
il suffit de recharger la page (le serveur redémarre et le navigateur ne garde pas l'ancienne interface).

⚠️ Ne pas ouvrir `web/index.html` en double-cliquant : l'interface a besoin du serveur Flask.

### Une seule fois : si vous aviez cloné le projet avant le 30/11

L'historique du dépôt a été réécrit le 30/11 : `git pull` affiche « divergent branches » ou
« unrelated histories ». Tapez une seule fois dans le dossier du projet, puis tout remarche avec `lancer.bat` :

```bash
git fetch origin
git reset --hard origin/main
```

(`reset --hard` efface les modifications locales non poussées : copiez-les ailleurs avant si vous en avez.)
Si `lancer.bat` affiche une erreur, envoyez la capture au groupe.

## Structure du projet

```text
projet-data-mining/
├── lancer.bat / lancer.sh  # double-clic : mise à jour + installation + lancement
├── app.py                  # serveur Flask + routes de l'API (Yacine)
├── utils/
│   ├── chargement.py       # import CSV / Excel / ARFF + résumé pour la page Données (Yacine)
│   ├── pretraitement.py    # techniques du TP1 + découpage train/test (Yacine A, Akram B)
│   ├── evaluation.py       # métriques, matrice de confusion, ROC (Salim)
│   ├── prediction.py       # prédiction d'une nouvelle ligne (Akram)
│   └── exemples.py         # résultats d'exemple tant que le code n'est pas fait
├── modeles/
│   ├── knn.py              # Salim
│   ├── naive_bayes.py      # Lina
│   ├── c45.py              # Lina2
│   └── cart.py             # Maria
├── web/                    # l'interface (Yacine)
│   ├── index.html
│   ├── css/app.css
│   ├── js/app.js
│   ├── assets/
│   └── vendor/chart.umd.min.js
├── data/                   # le dataset choisi (.csv, .xlsx, .arff) ; data/exemple/ = housing du TP pour tester
├── rapport/                # le rapport final
└── requirements.txt
```

## Ce qui est fait / ce qui reste à faire

L'interface est prête. L'import (CSV, Excel, ARFF) et la page Données marchent déjà.
Le reste est prêt à être codé : chaque fonction à écrire lève pour l'instant `NotImplementedError`.
Tant qu'elle n'est pas codée, l'interface affiche un **bandeau jaune** qui dit quel fichier et quelle
fonction il faut compléter, avec un résultat d'exemple pour voir le design.

| Fichier | Fonctions à coder | Qui |
| --- | --- | --- |
| `utils/pretraitement.py` | `corriger_types`, `supprimer_colonnes`, `supprimer_doublons`, `uniformiser_categories`, `traiter_manquantes` | Yacine |
| `utils/pretraitement.py` | `decouper`, `traiter_outliers`, `normaliser`, `encoder` | Akram |
| `modeles/knn.py` + `utils/evaluation.py` | `entrainer`, `details` + `evaluer` | Salim |
| `modeles/naive_bayes.py` | `entrainer`, `details` | Lina |
| `utils/prediction.py` | `predire` | Akram |
| `modeles/c45.py` | `entrainer`, `details` | Lina2 |
| `modeles/cart.py` | `entrainer`, `details` | Maria |

Ce que chaque fonction reçoit et doit renvoyer est écrit dans sa docstring.
Vous n'avez pas besoin de toucher au HTML ou au JavaScript : l'interface affiche directement ce que vos fonctions renvoient.

- Ordre donné par la prof :
  1. **Visualisations** (page Données) : 5 premières lignes, types, doublons et valeurs manquantes par colonne,
     distribution des valeurs numériques et catégorielles, valeurs uniques, matrice de corrélation, boxplots.
  2. **Traitement simple (sans fuite)** : corriger les types → supprimer les attributs non significatifs
     → supprimer les doublons → standardiser les valeurs catégorielles.
     Chaque fonction reçoit une copie du DataFrame et renvoie `(nouveau_df, message)`.
  3. **Découpage train / test**.
  4. **Après le découpage** (appris sur le train, appliqué au test) : valeurs manquantes → doublons après le remplacement
     → valeurs aberrantes (IQR) → normalisation → encodage. Chaque fonction reçoit `(X_train, X_test, ...)` et renvoie
     `(X_train, X_test, appliquer, message)` ; `appliquer(df)` refait la même chose sur une nouvelle ligne (page Prédiction).
- Les options des étapes (méthodes, colonnes) sont dans la liste `ETAPES` de `utils/pretraitement.py`.
- Les paramètres d'un modèle (curseurs et listes) sont dans la liste `PARAMETRES` de son fichier.

## Règles GitHub

- Une branche par personne : `akram/pretraitement`, `salim/knn`, `lina/naive-bayes`, `lina2/c45`, `maria/cart`.
- Personne ne pousse directement sur `main` : faites une Pull Request, Yacine la teste et la fusionne.
- Des commits clairs en français, par exemple : `KNN : ajout de la courbe accuracy en fonction de k`.
