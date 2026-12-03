
"""K plus proches voisins.

Responsable : Salim.
"""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


NOM = "KNN"
DESCRIPTION = "Classe une ligne selon la classe majoritaire de ses k plus proches voisins."
RESPONSABLE = "Salim"

PARAMETRES = [
    {
        "nom": "n_neighbors",
        "label": "k (nombre de voisins)",
        "type": "entier",
        "min": 1,
        "max": 30,
        "pas": 1,
        "defaut": 5
    },
    {
        "nom": "metric",
        "label": "Distance",
        "type": "choix",
        "choix": ["euclidean", "manhattan"],
        "defaut": "euclidean"
    },
    {
        "nom": "weights",
        "label": "Poids des voisins",
        "type": "choix",
        "choix": ["uniform", "distance"],
        "defaut": "uniform"
    },
]


def entrainer(X_train, y_train, **params):
    """
    Entraîne le modèle KNN et renvoie le modèle entraîné.
    """

    k = params.get("n_neighbors", 5)
    metric = params.get("metric", "euclidean")
    weights = params.get("weights", "uniform")

    if k < 1:
        raise ValueError("k doit être supérieur ou égal à 1.")

    if k > len(X_train):
        raise ValueError(
            "k ne peut pas dépasser le nombre d'observations d'entraînement."
        )

    modele = KNeighborsClassifier(
        n_neighbors=k,
        metric=metric,
        weights=weights
    )

    modele.fit(X_train, y_train)

    return modele


def predire(modele, X_test):
    """Effectue les prédictions."""
    return modele.predict(X_test)


def predire_proba(modele, X_test):
    """Retourne les probabilités estimées pour chaque classe."""
    return modele.predict_proba(X_test)


def get_knn_neighbors(modele, X_test):
    """Retourne les distances et les indices des k voisins."""
    distances, indices = modele.kneighbors(X_test)
    return distances, indices


def details(modele, split):
    """
    Génère la courbe Accuracy en fonction de K.

    On suppose que split est un dictionnaire contenant :
    X_train, y_train, X_val, y_val.
    """

    X_train = split["X_train"]
    y_train = split["y_train"]
    X_val = split["X_val"]
    y_val = split["y_val"]

    valeurs_k = range(1, min(16, len(X_train) + 1))

    accuracies = []

    for k in valeurs_k:

        modele_temp = KNeighborsClassifier(
            n_neighbors=k,
            metric=modele.metric,
            weights=modele.weights
        )

        modele_temp.fit(X_train, y_train)

        predictions = modele_temp.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)

        accuracies.append(accuracy)

    return {
        "type": "courbe",
        "titre": "Performance du KNN selon le nombre de voisins",
        "xlabel": "Nombre de voisins (K)",
        "x": list(valeurs_k),
        "y": accuracies
    }
