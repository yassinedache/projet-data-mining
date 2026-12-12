"""Réseau de neurones (perceptron multicouche) entraîné par rétropropagation du gradient.

Deux versions, comme pour C4.5 :
- "à la main (numpy)" : le vrai algorithme du cours, codé avec numpy.
    * propagation avant : pour chaque couche, z = a_prec · W + b puis a = activation(z) ;
      la couche de sortie utilise softmax, qui donne une probabilité par classe ;
    * erreur : entropie croisée  E = - moyenne( somme_k y_k * log(p_k) ) ;
    * rétropropagation : en sortie, delta = p - y (softmax + entropie croisée) ;
      on remonte couche par couche : delta_prec = (delta · W^T) * activation'(z_prec) ;
    * mise à jour (descente de gradient par mini-lots) : W <- W - taux * dE/dW, b <- b - taux * dE/db.
- "sklearn (MLPClassifier)" : la même chose avec MLPClassifier(solver="sgd"), pour comparer.

Les deux versions centrent et réduisent les attributs (moyenne et écart-type appris sur le TRAIN) :
sans cela, un attribut comme price (des millions) saturerait les neurones. Si la normalisation a déjà
été faite dans le Prétraitement, cette étape ne change presque rien.

details() renvoie la courbe de l'erreur (entropie croisée sur le train) en fonction des époques :
elle doit descendre, c'est ce que fait la rétropropagation.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NOM = "Réseau de neurones"
DESCRIPTION = "Perceptron multicouche entraîné par rétropropagation du gradient (descente de gradient)."
RESPONSABLE = "BOUKHEMKHEM Lina"
PARAMETRES = [
    {"nom": "version", "label": "Version", "type": "choix", "choix": ["à la main (numpy)", "sklearn (MLPClassifier)"],
     "defaut": "à la main (numpy)"},
    {"nom": "couches", "label": "Nombre de couches cachées", "type": "entier", "min": 1, "max": 3, "pas": 1, "defaut": 1},
    {"nom": "neurones", "label": "Neurones par couche cachée", "type": "entier", "min": 2, "max": 50, "pas": 1, "defaut": 10},
    {"nom": "activation", "label": "Fonction d'activation", "type": "choix", "choix": ["sigmoid", "tanh", "relu"],
     "defaut": "sigmoid"},
    {"nom": "taux", "label": "Taux d'apprentissage", "type": "choix", "choix": ["0.001", "0.01", "0.05", "0.1", "0.5"],
     "defaut": "0.05"},
    {"nom": "epoques", "label": "Nombre d'époques", "type": "entier", "min": 10, "max": 1000, "pas": 10, "defaut": 200},
    {"nom": "taille_lot", "label": "Taille des mini-lots", "type": "entier", "min": 1, "max": 128, "pas": 1, "defaut": 32},
]

GRAINE = 42   # même graine = mêmes poids de départ = mêmes résultats à chaque entraînement


# ---------------------------------------------------------------- fonctions d'activation et leurs dérivées

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def activer(z, nom):
    if nom == "tanh":
        return np.tanh(z)
    if nom == "relu":
        return np.maximum(0.0, z)
    return sigmoid(z)


def derivee(z, a, nom):
    """Dérivée de l'activation, écrite avec a = activation(z) quand c'est plus simple."""
    if nom == "tanh":
        return 1.0 - a ** 2                 # tanh' = 1 - tanh²
    if nom == "relu":
        return (z > 0).astype(float)        # relu' = 1 si z > 0, sinon 0
    return a * (1.0 - a)                    # sigmoid' = s (1 - s)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)    # on retire le max : même résultat, mais pas de débordement de exp
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- le réseau à la main

class ReseauNeurones:
    """Perceptron multicouche : entrées -> couches cachées -> softmax (une sortie par classe)."""

    def __init__(self, couches_cachees=(10,), activation="sigmoid", taux=0.05, epoques=200, taille_lot=32,
                 graine=GRAINE):
        self.couches_cachees = tuple(couches_cachees)
        self.activation = activation
        self.taux = taux
        self.epoques = epoques
        self.taille_lot = taille_lot
        self.graine = graine

    # --- préparation des entrées (apprise sur le train, refaite à l'identique sur le test et en prédiction)
    def _entrees(self, X):
        X = pd.DataFrame(X)
        if hasattr(self, "colonnes"):
            X = X[self.colonnes]
        return (X.to_numpy(dtype=float) - self.moyenne) / self.ecart_type

    # --- propagation avant : renvoie les z et les a de chaque couche (a[0] = les entrées)
    def _propager(self, X):
        zs, activations = [], [X]
        for i, (W, b) in enumerate(zip(self.poids, self.biais)):
            z = activations[-1] @ W + b
            derniere = i == len(self.poids) - 1
            a = softmax(z) if derniere else activer(z, self.activation)
            zs.append(z)
            activations.append(a)
        return zs, activations

    # --- rétropropagation sur un mini-lot, puis mise à jour des poids
    def _retropropager(self, X, Y):
        m = len(X)
        zs, a = self._propager(X)
        delta = (a[-1] - Y) / m                               # dE/dz de la couche de sortie (softmax + entropie croisée)
        for i in range(len(self.poids) - 1, -1, -1):
            grad_W = a[i].T @ delta                           # dE/dW = a_prec^T · delta
            grad_b = delta.sum(axis=0)                        # dE/db = somme des delta
            if i > 0:                                         # on remonte AVANT de modifier W
                delta = (delta @ self.poids[i].T) * derivee(zs[i - 1], a[i], self.activation)
            self.poids[i] -= self.taux * grad_W
            self.biais[i] -= self.taux * grad_b

    @staticmethod
    def _erreur(P, Y):
        """Entropie croisée moyenne."""
        return float(-np.mean(np.sum(Y * np.log(np.clip(P, 1e-12, 1.0)), axis=1)))

    def fit(self, X, y):
        X = pd.DataFrame(X)
        self.colonnes = list(X.columns)
        valeurs = X.to_numpy(dtype=float)
        self.moyenne = valeurs.mean(axis=0)
        self.ecart_type = valeurs.std(axis=0)
        self.ecart_type[self.ecart_type == 0] = 1.0           # colonne constante : on ne divise pas par 0
        X = self._entrees(X)

        y = np.asarray(y)
        self.classes_ = np.unique(y)
        Y = (y[:, None] == self.classes_[None, :]).astype(float)   # one-hot : une colonne par classe

        # poids de départ aléatoires et petits (initialisation de Xavier / He), biais à 0
        hasard = np.random.default_rng(self.graine)
        tailles = [X.shape[1], *self.couches_cachees, len(self.classes_)]
        self.poids, self.biais = [], []
        for n_entree, n_sortie in zip(tailles[:-1], tailles[1:]):
            echelle = np.sqrt(2.0 / n_entree) if self.activation == "relu" else np.sqrt(1.0 / n_entree)
            self.poids.append(hasard.normal(0.0, echelle, size=(n_entree, n_sortie)))
            self.biais.append(np.zeros(n_sortie))

        self.erreurs_, self.accuracies_ = [], []
        taille_lot = max(1, min(self.taille_lot, len(X)))
        for _ in range(self.epoques):
            ordre = hasard.permutation(len(X))                # on mélange les lignes à chaque époque
            for debut in range(0, len(X), taille_lot):
                lot = ordre[debut:debut + taille_lot]
                self._retropropager(X[lot], Y[lot])
            P = self._propager(X)[1][-1]
            self.erreurs_.append(self._erreur(P, Y))
            self.accuracies_.append(float(np.mean(P.argmax(axis=1) == Y.argmax(axis=1))))
        return self

    def predict_proba(self, X):
        return self._propager(self._entrees(X))[1][-1]

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


# ---------------------------------------------------------------- interface commune aux modèles

def entrainer(X_train, y_train, **params):
    """Renvoie le modèle entraîné (un objet avec .predict(), .predict_proba() et .classes_)."""
    couches = (int(params.get("neurones", 10)),) * int(params.get("couches", 1))
    activation = params.get("activation", "sigmoid")
    taux = float(params.get("taux", 0.05))
    epoques = int(params.get("epoques", 200))
    taille_lot = int(params.get("taille_lot", 32))

    if params.get("version", "à la main (numpy)").startswith("sklearn"):
        mlp = MLPClassifier(hidden_layer_sizes=couches,
                            activation="logistic" if activation == "sigmoid" else activation,
                            solver="sgd", learning_rate_init=taux, momentum=0.0,
                            batch_size=min(taille_lot, len(X_train)), max_iter=epoques,
                            alpha=0.0, n_iter_no_change=epoques, random_state=GRAINE)
        modele = make_pipeline(StandardScaler(), mlp)
        with warnings.catch_warnings():               # "pas convergé en N époques" : la courbe le montre déjà
            warnings.simplefilter("ignore", ConvergenceWarning)
            modele.fit(X_train, y_train)
        return modele

    modele = ReseauNeurones(couches, activation, taux, epoques, taille_lot)
    modele.fit(X_train, y_train)
    return modele


def details(modele, split):
    """La courbe de l'erreur (entropie croisée sur le train) à chaque époque."""
    if isinstance(modele, ReseauNeurones):
        erreurs = modele.erreurs_
        tailles = [len(modele.colonnes), *modele.couches_cachees, len(modele.classes_)]
        version = "à la main"
        fin = f" · accuracy train finale = {modele.accuracies_[-1]:.3f}"
    else:
        mlp = modele[-1]
        erreurs = mlp.loss_curve_
        tailles = [mlp.n_features_in_, *mlp.hidden_layer_sizes, len(mlp.classes_)]
        version = "sklearn"
        fin = ""

    architecture = " → ".join(str(t) for t in tailles)
    return {
        "type": "courbe",
        "titre": f"Erreur pendant l'apprentissage ({version}, réseau {architecture}){fin}",
        "xlabel": "Époque",
        "ylabel": "Erreur (entropie croisée)",
        "x": list(range(1, len(erreurs) + 1)),
        "y": [round(float(e), 4) for e in erreurs],
    }
