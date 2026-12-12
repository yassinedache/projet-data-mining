"""Tests du réseau de neurones (rétropropagation)."""

import numpy as np
import pandas as pd

from modeles import reseau_neurones as rn


def donnees_xor():
    # XOR : impossible pour un perceptron sans couche cachée, facile avec une couche cachée
    X = pd.DataFrame({"a": [0, 0, 1, 1] * 25, "b": [0, 1, 0, 1] * 25})
    y = np.array(["non", "oui", "oui", "non"] * 25)
    return X, y


def test_apprend_xor_a_la_main():
    X, y = donnees_xor()
    modele = rn.entrainer(X, y, couches=1, neurones=8, activation="tanh", taux="0.5", epoques=300, taille_lot=10)
    assert (modele.predict(X) == y).mean() == 1.0
    assert modele.erreurs_[-1] < modele.erreurs_[0]          # l'erreur descend


def test_probabilites_et_classes():
    X, y = donnees_xor()
    modele = rn.entrainer(X, y, epoques=20)
    p = modele.predict_proba(X)
    assert p.shape == (len(X), 2)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert list(modele.classes_) == ["non", "oui"]


def test_gradient_retropropagation():
    """Le gradient de la rétropropagation = la dérivée calculée numériquement (différences finies)."""
    hasard = np.random.default_rng(0)
    X = pd.DataFrame(hasard.normal(size=(12, 3)), columns=["x1", "x2", "x3"])
    y = np.array(["A", "B", "C"] * 4)
    for activation in ["sigmoid", "tanh"]:
        m = rn.ReseauNeurones((4, 3), activation, taux=0.0, epoques=1).fit(X, y)
        Xn = m._entrees(X)
        Y = (y[:, None] == m.classes_[None, :]).astype(float)
        # gradient analytique de W0 : on lit la mise à jour avec taux = 1
        avant = [W.copy() for W in m.poids]
        biais_avant = [b.copy() for b in m.biais]
        m.taux = 1.0
        m._retropropager(Xn, Y)
        analytique = avant[0] - m.poids[0]
        m.poids = [W.copy() for W in avant]
        m.biais = biais_avant
        # gradient numérique
        eps, numerique = 1e-6, np.zeros_like(avant[0])
        for i in range(avant[0].shape[0]):
            for j in range(avant[0].shape[1]):
                m.poids[0][i, j] += eps
                plus = m._erreur(m._propager(Xn)[1][-1], Y)
                m.poids[0][i, j] -= 2 * eps
                moins = m._erreur(m._propager(Xn)[1][-1], Y)
                m.poids[0][i, j] += eps
                numerique[i, j] = (plus - moins) / (2 * eps)
        assert np.allclose(analytique, numerique, atol=1e-6)


def test_version_sklearn_et_details():
    X, y = donnees_xor()
    for version in ["à la main (numpy)", "sklearn (MLPClassifier)"]:
        modele = rn.entrainer(X, y, version=version, epoques=50)
        d = rn.details(modele, {"X_train": X, "y_train": y})
        assert d["type"] == "courbe" and len(d["x"]) == len(d["y"]) > 0
