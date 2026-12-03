
import numpy as np
import pytest

from modeles.knn import (
    entrainer,
    predire,
    predire_proba,
    get_knn_neighbors
)


def test_entrainement_et_prediction():

    X_train = np.array([
        [1, 2],
        [2, 3],
        [3, 3],
        [7, 8],
        [8, 8],
        [9, 9]
    ])

    y_train = np.array([
        "A", "A", "A",
        "B", "B", "B"
    ])

    X_test = np.array([
        [2, 2],
        [8, 9]
    ])

    modele = entrainer(
        X_train,
        y_train,
        n_neighbors=3
    )

    predictions = predire(modele, X_test)

    assert list(predictions) == ["A", "B"]


def test_probabilites():

    X_train = np.array([
        [1, 2], [2, 3], [3, 3],
        [7, 8], [8, 8], [9, 9]
    ])

    y_train = np.array(["A", "A", "A", "B", "B", "B"])

    modele = entrainer(X_train, y_train, n_neighbors=3)

    probabilites = predire_proba(modele, X_train)

    assert probabilites.shape == (6, 2)
    assert np.allclose(probabilites.sum(axis=1), 1)


def test_nombre_voisins_invalide():

    X_train = np.array([[1, 2], [2, 3]])
    y_train = np.array(["A", "B"])

    with pytest.raises(ValueError):
        entrainer(X_train, y_train, n_neighbors=0)


def test_k_superieur_aux_donnees():

    X_train = np.array([[1, 2], [2, 3]])
    y_train = np.array(["A", "B"])

    with pytest.raises(ValueError):
        entrainer(X_train, y_train, n_neighbors=5)


def test_distances_et_indices():

    X_train = np.array([
        [1, 2], [2, 3], [3, 3],
        [7, 8], [8, 8], [9, 9]
    ])

    y_train = np.array(["A", "A", "A", "B", "B", "B"])

    modele = entrainer(X_train, y_train, n_neighbors=3)

    distances, indices = get_knn_neighbors(
        modele,
        np.array([[2, 2]])
    )

    assert distances.shape == (1, 3)
    assert indices.shape == (1, 3)
