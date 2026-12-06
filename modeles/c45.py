"""Arbre de décision C4.5 (GainRatio à la main + sklearn entropy).

Responsable : Lina2.
"""

import io
import base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree

NOM = "C4.5"
DESCRIPTION = "Arbre de décision qui choisit l'attribut avec le meilleur GainRatio."
RESPONSABLE = "Lina2"
PARAMETRES = [
    {"nom": "max_depth", "label": "Profondeur max", "type": "entier", "min": 1, "max": 20, "pas": 1, "defaut": 5},
    {"nom": "min_samples_leaf", "label": "Min. lignes par feuille", "type": "entier", "min": 1, "max": 30, "pas": 1, "defaut": 1},
    {"nom": "min_samples_split", "label": "Min. lignes pour couper", "type": "entier", "min": 2, "max": 30, "pas": 1, "defaut": 2},
    {"nom": "version", "label": "Implémentation", "type": "choix", "choix": ["à la main (GainRatio)", "sklearn (entropie)"], "defaut": "à la main (GainRatio)"},
]

NIVEAUX_DESSINES = 3


class _NoeudC45:
    """Noeud d'un arbre C4.5 construit à la main avec GainRatio."""
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None, proba=None, samples=0, gain_ratio=0.0):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.proba = proba
        self.samples = samples
        self.gain_ratio = gain_ratio


class ArbreC45Manuel:
    """Implémentation manuelle de C4.5 (critère GainRatio) compatible scikit-learn."""

    def __init__(self, max_depth=5, min_samples_leaf=1, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.root = None
        self.classes_ = None
        self.feature_names_ = None

    @staticmethod
    def _entropie(y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return float(-np.sum(probs * np.log2(probs + 1e-12)))

    def _meilleur_split(self, X, y):
        n_samples, n_features = X.shape
        entropie_parent = self._entropie(y)
        best_gr = -1.0
        best_feat, best_thresh = None, None

        for feat in range(n_features):
            col = X[:, feat]
            valeurs_uniques = np.unique(col)
            if len(valeurs_uniques) <= 1:
                continue

            # Seuils candidats (milieux entre valeurs triées)
            seuils = (valeurs_uniques[:-1] + valeurs_uniques[1:]) / 2.0
            if len(seuils) > 30:  # accélération sur variables continues
                seuils = np.percentile(col, np.linspace(5, 95, 25))

            for thresh in seuils:
                mask_g = col <= thresh
                mask_d = ~mask_g
                n_g, n_d = int(np.sum(mask_g)), int(np.sum(mask_d))

                if n_g < self.min_samples_leaf or n_d < self.min_samples_leaf:
                    continue

                p_g, p_d = n_g / n_samples, n_d / n_samples
                gain = entropie_parent - (p_g * self._entropie(y[mask_g]) + p_d * self._entropie(y[mask_d]))
                split_info = -(p_g * np.log2(p_g + 1e-12) + p_d * np.log2(p_d + 1e-12))

                if split_info <= 1e-9:
                    continue

                gain_ratio = gain / split_info
                if gain_ratio > best_gr:
                    best_gr = gain_ratio
                    best_feat = feat
                    best_thresh = float(thresh)

        return best_feat, best_thresh, best_gr

    def _construire(self, X, y, depth):
        n_samples = len(y)
        counts = np.array([np.sum(y == c) for c in self.classes_])
        proba = counts / max(n_samples, 1)
        classe_maj = self.classes_[int(np.argmax(counts))]

        if (
            depth >= self.max_depth
            or n_samples < self.min_samples_split
            or len(np.unique(y)) == 1
        ):
            return _NoeudC45(value=classe_maj, proba=proba, samples=n_samples)

        feat, thresh, gr = self._meilleur_split(X, y)
        if feat is None or gr <= 0:
            return _NoeudC45(value=classe_maj, proba=proba, samples=n_samples)

        mask_g = X[:, feat] <= thresh
        left = self._construire(X[mask_g], y[mask_g], depth + 1)
        right = self._construire(X[~mask_g], y[~mask_g], depth + 1)

        return _NoeudC45(
            feature=feat,
            threshold=thresh,
            left=left,
            right=right,
            value=classe_maj,
            proba=proba,
            samples=n_samples,
            gain_ratio=gr,
        )

    def fit(self, X, y):
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = list(X.columns)
            X_arr = X.to_numpy(dtype=float)
        else:
            X_arr = np.asarray(X, dtype=float)
            self.feature_names_ = [f"X[{i}]" for i in range(X_arr.shape[1])]

        y_arr = np.asarray(y)
        self.classes_ = np.unique(y_arr)
        self.root = self._construire(X_arr, y_arr, depth=0)
        return self

    def _predire_ligne(self, x, noeud):
        if noeud.feature is None:
            return noeud.value, noeud.proba
        if x[noeud.feature] <= noeud.threshold:
            return self._predire_ligne(x, noeud.left)
        return self._predire_ligne(x, noeud.right)

    def predict(self, X):
        X_arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
        return np.array([self._predire_ligne(row, self.root)[0] for row in X_arr])

    def predict_proba(self, X):
        X_arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
        return np.array([self._predire_ligne(row, self.root)[1] for row in X_arr])

    def get_depth(self, noeud=None):
        if noeud is None:
            noeud = self.root
        if noeud is None or noeud.feature is None:
            return 0
        return 1 + max(self.get_depth(noeud.left), self.get_depth(noeud.right))

    def get_n_leaves(self, noeud=None):
        if noeud is None:
            noeud = self.root
        if noeud is None:
            return 0
        if noeud.feature is None:
            return 1
        return self.get_n_leaves(noeud.left) + self.get_n_leaves(noeud.right)

    def export_rules(self, noeud=None, depth=0, max_niv=3):
        if noeud is None:
            noeud = self.root
        indent = "  " * depth
        if noeud.feature is None or depth >= max_niv:
            suffix = " (...)" if (noeud.feature is not None and depth >= max_niv) else ""
            return f"{indent}→ Classe : {noeud.value} (samples={noeud.samples}){suffix}\n"

        nom_feat = self.feature_names_[noeud.feature]
        txt = f"{indent}SI {nom_feat} <= {noeud.threshold:.3f} (GainRatio={noeud.gain_ratio:.3f}) :\n"
        txt += self.export_rules(noeud.left, depth + 1, max_niv)
        txt += f"{indent}SINON ({nom_feat} > {noeud.threshold:.3f}) :\n"
        txt += self.export_rules(noeud.right, depth + 1, max_niv)
        return txt


def entrainer(X_train, y_train, **params):
    """Renvoie le modèle C4.5 entraîné (.predict() et .predict_proba())."""
    max_depth = int(params.get("max_depth", 5))
    min_samples_leaf = int(params.get("min_samples_leaf", 1))
    min_samples_split = int(params.get("min_samples_split", 2))
    version = params.get("version", "à la main (GainRatio)")

    if version == "sklearn (entropie)":
        modele = DecisionTreeClassifier(
            criterion="entropy",
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            random_state=42,
        )
    else:
        modele = ArbreC45Manuel(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
        )

    modele.fit(X_train, y_train)
    return modele


def details(modele, split):
    """Affiche l'arbre en image (pour sklearn) ou les règles SI...ALORS (pour GainRatio à la main)."""
    if isinstance(modele, ArbreC45Manuel):
        regles = modele.export_rules(max_niv=NIVEAUX_DESSINES)
        titre = f"Règles C4.5 (GainRatio) — profondeur {modele.get_depth()}, {modele.get_n_leaves()} feuilles"
        return {"type": "texte", "titre": titre, "contenu": regles}

    fig, ax = plt.subplots(figsize=(16, 8))
    feature_names = None
    if isinstance(split, dict) and split.get("X_train") is not None:
        X_tr = split["X_train"]
        if hasattr(X_tr, "columns"):
            feature_names = list(X_tr.columns)

    class_names = [str(c) for c in modele.classes_] if hasattr(modele, "classes_") else None

    plot_tree(
        modele,
        max_depth=NIVEAUX_DESSINES,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax,
    )
    ax.set_title(
        f"Arbre C4.5 (Entropie) — profondeur {modele.get_depth()}, {modele.get_n_leaves()} feuilles",
        fontsize=12,
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    img_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    return {
        "type": "image",
        "titre": f"Arbre de décision C4.5 (profondeur {modele.get_depth()})",
        "src": f"data:image/png;base64,{img_base64}",
    }
