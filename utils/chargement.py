"""Import des fichiers (CSV, Excel une feuille, ARFF) et résumé du dataset pour la page Données.

Responsable : DACHE Yassine Abderrezak.
"""

import io
from pathlib import Path

import arff
import numpy as np
import pandas as pd

FORMATS = (".csv", ".txt", ".xlsx", ".xls", ".arff")


def charger_fichier(nom, contenu):
    """Lit le fichier envoyé par l'interface. Renvoie (DataFrame, avertissement ou None)."""
    extension = Path(nom).suffix.lower()
    avertissement = None
    if extension in (".csv", ".txt"):
        df = pd.read_csv(io.BytesIO(contenu), sep=None, engine="python")
    elif extension in (".xlsx", ".xls"):
        classeur = pd.ExcelFile(io.BytesIO(contenu))
        if len(classeur.sheet_names) > 1:
            avertissement = (f"Le fichier contient {len(classeur.sheet_names)} feuilles : "
                             f"seule la première ({classeur.sheet_names[0]}) a été lue.")
        df = classeur.parse(classeur.sheet_names[0])
    elif extension == ".arff":
        df = lire_arff(contenu.decode("utf-8", errors="replace"))
    else:
        raise ValueError(f"format non supporté ({extension}). Formats acceptés : CSV, Excel, ARFF.")
    df = df.dropna(axis=1, how="all")
    if df.empty or df.shape[1] < 2:
        raise ValueError("le fichier est vide ou n'a qu'une seule colonne.")
    df.columns = [str(c).strip() for c in df.columns]
    return df, avertissement


def lire_arff(texte):
    contenu = arff.loads(texte)
    colonnes = [a[0] for a in contenu["attributes"]]
    return pd.DataFrame(contenu["data"], columns=colonnes).replace({None: np.nan})


def est_numerique(serie):
    return pd.api.types.is_numeric_dtype(serie) and not pd.api.types.is_bool_dtype(serie)


def propre(valeur):
    """Convertit une valeur pandas/numpy en valeur JSON (NaN devient None)."""
    if valeur is None:
        return None
    if isinstance(valeur, (np.bool_, bool)):          # avant int : en Python, True est aussi un int
        return bool(valeur)
    if isinstance(valeur, (int, np.integer)):
        return int(valeur)
    if isinstance(valeur, (float, np.floating)):
        return None if np.isnan(valeur) else round(float(valeur), 4)
    if pd.isna(valeur):
        return None
    return str(valeur)


def brut(valeur):
    """Valeur Python simple, sans arrondi (NaN devient None) : pour l'envoyer à predire()."""
    if valeur is None or (not isinstance(valeur, str) and pd.isna(valeur)):
        return None
    return valeur.item() if hasattr(valeur, "item") else valeur


def distribution(serie):
    serie = serie.dropna()
    if serie.empty:
        return {"labels": [], "valeurs": []}
    if est_numerique(serie) and serie.nunique() > 10:
        effectifs, bornes = np.histogram(serie, bins=10)
        labels = [f"{bornes[i]:.3g} – {bornes[i + 1]:.3g}" for i in range(len(effectifs))]
        return {"labels": labels, "valeurs": [int(v) for v in effectifs]}
    comptes = serie.astype(str).value_counts().head(15)
    return {"labels": list(comptes.index), "valeurs": [int(v) for v in comptes.values]}


def valeurs_en_double(serie):
    """Nombre de catégories qui sont la même écrite autrement (ex. furnished et FUrnished → 1)."""
    s = serie.dropna().astype(str)
    return int(s.nunique() - s.str.strip().str.lower().nunique())


def texte_en_nombre(serie):
    """Une colonne de texte lue comme des nombres (les valeurs illisibles deviennent NaN). Utilisée partout dans l'appli :
    enlève les guillemets ("7420" → 7420), les espaces (12 500 → 12500), le + final (3+ → 3, « 3 ou plus »)
    et lit la virgule décimale (2,5 → 2.5)."""
    s = serie.astype(str).str.strip().str.strip("\"'").str.strip()
    # espaces ins\u00e9cables (12 500 \u00e9crit par Excel) enlev\u00e9s sans expression r\u00e9guli\u00e8re : avec pandas 3 + pyarrow,
    # le moteur RE2 refuse l'\u00e9criture \u00a0 dans un motif
    for espace in ("\u00a0", "\u202f"):
        s = s.str.replace(espace, "", regex=False)
    s = s.str.replace(r"\s", "", regex=True).str.replace(r"\+$", "", regex=True)
    s = s.where(~s.str.fullmatch(r"-?\d+,\d+"), s.str.replace(",", ".", regex=False))
    return pd.to_numeric(s.where(serie.notna()), errors="coerce")


def nombres_en_texte(serie):
    """Nombre de valeurs d'une colonne texte qui sont en fait des nombres (ex. "7420" avec des guillemets, ou 3+)."""
    s = serie.dropna()
    if s.empty:
        return 0
    convertis = texte_en_nombre(s)
    return int(convertis.notna().sum()) if convertis.notna().mean() >= 0.9 else 0


def boite(serie):
    """Ce qu'il faut pour dessiner la boîte à moustaches d'un attribut numérique."""
    q1, q3 = serie.quantile(.25), serie.quantile(.75)
    bas, haut = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    dedans = serie[(serie >= bas) & (serie <= haut)]
    hors = serie[(serie < bas) | (serie > haut)]
    return {"moustache_bas": propre(dedans.min()), "moustache_haut": propre(dedans.max()),
            "aberrantes": int(len(hors)), "points": [propre(v) for v in hors.head(60)]}


def resume(df, nom, cible):
    """Tout ce que la page Données affiche, au format JSON."""
    numeriques = [c for c in df.columns if est_numerique(df[c])]
    attributs = [{"nom": c,
                  "type": "numérique" if c in numeriques else "catégoriel",
                  "dtype": str(df[c].dtype),
                  "manquantes": int(df[c].isna().sum()),
                  "uniques": int(df[c].nunique()),
                  "repetees": int(df[c].notna().sum() - df[c].nunique()),
                  "casse": 0 if c in numeriques else valeurs_en_double(df[c]),
                  "num_texte": 0 if c in numeriques else nombres_en_texte(df[c])}
                 for c in df.columns]
    stats = []
    for c in numeriques:
        s = df[c].dropna()
        if s.empty:
            continue
        stats.append({"nom": c, "min": propre(s.min()), "q1": propre(s.quantile(.25)),
                      "mediane": propre(s.median()), "q3": propre(s.quantile(.75)),
                      "max": propre(s.max()), "moyenne": propre(s.mean()), "ecart_type": propre(s.std()), **boite(s)})
    correlation = None
    if len(numeriques) >= 2:
        m = df[numeriques].corr().round(2)
        correlation = {"colonnes": numeriques, "matrice": [[propre(v) for v in ligne] for ligne in m.values]}
    apercu = df.head(10)
    classes = None
    if cible in df.columns:
        comptes = df[cible].astype(str).value_counts()
        classes = {"nombre": int(len(comptes)), "labels": list(comptes.index[:12]),
                   "valeurs": [int(v) for v in comptes.values[:12]]}
    return {
        "nom": nom,
        "lignes": int(df.shape[0]),
        "colonnes": int(df.shape[1]),
        "manquantes": int(df.isna().sum().sum()),
        "lignes_incompletes": int(df.isna().any(axis=1).sum()),
        "doublons": int(df.duplicated().sum()),
        "cible": cible,
        "classes": classes,
        "attributs": attributs,
        "apercu": {"colonnes": list(apercu.columns),
                   "lignes": [[propre(v) for v in ligne] for ligne in apercu.itertuples(index=False)]},
        "stats": stats,
        "distributions": {c: distribution(df[c]) for c in df.columns},
        "correlation": correlation,
    }


def champs_formulaire(df, cible):
    """Les champs du formulaire de la page Prédiction (une ligne à saisir)."""
    champs = []
    for c in df.columns:
        if c == cible:
            continue
        s = df[c].dropna()
        if est_numerique(df[c]):
            champs.append({"nom": c, "type": "nombre", "min": propre(s.min()), "max": propre(s.max()),
                           "defaut": propre(s.median())})
        else:
            choix = sorted(s.astype(str).unique())[:100]
            champs.append({"nom": c, "type": "choix", "choix": choix,
                           "defaut": str(s.mode().iloc[0]) if not s.empty else None})
    return champs
