"""Suggestions pour chaque étape du prétraitement.

Responsable : DACHE Yassine Abderrezak.

Pour l'étape en cours, on regarde les données (avant le découpage : tout le dataset ; après : le TRAIN seulement,
pour ne rien apprendre du test) et on propose une méthode et des colonnes, avec une explication simple.
L'utilisateur reste libre : la suggestion coche seulement les cases, c'est lui qui clique sur « Appliquer ».

suggerer() renvoie :
    {"titre": "phrase courte",
     "methode": "mediane" | None,          # méthode conseillée (None : l'étape n'a pas de méthode)
     "colonnes": ["price", ...],           # colonnes conseillées
     "raisons": ["price : ...", ...],      # pourquoi, colonne par colonne
     "passer": False}                      # True : rien à faire, on conseille de passer l'étape
"""

import numpy as np
import pandas as pd

from utils.chargement import est_numerique, nombres_en_texte, texte_en_nombre, valeurs_en_double
from utils.dessin_arbre import nombre as _n

SEUIL_MANQUANTES_COLONNE = 0.5     # plus de 50 % de vide : la colonne n'apporte presque rien
SEUIL_ASYMETRIE = 1.0              # |skewness| > 1 : distribution asymétrique, la médiane résiste mieux que la moyenne
SEUIL_REDONDANCE = 0.98            # corrélation > 0,98 : deux colonnes disent la même chose
MAX_ONEHOT = 10                    # au-delà de 10 catégories, le One-Hot crée trop de colonnes
SEUIL_DOMINANTE = 0.85             # la même valeur sur 85 % des lignes ou plus : la colonne est presque constante
SEUIL_DOMINANTE_INFO = 0.80        # à partir de 80 %, on explique pourquoi on garde quand même la colonne
SEUIL_LIEN = 0.05                  # p-value > 0,05 : aucun lien prouvé entre la colonne et la classe cible
SEUIL_DOUBLONS_CREES = 0.02        # supprimer des colonnes ne doit pas rendre plus de 2 % des lignes identiques
MIN_LIGNES_TEST = 50               # en dessous, un test statistique ne prouve rien : on ne s'en sert pas
SEUIL_CLOCHE = 0.5                 # |skewness| < 0,5 : distribution presque symétrique (en cloche)
MIN_VALEURS_CONTINUES = 6          # 5 valeurs ou moins (ex. étages 1 à 4) : pas de valeur aberrante, ce sont des catégories


def _pct(n, total):
    return f"{round(100 * n / total)} %" if total else "0 %"


def _rien(titre, raison=None):
    return {"titre": titre, "methode": None, "colonnes": [], "raisons": [raison] if raison else [], "passer": True}


def _numeriques(df, cible):
    return [c for c in df.columns if c != cible and est_numerique(df[c])]


def _categorielles(df, cible):
    return [c for c in df.columns if c != cible and not est_numerique(df[c])]


def _iqr(serie):
    q1, q3 = serie.quantile(.25), serie.quantile(.75)
    return q1, q3, q3 - q1


def _a_des_extremes(serie):
    """Vrai si la colonne a des valeurs hors des bornes Q1 - 1,5 x IQR et Q3 + 1,5 x IQR."""
    q1, q3, iqr = _iqr(serie)
    return iqr > 0 and bool(((serie < q1 - 1.5 * iqr) | (serie > q3 + 1.5 * iqr)).any())


# ---------------------------------------------------------------- traitement simple

def _types(df, cible, deja):
    cols = [c for c in _categorielles(df, cible) if c not in deja and nombres_en_texte(df[c])]
    if not cols:
        return _rien("Aucune colonne de nombres enregistrés comme du texte : vous pouvez passer cette étape.")
    raisons = []
    for c in cols:
        valeurs = df[c].dropna().astype(str)
        parlants = valeurs[~valeurs.str.strip().str.fullmatch(r"-?\d+(\.\d+)?")]   # "7420", 3+, 2,5
        exemple = (parlants if len(parlants) else valeurs).iloc[0]
        texte = (f"{c} : les valeurs sont des nombres écrits comme du texte (ex. {exemple}). "
                 "Tant qu'elles sont du texte, on ne peut ni calculer une moyenne ni les donner à un modèle.")
        plus = sorted(set(valeurs[valeurs.str.strip().str.endswith("+")].str.strip()))
        if plus:      # ex. Dependents : 0, 1, 2, 3+ ; « 3+ » veut dire « 3 ou plus »
            texte += (f" {', '.join(plus)} veut dire « {plus[0][:-1]} ou plus » : "
                      f"{plus[0]} devient {plus[0][:-1]}, la valeur la plus proche.")
        illisibles = int(texte_en_nombre(valeurs).isna().sum())
        if illisibles:
            texte += f" {illisibles} valeur{'s' if illisibles > 1 else ''} qui ne sont pas des nombres deviendront vides."
        raisons.append(texte)
    return {"titre": f"Convertir {len(cols)} colonne{'s' if len(cols) > 1 else ''} en nombres",
            "methode": "numerique", "colonnes": cols, "raisons": raisons, "passer": False}


def _p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


def _lien_avec_cible(x, y):
    """Le lien entre une colonne et la classe cible : (p-value, nom du test), ou None si on ne peut pas tester.
    Colonne catégorielle ou à peu de valeurs : test du khi-deux (tableau colonne × classe).
    Colonne numérique continue : test de Kruskal-Wallis (les classes ont-elles des valeurs différentes ?).
    p petite (< 0,05) = lien prouvé ; p grande = la colonne se répartit pareil dans toutes les classes."""
    from scipy.stats import chi2_contingency, kruskal
    ok = x.notna() & y.notna()
    x, y = x[ok], y[ok].astype(str)
    if len(x) < MIN_LIGNES_TEST or not 2 <= y.nunique() <= 20 or x.nunique() < 2:
        return None
    try:
        if x.nunique() <= 10 or not est_numerique(x):
            if x.nunique() > 20:
                return None                      # trop de catégories : le khi-deux n'est pas fiable
            tableau = pd.crosstab(x.astype(str), y)
            return float(chi2_contingency(tableau)[1]), "du khi-deux"
        xn = pd.to_numeric(x, errors="coerce")
        groupes = [g for g in (xn[y == k].dropna() for k in y.unique()) if len(g)]
        return float(kruskal(*groupes).pvalue), "de Kruskal-Wallis"
    except ValueError:
        return None


def _colonnes(df, cible, deja, cible_brute=None):
    n = len(df)
    raisons, cols = [], []
    for c in df.columns:
        if c == cible or c in deja:
            continue
        s = df[c]
        nom = str(c).lower()
        if nom.startswith("unnamed") or nom in ("index", "id", "identifiant"):
            cols.append(c); raisons.append(f"{c} : c'est un index ou un identifiant (numéro de ligne), "
                                            "il ne dit rien sur la classe.")
        elif s.nunique(dropna=True) <= 1:
            cols.append(c); raisons.append(f"{c} : la même valeur partout, elle ne permet de distinguer aucune classe.")
        elif s.isna().mean() > SEUIL_MANQUANTES_COLONNE:
            cols.append(c); raisons.append(f"{c} : {_pct(s.isna().sum(), n)} de valeurs manquantes, "
                                            "trop peu d'information pour la garder.")
        elif not est_numerique(s) and s.nunique() == s.notna().sum() and s.nunique() > 20:
            cols.append(c); raisons.append(f"{c} : une valeur différente sur chaque ligne (comme un nom ou un code), "
                                            "le modèle ne peut rien en apprendre.")
        elif est_numerique(s) and s.is_monotonic_increasing and s.nunique() == n and n > 20:
            cols.append(c); raisons.append(f"{c} : les valeurs augmentent de 1 en 1 sur chaque ligne, "
                                            "c'est un numéro de ligne.")

    # colonnes redondantes : presque parfaitement corrélées à une autre (ex. price_annuel = price × 12)
    restantes = [c for c in _numeriques(df, cible) if c not in cols and c not in deja]
    if len(restantes) > 1:
        corr = df[restantes].astype(float).corr().abs()
        for i, a in enumerate(restantes):
            for b in restantes[i + 1:]:
                if b not in cols and a not in cols and corr.loc[a, b] > SEUIL_REDONDANCE:
                    cols.append(b)
                    raisons.append(f"{b} : corrélation de {corr.loc[a, b]:.2f} avec {a}, les deux colonnes disent "
                                   f"la même chose. On garde {a} et on supprime {b}.")
    # fuite : une colonne calculée à partir de la cible (ex. price_annuel = price × 12 quand la cible est price).
    # Si la cible est numérique (ou l'était avant la discrétisation) : corrélation ~1 avec elle ;
    # sinon : la colonne sépare parfaitement les classes.
    y = df[cible] if cible in df.columns else None
    brute = cible_brute if cible_brute is not None else (y if y is not None and est_numerique(y) else None)
    for c in _numeriques(df, cible):
        if c in cols or c in deja:
            continue
        r = None
        if brute is not None:
            r = pd.to_numeric(df[c], errors="coerce").corr(pd.to_numeric(brute.reindex(df.index), errors="coerce"))
        if r is not None and abs(r) > SEUIL_REDONDANCE:
            cols.append(c)
            raisons.append(f"{c} : corrélation de {abs(r):.2f} avec la cible {cible}"
                           + (" (avant la discrétisation)" if cible_brute is not None else "")
                           + " dans la matrice de corrélation : elle est calculée à partir de la cible. C'est une "
                             "fuite : le modèle « tricherait » et ne marcherait pas sur de vraies nouvelles données.")
        elif brute is None and _separe_parfaitement(df[c], y):
            cols.append(c)
            raisons.append(f"{c} : sépare parfaitement les classes de {cible} (aucun chevauchement entre les "
                           "classes). Elle est sans doute calculée à partir de la cible : c'est une fuite, "
                           "le modèle « tricherait » et ne marcherait pas sur de vraies nouvelles données.")

    # colonnes sans effet sur la cible : presque la même valeur partout, ou aucun lien prouvé avec la classe
    gardees = []
    if y is not None:
        restantes = [c for c in df.columns if c != cible and c not in cols and c not in deja]
        inutiles = []
        for c in restantes:
            comptes = df[c].value_counts(normalize=True)
            if comptes.empty:
                continue
            dominante, part = comptes.index[0], float(comptes.iloc[0])
            lien = _lien_avec_cible(df[c], y)
            sans_lien = lien is not None and lien[0] > SEUIL_LIEN
            if part >= SEUIL_DOMINANTE:
                autre = int(df[c].notna().sum() - df[c].value_counts().iloc[0])
                texte = (f"{c} : « {_n(dominante) if isinstance(dominante, float) else dominante} » sur "
                         f"{round(100 * part)} % des lignes, presque la même valeur partout : seules {autre} lignes "
                         "ont une autre valeur, elle ne distingue presque aucune ligne")
                if sans_lien:
                    texte += (f", et aucun lien avec {cible} (test {lien[1]} : {_p(lien[0])}, au-dessus du seuil "
                              "de 0.05). Elle n'aide pas à distinguer les classes.")
                elif lien is not None:
                    texte += (f". Remarque : le test {lien[1]} trouve quand même un lien avec {cible} ({_p(lien[0])}) ; "
                              "décochez-la si vous préférez la garder.")
                else:
                    texte += ". Elle n'aide pas à distinguer les classes."
                inutiles.append((c, texte))
            elif sans_lien:
                inutiles.append((c, f"{c} : aucun lien prouvé avec {cible} (test {lien[1]} : {_p(lien[0])}, au-dessus du seuil de 0.05). "
                                    "Ses valeurs se répartissent presque pareil dans toutes les classes : elle "
                                    "n'aide pas le modèle et ajoute du bruit."))
            elif part >= SEUIL_DOMINANTE_INFO and lien is not None:
                gardees.append(f"{c} est gardée : « {dominante} » sur {round(100 * part)} % des lignes, mais elle "
                               f"est liée à {cible} (test {lien[1]} : {_p(lien[0])}, sous le seuil de 0.05). "
                               "Les lignes rares disent quelque chose sur la classe.")
        if len(restantes) - len(inutiles) >= 2:       # on garde toujours au moins 2 attributs
            # Garde-fou : sans assez de colonnes, des lignes différentes deviennent identiques ; l'étape des
            # doublons les supprimerait et le train fondrait. On remet les colonnes les plus variées (revenus,
            # montants…) jusqu'à ce que la suppression ne crée presque plus de doublons.
            avant = int(df.drop(columns=cols).duplicated().sum())   # sans les identifiants déjà retirés
            # limite fixe (pas « avant + marge ») : sinon, après une 1re suppression, la marge se cumulerait
            # et la suggestion proposerait de nouvelles colonnes à chaque passage
            limite = max(5, int(SEUIL_DOUBLONS_CREES * n), avant)
            candidates = [c for c, _ in inutiles]
            doublons = lambda sans: int(df.drop(columns=cols + sans).duplicated().sum())
            remises = []
            for c in sorted(candidates, key=lambda c: -df[c].nunique()):
                if doublons([x for x in candidates if x not in remises]) <= limite:
                    break
                remises.append(c)
            if remises:
                crees = doublons(candidates) - avant
                gardees.append(f"{', '.join(remises)} {'sont gardées' if len(remises) > 1 else 'est gardée'} même sans "
                               f"lien prouvé avec {cible} : en supprimant toutes ces colonnes, {crees} lignes "
                               f"({_pct(crees, n)}) deviendraient identiques à une autre et seraient supprimées comme "
                               "doublons. Le modèle perdrait une grande partie des données.")
            for c, raison in inutiles:
                if c not in remises:
                    cols.append(c); raisons.append(raison)
    if not cols:
        return _rien("Aucun attribut inutile repéré : vous pouvez passer cette étape.",
                     "Pas d'index, d'identifiant, de colonne constante, de colonne en double ni de colonne sans "
                     "lien avec la classe cible.")
    if gardees:
        raisons += gardees
    if any("aucun lien" in r for r in raisons):
        raisons.append("p-value : la probabilité d'observer ces données si la colonne n'avait aucun lien avec la "
                       "classe. Au-dessus de 0,05, on ne peut pas dire qu'il y a un lien. Le test regarde la colonne "
                       "seule : vous pouvez la garder si vous pensez qu'elle compte avec d'autres.")
    return {"titre": f"Supprimer {len(cols)} attribut{'s' if len(cols) > 1 else ''} non significatif"
                     f"{'s' if len(cols) > 1 else ''}",
            "methode": None, "colonnes": cols, "raisons": raisons, "passer": False}


def _separe_parfaitement(x, y):
    """Vrai si, pour chaque classe, les valeurs de x sont dans un intervalle qui ne chevauche aucune autre classe."""
    if y is None:
        return False
    x = pd.to_numeric(x, errors="coerce")
    ok = x.notna() & y.notna()
    x, y = x[ok], y[ok].astype(str)
    if y.nunique() < 2 or y.nunique() > 20 or len(x) < 20 or x.nunique() <= y.nunique():
        return False
    bornes = x.groupby(y).agg(["min", "max", "count"]).sort_values("min")
    if bornes["count"].min() < 2:
        return False
    return bool((bornes["max"].to_numpy()[:-1] < bornes["min"].to_numpy()[1:]).all())


def _doublons(df, cible, deja):
    n = int(df.duplicated().sum())
    if not n:
        return _rien("Aucune ligne en double : vous pouvez passer cette étape.")
    return {"titre": f"Supprimer {n} ligne{'s' if n > 1 else ''} en double", "methode": None, "colonnes": [],
            "raisons": [f"{n} ligne{'s' if n > 1 else ''} identique{'s' if n > 1 else ''} à une autre "
                        f"({_pct(n, len(df))} du dataset). Une ligne répétée compte deux fois pendant "
                        "l'apprentissage, et si une copie part dans le test, le modèle a déjà vu la réponse."],
            "passer": False}


def _categories(df, cible, deja):
    cols = [c for c in df.columns if c not in deja and not est_numerique(df[c]) and valeurs_en_double(df[c])]
    if not cols:
        return _rien("Les valeurs catégorielles sont déjà écrites de la même façon : vous pouvez passer cette étape.")
    raisons = []
    for c in cols:
        s = df[c].dropna().astype(str)
        groupes = s.groupby(s.str.strip().str.lower()).unique()
        exemple = next(sorted(v) for v in groupes if len(v) > 1)
        raisons.append(f"{c} : {' / '.join(f'« {v} »' for v in exemple[:3])} sont la même catégorie écrite autrement"
                       f"{' (c’est la classe cible)' if c == cible else ''}. Sinon le modèle les compte comme "
                       "des catégories différentes.")
    return {"titre": "Mettre en minuscules les catégories écrites de plusieurs façons", "methode": "minuscules",
            "colonnes": cols, "raisons": raisons, "passer": False}


def decoupage(df, cible):
    """Suggestion pour le découpage train / test : la part du test selon la taille du dataset."""
    n = len(df)
    plus_petite = int(df[cible].value_counts().min()) if cible in df.columns and df[cible].notna().any() else 0
    test = 30 if n < 1000 else 20
    raisons = [f"{n} lignes : avec {test} % de test, il reste {n - round(n * test / 100)} lignes pour apprendre et "
               f"{round(n * test / 100)} lignes pour évaluer. "
               + ("Sur un petit dataset, on garde 30 % pour que le test soit assez grand."
                  if test == 30 else "Sur un grand dataset, 20 % de test suffisent.")]
    if plus_petite:
        raisons.append(f"La classe la plus rare a {plus_petite} lignes : le découpage est stratifié "
                       "(même proportion de chaque classe dans le train et le test).")
    raisons.append("Gardez la même graine (42) pour retrouver le même découpage et comparer les modèles.")
    return {"titre": f"{test} % de test, graine 42", "test": test, "graine": 42, "raisons": raisons}


# ---------------------------------------------------------------- après le découpage (sur le train)

def _manquantes(df, cible, deja):
    X = df.drop(columns=[cible], errors="ignore")
    cols = [c for c in X.columns if c not in deja and X[c].isna().any()]
    if not cols:
        return _rien("Aucune valeur manquante dans le train : vous pouvez passer cette étape.")
    lignes = int(X[cols].isna().any(axis=1).sum())
    # on remplace toujours plutôt que de supprimer : chaque ligne garde ses autres valeurs, utiles au modèle
    methode = "auto"
    titre = "Remplacer : médiane (numériques) et mode (catégoriels)"
    raisons = [f"{lignes} ligne{'s' if lignes > 1 else ''} sur {len(X)} ({_pct(lignes, len(X))}) "
               f"{'ont' if lignes > 1 else 'a'} un vide. On remplace les vides au lieu de supprimer les lignes : "
               "chaque ligne garde toutes ses autres valeurs, et le modèle apprend sur plus de données."]
    for c in cols:
        n = int(X[c].isna().sum())
        if est_numerique(X[c]):
            asym = float(X[c].astype(float).skew())
            if abs(asym) > SEUIL_ASYMETRIE:
                raisons.append(f"{c} : {n} vide{'s' if n > 1 else ''}, distribution asymétrique (skewness {asym:.1f}) : "
                               "la médiane est meilleure que la moyenne, qui est tirée par les valeurs extrêmes.")
            else:
                raisons.append(f"{c} : {n} vide{'s' if n > 1 else ''}, distribution plutôt symétrique "
                               f"(skewness {asym:.1f}) : on prend la médiane, ici proche de la moyenne.")
        else:
            mode = X[c].mode()
            raisons.append(f"{c} : {n} vide{'s' if n > 1 else ''}, attribut catégoriel : on prend le mode, la valeur "
                           f"la plus fréquente{f' ({mode.iloc[0]})' if len(mode) else ''}.")
    return {"titre": titre, "methode": methode, "colonnes": cols, "raisons": raisons, "passer": False}


def _doublons_apres(df, cible, deja):
    n = int(df.duplicated().sum())
    if not n:
        return _rien("Aucune ligne devenue identique après le remplacement : vous pouvez passer cette étape.")
    return {"titre": f"Supprimer {n} ligne{'s' if n > 1 else ''} devenue{'s' if n > 1 else ''} identique"
                     f"{'s' if n > 1 else ''}", "methode": None, "colonnes": [],
            "raisons": [f"Après le remplacement des vides, {n} ligne{'s' if n > 1 else ''} du train "
                        f"{'sont' if n > 1 else 'est'} identique{'s' if n > 1 else ''} à une autre "
                        "(attributs et classe) : elles compteraient deux fois pendant l'apprentissage."],
            "passer": False}


def _outliers(df, cible, deja):
    if deja:     # déjà fait une fois : après une suppression les quartiles bougent et l'IQR trouve toujours d'autres valeurs
        return _rien("Valeurs aberrantes déjà traitées : passez à l'étape suivante.",
                     "Refaire l'IQR après un premier traitement trouverait de « nouvelles » valeurs aberrantes, "
                     "car Q1 et Q3 changent quand on supprime des lignes. On ne le fait qu'une fois.")
    cols, raisons, peu, lignes = [], [], [], pd.Series(False, index=df.index)
    for c in _numeriques(df, cible):
        if c in deja:
            continue
        s = df[c].astype(float)
        q1, q3, iqr = _iqr(s)
        if s.nunique() < MIN_VALEURS_CONTINUES:
            peu.append(c)
            continue
        if iqr == 0:
            continue
        hors = (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)
        if hors.any():
            cols.append(c)
            lignes |= hors
            raisons.append(f"{c} : {int(hors.sum())} valeur{'s' if hors.sum() > 1 else ''} hors des bornes "
                           f"[{_n(q1 - 1.5 * iqr)} ; {_n(q3 + 1.5 * iqr)}].")
    note = (f"{', '.join(peu)} : peu de valeurs différentes (ex. un nombre d'étages), une valeur rare n'y est pas "
            "une erreur : non cochée." if peu else None)
    if not cols:
        return _rien("Aucune valeur aberrante selon la règle de l'IQR : vous pouvez passer cette étape.", note)
    n = int(lignes.sum())
    methode = "clip"      # on remplace toujours (ramener aux bornes) plutôt que de supprimer des lignes
    raisons.insert(0, f"{n} ligne{'s' if n > 1 else ''} touchée{'s' if n > 1 else ''} ({_pct(n, len(df))} du train). "
                      "On ramène chaque valeur extrême à la borne la plus proche au lieu de supprimer la ligne : "
                      "la ligne reste, avec toutes ses autres valeurs, et seule la valeur extrême est réduite.")
    if note:
        raisons.append(note)
    raisons.append("Les arbres (C4.5, CART) sont peu sensibles aux valeurs aberrantes ; KNN et Naïve Bayes "
                   "(gaussien) le sont beaucoup plus.")
    return {"titre": ("Ramener aux bornes" if methode == "clip" else "Supprimer") +
                     f" les valeurs aberrantes de {len(cols)} colonne{'s' if len(cols) > 1 else ''}",
            "methode": methode, "colonnes": cols, "raisons": raisons, "passer": False}


def _normalisation(df, cible, deja):
    cols = [c for c in _numeriques(df, cible) if c not in deja and df[c].nunique() > 2]
    if not cols:
        return _rien("Aucune colonne numérique à mettre à l'échelle : vous pouvez passer cette étape.")
    etendues = {c: float(df[c].max() - df[c].min()) for c in cols}
    grande, petite = max(etendues, key=etendues.get), min(etendues, key=etendues.get)
    raisons = []
    if etendues[petite] > 0 and etendues[grande] / etendues[petite] > 10:
        raisons.append(f"Les échelles sont très différentes : {grande} varie sur {_n(etendues[grande])}, "
                       f"{petite} sur {_n(etendues[petite])}. Sans normalisation, KNN ne regarderait presque que "
                       f"{grande} dans le calcul des distances.")
    # Le meilleur choix dépend des données :
    #  - valeurs extrêmes restantes -> Z-score (avec Min-Max, un seul extrême écrase toutes les autres valeurs près de 0) ;
    #  - distributions en cloche (symétriques) -> Z-score (il mesure l'écart à la moyenne en écarts-types) ;
    #  - sinon (asymétriques, discrètes, bornées) -> Min-Max (entre 0 et 1, garde la forme, pas de valeurs négatives).
    continues = [c for c in cols if df[c].nunique() >= MIN_VALEURS_CONTINUES]
    extremes = [c for c in continues if _a_des_extremes(df[c].astype(float))]
    asym = {c: float(df[c].astype(float).skew()) for c in continues}
    cloche = [c for c in continues if abs(asym[c]) < SEUIL_CLOCHE]
    pas_cloche = [c for c in continues if c not in cloche]
    detail = lambda liste: ", ".join(f"{c} ({asym[c]:.1f})" for c in liste[:5]) + (" …" if len(liste) > 5 else "")
    if extremes:
        methode = "zscore"
        raisons.append(f"Z-score conseillé : il reste des valeurs extrêmes ({', '.join(extremes[:4])}). Avec Min-Max, "
                       "la plus grande valeur devient 1 et toutes les autres sont écrasées près de 0 ; le Z-score "
                       "(moyenne 0, écart-type 1) les supporte mieux.")
    elif continues and len(cloche) > len(continues) / 2:
        methode = "zscore"
        raisons.append(f"Z-score conseillé : la plupart des colonnes ont une distribution en cloche, presque "
                       f"symétrique (skewness proche de 0 : {detail(cloche)}). Le Z-score est fait pour ça : chaque "
                       "valeur devient « combien d'écarts-types au-dessus ou au-dessous de la moyenne ».")
    else:
        methode = "minmax"
        raisons.append("Min-Max conseillé : pas de valeurs extrêmes"
                       + (f", et la plupart des distributions ne sont pas en cloche ({detail(pas_cloche)})" if pas_cloche else "")
                       + ". Min-Max met tout entre 0 et 1 en gardant la forme des données : 0 = le minimum, "
                         "1 = le maximum du train, pas de valeurs négatives.")
    if methode == "zscore":
        raisons.append("Le Z-score donne des valeurs négatives : c'est normal, une valeur négative est simplement "
                       "sous la moyenne. Le signe ne fausse rien, et les arbres affichent leurs seuils en "
                       "valeurs réelles. Choisissez Min-Max si vous voulez éviter les négatifs.")
    else:
        raisons.append("Le Z-score conviendrait mieux à des distributions en cloche ou s'il restait des valeurs "
                       "extrêmes ; ici il donnerait des valeurs négatives sans rien apporter.")
    exclues = [c for c in _numeriques(df, cible) if c not in deja and c not in cols]
    if exclues:
        raisons.append(f"{', '.join(exclues)} : seulement 2 valeurs (0/1), pas besoin de les normaliser.")
    raisons.append("La normalisation sert surtout à KNN (distances) ; elle ne change rien pour les arbres. "
                   "Elle est apprise sur le train puis appliquée au test.")
    return {"titre": f"{'Z-score' if methode == 'zscore' else 'Min-Max'} sur {len(cols)} colonne{'s' if len(cols) > 1 else ''}",
            "methode": methode, "colonnes": cols, "raisons": raisons, "passer": False}


def _encodage(df, cible, deja):
    cols = [c for c in _categorielles(df, cible) if c not in deja]
    if not cols:
        return _rien("Toutes les colonnes sont déjà numériques : vous pouvez passer cette étape.")
    binaires = [c for c in cols if df[c].nunique() <= 2]
    beaucoup = [c for c in cols if df[c].nunique() > MAX_ONEHOT]
    autres = [c for c in cols if c not in binaires and c not in beaucoup]
    raisons = []
    if binaires or beaucoup:
        methode, choisies = "label", binaires + beaucoup
        if binaires:
            ex = "/".join(str(v) for v in sorted(df[binaires[0]].dropna().astype(str).unique()))
            raisons.append(f"{', '.join(binaires)} : 2 valeurs (ex. {binaires[0]} : {ex}), le Label Encoding (0/1) "
                           "suffit et n'ajoute aucune colonne.")
        if beaucoup:
            raisons.append(f"{', '.join(beaucoup)} : plus de {MAX_ONEHOT} catégories, le One-Hot créerait trop "
                           "de colonnes : Label Encoding.")
        if autres:
            raisons.append(f"Ensuite, appliquez One-Hot sur {', '.join(autres)} (une nouvelle suggestion "
                           "s'affichera après « Appliquer »).")
    else:
        methode, choisies = "onehot", autres
        for c in autres:
            raisons.append(f"{c} : {df[c].nunique()} catégories sans ordre entre elles. Le One-Hot crée une colonne "
                           "0/1 par catégorie ; le Label Encoding (0, 1, 2…) inventerait un ordre qui n'existe pas, "
                           "ce qui gêne KNN.")
    return {"titre": f"{'Label Encoding' if methode == 'label' else 'One-Hot'} sur {len(choisies)} "
                     f"colonne{'s' if len(choisies) > 1 else ''}",
            "methode": methode, "colonnes": choisies, "raisons": raisons, "passer": False}


# ---------------------------------------------------------------- classe cible numérique

def cible_a_discretiser(df, cible):
    """Vrai si la cible est numérique avec beaucoup de valeurs différentes (ex. un prix) : ce n'est pas une classe."""
    from utils.pretraitement import en_nombres
    if cible not in df.columns:
        return False
    x = en_nombres(df[cible])
    return x.notna().mean() >= 0.9 and x.nunique() > 20


def discretisation(df, cible):
    """Suggestion pour discrétiser une cible numérique : méthode et nombre de classes, avec le pourquoi."""
    from utils.pretraitement import discretiser_cible, en_nombres, lisible
    x = en_nombres(df[cible]).dropna()
    n = len(x)
    nb = 3 if n >= 150 else 2
    _, effectif = discretiser_cible(df[cible], "effectif", nb)
    _, largeur = discretiser_cible(df[cible], "largeur", nb)
    eff_l = [c["effectif"] for c in largeur["classes"]]
    eff_e = [c["effectif"] for c in effectif["classes"]]
    asym = float(x.skew())
    raisons = [f"{cible} a {x.nunique()} valeurs différentes : un classifieur ne peut pas apprendre autant de "
               "classes. On regroupe les valeurs en quelques intervalles."]
    # On conseille toujours « même effectif » : classes équilibrées, donc une accuracy honnête
    # (le hasard ne fait que 1 / nb). Avec « même largeur », une grande classe peut gonfler l'accuracy.
    methode = "effectif"
    majorite = max(eff_l) / sum(eff_l)
    raisons.append(f"Même effectif (quantiles) conseillé : {' / '.join(map(str, eff_e))} lignes par classe. "
                   f"Les classes sont équilibrées, donc deviner au hasard ne donne que {100 // nb} % : "
                   "l'accuracy mesure vraiment ce que le modèle a appris.")
    if min(eff_l) < 0.5 * n / nb or abs(asym) > SEUIL_ASYMETRIE:   # une classe « même largeur » presque vide
        raisons.append(f"Avec la même largeur, les classes auraient {' / '.join(map(str, eff_l))} lignes"
                       + (f" (distribution asymétrique, skewness {asym:.1f} : quelques valeurs très grandes "
                          "étirent le dernier intervalle)" if abs(asym) > SEUIL_ASYMETRIE else "")
                       + f". Un modèle qui répond toujours la plus grande classe aurait déjà {100 * majorite:.0f} % "
                         "d'accuracy sans rien apprendre, et la petite classe serait mal apprise.")
    else:
        raisons.append(f"La même largeur est aussi possible ici : distribution assez symétrique (skewness "
                       f"{asym:.1f}), classes de {' / '.join(map(str, eff_l))} lignes, intervalles plus faciles "
                       f"à lire. Mais comparez à {100 * majorite:.0f} %, l'accuracy d'un modèle qui répond toujours la plus "
                       "grande classe.")
    raisons.append(f"{nb} classes : " + ("assez de lignes pour bas / moyen / élevé." if nb == 3 else
                                        "peu de lignes, on coupe en deux à la médiane.")
                   + f" Avec 2 classes, la coupure est la médiane ({lisible(x.median())}) : plus facile à prédire, "
                     "mais moins précis.")
    return {"titre": f"Discrétiser {cible} en {nb} classes de même {'effectif' if methode == 'effectif' else 'largeur'}",
            "methode": methode, "nb_classes": nb, "raisons": raisons}


SUGGESTIONS = {"types": _types, "colonnes": _colonnes, "doublons": _doublons, "categories": _categories,
               "manquantes": _manquantes, "doublons_apres": _doublons_apres, "outliers": _outliers,
               "normalisation": _normalisation, "encodage": _encodage}


def suggerer(etape, df, cible, deja=(), cible_brute=None):
    """Suggestion pour l'étape `etape` (id de ETAPES), calculée sur df (le train après le découpage).
    deja : colonnes déjà traitées à cette étape (elles ne sont plus proposées).
    cible_brute : les valeurs numériques de la cible avant la discrétisation (pour repérer les fuites)."""
    fonction = SUGGESTIONS.get(etape)
    if fonction is None or df is None or df.empty:
        return None
    if etape == "colonnes":
        return _colonnes(df, cible, set(deja), cible_brute)
    return fonction(df, cible, set(deja))
