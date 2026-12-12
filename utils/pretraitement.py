"""Prétraitement et découpage train/test, dans l'ordre donné par la prof.

L'ORDRE de la liste ETAPES est l'ordre imposé dans l'interface. Il y a deux phases :

1. "simple" : traitement simple, SANS FUITE (on peut le faire sur tout le dataset, car il
   n'apprend rien des données) : types, attributs non significatifs, doublons, catégories.
   Signature : fonction(df, methode=None, colonnes=(), **options) -> (nouveau_df, message)

2. Découpage train / test : decouper().

3. "apres" : traitements qui APPRENNENT quelque chose (moyenne, médiane, bornes IQR, min/max,
   catégories de l'encodeur...). Pour éviter la fuite de données, on apprend sur le TRAIN
   seulement, puis on applique la même chose au TEST.
   Signature : fonction(X_train, X_test, methode=None, colonnes=(), **options)
               -> (X_train, X_test, appliquer, message)
   "appliquer" est une fonction appliquer(df) -> df qui refait la même transformation
   (avec ce qui a été appris sur le train) : elle sert pour la page Prédiction.
   Si on supprime des lignes du train, garder l'index pandas : app.py réaligne y_train.

Partie A : DACHE Yassine Abderrezak, corriger_types, supprimer_colonnes, supprimer_doublons, uniformiser_categories,
                     traiter_manquantes, supprimer_doublons_apres.
Partie B : AICHOUNE Akram, decouper, traiter_outliers, normaliser, encoder.

Le message s'affiche dans l'historique, par exemple : "3 doublons supprimés".
"selection" dit à l'interface quelles colonnes cocher automatiquement pour chaque méthode :
"types" limite les colonnes possibles, "cocher" coche celles qui ont un problème
("manquantes", "casse" = catégories écrites de deux façons, "num_texte" = nombres stockés en texte).
"""

import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from utils.chargement import texte_en_nombre

ETAPES = [
    # ---------------------------------------------------- 1. Traitement simple (sans fuite)
    {"id": "types", "phase": "simple", "titre": "Corriger les types", "responsable": "DACHE Yassine Abderrezak",
     "fonction": "corriger_types", "colonnes": "categorielles", "compteur": "num_texte", "badge": "nombres en texte",
     "seulement": "num_texte",   # on ne propose que les colonnes concernées (convertir du vrai texte le viderait)
     "methodes": [["numerique", "Convertir en nombre"]],
     "selection": {"numerique": {"cocher": "num_texte"}},
     "aide": "Les colonnes qui contiennent des nombres enregistrés comme du texte sont cochées."},
    {"id": "colonnes", "phase": "simple", "titre": "Supprimer les attributs non significatifs",
     "responsable": "DACHE Yassine Abderrezak", "fonction": "supprimer_colonnes", "methodes": None, "colonnes": "toutes",
     "aide": "Attributs numériques ou catégoriels inutiles : index enregistré par erreur, identifiant, "
             "colonne redondante…"},
    {"id": "doublons", "phase": "simple", "titre": "Supprimer les doublons",
     "responsable": "DACHE Yassine Abderrezak", "fonction": "supprimer_doublons", "methodes": None, "colonnes": None,
     "aide": "Supprime les lignes identiques et garde la première."},
    {"id": "categories", "phase": "simple", "titre": "Standardiser les valeurs catégorielles",
     "responsable": "DACHE Yassine Abderrezak", "fonction": "uniformiser_categories", "colonnes": "categorielles",
     "avec_cible": True, "compteur": "casse",
     "methodes": [["minuscules", "Tout en minuscules"],
                  ["capitale", "Majuscule au début"]],
     "selection": {"minuscules": {"cocher": "casse"}, "capitale": {"cocher": "casse"}},
     "aide": "Regarde la distribution des valeurs uniques et fusionne celles écrites différemment "
             "(majuscules, espaces). La classe cible est comprise."},

    # ---------------------------------------------------- 3. Après le découpage (appris sur le train)
    {"id": "manquantes", "phase": "apres", "titre": "Valeurs manquantes", "responsable": "DACHE Yassine Abderrezak",
     "fonction": "traiter_manquantes", "colonnes": "toutes", "compteur": "manquantes",
     # deux choix seulement : remplacer (conseillé) ou supprimer. « auto » prend la médiane pour un nombre
     # (elle résiste aux valeurs extrêmes, la moyenne non) et le mode pour une catégorie.
     "methodes": [["auto", "Remplacer : médiane pour les nombres, mode pour les catégories"],
                  ["supprimer", "Supprimer les lignes qui ont un vide"]],
     "selection": {"auto": {"cocher": "manquantes"},
                   "supprimer": {"cocher": "manquantes"}},
     "aide": "La médiane et le mode sont calculés sur le train, puis appliqués au test."},
    {"id": "doublons_apres", "phase": "apres", "titre": "Supprimer les doublons après le remplacement",
     "responsable": "DACHE Yassine Abderrezak", "fonction": "supprimer_doublons_apres", "methodes": None, "colonnes": None,
     "aide": "Après le remplacement par la médiane et le mode, des lignes peuvent devenir identiques : "
             "on les cherche à nouveau dans le train (attributs + classe) et on les supprime."},
    {"id": "outliers", "phase": "apres", "titre": "Valeurs aberrantes (IQR)", "responsable": "AICHOUNE Akram",
     "fonction": "traiter_outliers", "colonnes": "numeriques",
     "methodes": [["clip", "Ramener aux bornes"], ["supprimer", "Supprimer les lignes (train)"]],
     "aide": "Bornes Q1 − 1,5 × IQR et Q3 + 1,5 × IQR, calculées sur le train. Une colonne avec IQR = 0 est ignorée."},
    {"id": "normalisation", "phase": "apres", "titre": "Normalisation", "responsable": "AICHOUNE Akram",
     "fonction": "normaliser", "colonnes": "numeriques",
     "methodes": [["minmax", "Min-Max (entre 0 et 1, pas de valeurs négatives)"],
                  ["zscore", "Z-score (moyenne 0, écart-type 1 : donne des valeurs négatives)"]],
     "aide": "Min, max, moyenne et écart-type du train. Indispensable pour KNN, inutile pour les arbres."},
    {"id": "encodage", "phase": "apres", "titre": "Encodage", "responsable": "AICHOUNE Akram",
     "fonction": "encoder", "colonnes": "categorielles",
     "methodes": [["label", "Label Encoding"], ["onehot", "One-Hot Encoding"]],
     "aide": "Les catégories sont apprises sur le train. Une catégorie inconnue dans le test reçoit un code à part."},
]


# ---------------------------------------------------------------- exemples tirés du dataset

def exemples_methodes(df, cible=None):
    """Les exemples affichés à côté des méthodes, pris dans le dataset importé (jamais un exemple fixe).
    Renvoie {"types": {"numerique": '"7420" → 7420'}, "categories": {"minuscules": ..., "capitale": ...}} ;
    une méthode sans exemple possible dans ce dataset n'a pas de clé."""
    exemples = {"types": {}, "categories": {}}
    texte = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]

    for c in texte:          # un nombre écrit comme du texte
        brut = df[c].dropna().astype(str).str.strip()
        nombres = texte_en_nombre(brut)
        if len(brut) and nombres.notna().mean() >= 0.9:
            # l'exemple le plus parlant : une valeur qui a besoin d'être nettoyée ("7420", 3+, 2,5) plutôt que 0
            lisibles = brut[nombres.notna()]
            parlants = lisibles[~lisibles.str.fullmatch(r"-?\d+(\.\d+)?")]
            v = (parlants if len(parlants) else lisibles).iloc[0]
            n = float(nombres[v == brut].iloc[0]) if (v == brut).any() else float(nombres.dropna().iloc[0])
            v = v if v.startswith(('"', "'")) or not re.fullmatch(r"-?\d+(\.\d+)?", v) else f'"{v}"'
            exemples["types"]["numerique"] = f"ex. {c} : {v} → {int(n) if n.is_integer() else n}"
            break

    doublees, autres = [], []      # valeurs catégorielles : d'abord celles écrites de deux façons (le vrai problème)
    for c in texte:
        s = df[c].dropna().astype(str)
        if s.empty or texte_en_nombre(s).notna().mean() >= 0.9:
            continue
        for formes in s.groupby(s.str.strip().str.lower()).agg(lambda x: list(dict.fromkeys(x))):
            (doublees if len(formes) > 1 else autres).extend(formes)
    valeurs = doublees + autres
    maj = next((v for v in valeurs if v.strip() != v.strip().lower()), None)
    if maj:
        exemples["categories"]["minuscules"] = f"ex. {maj.strip()} → {maj.strip().lower()}"
    mini = next((v for v in valeurs if v.strip()[:1].islower()), None)
    if mini:
        exemples["categories"]["capitale"] = f"ex. {mini.strip()} → {mini.strip().capitalize()}"
    return exemples


# ---------------------------------------------------------------- outils

def _verifier(colonnes):
    if not colonnes:
        raise ValueError("Cochez au moins une colonne.")


def _pluriel(n, mot):
    return f"{n} {mot}{'s' if n > 1 else ''}"


def _numeriques(df, colonnes):
    """Erreur claire si une colonne cochée n'est pas numérique (ex. moyenne sur du texte)."""
    texte = [c for c in colonnes if not pd.api.types.is_numeric_dtype(df[c])]
    if texte:
        raise ValueError(f"Ces colonnes ne sont pas numériques : {', '.join(texte)}. "
                         "Corrigez d'abord leur type (étape 1) ou choisissez une autre méthode.")


# ---------------------------------------------------------------- 1. Traitement simple (sans fuite)

def corriger_types(df, methode=None, colonnes=(), **options):
    """Ex. "area" est du texte à cause des guillemets ("7420") -> on enlève les guillemets
    puis on convertit en nombre."""
    _verifier(colonnes)
    vides = 0
    for c in colonnes:
        avant = df[c].isna().sum()
        df[c] = texte_en_nombre(df[c])     # "7420" → 7420, 3+ → 3 ; ce qui n'est pas un nombre devient NaN
        vides += df[c].isna().sum() - avant
    message = f"{_pluriel(len(colonnes), 'colonne')} convertie{'s' if len(colonnes) > 1 else ''} en nombre ({', '.join(colonnes)})"
    if vides:
        message += f", {_pluriel(int(vides), 'valeur')} non numérique{'s' if vides > 1 else ''} devenue{'s' if vides > 1 else ''} vide{'s' if vides > 1 else ''}"
    return df, message


def supprimer_colonnes(df, methode=None, colonnes=(), **options):
    """Ex. "Unnamed: 0" est l'ancien index, "price_annuel" est redondant avec "price" -> on les supprime."""
    _verifier(colonnes)
    df = df.drop(columns=list(colonnes))
    return df, f"{_pluriel(len(colonnes), 'colonne')} supprimée{'s' if len(colonnes) > 1 else ''} ({', '.join(colonnes)})"


def supprimer_doublons(df, methode=None, colonnes=(), **options):
    """On supprime les lignes identiques (on garde la première)."""
    n = int(df.duplicated().sum())
    df = df.drop_duplicates()
    if n == 0:
        return df, "aucun doublon trouvé"
    return df, f"{_pluriel(n, 'doublon')} supprimé{'s' if n > 1 else ''}"


def uniformiser_categories(df, methode=None, colonnes=(), **options):
    """Ex. "FUrnished" et "furnished" sont la même valeur -> on écrit tout de la même façon.
    "minuscules" : tout en minuscules ; "capitale" : majuscule au début, le reste en minuscules.
    Peut aussi s'appliquer à la classe cible."""
    _verifier(colonnes)
    details = []
    for c in colonnes:
        avant = df[c].nunique()
        texte = df[c].astype(str).str.strip()
        texte = texte.str.capitalize() if methode == "capitale" else texte.str.lower()
        df[c] = texte.where(df[c].notna())   # les cases vides restent vides
        apres = df[c].nunique()
        if apres < avant:
            details.append(f"{c} : {avant} → {apres} catégories")
    if not details:
        return df, "aucune catégorie en double trouvée"
    return df, "valeurs standardisées (" + ", ".join(details) + ")"


# ---------------------------------------------------------------- Discrétisation de la classe cible
# Une cible numérique avec beaucoup de valeurs (ex. price) n'est pas une classe : on regroupe ses valeurs
# en quelques intervalles (ex. « 1. bas », « 2. moyen », « 3. élevé ») pour faire de la classification.

NOMS_CLASSES = {2: ["bas", "élevé"], 3: ["bas", "moyen", "élevé"], 4: ["très bas", "bas", "élevé", "très élevé"],
                5: ["très bas", "bas", "moyen", "élevé", "très élevé"]}


def en_nombres(serie):
    """La colonne en nombres (enlève les guillemets comme "7420"). Les valeurs illisibles deviennent NaN."""
    if pd.api.types.is_numeric_dtype(serie):
        return serie.astype(float)
    return texte_en_nombre(serie)


def lisible(x):
    """3430000.0 -> "3 430 000" ; 2.5 -> "2.5"."""
    x = float(x)
    if abs(x) >= 1000:
        return f"{x:,.0f}".replace(",", " ")
    return f"{x:.0f}" if x.is_integer() else f"{x:.3g}"


def coupures_cible(serie, methode="effectif", nb_classes=3):
    """Les seuils entre les classes, appris sur la colonne.
    "effectif" : même nombre de lignes par classe (quantiles ; 2 classes = coupure à la médiane) ;
    "largeur" : intervalles de même largeur entre le min et le max."""
    x = en_nombres(serie).dropna()
    if methode == "largeur":
        bords = np.linspace(x.min(), x.max(), nb_classes + 1)
    else:
        bords = x.quantile(np.linspace(0, 1, nb_classes + 1)).to_numpy()
    return list(np.unique(bords[1:-1]))     # une valeur très répétée peut fusionner deux seuils


def discretiser_cible(serie, methode="effectif", nb_classes=3, coupures=None):
    """Remplace chaque valeur par sa classe. Renvoie (nouvelle_serie, infos).
    coupures : seuils déjà appris (sinon on les apprend sur cette colonne).
    Une valeur égale à un seuil va dans la classe du dessous (x <= seuil)."""
    if nb_classes not in NOMS_CLASSES:
        raise ValueError("Choisissez entre 2 et 5 classes.")
    x = en_nombres(serie)
    if coupures is None:
        if x.notna().sum() < 2 * nb_classes:
            raise ValueError("Cette colonne n'a pas assez de valeurs numériques pour être discrétisée.")
        coupures = coupures_cible(serie, methode, nb_classes)
    n = len(coupures) + 1
    libelles = [f"{i + 1}. {nom}" for i, nom in enumerate(NOMS_CLASSES.get(n, [f"classe {i + 1}" for i in range(n)]))]
    codes = np.searchsorted(coupures, x.fillna(0).to_numpy(), side="left")
    nouvelle = pd.Series(np.array(libelles, dtype=object)[codes], index=serie.index).where(x.notna())

    classes = []
    for i, libelle in enumerate(libelles):
        if i == 0:
            intervalle = f"≤ {lisible(coupures[0])}" if coupures else "toutes"
        elif i == n - 1:
            intervalle = f"> {lisible(coupures[-1])}"
        else:
            intervalle = f"> {lisible(coupures[i - 1])} et ≤ {lisible(coupures[i])}"
        classes.append({"libelle": libelle, "intervalle": intervalle, "effectif": int((nouvelle == libelle).sum())})
    infos = {"methode": methode, "nb_classes": n, "coupures": [float(c) for c in coupures], "classes": classes}
    return nouvelle, infos


# ---------------------------------------------------------------- 2. Découpage

def decouper(df, cible, taille_test, graine):
    """Sépare X et y, puis train/test (stratify=y). Les lignes où la cible est vide sont retirées.

    Renvoie un dict : {"X_train", "X_test", "y_train", "y_test"} (DataFrame / Series pandas).
    """
    df = df.dropna(subset=[cible])        # on ne peut pas apprendre sur une ligne sans classe
    X = df.drop(columns=[cible])          # X = variables d'entree
    y = df[cible].astype(str)             # y = classe a predire

    if y.nunique() < 2:
        raise ValueError("La classe cible n'a qu'une seule classe : il n'y a rien à prédire.")
    # stratify=y : meme proportion de chaque classe dans le train et le test
    # (impossible si une classe n'a qu'une seule ligne)
    stratifier = y if y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=taille_test, random_state=graine, stratify=stratifier
    )
    return {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test}


# ---------------------------------------------------------------- 3. Après le découpage (appris sur le train)

def traiter_manquantes(X_train, X_test, methode=None, colonnes=(), **options):
    """Les valeurs de remplacement sont calculées sur le TRAIN, puis réutilisées pour le test.
    methode : "auto" (médiane si numérique, mode si catégoriel), "moyenne", "mediane", "mode" ou "supprimer".
    Renvoie (X_train, X_test, appliquer, message)."""
    _verifier(colonnes)
    colonnes = list(colonnes)

    if methode == "supprimer":
        avant_train, avant_test = len(X_train), len(X_test)
        X_train = X_train.dropna(subset=colonnes)
        X_test = X_test.dropna(subset=colonnes)
        n_train, n_test = avant_train - len(X_train), avant_test - len(X_test)
        return X_train, X_test, None, (f"{_pluriel(n_train, 'ligne')} supprimée{'s' if n_train > 1 else ''} dans le train, "
                                       f"{n_test} dans le test")

    if methode in ("moyenne", "mediane"):
        _numeriques(X_train, colonnes)

    valeurs = {}   # la valeur de remplacement de chaque colonne (apprise sur le train)
    for c in colonnes:
        numerique = pd.api.types.is_numeric_dtype(X_train[c])
        if methode == "moyenne":
            valeurs[c] = X_train[c].mean()
        elif methode == "mediane" or (methode == "auto" and numerique):
            valeurs[c] = X_train[c].median()           # robuste aux outliers
        else:
            valeurs[c] = X_train[c].mode()[0]          # valeur la plus frequente

    remplies = int(X_train[colonnes].isna().sum().sum() + X_test[colonnes].isna().sum().sum())

    def appliquer(df):
        return df.fillna({c: v for c, v in valeurs.items() if c in df.columns})

    # pour la page Prédiction : montrer par quelle valeur une case vide a été remplacée
    appliquer.remplacements = {c: (v, "moyenne" if methode == "moyenne" else
                                   "médiane" if (methode == "mediane" or (methode == "auto" and pd.api.types.is_numeric_dtype(X_train[c])))
                                   else "mode") for c, v in valeurs.items()}

    noms = {"auto": "la médiane ou le mode", "moyenne": "la moyenne", "mediane": "la médiane", "mode": "le mode"}
    message = (f"{_pluriel(remplies, 'valeur')} remplacée{'s' if remplies > 1 else ''} par "
               f"{noms.get(methode, 'la valeur du train')} du train")
    return appliquer(X_train), appliquer(X_test), appliquer, message


def supprimer_doublons_apres(X_train, X_test, methode=None, colonnes=(), y_train=None, **options):
    """On vérifie les doublons après le traitement des valeurs manquantes.
    Une ligne est un doublon si ses attributs ET sa classe sont identiques à une ligne déjà vue dans le train.
    Renvoie (X_train, X_test, appliquer, message) ; appliquer = None (rien à refaire pour une nouvelle ligne)."""
    lignes = X_train if y_train is None else X_train.assign(__classe__=y_train.values)
    doublons = lignes.duplicated()
    n = int(doublons.sum())
    if n == 0:
        return X_train, X_test, None, "aucun doublon dans le train après le remplacement"
    return X_train[~doublons.values], X_test, None, f"{_pluriel(n, 'doublon')} supprimé{'s' if n > 1 else ''} du train"


def traiter_outliers(X_train, X_test, methode=None, colonnes=(), **options):
    """Règle de l'IQR. Les bornes Q1 - 1,5 x IQR et Q3 + 1,5 x IQR sont calculées sur le TRAIN.
    "clip" : on ramène les valeurs aux bornes (train et test) ; "supprimer" : on retire les lignes du train.
    Renvoie (X_train, X_test, appliquer, message)."""
    _verifier(colonnes)
    colonnes = list(colonnes)
    _numeriques(X_train, colonnes)

    bornes, ignorees = {}, []
    for c in colonnes:
        Q1 = X_train[c].quantile(0.25)
        Q3 = X_train[c].quantile(0.75)
        IQR = Q3 - Q1
        if IQR == 0:            # ex. bedrooms : presque toutes les maisons ont 3 chambres -> la regle IQR
            ignorees.append(c)  # marquerait toutes les autres valeurs comme aberrantes : on n'y touche pas
            continue
        bornes[c] = (Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)
    colonnes = list(bornes)
    note = f" ({', '.join(ignorees)} ignorée{'s' if len(ignorees) > 1 else ''} : IQR = 0)" if ignorees else ""

    hors = pd.Series(False, index=X_train.index)
    for c in colonnes:
        bas, haut = bornes[c]
        hors = hors | (X_train[c] < bas) | (X_train[c] > haut)

    if methode == "supprimer":
        n = int(hors.sum())
        return X_train[~hors], X_test, None, f"{_pluriel(n, 'ligne')} avec des outliers supprimée{'s' if n > 1 else ''} du train{note}"

    n = int(sum(((X_train[c] < bornes[c][0]) | (X_train[c] > bornes[c][1])).sum() for c in colonnes))

    def appliquer(df):
        df = df.copy()
        for c in colonnes:
            if c in df.columns:
                df[c] = df[c].clip(bornes[c][0], bornes[c][1])
        return df

    return appliquer(X_train), appliquer(X_test), appliquer, f"{_pluriel(n, 'valeur')} ramenée{'s' if n > 1 else ''} aux bornes IQR{note}"


def normaliser(X_train, X_test, methode=None, colonnes=(), **options):
    """Le scaler apprend sur le TRAIN (min/max ou moyenne/écart-type) puis on l'applique au test.
    "minmax" : entre 0 et 1, jamais négatif (une valeur du test plus petite que le min du train devient 0,
               plus grande que le max devient 1) ; "zscore" : moyenne 0 et écart-type 1 (valeurs négatives possibles).
    Renvoie (X_train, X_test, appliquer, message)."""
    _verifier(colonnes)
    colonnes = list(colonnes)
    _numeriques(X_train, colonnes)

    scaler = MinMaxScaler(clip=True) if methode == "minmax" else StandardScaler()
    scaler.fit(X_train[colonnes])                     # apprend sur le train seulement

    def appliquer(df):
        df = df.copy()
        df[colonnes] = scaler.transform(df[colonnes])  # memes valeurs que le train
        return df

    # pour afficher les seuils des arbres en valeurs reelles : valeur reelle = valeur normalisee * a + b
    if methode == "minmax":      # x_norm = x * scale_ + min_
        a, b = 1 / scaler.scale_, -scaler.min_ / scaler.scale_
    else:                        # x_norm = (x - mean_) / scale_
        a, b = scaler.scale_, scaler.mean_
    appliquer.echelles = {c: (float(a[i]), float(b[i])) for i, c in enumerate(colonnes)}

    nom = "Min-Max" if methode == "minmax" else "Z-score"
    return appliquer(X_train), appliquer(X_test), appliquer, f"{nom} appliqué sur {_pluriel(len(colonnes), 'colonne')}"


def encoder(X_train, X_test, methode=None, colonnes=(), **options):
    """Les catégories sont apprises sur le TRAIN.
    "label" : chaque catégorie devient un nombre (0, 1, 2…), une catégorie inconnue du train devient -1 ;
    "onehot" : une colonne 0/1 par catégorie. Renvoie (X_train, X_test, appliquer, message)."""
    _verifier(colonnes)
    colonnes = list(colonnes)

    if methode == "onehot":
        modele = pd.get_dummies(X_train, columns=colonnes, dtype=int).columns   # colonnes apprises sur le train

        def appliquer(df):
            df = pd.get_dummies(df, columns=[c for c in colonnes if c in df.columns], dtype=int)
            return df.reindex(columns=modele, fill_value=0)   # meme colonnes que le train

        nouvelles = len(modele) - (X_train.shape[1] - len(colonnes))
        return (appliquer(X_train), appliquer(X_test), appliquer,
                f"One-Hot : {_pluriel(len(colonnes), 'colonne')} remplacée{'s' if len(colonnes) > 1 else ''} "
                f"par {nouvelles} colonnes 0/1")

    codes = {}
    for c in colonnes:
        categories = sorted(X_train[c].dropna().astype(str).unique())
        codes[c] = {v: i for i, v in enumerate(categories)}   # comme LabelEncoder : ordre alphabetique

    def appliquer(df):
        df = df.copy()
        for c in colonnes:
            if c in df.columns:
                df[c] = df[c].map(lambda v: codes[c].get(str(v), -1) if pd.notna(v) else np.nan)
        return df

    appliquer.libelles = {c: {i: v for v, i in codes[c].items()} for c in colonnes}   # pour réafficher le texte
    detail = "; ".join(f"{c} : {', '.join(f'{v}={i}' for v, i in list(codes[c].items())[:4])}"
                       f"{'…' if len(codes[c]) > 4 else ''}" for c in colonnes[:3])
    return appliquer(X_train), appliquer(X_test), appliquer, f"Label Encoding sur {_pluriel(len(colonnes), 'colonne')} ({detail})"
