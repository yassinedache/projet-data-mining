"""Serveur Flask : sert l'interface (dossier web/) et expose l'API JSON utilisée par web/js/app.js.

Lancer :  python app.py   puis ouvrir http://127.0.0.1:5000

Tant qu'une fonction de l'équipe lève NotImplementedError, l'API renvoie un résultat d'exemple
avec le champ "a_faire" : l'interface affiche alors un bandeau jaune qui dit quoi coder et où.
"""

import sys
from pathlib import Path

if sys.version_info < (3, 8):
    sys.exit("Python 3.8 ou plus récent est nécessaire (python --version pour vérifier).")
try:
    from flask import Flask, jsonify, request, send_from_directory
    import arff, numpy, openpyxl, pandas, sklearn  # noqa: F401  (vérifie que tout est installé)
except ImportError as e:
    sys.exit(f"Bibliothèque manquante : {e.name}. Dans le dossier du projet, lancez : pip install -r requirements.txt")

import pandas as pd

from modeles import MODELES
from utils import chargement, evaluation, exemples, prediction, pretraitement, suggestions

app = Flask(__name__, static_folder="web", static_url_path="")
app.json.ensure_ascii = False
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0   # toujours la dernière version de l'interface
EXEMPLES = Path(__file__).parent / "data" / "exemple"

ETAT = {
    "df_original": None,
    "df": None,              # le dataset après le traitement simple (avant le découpage)
    "nom": None,
    "cible": None,
    "avertissement": None,
    "historique": [],
    "traitees": {},
    "etape": 0,              # numéro de l'étape de prétraitement en cours (dans pretraitement.ETAPES)
    "transfos": [],          # fonctions df -> df à rejouer sur une nouvelle ligne (page Prédiction)
    "nb_transfos_simple": 0, # combien de ces fonctions viennent du traitement simple
    "split": None,           # {"X_train", "X_test", "y_train", "y_test"} après le découpage
    "decoupage": None,
    "a_faire_decoupage": None,
    "modeles": {},
    "resultats": {},
    "discretisation": None,  # si la cible numérique est regroupée en classes : seuils, classes, valeurs d'avant
}

NB_SIMPLE = sum(e["phase"] == "simple" for e in pretraitement.ETAPES)


def erreur(message, code=400):
    return jsonify({"erreur": message}), code


def split_reel():
    return isinstance(ETAT["split"], dict)


def donnees_affichees():
    """Avant le découpage : tout le dataset. Après : le train (c'est lui qu'on traite)."""
    if split_reel():
        s = ETAT["split"]
        return s["X_train"].assign(**{ETAT["cible"]: s["y_train"].values})
    return ETAT["df"]


def echelles_courantes():
    """Pour chaque colonne normalisée : (a, b) tels que valeur réelle = valeur normalisée * a + b."""
    echelles = {}
    for t in ETAT["transfos"]:
        echelles.update(getattr(t, "echelles", {}))
    return echelles


def libelles_courants():
    """Pour chaque colonne en Label Encoding : {code: texte d'origine}."""
    libelles = {}
    for t in ETAT["transfos"]:
        libelles.update(getattr(t, "libelles", {}))
    return libelles


def apercu_reel(df, echelles, libelles):
    """Les 10 premières lignes en valeurs réelles : colonnes normalisées remises à leur échelle, codes du Label
    Encoding remis en texte. Pour l'affichage seulement : le modèle, lui, apprend sur les valeurs transformées."""
    lignes = df.head(10).copy()
    for c, (a, b) in echelles.items():
        if c in lignes.columns:
            lignes[c] = lignes[c].astype(float) * a + b
    for c, codes in libelles.items():
        if c in lignes.columns:
            lignes[c] = lignes[c].map(lambda v: codes.get(int(v), "inconnue") if pd.notna(v) else None)
    return {"colonnes": list(lignes.columns),
            "lignes": [[chargement.propre(v) for v in ligne] for ligne in lignes.itertuples(index=False)]}


def resume():
    r = chargement.resume(donnees_affichees(), ETAT["nom"], ETAT["cible"])
    echelles = echelles_courantes() if split_reel() else {}
    libelles = libelles_courants() if split_reel() else {}
    r["normalisees"] = [c for c in echelles if c in r["apercu"]["colonnes"]]
    r["encodees"] = [c for c in libelles if c in r["apercu"]["colonnes"]]
    r["apercu_reel"] = (apercu_reel(donnees_affichees(), echelles, libelles)
                        if r["normalisees"] or r["encodees"] else None)
    r["vue"] = "train" if split_reel() else "tout"
    r["historique"] = ETAT["historique"]
    r["traitees"] = ETAT["traitees"]
    r["etape"] = ETAT["etape"]
    r["nb_etapes"] = len(pretraitement.ETAPES)
    r["nb_simple"] = NB_SIMPLE
    r["exemples"] = pretraitement.exemples_methodes(ETAT["df"], ETAT["cible"]) if ETAT["df"] is not None else {}
    r["decoupage"] = ETAT["decoupage"]
    r["avertissement"] = ETAT["avertissement"]
    r["suggestion"] = suggestion_courante()
    d = ETAT["discretisation"]
    r["discretisation"] = {k: v for k, v in d.items() if k != "brut"} if d else None
    r["suggestion_cible"] = None
    if not d and ETAT["df"] is not None:
        try:
            if suggestions.cible_a_discretiser(ETAT["df"], ETAT["cible"]):
                r["suggestion_cible"] = suggestions.discretisation(ETAT["df"], ETAT["cible"])
        except Exception:          # une suggestion ratée ne doit jamais bloquer la page
            app.logger.exception("suggestion de discrétisation impossible")
    return r


def annuler_discretisation():
    """Remet les valeurs numériques d'origine de la colonne discrétisée."""
    d = ETAT["discretisation"]
    if not d:
        return
    col = d["colonne"]
    ETAT["df_original"][col] = d["brut"]["original"]
    if col in ETAT["df"].columns:
        ETAT["df"][col] = d["brut"]["courant"].reindex(ETAT["df"].index)
    ETAT["discretisation"] = None


def suggestion_courante():
    """Suggestion (méthode, colonnes, explication) pour l'étape en cours ou pour le découpage."""
    try:
        if ETAT["etape"] == NB_SIMPLE and ETAT["split"] is None:
            return {"etape": "decoupage", **suggestions.decoupage(ETAT["df"], ETAT["cible"])}
        if ETAT["etape"] >= len(pretraitement.ETAPES):
            return None
        etape = pretraitement.ETAPES[ETAT["etape"]]["id"]
        d = ETAT["discretisation"]
        brute = d["brut"]["courant"] if d and d["colonne"] == ETAT["cible"] else None
        s = suggestions.suggerer(etape, donnees_affichees(), ETAT["cible"], ETAT["traitees"].get(etape, []), brute)
        return {"etape": etape, **s} if s else None
    except Exception:              # une suggestion ratée ne doit jamais bloquer le prétraitement
        app.logger.exception("suggestion impossible")
        return None


def oublier_modeles():
    ETAT.update(modeles={}, resultats={})


def oublier_entrainement():
    """Oublie le découpage, les traitements faits après lui et les modèles."""
    ETAT.update(split=None, decoupage=None, a_faire_decoupage=None)
    ETAT["transfos"] = ETAT["transfos"][:ETAT["nb_transfos_simple"]]
    oublier_modeles()


def classes_cible():
    if ETAT["df"] is None or ETAT["cible"] not in ETAT["df"].columns:
        return []
    return sorted(str(v) for v in ETAT["df"][ETAT["cible"]].dropna().unique())


@app.get("/")
def accueil():
    return app.send_static_file("index.html")


@app.get("/exemple/<nom>")
def fichier_exemple(nom):
    """Les fichiers d'exemple (boutons « Utiliser le dataset d'exemple »)."""
    return send_from_directory(EXEMPLES, nom)


@app.post("/api/upload")
def upload():
    fichier = request.files.get("fichier")
    if fichier is None or not fichier.filename:
        return erreur("Aucun fichier reçu.")
    try:
        df, avertissement = chargement.charger_fichier(fichier.filename, fichier.read())
    except Exception as e:
        return erreur(f"Impossible de lire le fichier : {e}")
    ETAT.update(df_original=df, df=df.copy(), nom=fichier.filename, cible=str(df.columns[-1]),
                avertissement=avertissement, historique=[], traitees={}, etape=0,
                transfos=[], nb_transfos_simple=0, discretisation=None)
    oublier_entrainement()
    return jsonify(resume())


@app.get("/api/donnees")
def donnees():
    if ETAT["df"] is None:
        return jsonify({"vide": True})
    return jsonify(resume())


@app.post("/api/cible")
def cible():
    nom = (request.get_json(silent=True) or {}).get("cible")
    if ETAT["df"] is None or nom not in ETAT["df"].columns:
        return erreur("Colonne cible inconnue.")
    if ETAT["split"] is not None:
        return erreur("Le découpage est déjà fait : réinitialisez le prétraitement pour changer de cible.")
    if ETAT["discretisation"] and ETAT["discretisation"]["colonne"] != nom:
        annuler_discretisation()          # l'ancienne cible redevient un attribut numérique normal
    ETAT["cible"] = nom
    oublier_entrainement()
    return jsonify(resume())


@app.post("/api/cible/discretiser")
def discretiser():
    """Regroupe une cible numérique (ex. price) en quelques classes : même effectif ou même largeur."""
    corps = request.get_json(silent=True) or {}
    if ETAT["df"] is None:
        return erreur("Importez d'abord un fichier.")
    if ETAT["split"] is not None:
        return erreur("Le découpage est déjà fait : réinitialisez le prétraitement pour changer la cible.")
    methode = corps.get("methode", "effectif")
    if methode not in ("effectif", "largeur"):
        return erreur("Méthode inconnue : choisissez « même effectif » ou « même largeur ».")
    try:
        nb = int(corps.get("nb_classes", 3))
    except (TypeError, ValueError):
        return erreur("Nombre de classes invalide.")
    annuler_discretisation()              # on repart toujours des valeurs d'origine
    col = ETAT["cible"]
    try:
        nouvelle, infos = pretraitement.discretiser_cible(ETAT["df"][col], methode, nb)
        originale, _ = pretraitement.discretiser_cible(ETAT["df_original"][col], methode, nb, infos["coupures"])
    except ValueError as e:
        return erreur(str(e))
    brut = {"original": ETAT["df_original"][col].copy(), "courant": ETAT["df"][col].copy()}
    ETAT["df_original"][col] = originale
    ETAT["df"][col] = nouvelle
    ETAT["discretisation"] = {"colonne": col, **infos, "brut": brut}
    oublier_entrainement()
    return jsonify(resume())


@app.get("/api/cible/apercu")
def apercu_discretisation():
    """Les classes qu'on obtiendrait (intervalles et nombre de lignes), sans rien modifier."""
    if ETAT["df"] is None or ETAT["cible"] not in ETAT["df"].columns:
        return erreur("Importez d'abord un fichier.")
    try:
        _, infos = pretraitement.discretiser_cible(ETAT["df"][ETAT["cible"]], request.args.get("methode", "effectif"),
                                                   int(request.args.get("nb_classes", 3)))
    except ValueError as e:
        return erreur(str(e))
    return jsonify(infos)


@app.post("/api/cible/annuler")
def annuler_cible():
    if ETAT["split"] is not None:
        return erreur("Le découpage est déjà fait : réinitialisez le prétraitement d'abord.")
    annuler_discretisation()
    oublier_entrainement()
    return jsonify(resume())


@app.get("/api/etapes")
def etapes():
    return jsonify([{k: v for k, v in e.items() if k != "fonction"} for e in pretraitement.ETAPES])


def rejouer(fonction, options):
    """Pour la page Prédiction : refait une étape du traitement simple sur une nouvelle ligne."""
    def appliquer(df):
        colonnes = [c for c in options["colonnes"] if c in df.columns]
        if options["colonnes"] and not colonnes:      # ex. seule la cible était cochée : rien à faire sur la ligne
            return df
        return fonction(df.copy(), methode=options["methode"], colonnes=colonnes, **options["autres"])[0]
    return appliquer


@app.post("/api/pretraitement")
def appliquer_etape():
    if ETAT["df"] is None:
        return erreur("Importez d'abord un fichier.")
    corps = request.get_json(silent=True) or {}
    numero = next((i for i, e in enumerate(pretraitement.ETAPES) if e["id"] == corps.get("etape")), None)
    if numero is None:
        return erreur("Étape inconnue.")
    if numero != ETAT["etape"]:
        return erreur("Faites les étapes du prétraitement dans l'ordre.")
    etape = pretraitement.ETAPES[numero]
    fonction = getattr(pretraitement, etape["fonction"])
    options = {"methode": corps.get("methode"), "colonnes": corps.get("colonnes") or [],
               "autres": corps.get("options") or {}}
    appliquer = None
    try:
        if etape["phase"] == "simple":
            df, message = fonction(ETAT["df"].copy(), methode=options["methode"], colonnes=options["colonnes"],
                                   **options["autres"])
        else:
            if ETAT["split"] is None:
                return erreur("Faites d'abord le découpage train / test.")
            if not split_reel():
                raise NotImplementedError(ETAT["a_faire_decoupage"])
            s = ETAT["split"]
            X_train, X_test, appliquer, message = fonction(
                s["X_train"].copy(), s["X_test"].copy(), methode=options["methode"],
                colonnes=options["colonnes"], y_train=s["y_train"], y_test=s["y_test"], **options["autres"])
    except NotImplementedError as e:
        return jsonify({**resume(), "a_faire": str(e)})
    except (ValueError, KeyError, TypeError) as e:
        return erreur(str(e))

    if etape["phase"] == "simple":
        ETAT["df"] = df
        if ETAT["cible"] not in df.columns:
            ETAT["cible"] = str(df.columns[-1])
        if etape["id"] != "doublons":
            ETAT["transfos"].append(rejouer(fonction, options))
        ETAT["nb_transfos_simple"] = len(ETAT["transfos"])
        oublier_entrainement()
    else:
        s = ETAT["split"]
        s["X_train"], s["X_test"] = X_train, X_test
        if len(s["y_train"]) != len(X_train):          # des lignes du train ont été supprimées
            s["y_train"] = s["y_train"].loc[X_train.index]
        if len(s["y_test"]) != len(X_test):            # des lignes du test ont été supprimées
            s["y_test"] = s["y_test"].loc[X_test.index]
        ETAT["decoupage"].update(train=len(X_train), test=len(X_test))
        if appliquer is not None:
            ETAT["transfos"].append(appliquer)
        oublier_modeles()
    ETAT["historique"].append(f"{etape['titre']} : {message}")
    deja = ETAT["traitees"].setdefault(etape["id"], [])
    deja.extend(c for c in options["colonnes"] if c not in deja)
    return jsonify({**resume(), "message": message})


@app.post("/api/pretraitement/suivant")
def etape_suivante():
    """Passe à l'étape suivante du prétraitement (après l'avoir faite, ou pour la sauter)."""
    if ETAT["df"] is None:
        return erreur("Importez d'abord un fichier.")
    if ETAT["etape"] >= NB_SIMPLE and ETAT["split"] is None:
        return erreur("Faites d'abord le découpage train / test.")
    ETAT["etape"] = min(ETAT["etape"] + 1, len(pretraitement.ETAPES))
    return jsonify(resume())


@app.post("/api/decoupage")
def decoupage():
    if ETAT["df"] is None:
        return erreur("Importez d'abord un fichier.")
    if ETAT["etape"] != NB_SIMPLE:
        return erreur("Le découpage se fait juste après le traitement simple.")
    corps = request.get_json(silent=True) or {}
    test = int(corps.get("test", 30))
    graine = int(corps.get("graine", 42))
    oublier_entrainement()
    try:
        split = pretraitement.decouper(ETAT["df"].copy(), ETAT["cible"], test / 100, graine)
    except NotImplementedError as e:
        ETAT.update(split="exemple", a_faire_decoupage=str(e),
                    decoupage={"exemple": True, "test_pct": test, "graine": graine})
        return jsonify({**resume(), "a_faire": str(e)})
    except (ValueError, KeyError) as e:
        return erreur(str(e))
    ETAT["split"] = split
    ETAT["decoupage"] = {"train": len(split["y_train"]), "test": len(split["y_test"]),
                         "test_pct": test, "graine": graine}
    return jsonify(resume())


@app.post("/api/reinitialiser")
def reinitialiser():
    if ETAT["df_original"] is None:
        return erreur("Importez d'abord un fichier.")
    colonnes = ETAT["df_original"].columns
    cible = ETAT["cible"] if ETAT["cible"] in colonnes else str(colonnes[-1])
    ETAT.update(df=ETAT["df_original"].copy(), historique=[], traitees={}, etape=0, cible=cible,
                transfos=[], nb_transfos_simple=0)
    oublier_entrainement()
    return jsonify(resume())


@app.get("/api/modeles")
def liste_modeles():
    return jsonify([{"id": i, "nom": m.NOM, "description": m.DESCRIPTION,
                     "responsable": m.RESPONSABLE, "parametres": m.PARAMETRES}
                    for i, m in MODELES.items()])


def lire_parametres(module, recus):
    params = {}
    for p in module.PARAMETRES:
        valeur = recus.get(p["nom"], p["defaut"])
        if p["type"] == "entier":
            valeur = int(valeur)
        elif p["type"] == "reel":
            valeur = float(valeur)
        params[p["nom"]] = valeur
    return params


@app.post("/api/entrainer")
def entrainer():
    corps = request.get_json(silent=True) or {}
    identifiant = corps.get("modele")
    module = MODELES.get(identifiant)
    if module is None:
        return erreur("Modèle inconnu.")
    if ETAT["split"] is None:
        return erreur("Faites d'abord le découpage train/test dans la page Prétraitement.")
    params = lire_parametres(module, corps.get("params") or {})
    modele = None
    try:
        if ETAT["split"] == "exemple":
            raise NotImplementedError(ETAT["a_faire_decoupage"])
        s = ETAT["split"]
        modele = module.entrainer(s["X_train"], s["y_train"], **params)
        ETAT["modeles"][identifiant] = modele
        resultat = evaluation.evaluer(modele, s["X_train"], s["y_train"], s["X_test"], s["y_test"])
    except NotImplementedError as e:
        resultat = exemples.resultat(identifiant, classes_cible())
        resultat["exemple"] = True
        resultat["a_faire"] = str(e)
    except ValueError as e:
        texte = str(e)
        if "convert string to float" in texte or "could not convert" in texte:
            return erreur("Le modèle a besoin de nombres : faites l'étape « Encodage » des attributs catégoriels "
                          "dans le Prétraitement.")
        if "NaN" in texte:
            return erreur("Il reste des valeurs manquantes : faites l'étape « Valeurs manquantes » dans le Prétraitement.")
        return erreur(f"Entraînement impossible : {texte}")
    # Les détails (courbe, image de l'arbre…) viennent du vrai modèle, même si l'évaluation n'est pas encore codée.
    if modele is not None:
        try:
            # "echelles" : pour chaque colonne normalisée, valeur réelle = valeur normalisée * a + b
            # (les arbres affichent leurs seuils en valeurs réelles)
            echelles = echelles_courantes()
            resultat["details"] = module.details(modele, {**ETAT["split"], "echelles": echelles})
        except NotImplementedError:
            resultat["details"] = None
        except Exception as e:      # un bug dans details() ne doit pas empêcher d'entraîner le modèle
            app.logger.exception("details() de %s a échoué", identifiant)
            resultat["details"] = None
            resultat["erreur_details"] = f"details() a échoué : {type(e).__name__} : {e}"
    resultat.update(modele=identifiant, nom=module.NOM, params=params)
    ETAT["resultats"][identifiant] = resultat
    return jsonify(resultat)


@app.get("/api/resultats")
def resultats():
    return jsonify(list(ETAT["resultats"].values()))


def valeurs_de_secours():
    """Pour chaque attribut : (valeur, "médiane" | "moyenne" | "mode") qui remplace une case vide d'une ligne à prédire.
    Comme au prétraitement : médiane (nombres) ou mode (catégories) calculés sur le TRAIN. Si l'étape des valeurs
    manquantes a appris une autre valeur pour une colonne (ex. la moyenne), on reprend celle-là.
    Sans ça, une case vide dans une colonne qui n'avait aucun vide dans le train ferait planter KNN et Naïve Bayes."""
    df = ETAT["df"]
    train = df.loc[df.index.intersection(ETAT["split"]["X_train"].index)] if split_reel() else df
    secours = {}
    for c in train.columns:
        s = train[c].dropna()
        if c == ETAT["cible"] or s.empty:
            continue
        secours[c] = (float(s.median()), "médiane") if pd.api.types.is_numeric_dtype(s) else (str(s.mode().iloc[0]), "mode")
    for t in ETAT["transfos"]:
        for c, (v, comment) in getattr(t, "remplacements", {}).items():
            secours[c] = (chargement.brut(v), comment)
    return secours


def remplir_vides(valeurs, secours):
    """Remplit les cases vides d'une ligne à prédire. Renvoie {colonne: comment} pour les cases remplies."""
    remplies = {}
    for c, v in list(valeurs.items()):
        vide = v is None or (isinstance(v, str) and not v.strip())
        if vide and c in secours:
            valeurs[c], remplies[c] = secours[c]
    return remplies


def champs_prediction():
    """Les colonnes à saisir pour prédire : celles du dataset après le traitement simple, sans la cible."""
    return chargement.champs_formulaire(ETAT["df"], ETAT["cible"])


@app.get("/api/formulaire")
def formulaire():
    if ETAT["df_original"] is None:
        return jsonify({"champs": [], "modeles": []})
    champs = champs_prediction()
    modeles = [{"id": r["modele"], "nom": r["nom"], "exemple": bool(r.get("exemple"))}
               for r in ETAT["resultats"].values()]
    return jsonify({"champs": champs, "modeles": modeles, "fichier_exemple": fichier_exemple_compatible(champs)})


def fichier_exemple_compatible(champs):
    """Un fichier de data/exemple/ qui contient toutes les colonnes à prédire (None s'il n'y en a pas) :
    le bouton « fichier d'exemple » de la page Prédiction ne propose jamais un fichier d'un autre dataset."""
    attendues = {c["nom"] for c in champs}
    # d'abord les fichiers « …a_predire » sans la cible (de vraies lignes jamais vues à l'entraînement)
    fichiers = sorted(EXEMPLES.glob("*.csv"), key=lambda p: ("a_predire" not in p.stem, "avec_cible" in p.stem, p.name))
    for chemin in fichiers:
        try:
            colonnes = set(pd.read_csv(chemin, nrows=0, sep=None, engine="python").columns)
        except Exception:
            continue
        if attendues and attendues <= colonnes:
            return chemin.name
    return None


def verifier_sortie(sortie):
    """Vérifie que predire() renvoie bien {"classe": ..., "probas": {...}} : message clair sinon."""
    if not isinstance(sortie, dict) or "classe" not in sortie:
        raise TypeError("predire() doit renvoyer un dict {\"classe\": ..., \"probas\": {...}}, "
                        f"elle a renvoyé : {type(sortie).__name__} {str(sortie)[:120]}")
    probas = sortie.get("probas")
    if probas is not None and not isinstance(probas, dict):
        raise TypeError(f"\"probas\" doit être un dict {{classe: probabilité}}, reçu : {type(probas).__name__}")
    return {"classe": str(sortie["classe"]),
            "probas": {str(c): float(p) for c, p in (probas or {}).items()}}


def erreur_prediction(e, ligne=None):
    """Une erreur dans predire() : le détail complet est dans le terminal, le résumé dans la page."""
    app.logger.exception("predire() a échoué")
    ou = f" (ligne {ligne} du fichier)" if ligne is not None else ""
    return erreur(f"predire() a échoué{ou} : {type(e).__name__} : {str(e).rstrip('.')}. Le détail complet est dans le terminal.")


@app.post("/api/predire")
def predire():
    corps = request.get_json(silent=True) or {}
    identifiant = corps.get("modele")
    resultat = ETAT["resultats"].get(identifiant)
    if resultat is None:
        return erreur("Entraînez d'abord ce modèle dans la page Classification.")
    if identifiant not in ETAT["modeles"]:
        return erreur(f"Le modèle {resultat['nom']} n'est pas encore codé : impossible de prédire avec lui.")
    valeurs = corps.get("valeurs") or {}
    remplies = remplir_vides(valeurs, valeurs_de_secours()) if isinstance(valeurs, dict) else {}
    try:
        sortie = verifier_sortie(prediction.predire(ETAT["modeles"][identifiant], ETAT["transfos"], valeurs))
    except NotImplementedError as e:
        return jsonify({"a_faire": str(e), "modele": resultat["nom"]})
    except Exception as e:
        return erreur_prediction(e)
    sortie["modele"] = resultat["nom"]
    sortie["remplies"] = [{"colonne": c, "valeur": chargement.propre(valeurs[c]), "comment": comment}
                          for c, comment in remplies.items()]
    return jsonify(sortie)


@app.post("/api/predire-fichier")
def predire_fichier():
    """Prédit toutes les lignes d'un fichier importé dans la page Prédiction (en appelant predire() ligne par ligne)."""
    identifiant = request.form.get("modele")
    resultat = ETAT["resultats"].get(identifiant)
    if resultat is None:
        return erreur("Entraînez d'abord ce modèle dans la page Classification.")
    if identifiant not in ETAT["modeles"]:
        return erreur(f"Le modèle {resultat['nom']} n'est pas encore codé : impossible de prédire avec lui.")
    fichier = request.files.get("fichier")
    if fichier is None or not fichier.filename:
        return erreur("Aucun fichier reçu.")
    try:
        df, _ = chargement.charger_fichier(fichier.filename, fichier.read())
    except Exception as e:
        return erreur(f"Impossible de lire le fichier : {e}")
    attendues = [c["nom"] for c in champs_prediction()]
    manquantes = [c for c in attendues if c not in df.columns]
    if manquantes:
        return erreur("Colonnes manquantes dans le fichier : " + ", ".join(manquantes))
    if len(df) > 5000:
        return erreur("Le fichier a trop de lignes (5 000 au maximum).")
    lignes = [{c: chargement.brut(v) for c, v in zip(attendues, ligne)} for ligne in df[attendues].itertuples(index=False)]
    secours = valeurs_de_secours()
    remplies = []
    for v in lignes:      # cases vides remplies comme au prétraitement, et marquées pour l'affichage
        faites = remplir_vides(v, secours)
        remplies.append([faites.get(c) for c in attendues])
    modele, sorties = ETAT["modeles"][identifiant], []
    for numero, v in enumerate(lignes, start=1):
        try:
            sorties.append(verifier_sortie(prediction.predire(modele, ETAT["transfos"], v)))
        except NotImplementedError as e:
            return jsonify({"a_faire": str(e), "modele": resultat["nom"], "fichier": fichier.filename})
        except Exception as e:
            return erreur_prediction(e, numero)
    reponse = {
        "modele": resultat["nom"],
        "fichier": fichier.filename,
        "n": len(lignes),
        "colonnes": attendues,
        "lignes": [[chargement.propre(v[c]) for c in attendues] for v in lignes],
        "remplies": remplies,
        "predictions": [{"classe": s["classe"],
                         "proba": round(max(s["probas"].values()), 4) if s["probas"] else None} for s in sorties],
    }
    if ETAT["cible"] in df.columns:
        vraies = df[ETAT["cible"]]
        d = ETAT["discretisation"]
        if d and d["colonne"] == ETAT["cible"]:
            # cible discrétisée : le fichier contient les valeurs brutes (ex. un prix) -> mêmes seuils que le dataset
            vraies, _ = pretraitement.discretiser_cible(vraies, d["methode"], d["nb_classes"], d["coupures"])
        # comparaison sans tenir compte des majuscules/espaces (ex. « FUrnished » dans le fichier brut)
        vraies = vraies.astype(str).str.strip().str.lower().tolist()
        bonnes = sum(p["classe"].strip().lower() == v for p, v in zip(reponse["predictions"], vraies))
        reponse["verite"] = {"colonne": ETAT["cible"], "bonnes": bonnes, "total": len(vraies)}
    return jsonify(reponse)


if __name__ == "__main__":
    import os
    import threading
    import webbrowser

    # ouvre le navigateur une seule fois (le mode debug relance le script quand un fichier change)
    if os.environ.get("WERKZEUG_RUN_MAIN") != "true" and not os.environ.get("PAS_DE_NAVIGATEUR"):
        threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    app.run(debug=True)
