"""Serveur Flask : sert l'interface (dossier web/) et expose l'API JSON utilisée par web/js/app.js.

Lancer :  python app.py   puis ouvrir http://127.0.0.1:5000

Tant qu'une fonction de l'équipe lève NotImplementedError, l'API renvoie un résultat d'exemple
avec le champ "a_faire" : l'interface affiche alors un bandeau jaune qui dit quoi coder et où.
"""

from flask import Flask, jsonify, request

from modeles import MODELES
from utils import chargement, evaluation, exemples, prediction, pretraitement

app = Flask(__name__, static_folder="web", static_url_path="")
app.json.ensure_ascii = False
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

ETAT = {
    "df_original": None,
    "df": None,
    "nom": None,
    "cible": None,
    "avertissement": None,
    "historique": [],
    "split": None,
    "decoupage": None,
    "a_faire_decoupage": None,
    "modeles": {},
    "resultats": {},
}


def erreur(message, code=400):
    return jsonify({"erreur": message}), code


def resume():
    r = chargement.resume(ETAT["df"], ETAT["nom"], ETAT["cible"])
    r["historique"] = ETAT["historique"]
    r["decoupage"] = ETAT["decoupage"]
    r["avertissement"] = ETAT["avertissement"]
    return r


def oublier_entrainement():
    ETAT.update(split=None, decoupage=None, a_faire_decoupage=None, modeles={}, resultats={})


def classes_cible():
    if ETAT["df"] is None or ETAT["cible"] not in ETAT["df"].columns:
        return []
    return sorted(str(v) for v in ETAT["df"][ETAT["cible"]].dropna().unique())


@app.get("/")
def accueil():
    return app.send_static_file("index.html")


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
                avertissement=avertissement, historique=[])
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
    ETAT["cible"] = nom
    oublier_entrainement()
    return jsonify(resume())


@app.get("/api/etapes")
def etapes():
    return jsonify([{k: v for k, v in e.items() if k != "fonction"} for e in pretraitement.ETAPES])


@app.post("/api/pretraitement")
def appliquer_etape():
    if ETAT["df"] is None:
        return erreur("Importez d'abord un fichier.")
    corps = request.get_json(silent=True) or {}
    etape = next((e for e in pretraitement.ETAPES if e["id"] == corps.get("etape")), None)
    if etape is None:
        return erreur("Étape inconnue.")
    fonction = getattr(pretraitement, etape["fonction"])
    try:
        df, message = fonction(ETAT["df"].copy(), methode=corps.get("methode"),
                               colonnes=corps.get("colonnes") or [], **(corps.get("options") or {}))
    except NotImplementedError as e:
        return jsonify(resume() | {"a_faire": str(e)})
    except (ValueError, KeyError, TypeError) as e:
        return erreur(str(e))
    ETAT["df"] = df
    if ETAT["cible"] not in df.columns:
        ETAT["cible"] = str(df.columns[-1])
    ETAT["historique"].append(f"{etape['titre']} : {message}")
    oublier_entrainement()
    return jsonify(resume() | {"message": message})


@app.post("/api/decoupage")
def decoupage():
    if ETAT["df"] is None:
        return erreur("Importez d'abord un fichier.")
    corps = request.get_json(silent=True) or {}
    test = int(corps.get("test", 30))
    graine = int(corps.get("graine", 42))
    oublier_entrainement()
    try:
        split = pretraitement.decouper(ETAT["df"].copy(), ETAT["cible"], test / 100, graine)
    except NotImplementedError as e:
        ETAT.update(split="exemple", a_faire_decoupage=str(e),
                    decoupage={"exemple": True, "test_pct": test, "graine": graine})
        return jsonify(resume() | {"a_faire": str(e)})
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
    ETAT.update(df=ETAT["df_original"].copy(), historique=[], cible=str(ETAT["df_original"].columns[-1]))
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
    try:
        if ETAT["split"] == "exemple":
            raise NotImplementedError(ETAT["a_faire_decoupage"])
        s = ETAT["split"]
        modele = module.entrainer(s["X_train"], s["y_train"], **params)
        resultat = evaluation.evaluer(modele, s["X_train"], s["y_train"], s["X_test"], s["y_test"])
        try:
            resultat["details"] = module.details(modele, s)
        except NotImplementedError:
            resultat["details"] = None
        ETAT["modeles"][identifiant] = modele
    except NotImplementedError as e:
        resultat = exemples.resultat(identifiant, classes_cible())
        resultat["exemple"] = True
        resultat["a_faire"] = str(e)
    resultat.update(modele=identifiant, nom=module.NOM, params=params)
    ETAT["resultats"][identifiant] = resultat
    return jsonify(resultat)


@app.get("/api/resultats")
def resultats():
    return jsonify(list(ETAT["resultats"].values()))


@app.get("/api/formulaire")
def formulaire():
    if ETAT["df_original"] is None:
        return jsonify({"champs": [], "modeles": []})
    champs = chargement.champs_formulaire(ETAT["df_original"], ETAT["cible"])
    modeles = [{"id": r["modele"], "nom": r["nom"], "exemple": bool(r.get("exemple"))}
               for r in ETAT["resultats"].values()]
    return jsonify({"champs": champs, "modeles": modeles})


@app.post("/api/predire")
def predire():
    corps = request.get_json(silent=True) or {}
    identifiant = corps.get("modele")
    resultat = ETAT["resultats"].get(identifiant)
    if resultat is None:
        return erreur("Entraînez d'abord ce modèle dans la page Classification.")
    valeurs = corps.get("valeurs") or {}
    try:
        if resultat.get("exemple"):
            raise NotImplementedError(resultat.get("a_faire"))
        transfo = ETAT["split"].get("transfo") if isinstance(ETAT["split"], dict) else None
        sortie = prediction.predire(ETAT["modeles"][identifiant], transfo, valeurs)
    except NotImplementedError as e:
        sortie = exemples.prediction(classes_cible())
        sortie["exemple"] = True
        sortie["a_faire"] = str(e)
    except (ValueError, KeyError) as e:
        return erreur(str(e))
    sortie["modele"] = resultat["nom"]
    return jsonify(sortie)


if __name__ == "__main__":
    app.run(debug=True)
