#!/bin/sh
# Mac / Linux : ./lancer.sh  -> met le projet à jour, installe les bibliothèques et lance l'application.
cd "$(dirname "$0")" || exit 1

echo "[1/3] Récupération de la dernière version (git pull)..."
if ! git pull --ff-only; then
    echo "  La mise à jour a échoué. Si vous aviez cloné le projet avant le 30/11, tapez une seule fois :"
    echo "    git fetch origin && git reset --hard origin/main"
    echo "  L'application démarre quand même avec la version actuelle."
fi

echo "[2/3] Installation des bibliothèques..."
python3 -m pip install --quiet --disable-pip-version-check -r requirements.txt || exit 1

echo "[3/3] Lancement : le navigateur va s'ouvrir sur http://127.0.0.1:5000 (Ctrl + C pour arrêter)"
python3 app.py
