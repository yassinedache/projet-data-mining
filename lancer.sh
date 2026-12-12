#!/bin/sh
# Mac / Linux : ./lancer.sh  -> met le projet à jour, installe les bibliothèques et lance l'application.
cd "$(dirname "$0")" || exit 1

# mise à jour seulement si le projet a été cloné avec git (rien à faire pour un ZIP téléchargé)
if [ -d .git ] && command -v git >/dev/null 2>&1; then
    echo "[1/3] Récupération de la dernière version (git pull)..."
    git pull --ff-only || echo "  La mise à jour a échoué : l'application démarre avec la version actuelle."
fi

echo "[2/3] Installation des bibliothèques..."
python3 -m pip install --quiet --disable-pip-version-check -r requirements.txt || exit 1

echo "[3/3] Lancement : le navigateur va s'ouvrir sur http://127.0.0.1:5000 (Ctrl + C pour arrêter)"
python3 app.py
