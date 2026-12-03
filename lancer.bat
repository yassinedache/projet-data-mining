@echo off
rem Double-cliquer sur ce fichier : met le projet a jour, installe les bibliotheques et lance l'application.
cd /d "%~dp0"
title DataMiner

echo [1/3] Recuperation de la derniere version (git pull)...
git pull --ff-only
if errorlevel 1 (
    echo.
    echo   La mise a jour a echoue. Si vous aviez clone le projet avant le 30/11, tapez une seule fois :
    echo     git fetch origin
    echo     git reset --hard origin/main
    echo   puis relancez lancer.bat. L'application demarre quand meme avec la version actuelle.
    echo.
)

echo [2/3] Installation des bibliotheques (rapide si deja installees)...
python -m pip install --quiet --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
    echo   Impossible d'installer les bibliotheques. Python est-il installe ? Tapez : python --version
    pause
    exit /b 1
)

echo [3/3] Lancement de l'application : le navigateur va s'ouvrir sur http://127.0.0.1:5000
echo       Pour arreter : fermez cette fenetre ou faites Ctrl + C.
echo.
python app.py
pause
