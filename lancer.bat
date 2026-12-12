@echo off
rem Double-cliquer sur ce fichier : met le projet a jour, installe les bibliotheques et lance l'application.
cd /d "%~dp0"
title ModSim

rem Mise a jour seulement si le projet a ete clone avec git (rien a faire pour un ZIP telecharge)
if exist ".git\" (
    where git >nul 2>nul && (
        echo [1/3] Recuperation de la derniere version ^(git pull^)...
        git pull --ff-only || echo   La mise a jour a echoue : l'application demarre avec la version actuelle.
    )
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
