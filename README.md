# CraftimizerPPO

Fork non officiel de [Craftimizer](https://github.com/WorkingRobot/Craftimizer) par Asriel Camora. Le modèle PPO propose une action à chaque étape de synthèse selon la progression, la qualité, les ressources et la condition actuelle. Le calcul se fait localement avec ONNX Runtime. Python est inutile en jeu.

## Installation dans Dalamud

Désactivez d’abord Craftimizer et toute ancienne copie de développement de ce plugin. Les deux versions partagent les mêmes commandes. Le fork utilise son propre identifiant et ses propres réglages.

1. Ouvrez `/xlsettings`, onglet **Experimental**, section **Custom Plugin Repositories**.
2. Collez le lien ci-dessous, cliquez sur **+**, puis enregistrez.
3. Ouvrez `/xlplugins`, recherchez **CraftimizerPPO** et installez-le.
4. Dans `/craftimizer`, ouvrez **Synthesis Helper**, activez l’assistant et sélectionnez **PPO (RL Policy)** comme algorithme.

~~~text
https://raw.githubusercontent.com/Narzaal/CraftimizerPPO/main/repo.json
~~~

La version 2.9.0.1 cible Dalamud API 15. [Télécharger l’archive](dist/CraftimizerPPO-2.9.0.1.zip) · [Voir le manifeste](repo.json)

## Choix des actions

Commencez avec une seule suggestion à la fois. L’assistant peut alors recalculer la recommandation après chaque action. Le bouton **PPO training actions (includes risky actions)** permet d’utiliser les actions de l’entraînement, dont certaines peuvent échouer. **Restore default actions** rétablit la sélection initiale. La case **Auto** de l’assistant déclenche les actions proposées lorsqu’elles sont disponibles. Elle est désactivée par défaut.

Le modèle et ses statistiques sont inclus dans `data/`. Sur les 15 900 simulations du banc de test, la réussite avec les actions par défaut passe de 95,00 % à 95,87 %. Ces résultats concernent le simulateur et les deux profils testés. Voir [le protocole et ses limites](PPO/README.md) et [les mesures par profil](PPO/results.csv).

## Compiler et tester

Sous Windows avec le SDK .NET 10 et les bibliothèques de Dalamud API 15 installées par XIVLauncher ou indiquées par `DALAMUD_HOME`, exécutez depuis la racine du dépôt les commandes suivantes.

~~~powershell
dotnet test Test -c Release -p:Platform=x64 -m:1
dotnet build Craftimizer -c Release -p:Platform=x64 -p:OutputPath=bin/Distribution -m:1
~~~

Pour préparer une mise à jour, augmentez la version dans `Craftimizer/Craftimizer.csproj`, recompilez et lancez `python .github/package.py`. Publiez ensemble `repo.json` et le nouveau ZIP versionné de `dist/` sur `main`. Les fichiers générés par la compilation seule ne changent pas le dépôt public.

[Licence MIT](LICENSE) · Projet original par Asriel Camora · Adaptation PPO par Narzaal
