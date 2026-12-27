# CraftimizerPPO — modèle et évaluation

Le plugin compilé se trouve dans `../Craftimizer/bin/Distribution/`. Le fichier `CraftimizerPPO/latest.zip` de ce dossier inclut les DLL, le modèle ONNX et ses statistiques de normalisation. Le plugin utilise le SDK Dalamud 15 du projet. Aucune installation dans le jeu n’est effectuée par ces scripts.

Dans **Synthesis Helper**, choisir **PPO (RL Policy)**. La sélection des actions reste celle de la configuration existante. Pour se rapprocher de l’évaluation, demander une suggestion à la fois.

- **Restore default actions** rétablit le choix par défaut de l’assistant.
- **PPO training actions (includes risky actions)** remplace la sélection par les actions de l’entraînement. Rapid Synthesis, Hasty Touch et Daring Touch peuvent échouer. Careful Observation et les autres actions de spécialiste supposent que le personnage peut les utiliser et dispose des consommables nécessaires. Ce profil vise les décisions recalculées en cours de synthèse. Une macro figée ne peut pas réagir aux tirages observés.

## Mesures

Chaque ligne représente 15 900 simulations avec 159 recettes du fichier `patterns_100.json`, deux profils niveau 100 et 50 graines par recette et profil. Le simulateur C# est commun à toutes les lignes, avec les corrections de coût Pliant et Robust. L’acteur choisit l’action autorisée de score maximal à chaque décision. Les conditions et les réussites des actions restent aléatoires. La progression et le minimum requis déterminent la réussite. La cible exige aussi la qualité maximale pour les recettes HQ, ou la qualité requise pour les autres. Six recettes sans exigence de qualité comptent donc une réussite comme une cible atteinte.

| Actions | Version | Réussite | Réussite avec cible | Actions moyennes |
| --- | --- | ---: | ---: | ---: |
| Par défaut | Juin | 95,00 % | 86,25 % | 21,64 |
| Par défaut | Nouvel acteur seul | 95,71 % | 86,81 % | 21,70 |
| Par défaut | Nouvel acteur et contrôles de fin | 95,87 % | 87,07 % | 21,46 |
| Entraînement | Juin | 99,69 % | 97,86 % | 21,08 |
| Entraînement | Nouvel acteur et contrôles de fin | 99,74 % | 98,04 % | 20,56 |

Sur les 5 100 essais experts, le taux de cible passe de 66,53 % à 67,90 % avec les actions par défaut. Le nombre moyen d’actions augmente de 31,28 à 32,40 dans ce sous-ensemble. Avec toutes les actions, le taux de cible passe de 94,57 % à 94,90 %. Pour le seul spécialiste avec toutes les actions sur recettes expertes, la cible recule de deux épisodes (2 447 à 2 445 sur 2 550). Les différences faibles peuvent relever des tirages.

Les résultats portent sur deux profils, spécialiste 5848/5526/776 et non-spécialiste 5933/5585/776, tous deux avec Splendor et Manipulation. Les graines finales sont distinctes de la sélection et de l’ajustement, les recettes peuvent déjà avoir été vues. Le banc limite chaque épisode à 120 actions. Il ne reproduit ni l’ancien arrêt après 29 actions ni la disponibilité réelle des consommables. Les mesures concernent les décisions de l’assistant dans le simulateur, pas une exécution en jeu. Le détail figure dans [results.csv](results.csv).

## Modèle retenu

Le point de départ est le checkpoint local `runs/ppo_mask_general_quality_penalty_a05_lr2_continue/final`. Les couches internes de l’acteur restent celles du checkpoint. Une recherche de biais sur les sorties, sur 39 recettes difficiles du profil spécialiste, maximise deux points par réussite et un point supplémentaire par cible. Chaque génération compare 17 vecteurs sur les mêmes tirages, puis conserve la moyenne des quatre meilleurs. La génération 5 (index à partir de zéro) a été retenue parmi 2, 5 et 9 sur les deux profils avec la graine de base 81 000 000.

Les biais de [default_bias.json](default_bias.json) sont intégrés dans le graphe ONNX uniquement lorsque les deux emplacements Rapid Synthesis et Hasty/Daring Touch sont masqués. L’entrée reste composée de 82 observations et 35 indicateurs d’actions. Le modèle expose la sortie `logits` utilisée par le plugin. Le normaliseur associé est indispensable. L’export compare les probabilités sur 64 entrées au calcul PyTorch corrigé.

Le moteur vérifie les fins à une ou deux actions garanties dans sa simulation déterministe. Il écarte aussi les actions certaines de casser le craft ou de terminer sous le minimum obligatoire. Il peut donc cesser de proposer une action si aucune option admissible ne subsiste. Les actions à réussite aléatoire restent soumises à la sélection de l’utilisateur.

## Reproduire depuis ce dossier

Les commandes utilisent .NET 10 x64 et, pour l’export et l’ajustement, l’environnement Python local avec PyTorch, sb3-contrib, NumPy, ONNX et ONNX Runtime. N’ouvrir avec l’exporteur que des checkpoints locaux de confiance.

~~~powershell
dotnet build Evaluate.csproj -c Release -p:Platform=x64 -m:1
python compare.py
dotnet test ../Test -c Release -p:Platform=x64 -m:1
~~~

Les scénarios de comparaison sont inclus dans `fixtures`. Le calibrage et un nouvel export nécessitent en plus le checkpoint de travail MaskablePPO et son normaliseur Python, qui ne sont pas distribués. Le premier export prépare le modèle de départ. Le deuxième utilise le vecteur livré, comparable à `obj/tuning/gen5/bias.json`.

~~~powershell
$source = "../../runs/ppo_mask_general_quality_penalty_a05_lr2_continue/final"
python export_actor.py $source obj/continue
python calibrate.py
python export_actor.py $source obj/candidate --bias default_bias.json
dotnet bin/x64/Release/net10.0/Evaluate.dll fixtures/patterns_100.json fixtures/stats_fixed.json 50 113000000 baseline-june obj/candidate
~~~

Le banc accepte `PPO_POOL=full` pour toutes les actions et `PPO_RAW=1` pour désactiver les contrôles de fin. Le script de comparaison fixe ces variables pour chaque version. Pour revenir aux poids de juin, utiliser ensemble `baseline-june/policy.onnx` et `baseline-june/vecnorm.json` dans le dossier `data` du plugin.
