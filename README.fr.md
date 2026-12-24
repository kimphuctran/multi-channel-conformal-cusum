# Carte CUSUM conforme à trois canaux et référence fixe

[English](README.md) · **Français** · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

Kim Phuc Tran · **En révision**

*A Fixed Multi-Channel Conformal Residual Cumulative Sum Chart for Robust Monitoring of Machine-Learning Residuals*

L’erreur de prédiction peut dériver dans les deux sens ou devenir plus variable à moyenne constante. La carte cumule les écarts détectés à partir des résidus positifs, négatifs et absolus par rapport à un échantillon de référence fixe. Une limite de contrôle unique est calibrée sur le maximum des trois canaux.

## Exemple rapide

Sous Linux, utilisez Python 3.12 et g++ avec C++17 et OpenMP depuis la racine du dépôt. Le premier lancement compile les noyaux de calcul.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python example.py
```

L’exemple affiche le délai moyen d’alarme de cinq cartes pour un processus de Student stable puis décalé vers le haut. Les estimations sur 1 000 trajectoires de calibration et 2 000 d’évaluation par condition fluctuent davantage que dans l’étude complète.

## Vérifier les calculs

```bash
python test_engine.py
python vovk_comparison/test_engine.py
```

Les tests couvrent les scores, les ex æquo, les temps d’arrêt, la calibration et les limites de sécurité. La deuxième série vérifie la comparaison avec des rangs actualisés séquentiellement.

## Étude complète

Lancez les commandes dans cet ordre pour réutiliser les seuils. Chaque scénario mobilise 200 000 trajectoires de calibration et 200 000 d’évaluation et sollicite fortement le processeur.

```bash
python rerun_200k.py --workers 2 --threads 4
python benchmark/prepare_data.py
CHART_THREADS=4 python benchmark/run_benchmark.py
python audit_200k.py --threads 4
python vovk_comparison/run_comparison.py --threads 4
python vovk_comparison/audit_results.py
```

Le script télécharge et vérifie les données de Brooks, Pope et Marcolini. Hors connexion, placez `airfoil_self_noise.dat` dans `benchmark/data/`. Le banc d’essai rééchantillonne les résidus d’une forêt aléatoire sur le jeu de test sans supposer d’ordre temporel des mesures.

[Airfoil Self-Noise · UCI](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise)

- `results/simulation_results.csv`
- `benchmark/results.csv`
- `vovk_comparison/results/results.csv`

La comparaison inclut deux CUSUM conformes Simple Jumper et trois CAO. Pour reproduire les tirages à l’identique, conservez le compilateur et la bibliothèque standard. Réservez `--resume` aux mêmes sources et paramètres.
