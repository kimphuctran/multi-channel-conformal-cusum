# Conforme CUSUM-kaart met drie kanalen en een vaste referentie

[English](README.md) · [Français](README.fr.md) · **Nederlands** · [Tiếng Việt](README.vi.md)

Kim Phuc Tran · **In herziening**

*A Fixed Multi-Channel Conformal Residual Cumulative Sum Chart for Robust Monitoring of Machine-Learning Residuals*

Voorspelfouten kunnen omhoog of omlaag verschuiven. Ook de spreiding kan toenemen terwijl het gemiddelde gelijk blijft. De kaart vergelijkt positieve, negatieve en absolute residuscores met een vaste referentiesteekproef. Voor het maximum van de drie cumulatieve scores wordt één controlegrens gekalibreerd.

## Klein voorbeeld

Start in de hoofdmap onder Linux met Python 3.12 en g++ met C++17 en OpenMP. De eerste uitvoering compileert de rekenkernen lokaal.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python example.py
```

Het voorbeeld toont de gemiddelde tijd tot alarm voor vijf kaarten bij een stabiel Student-t-proces en bij een positieve verschuiving. De schattingen variëren sterker dan in de volledige studie door de kleinere aantallen van 1.000 kalibratiepaden en 2.000 evaluatiepaden per conditie.

## Berekeningen controleren

```bash
python test_engine.py
python vovk_comparison/test_engine.py
```

De tests controleren scores, gelijke waarden, stoptijden, kalibratie en veiligheidsgrenzen. De tweede reeks toetst de vergelijking met sequentieel bijgewerkte rangen.

## Volledige studie

Voer de opdrachten in deze volgorde uit om de drempels opnieuw te gebruiken. Elk scenario vraagt veel rekentijd met 200.000 kalibratiepaden en 200.000 evaluatiepaden.

```bash
python rerun_200k.py --workers 2 --threads 4
python benchmark/prepare_data.py
CHART_THREADS=4 python benchmark/run_benchmark.py
python audit_200k.py --threads 4
python vovk_comparison/run_comparison.py --threads 4
python vovk_comparison/audit_results.py
```

Het script downloadt en controleert de gegevens van Brooks, Pope en Marcolini. Plaats offline `airfoil_self_noise.dat` in `benchmark/data/`. De benchmark trekt nieuwe steekproeven uit de residuen van een random forest op de testset. De oorspronkelijke metingen hebben geen veronderstelde tijdsvolgorde.

[Airfoil Self-Noise · UCI](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise)

- `results/simulation_results.csv`
- `benchmark/results.csv`
- `vovk_comparison/results/results.csv`

De vergelijking omvat twee conforme Simple Jumper-CUSUMs en drie CAO-varianten. Gebruik dezelfde compiler en standaardbibliotheek voor identieke trekkingen. Gebruik `--resume` alleen bij dezelfde broncode en instellingen.
