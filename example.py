"""Small demonstration using independent calibration and evaluation paths."""
from simulation import CHARTS, make_engine

if __name__ == "__main__":
    chart, _ = make_engine("t5", seed=202609240)
    limits = chart.calibrate(n=1000, seed=1000000, target=200)
    print("Chart                   In control    Positive shift")
    baseline = chart.run(2000, limits, seed=2000000)
    shifted = chart.run(2000, limits, scenario="shift_pos", seed=3000000)
    for name, ic, shift in zip(CHARTS, baseline.mean(axis=0), shifted.mean(axis=0)):
        print(f"{name:23} {ic:10.2f} {shift:16.2f}")
