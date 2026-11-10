"""Prepare one cohort, compare baselines, freeze the validation winner."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from baseline_study import prepare, run, plot_comparison

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['prepare', 'train', 'all'], default='all')
    args = parser.parse_args()
    if args.stage == 'prepare':
        record = prepare(); print('Prepared', record['pairs'], 'pairs')
    else:
        record = run(); plot_comparison()
        print('Selected:', record['selected'], '; training seconds:', round(record['training_seconds'], 1))
