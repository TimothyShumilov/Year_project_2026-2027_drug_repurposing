"""Shared paths, checksums and regression metrics for the final baseline."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def metrics(y,prediction):
    corr=float(spearmanr(y,prediction).statistic) if np.ptp(y)>0 and np.ptp(prediction)>0 else None
    return {'n':len(y),'MAE':float(mean_absolute_error(y,prediction)),
            'RMSE':float(np.sqrt(mean_squared_error(y,prediction))),
            'R2':float(r2_score(y,prediction)), 'Spearman':corr if corr is None or np.isfinite(corr) else None}
