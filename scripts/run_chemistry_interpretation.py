import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chemistry_interpretation import run

print(json.dumps(run(),ensure_ascii=False,indent=2))
