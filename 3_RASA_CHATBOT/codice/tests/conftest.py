import sys
from pathlib import Path

# rende importabile il pacchetto `actions` quando pytest gira da codice/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
