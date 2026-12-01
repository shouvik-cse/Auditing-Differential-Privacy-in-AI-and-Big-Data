import os
import sys

# make the `privaudit` package importable when tests run from the repo root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
