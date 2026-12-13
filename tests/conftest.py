import os
import tempfile
from pathlib import Path


# app.main creates its SQLite memory and knowledge base at import time.
# Point tests at a temporary database before any test module imports it.
_test_data_dir = Path(tempfile.mkdtemp(prefix="neural-lab-tests-"))
os.environ.setdefault("DATABASE_PATH", str(_test_data_dir / "neural_lab.db"))
