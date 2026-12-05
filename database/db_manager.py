"""Small SQLite experiment history store."""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = Path("database") / "experiments.sqlite3"


def initialize_database(path: str | Path = DEFAULT_DB) -> None:
    """Create the experiment table if needed; safe to call on each startup."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(target) as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            model_name TEXT NOT NULL,
            dataset TEXT NOT NULL,
            config_json TEXT NOT NULL,
            result_json TEXT NOT NULL,
            hardware_json TEXT NOT NULL
        )""")


def save_experiment(model_name: str, result: dict, hardware: dict, config: dict | None = None,
                    dataset: str = "MNIST", path: str | Path = DEFAULT_DB) -> int:
    """Persist a real experiment result and return its generated identifier."""
    initialize_database(path)
    with sqlite3.connect(path) as connection:
        cursor = connection.execute(
            "INSERT INTO experiments(created_at, model_name, dataset, config_json, result_json, hardware_json) VALUES (?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), model_name, dataset,
             json.dumps(config or {}, sort_keys=True), json.dumps(result, sort_keys=True),
             json.dumps(hardware, sort_keys=True)),
        )
        return int(cursor.lastrowid)


def list_experiments(path: str | Path = DEFAULT_DB) -> list[dict]:
    """Return experiments in newest-first order, decoding stored JSON fields."""
    if not Path(path).exists():
        return []
    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute("SELECT * FROM experiments ORDER BY id DESC").fetchall()
    return [{"id": row["id"], "created_at": row["created_at"], "model_name": row["model_name"],
             "dataset": row["dataset"], "config": json.loads(row["config_json"]),
             "result": json.loads(row["result_json"]), "hardware": json.loads(row["hardware_json"])} for row in rows]
