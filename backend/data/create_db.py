"""Build hr.db from schema.sql and seed.sql:  python backend/data/create_db.py"""
import os
import sqlite3

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(DATA_DIR, "hr.db")


def create_database(path: str = DB_PATH) -> None:
    """Create the database from scratch, replacing `path` only if everything succeeds."""
    tmp = path + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    conn = sqlite3.connect(tmp)
    try:
        for name in ("schema.sql", "seed.sql"):
            with open(os.path.join(DATA_DIR, name), encoding="utf-8") as f:
                conn.executescript(f.read())
        broken = conn.execute("PRAGMA foreign_key_check").fetchall()
        if broken:
            raise ValueError(f"Broken foreign keys: {broken}")
        conn.commit()
    finally:
        conn.close()
    os.replace(tmp, path)


if __name__ == "__main__":
    create_database()
    conn = sqlite3.connect(DB_PATH)
    for table in ("departments", "employees", "leave_requests"):
        print(f"{table}: {conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]} rows")
    conn.close()
