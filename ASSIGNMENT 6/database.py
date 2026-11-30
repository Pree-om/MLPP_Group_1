"""database.py - SQLite storage for registered users and their face embeddings."""
import os
import shutil
import sqlite3
import numpy as np
from utils import DB_PATH, REG_DIR

def _conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return sqlite3.connect(DB_PATH)

def init_db():
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS users(
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       name TEXT UNIQUE NOT NULL,
                       registered_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
        c.execute("""CREATE TABLE IF NOT EXISTS embeddings(
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       user_id INTEGER NOT NULL, vector BLOB NOT NULL)""")

def user_exists(name):
    with _conn() as c:
        return c.execute("SELECT 1 FROM users WHERE name=?", (name,)).fetchone() is not None

def add_user(name, embeddings):
    """embeddings: array (k, 128). Returns the new user id."""
    init_db()
    if user_exists(name):
        raise ValueError(f"User '{name}' already exists")
    with _conn() as c:
        uid = c.execute("INSERT INTO users(name) VALUES (?)", (name,)).lastrowid
        c.executemany("INSERT INTO embeddings(user_id, vector) VALUES (?, ?)",
                      [(uid, np.asarray(e, dtype="float32").tobytes()) for e in embeddings])
    return uid

def get_all_users():
    """List of (name, array (k,128))."""
    init_db()
    out = []
    with _conn() as c:
        for uid, name in c.execute("SELECT id, name FROM users ORDER BY id").fetchall():
            rows = c.execute("SELECT vector FROM embeddings WHERE user_id=?", (uid,)).fetchall()
            if rows:
                out.append((name, np.array([np.frombuffer(r[0], dtype="float32") for r in rows])))
    return out

def list_users():
    """List of (id, name, registered_at, n_embeddings)."""
    init_db()
    with _conn() as c:
        return c.execute("""SELECT u.id, u.name, u.registered_at, COUNT(e.id)
                            FROM users u LEFT JOIN embeddings e ON e.user_id=u.id
                            GROUP BY u.id ORDER BY u.id""").fetchall()

def get_user_images(name):
    """Return list of saved image paths for a registered user."""
    folder = os.path.join(REG_DIR, name)
    if not os.path.isdir(folder):
        return []
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder))
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".pgm"))]

def delete_user(name):
    init_db()
    with _conn() as c:
        row = c.execute("SELECT id FROM users WHERE name=?", (name,)).fetchone()
        if not row:
            return False
        c.execute("DELETE FROM embeddings WHERE user_id=?", (row[0],))
        c.execute("DELETE FROM users WHERE id=?", (row[0],))
    shutil.rmtree(os.path.join(REG_DIR, name), ignore_errors=True)
    return True