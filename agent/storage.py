import sqlite3
from datetime import datetime, timezone

import pandas as pd

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dt TEXT NOT NULL,
    amount REAL NOT NULL,
    type TEXT NOT NULL CHECK (type IN ('income', 'expense')),
    category TEXT NOT NULL,
    subcategory TEXT NOT NULL,
    risk TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    bank_category TEXT NOT NULL DEFAULT '',
    mcc TEXT NOT NULL DEFAULT '',
    card TEXT NOT NULL DEFAULT '',
    source_file TEXT NOT NULL DEFAULT '',
    imported_at TEXT NOT NULL,
    UNIQUE (dt, amount, description, card)
);
"""


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    with _connect() as conn:
        conn.executescript(SCHEMA)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(transactions)")}
        if "risk" not in cols:
            conn.execute("ALTER TABLE transactions ADD COLUMN risk TEXT NOT NULL DEFAULT ''")
            conn.execute("UPDATE transactions SET risk = 'высокий' WHERE subcategory = 'Разное'")


def insert_many(df):
    init_db()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    added = skipped = 0
    conn = _connect()
    cur = conn.cursor()
    for r in df.itertuples():
        dt = pd.to_datetime(r.dt, errors="coerce")
        if pd.isna(dt) or pd.isna(r.amount):
            skipped += 1
            continue
        cur.execute(
            """
            INSERT OR IGNORE INTO transactions
                (dt, amount, type, category, subcategory, risk, description,
                 bank_category, mcc, card, source_file, imported_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dt.isoformat(sep=" "),
                float(r.amount),
                r.type,
                str(r.category),
                str(r.subcategory),
                str(getattr(r, "risk", "") or ""),
                str(r.description),
                str(r.bank_category),
                str(r.mcc),
                str(r.card),
                str(r.source_file),
                now,
            ),
        )
        if cur.rowcount:
            added += 1
        else:
            skipped += 1
    conn.commit()
    conn.close()
    return added, skipped


def fetch_df():
    init_db()
    conn = _connect()
    df = pd.read_sql_query("SELECT * FROM transactions ORDER BY dt DESC, id DESC", conn)
    conn.close()
    return df


def apply_changes(edited):
    """Синхронизирует БД с отредактированной таблицей.

    Колонки edited: id, Дата, Тип, Сумма, Категория, Подкатегория, Описание.
    visible_ids — id строк, отображаемых в таблице (при активном фильтре). Если
    заданы, удаляются/обновляются только видимые строки, скрытые не трогаются.
    Возвращает (добавлено, обновлено, удалено).
    """
    conn = _connect()
    try:
        cur = conn.cursor()
        rows = {
            row[0]: (row[1], row[2], row[3])
            for row in cur.execute("SELECT id, category, subcategory, risk FROM transactions")
        }
        current = set(rows)
        seen = set()
        added = updated = 0
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")

        for rec in edited.to_dict("records"):
            rid = rec.get("id")
            dt = pd.to_datetime(rec.get("Дата"), errors="coerce")
            amount = pd.to_numeric(rec.get("Сумма"), errors="coerce")
            if pd.isna(dt) or pd.isna(amount):
                continue
            ttype = "income" if str(rec.get("Тип")).strip() == "Доход" else "expense"
            signed = abs(float(amount)) if ttype == "income" else -abs(float(amount))
            cat = str(rec.get("Категория") or "").strip()
            sub = str(rec.get("Подкатегория") or "").strip()
            desc = str(rec.get("Описание") or "").strip()

            is_new = rid is None or (isinstance(rid, float) and pd.isna(rid))
            if not is_new:
                try:
                    rid = int(rid)
                except (TypeError, ValueError):
                    is_new = True
            if not is_new and rid not in current:
                is_new = True

            if is_new:
                cur.execute(
                    """
                    INSERT INTO transactions
                        (dt, amount, type, category, subcategory, risk, description,
                         bank_category, mcc, card, source_file, imported_at)
                    VALUES (?, ?, ?, ?, ?, '', ?, '', '', '', 'manual', ?)
                    """,
                    (dt.isoformat(sep=" "), signed, ttype, cat, sub, desc, now),
                )
                added += 1
            else:
                seen.add(rid)
                old_cat, old_sub, old_risk = rows[rid]
                new_risk = "" if (cat, sub) != (old_cat, old_sub) else old_risk
                cur.execute(
                    """
                    UPDATE transactions
                    SET dt = ?, amount = ?, type = ?, category = ?, subcategory = ?,
                        risk = ?, description = ?
                    WHERE id = ?
                    """,
                    (dt.isoformat(sep=" "), signed, ttype, cat, sub, new_risk, desc, rid),
                )
                updated += 1

        if visible_ids is None:
            deleted_ids = current - seen
        else:
            deleted_ids = (set(visible_ids) & current) - seen
        for rid in deleted_ids:
            cur.execute("DELETE FROM transactions WHERE id = ?", (rid,))
        conn.commit()
        return added, updated, len(deleted_ids)
    finally:
        conn.close()
