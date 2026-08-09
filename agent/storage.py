import re
import sqlite3
from datetime import datetime, timezone

import pandas as pd

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS learned (
    pattern TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    subcategory TEXT NOT NULL,
    source TEXT NOT NULL,
    hits INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS budgets (
    category TEXT PRIMARY KEY,
    monthly_limit REAL NOT NULL
);

-- Правила, заведённые человеком. В отличие от памяти решений (learned), которая
-- привязана к конкретному описанию, правило ловит фрагмент текста и потому
-- срабатывает и на точках сети, которых в базе ещё не было.
CREATE TABLE IF NOT EXISTS rules (
    pattern TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    subcategory TEXT NOT NULL,
    created_at TEXT NOT NULL
);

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
    dedup_key TEXT NOT NULL DEFAULT '',
    UNIQUE (dt, amount, description, card)
);
"""

# Второй ключ дедупликации — по дате, сумме и очищенному описанию. Нужен потому,
# что одну и ту же операцию xlsx и PDF описывают по-разному, и без него импорт
# одного периода в двух форматах задваивает все траты. Создаётся отдельно от
# схемы: на базе, созданной до появления колонки, её сначала надо добавить.
DEDUP_INDEX = """
CREATE UNIQUE INDEX IF NOT EXISTS ix_transactions_dedup
    ON transactions(dedup_key) WHERE dedup_key <> ''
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
        if "dedup_key" not in cols:
            conn.execute("ALTER TABLE transactions ADD COLUMN dedup_key TEXT NOT NULL DEFAULT ''")
            _backfill_dedup(conn)
        conn.execute(DEDUP_INDEX)


def dedup_key(dt, amount, description, occurrence=0):
    """Ключ операции, не зависящий от того, из какого файла она пришла.

    Время отбрасываем: в xlsx оно есть, в PDF обычно нет. Описание чистим
    ``normalize_key``, иначе «PYATEROCHKA 4412» и «Пятёрочка» разойдутся.
    Номер повторения различает несколько одинаковых покупок за один день —
    без него вторая такая покупка выглядела бы дублем первой.
    """
    day = pd.to_datetime(dt, errors="coerce")
    if pd.isna(day):
        return ""
    return f"{day.strftime('%Y-%m-%d')}|{float(amount):.2f}|{normalize_key(description)}|{occurrence}"


def _with_occurrence(items):
    """Нумерует повторы одинаковых ключей: 0, 1, 2… Возвращает готовые ключи."""
    seen, keys = {}, []
    for dt, amount, description in items:
        base = dedup_key(dt, amount, description)
        if not base:
            keys.append("")
            continue
        stem = base.rsplit("|", 1)[0]
        index = seen.get(stem, 0)
        seen[stem] = index + 1
        keys.append(f"{stem}|{index}")
    return keys


def _backfill_dedup(conn):
    """Проставляет ключи уже сохранённым операциям при обновлении схемы."""
    rows = conn.execute(
        "SELECT id, dt, amount, description FROM transactions ORDER BY dt, id"
    ).fetchall()
    if not rows:
        return
    keys = _with_occurrence([(r[1], r[2], r[3]) for r in rows])
    conn.executemany(
        "UPDATE transactions SET dedup_key = ? WHERE id = ?",
        [(key, row[0]) for row, key in zip(rows, keys) if key],
    )


def insert_many(df):
    init_db()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    added = skipped = 0
    rows = list(df.itertuples())
    keys = _with_occurrence([(r.dt, r.amount, r.description) for r in rows])
    conn = _connect()
    cur = conn.cursor()
    for r, key in zip(rows, keys):
        dt = pd.to_datetime(r.dt, errors="coerce")
        if pd.isna(dt) or pd.isna(r.amount):
            skipped += 1
            continue
        cur.execute(
            """
            INSERT OR IGNORE INTO transactions
                (dt, amount, type, category, subcategory, risk, description,
                 bank_category, mcc, card, source_file, imported_at, dedup_key)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                key,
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


_NOISE = re.compile(r"[0-9]+|[*№#]+|\b(ru|rus|moscow|mow|spb)\b", re.I)
_PUNCT = re.compile(r"[^\w\s]+", re.U)


def normalize_key(description):
    """Приводит описание к ключу запоминания.

    Из «PYATEROCHKA 4412» и «PYATEROCHKA 8801» должен получиться один ключ,
    иначе каждая новая точка сети считалась бы незнакомой и уезжала в LLM.
    """
    s = (description or "").lower().replace("ё", "е")
    s = _NOISE.sub(" ", s)
    s = _PUNCT.sub(" ", s)
    return " ".join(s.split())[:120]


def learned_map():
    """{ключ: (категория, подкатегория)} — всё, что агент уже знает."""
    init_db()
    conn = _connect()
    try:
        return {
            row[0]: (row[1], row[2])
            for row in conn.execute("SELECT pattern, category, subcategory FROM learned")
        }
    finally:
        conn.close()


def learn(pattern, category, subcategory, source):
    """Запоминает соответствие. Правка пользователя всегда важнее ответа LLM."""
    if not pattern or not category or not subcategory:
        return False
    init_db()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn = _connect()
    try:
        cur = conn.cursor()
        row = cur.execute("SELECT source FROM learned WHERE pattern = ?", (pattern,)).fetchone()
        if row and row[0] == "user" and source != "user":
            return False
        cur.execute(
            """
            INSERT INTO learned (pattern, category, subcategory, source, hits, updated_at)
            VALUES (?, ?, ?, ?, 0, ?)
            ON CONFLICT(pattern) DO UPDATE SET
                category = excluded.category,
                subcategory = excluded.subcategory,
                source = excluded.source,
                updated_at = excluded.updated_at
            """,
            (pattern, str(category), str(subcategory), source, now),
        )
        conn.commit()
        return True
    finally:
        conn.close()


def bump_hits(patterns):
    """Отмечает попадания в память — видно, что именно экономит запросы."""
    if not patterns:
        return
    init_db()
    conn = _connect()
    try:
        conn.executemany(
            "UPDATE learned SET hits = hits + 1 WHERE pattern = ?", [(p,) for p in patterns]
        )
        conn.commit()
    finally:
        conn.close()


def learned_df():
    init_db()
    conn = _connect()
    try:
        return pd.read_sql_query(
            "SELECT pattern, category, subcategory, source, hits, updated_at "
            "FROM learned ORDER BY hits DESC, updated_at DESC",
            conn,
        )
    finally:
        conn.close()


def forget(patterns):
    if not patterns:
        return 0
    conn = _connect()
    try:
        cur = conn.cursor()
        cur.executemany("DELETE FROM learned WHERE pattern = ?", [(p,) for p in patterns])
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


def user_rules():
    """{фрагмент: (категория, подкатегория)} — правила, заведённые человеком."""
    init_db()
    conn = _connect()
    try:
        return {
            row[0]: (row[1], row[2])
            for row in conn.execute("SELECT pattern, category, subcategory FROM rules")
        }
    finally:
        conn.close()


def add_rule(pattern, category, subcategory):
    """Заводит правило. Фрагмент приводим к нижнему регистру: поиск регистронезависим."""
    pattern = " ".join(str(pattern or "").lower().replace("ё", "е").split())
    if not pattern or not category or not subcategory:
        return False
    init_db()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn = _connect()
    try:
        conn.execute(
            """
            INSERT INTO rules (pattern, category, subcategory, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(pattern) DO UPDATE SET
                category = excluded.category,
                subcategory = excluded.subcategory,
                created_at = excluded.created_at
            """,
            (pattern, str(category), str(subcategory), now),
        )
        conn.commit()
        return True
    finally:
        conn.close()


def rules_df():
    init_db()
    conn = _connect()
    try:
        return pd.read_sql_query(
            "SELECT pattern, category, subcategory, created_at FROM rules "
            "ORDER BY LENGTH(pattern) DESC, pattern",
            conn,
        )
    finally:
        conn.close()


def delete_rules(patterns):
    if not patterns:
        return 0
    conn = _connect()
    try:
        cur = conn.cursor()
        cur.executemany("DELETE FROM rules WHERE pattern = ?", [(p,) for p in patterns])
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


def get_budgets():
    init_db()
    conn = _connect()
    try:
        return {row[0]: float(row[1]) for row in conn.execute(
            "SELECT category, monthly_limit FROM budgets")}
    finally:
        conn.close()


def set_budgets(limits):
    """limits: {категория: лимит}. Ноль или пусто — лимит снимается."""
    init_db()
    conn = _connect()
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM budgets")
        cur.executemany(
            "INSERT INTO budgets (category, monthly_limit) VALUES (?, ?)",
            [(c, float(v)) for c, v in limits.items() if v and float(v) > 0],
        )
        conn.commit()
    finally:
        conn.close()


def update_assignments(assignments, risk=""):
    """Точечно проставляет категорию/подкатегорию по id транзакции.

    assignments: {id: (category, subcategory)}. Возвращает число обновлённых.
    ``risk`` — метка достоверности для обновлённых записей: пусто у решений
    человека и правил, «средний» у решений модели. Подкатегория «Разное» всегда
    остаётся высоким риском: она означает, что операцию так и не разобрали.
    """
    if not assignments:
        return 0
    conn = _connect()
    try:
        cur = conn.cursor()
        n = 0
        for rid, (cat, sub) in assignments.items():
            row_risk = "высокий" if sub == "Разное" else risk
            cur.execute(
                "UPDATE transactions SET category = ?, subcategory = ?, risk = ? WHERE id = ?",
                (str(cat), str(sub), row_risk, int(rid)),
            )
            n += cur.rowcount
        conn.commit()
        return n
    finally:
        conn.close()


def apply_changes(edited, visible_ids=None):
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
        learned = []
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
                if (cat, sub) != (old_cat, old_sub):
                    # Правка пользователя — самый точный сигнал: запоминаем,
                    # чтобы такие же операции больше не уходили в LLM.
                    learned.append((normalize_key(desc), cat, sub))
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
    finally:
        conn.close()

    for pattern, cat, sub in learned:
        learn(pattern, cat, sub, "user")
    return added, updated, len(deleted_ids)
