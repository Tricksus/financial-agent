"""Выводы из уже разложенных операций: переводы себе, регулярные платежи, бюджеты.

Всё считается детерминированно по базе — LLM здесь не нужна и не используется.
"""

import pandas as pd

from .storage import normalize_key


def self_transfers(df, days=3, tolerance=0.01):
    """Находит переводы между собственными счетами.

    Признак — пара «расход и доход на одну и ту же сумму в пределах нескольких
    дней». Такие пары раздувают и доходы, и расходы: деньги не заработаны и не
    потрачены, они просто переложены. Возвращает множество id обеих сторон.
    """
    if df.empty:
        return set()
    d = df.copy()
    d["dt"] = pd.to_datetime(d["dt"])
    expenses = d[d["type"] == "expense"].sort_values("dt")
    incomes = d[d["type"] == "income"].sort_values("dt")
    if expenses.empty or incomes.empty:
        return set()

    window = pd.Timedelta(days=days)
    used_income, paired = set(), set()
    for e in expenses.itertuples():
        target = abs(float(e.amount))
        for i in incomes.itertuples():
            if int(i.id) in used_income:
                continue
            if abs(abs(float(i.amount)) - target) > tolerance:
                continue
            if abs(i.dt - e.dt) > window:
                continue
            used_income.add(int(i.id))
            paired.add(int(i.id))
            paired.add(int(e.id))
            break
    return paired


def recurring(df, min_occurrences=2, spread=0.2):
    """Регулярные платежи: одна и та же точка в разные месяцы на близкую сумму.

    Возвращает таблицу с числом списаний, средней суммой и месяцами. Это основа
    для оценки обязательной месячной нагрузки — подписки, связь, ЖКХ, кредиты.
    """
    if df.empty:
        return pd.DataFrame()
    d = df[df["type"] == "expense"].copy()
    if d.empty:
        return pd.DataFrame()
    d["dt"] = pd.to_datetime(d["dt"])
    d["month"] = d["dt"].dt.strftime("%Y-%m")
    d["key"] = d["description"].map(normalize_key)
    d = d[d["key"].str.len() > 2]

    rows = []
    for key, g in d.groupby("key"):
        months = sorted(g["month"].unique())
        if len(g) < min_occurrences or len(months) < min_occurrences:
            continue
        amounts = g["amount"].abs()
        mean = float(amounts.mean())
        if mean <= 0:
            continue
        # Разброс сумм: у подписки он почти нулевой, у случайных покупок большой.
        if float(amounts.std(ddof=0)) / mean > spread:
            continue
        rows.append(
            {
                "Платёж": g["description"].mode().iat[0],
                "Категория": g["category"].mode().iat[0],
                "Списаний": len(g),
                "Месяцев": len(months),
                "Средняя сумма": round(mean, 2),
                "Период": f"{months[0]} — {months[-1]}",
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("Средняя сумма", ascending=False).reset_index(drop=True)


def budget_status(df, limits, month):
    """Исполнение лимитов по категориям за месяц: сколько потрачено и осталось."""
    if not limits:
        return pd.DataFrame()
    d = df.copy()
    d["dt"] = pd.to_datetime(d["dt"])
    d = d[(d["type"] == "expense") & (d["dt"].dt.strftime("%Y-%m") == month)]
    spent = d.groupby("category")["amount"].sum().abs()

    rows = []
    for cat, limit in sorted(limits.items()):
        used = float(spent.get(cat, 0.0))
        share = used / limit if limit else 0.0
        rows.append(
            {
                "Категория": cat,
                "Лимит": limit,
                "Потрачено": round(used, 2),
                "Остаток": round(limit - used, 2),
                "Доля": share,
                "Статус": "превышен" if share > 1 else ("на грани" if share >= 0.8 else "в норме"),
            }
        )
    return pd.DataFrame(rows)
