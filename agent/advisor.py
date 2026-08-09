import pandas as pd

from .config import DEFAULT_MODEL, OLLAMA_HOST

SYSTEM_TEMPLATE = """Ты — личный финансовый аналитик. Ниже — реальные данные о доходах
и расходах пользователя (категоризированные банковские операции).

{context}

Отвечай на русском языке. Опирайся только на эти данные, ссылайся на конкретные суммы,
категории и месяцы. Давай практические рекомендации: какие статьи расходов можно
оптимизировать, где видны аномалии или рост трат, как улучшить баланс. Не выдумывай
операции, которых нет в данных. Если данных для ответа недостаточно — так и скажи."""

MAX_HISTORY = 12


def build_context(df):
    """Собирает компактную текстовую сводку по транзакциям для передачи в LLM."""
    df = df.copy()
    df["dt"] = pd.to_datetime(df["dt"])
    df["month"] = df["dt"].dt.strftime("%Y-%m")
    lines = []

    income = df.loc[df["type"] == "income", "amount"].sum()
    expense = -df.loc[df["type"] == "expense", "amount"].sum()
    lines.append(f"Период: {df['month'].min()} — {df['month'].max()}, операций: {len(df)}")
    lines.append(f"Итого доходы: {income:.0f} руб., расходы: {expense:.0f} руб., "
                 f"баланс: {income - expense:.0f} руб.")

    lines.append("По месяцам (доходы / расходы):")
    monthly = df.groupby(["month", "type"])["amount"].sum().abs()
    for m in sorted(df["month"].unique()):
        inc = monthly.get((m, "income"), 0.0)
        exp = monthly.get((m, "expense"), 0.0)
        lines.append(f"  {m}: {inc:.0f} / {exp:.0f}")

    exp_df = df[df["type"] == "expense"]
    lines.append("Расходы по категориям и подкатегориям:")
    by_cat = exp_df.groupby("category")["amount"].sum().abs().sort_values(ascending=False)
    for cat, total in by_cat.items():
        lines.append(f"  {cat}: {total:.0f}")
        by_sub = (
            exp_df[exp_df["category"] == cat]
            .groupby("subcategory")["amount"].sum().abs().sort_values(ascending=False)
        )
        for sub, v in by_sub.head(6).items():
            lines.append(f"    - {sub}: {v:.0f}")

    unclass = exp_df[exp_df["subcategory"] == "Разное"]
    if not unclass.empty:
        lines.append(f"Неклассифицированные расходы (подкатегория «Разное»): "
                     f"{len(unclass)} операций на {-unclass['amount'].sum():.0f} руб.")

    top = exp_df.sort_values("amount").head(10)
    lines.append("Крупнейшие разовые расходы:")
    for r in top.itertuples():
        desc = r.description or r.category
        lines.append(f"  {pd.Timestamp(r.dt):%Y-%m-%d} {desc}: {-r.amount:.0f}")

    return "\n".join(lines)


def stream_chat(history, context, model=DEFAULT_MODEL):
    """Стримит ответ локальной LLM по истории диалога."""
    from ollama import Client

    client = Client(host=OLLAMA_HOST, timeout=600)
    messages = [{"role": "system", "content": SYSTEM_TEMPLATE.format(context=context)}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history[-MAX_HISTORY:]]
    try:
        stream = client.chat(model=model, messages=messages, stream=True,
                             think=False, options={"temperature": 0.4})
    except TypeError:
        stream = client.chat(model=model, messages=messages, stream=True,
                             options={"temperature": 0.4})
    for chunk in stream:
        msg = chunk["message"]
        delta = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
        if delta:
            yield delta
