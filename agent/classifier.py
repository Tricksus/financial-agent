import json
import re

from .categories import load_categories, tree_lines, validate_assignment
from .config import BATCH_SIZE, DEFAULT_MODEL, OLLAMA_HOST

EXTRA_SYNONYMS = {
    "ozon": ("Маркетплейсы", "Ozon.ru"),
    "озон": ("Маркетплейсы", "Ozon.ru"),
    "wildberries": ("Маркетплейсы", "WILDBERRIES"),
    "вайлдберриз": ("Маркетплейсы", "WILDBERRIES"),
    "яндекс такси": ("Транспорт", "Яндекс Такси"),
    "такси": ("Транспорт", "Яндекс Такси"),
    "steam": ("Развлечения", "Стим"),
    "аптека": ("Здоровье_Спорт", "Таблетки"),
    "жкх": ("Ежемесячное", "ЖКХ"),
    "фкр": ("Ежемесячное", "ЖКХ"),
    "управляющая компания": ("Ежемесячное", "ЖКХ"),
    "мтс": ("Ежемесячное", "Мобильная связь"),
    "билайн": ("Ежемесячное", "Мобильная связь"),
    "мегафон": ("Ежемесячное", "Мобильная связь"),
    "теле2": ("Ежемесячное", "Мобильная связь"),
    "32links": ("Подписки", "ВПН"),
    "ситилинк": ("Крупное_Разное", "DNS"),
    "кофейня": ("Рестораны и доставка", "Ресторан"),
    "кофе ": ("Рестораны и доставка", "Ресторан"),
    "шаурм": ("Рестораны и доставка", "Шаурмичка"),
    "пицц": ("Рестораны и доставка", "Пиццерия"),
    "ролл": ("Рестораны и доставка", "Роллы"),
    "суши": ("Рестораны и доставка", "Роллы"),
    "бургер": ("Рестораны и доставка", "Бургерная"),
    "продуктов": ("Продукты", "Разное"),
    "супермаркет": ("Продукты", "Разное"),
    "магнит косметик": ("Красота", "Магнит Костметик"),
    "зоомагазин": ("Миси", "Корм"),
    "ветеринар": ("Миси", "Ветеринар"),
    "животн": ("Миси", "Разное"),
    "бензин": ("Транспорт", "Бензин"),
    "заправк": ("Транспорт", "Бензин"),
    "лукойл": ("Транспорт", "Бензин"),
    "парковк": ("Транспорт", "Парковка"),
    "мойка": ("Транспорт", "Мойка"),
    "кинотеатр": ("Развлечения", "Кино"),
    "кино": ("Развлечения", "Кино"),
    "музей": ("Развлечения", "Музей"),
    "концерт": ("Развлечения", "Концерт"),
    "квиз": ("Развлечения", "Квиз"),
    "ivi": ("Подписки", "Иви"),
    "кинопоиск": ("Подписки", "Яндекс Плюс"),
    "яндекс плюс": ("Подписки", "Яндекс Плюс"),
    "boosty": ("Подписки", "Boosty.to"),
    "telegram": ("Подписки", "Телега"),
    "телеграм": ("Подписки", "Телега"),
    "тинькофф": ("Подписки", "Тинька"),
    "спортзал": ("Здоровье_Спорт", "Абонемент в спортзал"),
    "фитнес": ("Здоровье_Спорт", "Абонемент в спортзал"),
    "инвитро": ("Здоровье_Спорт", "Анализы"),
    "анализ": ("Здоровье_Спорт", "Анализы"),
    "клиник": ("Здоровье_Спорт", "Врачи"),
    "врач": ("Здоровье_Спорт", "Врачи"),
    "красное белое": ("Вредности", "Алкоголь"),
    "красное и белое": ("Вредности", "Алкоголь"),
    "яндекс еда": ("Рестораны и доставка", "Доставка еды"),
    "delivery club": ("Рестораны и доставка", "Доставка еды"),
    "бристоль": ("Вредности", "Алкоголь"),
    "алкоголь": ("Вредности", "Алкоголь"),
    "вино": ("Вредности", "Алкоголь"),
    "пиво": ("Вредности", "Алкоголь"),
}

SYSTEM_PROMPT = (
    "Ты — локальный агент классификации банковских операций. "
    "Отвечай только валидным JSON без пояснений и без markdown."
)


def build_rules(expense_tree, income_tree):
    strong, weak = {}, {}
    for cat in expense_tree:
        for sub in cat.get("subcategories", []):
            strong[sub.lower()] = (cat["name"], sub)
    for key, val in EXTRA_SYNONYMS.items():
        (weak if val[1] == "Разное" else strong)[key] = val
    strong = dict(sorted(strong.items(), key=lambda kv: len(kv[0]), reverse=True))
    weak = dict(sorted(weak.items(), key=lambda kv: len(kv[0]), reverse=True))
    return strong, weak


def rule_classify(description, bank_category, amount, rules):
    text = f"{description} {bank_category}".lower().replace("ё", "е")
    if amount > 0:
        if "зарплат" in text:
            return "Доходы", "Зарплата"
        if "кэшбэк" in text or "кешбек" in text:
            return "Доходы", "Кэшбэк"
        if "процент" in text:
            return "Доходы", "Проценты"
        return "Доходы", "Переводы" if "перевод" in text else "Разное"
    strong, weak = rules
    for key, val in strong.items():
        if key in text:
            return val
    for key, val in weak.items():
        if key in text:
            return val
    if "перевод" in text:
        return "Переводы", "Разное"
    return "Крупное_Разное", "Разное"


def _client():
    try:
        from ollama import Client

        c = Client(host=OLLAMA_HOST, timeout=300)
        c.list()
        return c
    except Exception:
        return None


def _extract_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("нет JSON в ответе модели")
    return json.loads(m.group(0))


def _user_prompt(batch, expense_tree, income_tree):
    txs = [
        {
            "id": t["id"],
            "описание": t["description"],
            "категория_банка": t["bank_category"],
            "mcc": t["mcc"],
            "сумма": t["amount"],
        }
        for t in batch
    ]
    return (
        "/no_think\n"
        "Справочник категорий расходов:\n" + tree_lines(expense_tree) + "\n\n"
        "Справочник категорий доходов:\n" + tree_lines(income_tree) + "\n\n"
        "Правила:\n"
        "- если сумма > 0 — это доход, выбирай из справочника доходов;\n"
        "- если сумма < 0 — это расход, выбирай из справочника расходов;\n"
        "- категория и подкатегория должны быть строго из справочника.\n"
        'Верни только JSON вида {"results": [{"id": 1, "category": "...", "subcategory": "..."}]}.\n\n'
        "Транзакции:\n" + json.dumps(txs, ensure_ascii=False)
    )


def classify(df, use_llm=True, model=DEFAULT_MODEL, progress_cb=None):
    """Классифицирует транзакции: сначала правила, затем (опционально) LLM.

    Возвращает (df с колонками category/subcategory/risk, использовалась ли LLM).
    risk: "" — правило дало точную подкатегорию; "средний" — определила LLM;
    "высокий" — осталась подкатегория "Разное" (нужна проверка).
    """
    expense_tree, income_tree = load_categories()
    rules = build_rules(expense_tree, income_tree)
    df = df.copy().reset_index(drop=True)

    pairs = [rule_classify(r.description, r.bank_category, r.amount, rules) for r in df.itertuples()]
    df["category"] = [p[0] for p in pairs]
    df["subcategory"] = [p[1] for p in pairs]
    uncertain_set = {i for i, p in enumerate(pairs) if p[1] == "Разное"}

    def _apply_risk(frame):
        risks = []
        for i, r in frame.iterrows():
            if r.subcategory == "Разное":
                risks.append("высокий")
            elif i in uncertain_set:
                risks.append("средний")
            else:
                risks.append("")
        frame["risk"] = risks
        return frame

    client = _client() if use_llm else None
    if client is None:
        if progress_cb:
            progress_cb(len(df), len(df))
        return _apply_risk(df), False

    tree_map = {"income": income_tree, "expense": expense_tree}
    total = len(df)

    uncertain = sorted(uncertain_set)
    if not uncertain:
        if progress_cb:
            progress_cb(total, total)
        return _apply_risk(df), True

    done = total - len(uncertain)
    if progress_cb:
        progress_cb(done, total)
    for start in range(0, len(uncertain), BATCH_SIZE):
        idxs = uncertain[start:start + BATCH_SIZE]
        batch_df = df.iloc[idxs]
        batch = [
            {
                "id": int(i),
                "description": r.description,
                "bank_category": r.bank_category,
                "mcc": r.mcc,
                "amount": float(r.amount),
            }
            for i, r in batch_df.iterrows()
        ]
        try:
            resp = client.chat(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": _user_prompt(batch, expense_tree, income_tree)},
                ],
                format="json",
                options={"temperature": 0.1},
            )
            data = _extract_json(resp["message"]["content"])
            by_id = {}
            for item in data.get("results", []):
                try:
                    by_id[int(item["id"])] = item
                except (KeyError, TypeError, ValueError):
                    continue
            for i, r in batch_df.iterrows():
                res = by_id.get(int(i))
                if not res:
                    continue
                valid = validate_assignment(
                    tree_map[r.type], str(res.get("category", "")), str(res.get("subcategory", ""))
                )
                if valid:
                    df.loc[i, ["category", "subcategory"]] = valid
        except Exception:
            pass
        done += len(batch_df)
        if progress_cb:
            progress_cb(done, total)
    return _apply_risk(df), True
