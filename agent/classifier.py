import json

from . import llm, mcc as mcc_ref, storage
from .categories import load_categories, tree_lines, validate_assignment
from .config import BATCH_SIZE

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
    # Банки часто отдают названия торговых точек латиницей — без этих ключей
    # знакомые магазины не ловились правилами и уходили в LLM за деньги.
    "magnit": ("Продукты", "Магнит"),
    "pyaterochka": ("Продукты", "Пятерочка"),
    "perekrestok": ("Продукты", "Перекресток"),
    "chizhik": ("Продукты", "Чижик"),
    "lukoil": ("Транспорт", "Бензин"),
    "gazpromneft": ("Транспорт", "Бензин"),
    "rosneft": ("Транспорт", "Бензин"),
    "tatneft": ("Транспорт", "Бензин"),
    "azs": ("Транспорт", "Бензин"),
    "yandex.taxi": ("Транспорт", "Яндекс Такси"),
    "yandex taxi": ("Транспорт", "Яндекс Такси"),
    "citilink": ("Крупное_Разное", "DNS"),
    "apteka": ("Здоровье_Спорт", "Таблетки"),
    "pharmacy": ("Здоровье_Спорт", "Таблетки"),
    "vkusvill": ("Продукты", "Разное"),
    "supermarket": ("Продукты", "Разное"),
    "restaurant": ("Рестораны и доставка", "Ресторан"),
    "coffee": ("Рестораны и доставка", "Ресторан"),
    "kofe": ("Рестораны и доставка", "Ресторан"),
}

SYSTEM_PROMPT = (
    "Ты — локальный агент классификации банковских операций. "
    "Отвечай только валидным JSON без пояснений и без markdown."
)


# Подкатегории-заглушки: как ключ правила бесполезны и опасны — они есть почти
# в каждой категории, а банк ставит «Разное» в собственную колонку категории,
# из-за чего любая такая операция уезжала в последнюю категорию справочника.
GENERIC_SUBS = {"разное", "прочее", "другое"}


def build_rules(expense_tree, income_tree, user_rules=None):
    """Собирает словари правил: точные (strong) и расплывчатые (weak).

    Правила человека идут первыми и потому побеждают встроенные: если он завёл
    «магнит → Красота», спорить с ним справочником неправильно. Внутри каждой
    группы порядок по длине ключа — длинное совпадение точнее короткого
    («магнит косметик» должен выиграть у «магнит»).
    """
    strong, weak = {}, {}
    for cat in expense_tree:
        for sub in cat.get("subcategories", []):
            if sub.lower() in GENERIC_SUBS:
                continue
            strong[sub.lower()] = (cat["name"], sub, "rule")
    for key, val in EXTRA_SYNONYMS.items():
        if val[1] == "Разное":
            weak[key] = val
        else:
            strong[key] = (val[0], val[1], "rule")

    by_length = lambda kv: len(kv[0])  # noqa: E731
    merged = {}
    for key, val in sorted((user_rules or {}).items(), key=by_length, reverse=True):
        merged[key] = (val[0], val[1], "user_rule")
    for key, val in sorted(strong.items(), key=by_length, reverse=True):
        merged.setdefault(key, val)
    weak = dict(sorted(weak.items(), key=by_length, reverse=True))
    return merged, weak


def rule_classify(description, bank_category, amount, rules, mcc=""):
    """Возвращает (категория, подкатегория, источник).

    Источник: rule — точное текстовое правило; mcc — код типа торговой точки;
    weak — расплывчатое совпадение; none — не определено. В LLM уходят только
    weak и none: там, где сработал MCC, модель не добавит знания.
    """
    text = f"{description} {bank_category}".lower().replace("ё", "е")
    if amount > 0:
        if "зарплат" in text:
            return "Доходы", "Зарплата", "rule"
        if "кэшбэк" in text or "кешбек" in text:
            return "Доходы", "Кэшбэк", "rule"
        if "процент" in text:
            return "Доходы", "Проценты", "rule"
        if "перевод" in text:
            return "Доходы", "Переводы", "rule"
        return "Доходы", "Разное", "none"
    strong, weak = rules
    for key, val in strong.items():
        if key in text:
            return val[0], val[1], val[2]
    hit = mcc_ref.lookup(mcc)
    if hit:
        return hit[0], hit[1], "mcc"
    for key, val in weak.items():
        if key in text:
            return val[0], val[1], "weak"
    if "перевод" in text:
        return "Переводы", "Разное", "weak"
    return "Крупное_Разное", "Разное", "none"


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
        "Справочник категорий расходов:\n" + tree_lines(expense_tree) + "\n\n"
        "Справочник категорий доходов:\n" + tree_lines(income_tree) + "\n\n"
        "Правила:\n"
        "- если сумма > 0 — это доход, выбирай из справочника доходов;\n"
        "- если сумма < 0 — это расход, выбирай из справочника расходов;\n"
        "- категория и подкатегория должны быть строго из справочника.\n"
        'Верни только JSON вида {"results": [{"id": 1, "category": "...", "subcategory": "..."}]}.\n\n'
        "Транзакции:\n" + json.dumps(txs, ensure_ascii=False)
    )


def classify(df, use_llm=True, provider=None, model=None, progress_cb=None, use_memory=True):
    """Классифицирует транзакции по каскаду: память → правила → MCC → LLM.

    Возвращает (df с колонками category/subcategory/risk, статистика).
    Статистика: llm_used, error, sources (сколько операций дал каждый источник),
    usage (токены) и cost_usd.

    risk: "" — определено детерминированно; "средний" — решение LLM;
    "высокий" — подкатегория осталась «Разное», нужна проверка человеком.
    """
    expense_tree, income_tree = load_categories()
    rules = build_rules(expense_tree, income_tree, storage.user_rules())
    df = df.copy().reset_index(drop=True)

    memory = storage.learned_map() if use_memory else {}
    keys = [storage.normalize_key(d) for d in df["description"]]

    triples, hit_keys = [], []
    for i, r in enumerate(df.itertuples()):
        remembered = memory.get(keys[i])
        if remembered:
            triples.append((remembered[0], remembered[1], "memory"))
            hit_keys.append(keys[i])
        else:
            triples.append(rule_classify(r.description, r.bank_category, r.amount, rules, r.mcc))
    if hit_keys:
        storage.bump_hits(hit_keys)

    df["category"] = [t[0] for t in triples]
    df["subcategory"] = [t[1] for t in triples]
    sources = [t[2] for t in triples]
    # В LLM идёт то, что не определено, и то, где MCC дал только категорию:
    # там модель ещё может уточнить подкатегорию. Точные попадания MCC
    # («Бензин», «Врачи») в модель не отправляем — она не добавит знания.
    uncertain_set = {
        i for i, t in enumerate(triples)
        if t[2] in ("weak", "none") or (t[2] == "mcc" and t[1] == "Разное")
    }

    stats = {
        "llm_used": False,
        "error": None,
        "sources": {},
        "usage": {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0},
        "cost_usd": 0.0,
    }

    def _finish(frame):
        risks = []
        for i, r in frame.iterrows():
            if r.subcategory == "Разное":
                risks.append("высокий")
            elif sources[i] == "llm":
                risks.append("средний")
            else:
                risks.append("")
        frame["risk"] = risks
        frame["source"] = sources
        counts = {}
        for s in sources:
            counts[s] = counts.get(s, 0) + 1
        stats["sources"] = counts
        return frame, stats

    if not use_llm:
        if progress_cb:
            progress_cb(len(df), len(df))
        return _finish(df)

    provider = llm.resolve_provider(provider)
    model = model or llm.default_model(provider)
    problem = llm.check(provider, model)
    if problem:
        stats["error"] = problem
        if progress_cb:
            progress_cb(len(df), len(df))
        return _finish(df)

    tree_map = {"income": income_tree, "expense": expense_tree}
    total = len(df)
    stats["llm_used"] = True

    uncertain = sorted(uncertain_set)
    if not uncertain:
        if progress_cb:
            progress_cb(total, total)
        return _finish(df)

    done = total - len(uncertain)
    error = None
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
            data, usage = llm.chat_json(
                SYSTEM_PROMPT,
                _user_prompt(batch, expense_tree, income_tree),
                provider=provider,
                model=model,
                schema=llm.CLASSIFY_SCHEMA,
            )
            for k in stats["usage"]:
                stats["usage"][k] += usage.get(k, 0)
            stats["cost_usd"] += llm.cost_usd(model, usage)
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
                    sources[i] = "llm"
                    if use_memory and valid[1] != "Разное":
                        # Запоминаем, чтобы такая же операция в следующем месяце
                        # разложилась бесплатно.
                        storage.learn(keys[i], valid[0], valid[1], "llm")
        except Exception as e:
            # Батч не удался — операции остаются на правилах; ошибку показываем
            # пользователю, чтобы молчаливый сбой платного API не остался незамеченным.
            if error is None:
                error = str(e)
        done += len(batch_df)
        if progress_cb:
            progress_cb(done, total)
    stats["error"] = error
    return _finish(df)
