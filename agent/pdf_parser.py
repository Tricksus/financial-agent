"""Разбор банковских выписок в PDF.

Вёрстка у каждого банка своя, поэтому парсер не привязан ни к одному формату.
Работаем от геометрии: pdfplumber отдаёт каждое слово с координатами, слова
собираются в строки по вертикали, а строка таблицы — в колонки по горизонтали.
Роли колонок («сумма», «остаток», «приход») берём из строки заголовка, сверяясь
со словарём синонимов: именно заголовок отличает сумму операции от остатка на
счёте, а без него любая эвристика рано или поздно запишет баланс в траты.

Если заголовок не найден (встречается в коротких справках), включается запасной
разбор: дата в начале строки, первая денежная величина — сумма операции.

Возвращаемая таблица совпадает по колонкам с разбором xlsx, поэтому дальше по
конвейеру — классификация, аналитика, база — ничего не знает про формат файла.
"""

import re
from datetime import datetime

import pandas as pd

# --- словарь ролей колонок -------------------------------------------------
# Ключ — роль, значение — куски заголовков, по которым она узнаётся. Сравнение
# идёт по вхождению подстроки, поэтому «дата» ловит и «ДАТА ОПЕРАЦИИ».
COLUMN_ROLES = {
    "date": ("дата", "date"),
    "description": (
        "описание", "назначение", "операция", "детали", "контрагент",
        "комментарий", "получатель", "место", "description", "details",
    ),
    "category": ("категория", "category"),
    "income": ("приход", "поступлен", "зачислен", "кредит", "credit"),
    "expense": ("расход", "списан", "дебет", "debit"),
    "amount": ("сумма", "amount", "оборот"),
    "balance": ("остаток", "баланс", "balance"),
    "mcc": ("mcc", "мсс"),
    "card": ("карта", "карты"),
    "currency": ("валюта",),
    "status": ("статус", "status"),
}

# Строки с такими словами — не операции, а итоги и служебные пометки.
SKIP_MARKERS = ("итого", "всего", "входящий остаток", "исходящий остаток", "продолжение")

# Операция ещё не проведена — в xlsx такие отсеивает фильтр «Статус = OK»,
# в PDF колонки статуса может не быть, поэтому ловим по тексту.
PENDING_MARKERS = ("в обработке", "обработка", "ожидает", "hold", "отменен", "отменён", "отклонен")

# Слова, по которым операцию без явного знака относим к доходам.
INCOME_HINTS = (
    "зарплат", "аванс", "перевод от", "возврат", "пополнение", "зачислен",
    "кэшбэк", "кешбэк", "cashback", "проценты", "дивиденд", "refund",
)

MONTHS = {
    "янв": 1, "фев": 2, "мар": 3, "апр": 4, "мая": 5, "май": 5, "июн": 6,
    "июл": 7, "авг": 8, "сен": 9, "окт": 10, "ноя": 11, "дек": 12,
}

DATE_RE = re.compile(r"^(\d{1,2})[.\-/](\d{1,2})[.\-/](\d{2,4})$")
ISO_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
TEXT_DATE_RE = re.compile(r"^(\d{1,2})\s+([а-яё]{3,})\.?\s+(\d{4})$", re.I)
# Денежная величина: пробелы-разделители тысяч уже склеены вызывающим кодом.
MONEY_RE = re.compile(r"^[+\-−–(]?\s*\d[\d\s ]*([.,]\d{1,2})?\s*[)]?\s*(₽|руб\.?|rub|\$|€)?$", re.I)
CARD_RE = re.compile(r"[*•·]{1,4}\s?(\d{4})")
MCC_RE = re.compile(r"\bMCC\s*[:№]?\s*(\d{4})\b", re.I)
CURRENCY_RE = re.compile(r"(₽|руб\.?|rub|\$|€|usd|eur)", re.I)


def _role_of(title):
    """Определяет роль колонки по её заголовку."""
    low = title.lower().replace("ё", "е")
    for role, keys in COLUMN_ROLES.items():
        for key in keys:
            if key.replace("ё", "е") in low:
                return role
    return None


def parse_date(token):
    """Разбирает дату в любом из встречающихся в выписках написаний."""
    token = (token or "").strip()
    m = DATE_RE.match(token)
    if m:
        day, month, year = (int(x) for x in m.groups())
        if year < 100:
            year += 2000
        try:
            return datetime(year, month, day)
        except ValueError:
            return None
    m = ISO_RE.match(token)
    if m:
        year, month, day = (int(x) for x in m.groups())
        try:
            return datetime(year, month, day)
        except ValueError:
            return None
    m = TEXT_DATE_RE.match(token)
    if m:
        day, name, year = m.group(1), m.group(2).lower()[:3], m.group(3)
        month = MONTHS.get(name)
        if month:
            try:
                return datetime(int(year), month, int(day))
            except ValueError:
                return None
    return None


def parse_money(text):
    """Превращает «1 234,56 ₽», «-1.234,56», «(450,00)» в число.

    Знак возвращается вместе с величиной: минус, длинное тире и скобки означают
    списание. Отсутствие знака здесь не трактуем — это решает вызывающий код по
    колонке, в которую попала сумма.
    """
    if not text:
        return None
    s = str(text).replace(" ", " ").strip()
    negative = s.startswith("(") and s.endswith(")")
    s = CURRENCY_RE.sub("", s).strip()
    s = s.replace("(", "").replace(")", "")
    if s[:1] in "-−–":
        negative = True
        s = s[1:]
    elif s.startswith("+"):
        s = s[1:]
    s = s.replace(" ", "")
    if not s:
        return None
    # Разделители: «1 234,56» и «1,234.56» — последний знак препинания дробный.
    if "," in s and "." in s:
        s = s.replace("," if s.rfind(",") < s.rfind(".") else ".", "")
    s = s.replace(",", ".")
    try:
        value = float(s)
    except ValueError:
        return None
    return -value if negative else value


def _looks_like_money(text):
    s = str(text).replace(" ", " ").strip()
    return bool(s) and bool(MONEY_RE.match(s)) and any(ch.isdigit() for ch in s)


def _clean_words(words):
    """Чистит текст слов от мусора, который остаётся после извлечения.

    Если в шрифте нет глифа (частый случай с «₽»), на его месте приходит
    управляющий символ. Оставленный в строке, он ломает разбор суммы: «1 234,56»
    с хвостом \\x00 перестаёт выглядеть числом.
    """
    cleaned = []
    for word in words:
        text = "".join(
            ch for ch in str(word.get("text", "")) if ch.isprintable() or ch.isspace()
        ).replace("\xa0", " ").strip()
        if text:
            item = dict(word)
            item["text"] = text
            cleaned.append(item)
    return cleaned


def _group_lines(words, tolerance=3.0):
    """Собирает слова в визуальные строки по вертикальной координате."""
    lines = []
    for word in sorted(words, key=lambda w: (round(w["top"], 1), w["x0"])):
        if lines and abs(word["top"] - lines[-1][0]) <= tolerance:
            lines[-1][1].append(word)
        else:
            lines.append([word["top"], [word]])
    return [sorted(items, key=lambda w: w["x0"]) for _, items in lines]


def _find_header(lines):
    """Ищет строку заголовка таблицы и возвращает колонки с границами.

    Заголовком считаем строку, где опознано не меньше двух ролей и есть дата или
    сумма — иначе за него сойдёт шапка с адресом банка.
    """
    for index, line in enumerate(lines):
        cells = _merge_cells(line)
        roles = [(_role_of(text), x0, x1) for text, x0, x1 in cells]
        known = [r for r in roles if r[0]]
        if len(known) < 2:
            continue
        names = {r[0] for r in known}
        if not (names & {"date", "amount", "income", "expense"}):
            continue
        columns = []
        for i, (role, x0, x1) in enumerate(roles):
            if not role:
                continue
            start = x0 - 4
            if columns:
                start = (columns[-1]["x1_raw"] + x0) / 2
            columns.append({"role": role, "start": start, "x1_raw": x1, "end": None})
        for i, col in enumerate(columns):
            col["end"] = columns[i + 1]["start"] if i + 1 < len(columns) else float("inf")
        return index, columns
    return None, None


def _merge_cells(line, gap=6.0):
    """Склеивает соседние слова в ячейки: пробел внутри «1 234,56» не разрыв.

    Возвращает список (текст, x0, x1).
    """
    cells = []
    for word in line:
        if cells and word["x0"] - cells[-1][2] <= gap:
            cells[-1][0] += " " + word["text"]
            cells[-1][2] = word["x1"]
        else:
            cells.append([word["text"], word["x0"], word["x1"]])
    return [(text, x0, x1) for text, x0, x1 in cells]


def _split_by_columns(line, columns):
    """Раскладывает слова строки по колонкам заголовка."""
    buckets = {i: [] for i in range(len(columns))}
    for word in line:
        center = (word["x0"] + word["x1"]) / 2
        for i, col in enumerate(columns):
            if col["start"] <= center < col["end"]:
                buckets[i].append(word)
                break
    return {i: " ".join(w["text"] for w in words) for i, words in buckets.items()}


def _cell(values, columns, role):
    """Значение первой колонки указанной роли."""
    for i, col in enumerate(columns):
        if col["role"] == role:
            text = values.get(i, "").strip()
            if text:
                return text
    return ""


def _amount_cell(values, columns):
    """Сумма операции с учётом ролей колонок.

    Порядок разбора важен. Отдельные колонки прихода и расхода дают знак сами.
    Если колонка суммы одна — берём её. Если их несколько (сумма в валюте
    операции и в валюте счёта), берём правую: она в валюте счёта.
    """
    income = _cell(values, columns, "income")
    expense = _cell(values, columns, "expense")
    if income and _looks_like_money(income):
        value = parse_money(income)
        return abs(value) if value is not None else None
    if expense and _looks_like_money(expense):
        value = parse_money(expense)
        return -abs(value) if value is not None else None

    best = None
    for i, col in enumerate(columns):
        if col["role"] != "amount":
            continue
        text = values.get(i, "").strip()
        if text and _looks_like_money(text):
            best = text
    return parse_money(best) if best else None


def _fallback_row(cells):
    """Разбор строки без заголовка: дата в начале, первая сумма — сумма операции.

    Первая, а не последняя: справа обычно печатают остаток на счёте.
    """
    dt = parse_date(cells[0][0]) if cells else None
    if dt is None:
        return None
    money_cells = [text for text, _, _ in cells[1:] if _looks_like_money(text)]
    if not money_cells:
        return None
    amount = parse_money(money_cells[0])
    if amount is None:
        return None
    words = [text for text, _, _ in cells[1:] if not _looks_like_money(text)]
    return {"dt": dt, "amount": amount, "description": " ".join(words).strip()}


def _sign(amount, description):
    """Доопределяет знак, если банк его не напечатал."""
    low = description.lower().replace("ё", "е")
    positive = any(hint.replace("ё", "е") in low for hint in INCOME_HINTS)
    return abs(amount) if positive else -abs(amount)


def extract_rows(source):
    """Достаёт операции из PDF. Возвращает список словарей."""
    import pdfplumber

    rows = []
    with pdfplumber.open(source) as pdf:
        for page in pdf.pages:
            words = _clean_words(page.extract_words(use_text_flow=False, keep_blank_chars=False))
            if not words:
                continue
            lines = _group_lines(words)
            header_index, columns = _find_header(lines)
            body = lines[header_index + 1:] if columns else lines
            rows.extend(_rows_from_lines(body, columns))
    return rows


def _rows_from_lines(lines, columns):
    """Проходит строки таблицы, склеивая переносы описания с операцией."""
    rows = []
    for line in lines:
        cells = _merge_cells(line)
        if not cells:
            continue
        text_all = " ".join(text for text, _, _ in cells)
        low = text_all.lower().replace("ё", "е")
        if any(marker.replace("ё", "е") in low for marker in SKIP_MARKERS):
            continue

        if columns:
            values = _split_by_columns(line, columns)
            date_text = _cell(values, columns, "date")
            dt = parse_date(date_text.split()[0]) if date_text else None
            if dt is None:
                # Строки без даты — перенос описания предыдущей операции.
                _append_tail(rows, _cell(values, columns, "description") or text_all)
                continue
            amount = _amount_cell(values, columns)
            if amount is None:
                continue
            description = _cell(values, columns, "description")
            rows.append(
                {
                    "dt": dt,
                    "amount": amount,
                    "description": description,
                    "bank_category": _cell(values, columns, "category"),
                    "mcc": _cell(values, columns, "mcc"),
                    "card": _cell(values, columns, "card"),
                    "status": _cell(values, columns, "status"),
                    "explicit_sign": _has_sign(values, columns),
                }
            )
        else:
            row = _fallback_row(cells)
            if row is None:
                _append_tail(rows, text_all)
                continue
            row.update({"bank_category": "", "mcc": "", "card": "", "status": ""})
            row["explicit_sign"] = _fallback_has_sign(cells)
            rows.append(row)
    return rows


def _has_sign(values, columns):
    """Был ли знак напечатан явно — плюсом, минусом или отдельной колонкой."""
    for role in ("income", "expense"):
        if _cell(values, columns, role):
            return True
    for i, col in enumerate(columns):
        if col["role"] == "amount":
            text = values.get(i, "").strip()
            if text[:1] in "+-−–(" or text.endswith(")"):
                return True
    return False


def _fallback_has_sign(cells):
    for text, _, _ in cells[1:]:
        if _looks_like_money(text) and (text.strip()[:1] in "+-−–(" or text.strip().endswith(")")):
            return True
    return False


def _append_tail(rows, tail):
    """Дописывает перенос строки к описанию последней операции."""
    tail = (tail or "").strip()
    if not rows or not tail:
        return
    if any(marker in tail.lower() for marker in SKIP_MARKERS):
        return
    rows[-1]["description"] = (rows[-1]["description"] + " " + tail).strip()


def parse_pdf(source, source_name=""):
    """Разбирает выписку PDF в таблицу того же вида, что и разбор xlsx."""
    rows = extract_rows(source)
    if not rows:
        raise ValueError(
            "В PDF не найдено ни одной операции. "
            "Возможно, это скан без текстового слоя — такой файл нужно сначала распознать."
        )

    prepared = []
    for row in rows:
        description = " ".join(str(row.get("description", "")).split())
        status = str(row.get("status", "")).lower()
        haystack = f"{description} {status}".lower().replace("ё", "е")
        if any(m.replace("ё", "е") in haystack for m in PENDING_MARKERS):
            continue
        amount = row["amount"]
        if not row.get("explicit_sign"):
            amount = _sign(amount, description)
        if not amount:
            continue

        card = ""
        match = CARD_RE.search(description) or CARD_RE.search(str(row.get("card", "")))
        if match:
            card = "*" + match.group(1)
        elif row.get("card"):
            digits = re.sub(r"\D", "", str(row["card"]))
            card = "*" + digits[-4:] if len(digits) >= 4 else ""

        mcc = re.sub(r"\D", "", str(row.get("mcc", "")))
        if not mcc:
            match = MCC_RE.search(description)
            mcc = match.group(1) if match else ""

        prepared.append(
            {
                "dt": row["dt"],
                "amount": float(amount),
                "type": "income" if amount > 0 else "expense",
                "description": description,
                "bank_category": " ".join(str(row.get("bank_category", "")).split()),
                "mcc": mcc[:4],
                "card": card,
                "source_file": source_name,
            }
        )

    if not prepared:
        raise ValueError("В PDF найдены строки, но ни одной проведённой операции.")

    df = pd.DataFrame(prepared)
    df["dt"] = pd.to_datetime(df["dt"])
    return df[
        ["dt", "amount", "type", "description", "bank_category", "mcc", "card", "source_file"]
    ].reset_index(drop=True)
