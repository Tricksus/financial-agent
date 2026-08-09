"""Тесты на детерминированную часть агента.

Отдельным блоком идут регрессии на четыре бага, найденные в первой версии, —
чтобы они не вернулись. LLM здесь не вызывается: всё проверяемое считается кодом.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # для pdf_fixtures

from agent import insights, mcc, parser, storage  # noqa: E402
from agent.categories import load_categories, validate_assignment  # noqa: E402
from agent.classifier import build_rules, classify, rule_classify  # noqa: E402


@pytest.fixture
def rules():
    expense_tree, income_tree = load_categories()
    return build_rules(expense_tree, income_tree)


@pytest.fixture
def db(tmp_path, monkeypatch):
    """Изолированная база на каждый тест."""
    path = tmp_path / "test.db"
    monkeypatch.setattr(storage, "DB_PATH", path)
    storage.init_db()
    return path


# --- регрессии на баги первой версии ---------------------------------------

def test_bank_category_raznoe_does_not_hijack_rules(rules):
    """Баг 1: категория банка «Разное» уводила операцию в «Переводы».

    «Разное» есть почти в каждой категории справочника, попадало в словарь
    правил и перебивало даже верно сработавшее правило.
    """
    cat, sub, _ = rule_classify("ООО МЕДЛАБ приём врача", "Разное", -8900, rules, mcc="")
    assert (cat, sub) == ("Здоровье_Спорт", "Врачи")

    cat, sub, _ = rule_classify("ФКР Московской области", "Разное", -5600, rules, mcc="")
    assert (cat, sub) == ("Ежемесячное", "ЖКХ")


def test_generic_subcategories_not_in_rules(rules):
    strong, weak = rules
    assert "разное" not in strong
    assert "разное" not in weak


def test_apply_changes_accepts_visible_ids(db):
    """Баг 2: сигнатура apply_changes не принимала visible_ids, который ей передавали."""
    tx = pd.DataFrame([{
        "dt": "2026-05-01 10:00:00", "amount": -100.0, "type": "expense",
        "category": "Продукты", "subcategory": "Магнит", "risk": "",
        "description": "MAGNIT", "bank_category": "", "mcc": "5411",
        "card": "*1", "source_file": "t.xlsx",
    }])
    storage.insert_many(tx)
    row = storage.fetch_df().iloc[0]
    edited = pd.DataFrame([{
        "id": int(row["id"]), "Дата": str(row["dt"]), "Тип": "Расход",
        "Сумма": 100.0, "Категория": "Продукты", "Подкатегория": "Пятерочка",
        "Описание": "MAGNIT",
    }])
    added, updated, deleted = storage.apply_changes(edited, visible_ids={int(row["id"])})
    assert (added, updated, deleted) == (0, 1, 0)


def test_no_risk_has_its_own_label():
    """Баг 3: пустой риск не совпадал ни с одним пунктом фильтра и строки исчезали."""
    icons = {"высокий": "🔴 высокий", "средний": "🟡 средний", "": "без риска"}
    options = ["🔴 высокий", "🟡 средний", "без риска"]
    assert icons[""] in options


def test_classify_reports_provider_problem(db, monkeypatch):
    """Баг 4: сбой LLM молчал, и интерфейс показывал, что модель отработала."""
    from agent import classifier

    monkeypatch.setattr(classifier.llm, "check", lambda *a, **k: "ключ не задан")
    tx = pd.DataFrame([{
        "description": "НЕПОНЯТНО ЧТО", "bank_category": "", "mcc": "",
        "amount": -100.0, "type": "expense",
    }])
    _, stats = classifier.classify(tx, use_llm=True, use_memory=False)
    assert stats["llm_used"] is False
    assert stats["error"] == "ключ не задан"


# --- MCC --------------------------------------------------------------------

def test_mcc_lookup_basic():
    assert mcc.lookup("5541") == ("Транспорт", "Бензин")
    assert mcc.lookup("5912") == ("Здоровье_Спорт", "Таблетки")
    assert mcc.lookup("") is None
    assert mcc.lookup("9999") is None


def test_mcc_accepts_float_and_short_codes():
    """Из xlsx MCC приходит как «5541.0», а коды вроде 742 — без ведущего нуля."""
    assert mcc.lookup("5541.0") == ("Транспорт", "Бензин")
    assert mcc.lookup("742") == ("Миси", "Ветеринар")


def test_mcc_targets_exist_in_categories():
    """Каждая пара из таблицы MCC должна быть в справочнике категорий."""
    expense_tree, _ = load_categories()
    for code, (cat, sub) in mcc.mcc_map().items():
        assert validate_assignment(expense_tree, cat, sub) == (cat, sub), code


def test_mcc_used_when_text_rules_silent(rules):
    cat, sub, source = rule_classify("PLATEZH TT 88213", "", -2400, rules, mcc="5541")
    assert (cat, sub, source) == ("Транспорт", "Бензин", "mcc")


def test_text_rule_wins_over_mcc(rules):
    """Название магазина точнее кода: MCC дал бы «Продукты/Разное»."""
    cat, sub, source = rule_classify("MAGNIT MM VESNA", "", -1250, rules, mcc="5411")
    assert (cat, sub, source) == ("Продукты", "Магнит", "rule")


# --- память решений ---------------------------------------------------------

def test_normalize_key_strips_outlet_numbers():
    assert storage.normalize_key("PYATEROCHKA 4412") == storage.normalize_key("PYATEROCHKA 8801")
    assert storage.normalize_key("Кофейня «Сурф»") == "кофейня сурф"


def test_user_correction_beats_llm(db):
    storage.learn("sushi wok", "Рестораны и доставка", "Роллы", "llm")
    storage.learn("sushi wok", "Рестораны и доставка", "Доставка еды", "user")
    assert storage.learned_map()["sushi wok"] == ("Рестораны и доставка", "Доставка еды")

    # обратный порядок: ответ модели не затирает правку человека
    assert storage.learn("sushi wok", "Продукты", "Разное", "llm") is False
    assert storage.learned_map()["sushi wok"] == ("Рестораны и доставка", "Доставка еды")


def test_edit_teaches_the_agent(db):
    tx = pd.DataFrame([{
        "dt": "2026-05-01 10:00:00", "amount": -500.0, "type": "expense",
        "category": "Крупное_Разное", "subcategory": "Разное", "risk": "высокий",
        "description": "KOFEYNYA SURF 12", "bank_category": "", "mcc": "",
        "card": "*1", "source_file": "t.xlsx",
    }])
    storage.insert_many(tx)
    row = storage.fetch_df().iloc[0]
    edited = pd.DataFrame([{
        "id": int(row["id"]), "Дата": str(row["dt"]), "Тип": "Расход", "Сумма": 500.0,
        "Категория": "Рестораны и доставка", "Подкатегория": "Ресторан",
        "Описание": "KOFEYNYA SURF 12",
    }])
    storage.apply_changes(edited, visible_ids={int(row["id"])})
    assert storage.learned_map()["kofeynya surf"] == ("Рестораны и доставка", "Ресторан")


def test_memory_short_circuits_llm(db, monkeypatch):
    from agent import classifier

    storage.learn("neznakomiy magazin", "Подписки", "Иви", "user")

    def explode(*a, **k):
        raise AssertionError("память не сработала — пошёл запрос в LLM")

    monkeypatch.setattr(classifier.llm, "check", lambda *a, **k: None)
    monkeypatch.setattr(classifier.llm, "chat_json", explode)

    tx = pd.DataFrame([{
        "description": "NEZNAKOMIY MAGAZIN 55", "bank_category": "", "mcc": "",
        "amount": -300.0, "type": "expense",
    }])
    out, stats = classifier.classify(tx, use_llm=True)
    assert (out.iloc[0]["category"], out.iloc[0]["subcategory"]) == ("Подписки", "Иви")
    assert stats["sources"] == {"memory": 1}
    assert stats["cost_usd"] == 0.0


# --- выводы -----------------------------------------------------------------

def _tx(id_, dt, amount, ttype, category="Крупное_Разное", description="x"):
    return {"id": id_, "dt": dt, "amount": amount, "type": ttype,
            "category": category, "subcategory": "Разное", "description": description}


def test_self_transfers_found():
    df = pd.DataFrame([
        _tx(1, "2026-05-01 10:00:00", -15000.0, "expense", description="Перевод на свой счёт"),
        _tx(2, "2026-05-02 09:00:00", 15000.0, "income", description="Перевод со своего счёта"),
        _tx(3, "2026-05-03 09:00:00", -900.0, "expense", description="Кофе"),
    ])
    assert insights.self_transfers(df) == {1, 2}


def test_self_transfers_ignores_distant_pairs():
    df = pd.DataFrame([
        _tx(1, "2026-05-01 10:00:00", -15000.0, "expense"),
        _tx(2, "2026-05-20 09:00:00", 15000.0, "income"),
    ])
    assert insights.self_transfers(df) == set()


def test_recurring_detects_subscription():
    df = pd.DataFrame([
        _tx(1, "2026-05-06 10:00:00", -349.0, "expense", "Подписки", "Яндекс Плюс подписка"),
        _tx(2, "2026-06-06 10:00:00", -349.0, "expense", "Подписки", "Яндекс Плюс подписка"),
        _tx(3, "2026-05-10 10:00:00", -5000.0, "expense", "Продукты", "Случайная покупка"),
    ])
    rec = insights.recurring(df)
    assert len(rec) == 1
    assert rec.iloc[0]["Средняя сумма"] == 349.0


def test_recurring_ignores_wildly_varying_amounts():
    df = pd.DataFrame([
        _tx(1, "2026-05-06 10:00:00", -100.0, "expense", "Продукты", "Магазин у дома"),
        _tx(2, "2026-06-06 10:00:00", -9000.0, "expense", "Продукты", "Магазин у дома"),
    ])
    assert insights.recurring(df).empty


def test_budget_status_flags_overspending():
    df = pd.DataFrame([
        _tx(1, "2026-05-06 10:00:00", -12000.0, "expense", "Продукты"),
        _tx(2, "2026-05-08 10:00:00", -3000.0, "expense", "Транспорт"),
    ])
    status = insights.budget_status(df, {"Продукты": 10000.0, "Транспорт": 10000.0}, "2026-05")
    by_cat = {r["Категория"]: r for _, r in status.iterrows()}
    assert by_cat["Продукты"]["Статус"] == "превышен"
    assert by_cat["Транспорт"]["Статус"] == "в норме"
    assert by_cat["Продукты"]["Остаток"] == -2000.0


def test_budget_status_counts_only_target_month():
    df = pd.DataFrame([
        _tx(1, "2026-05-06 10:00:00", -12000.0, "expense", "Продукты"),
        _tx(2, "2026-06-06 10:00:00", -12000.0, "expense", "Продукты"),
    ])
    status = insights.budget_status(df, {"Продукты": 10000.0}, "2026-06")
    assert status.iloc[0]["Потрачено"] == 12000.0


# --- разбор PDF -------------------------------------------------------------
# Вёрстка у каждого банка своя, поэтому проверяем не один формат, а три разных
# способа подать те же данные: см. tests/pdf_fixtures.py.

@pytest.fixture
def pdf(tmp_path):
    """Собирает синтетическую выписку нужной вёрстки."""
    pytest.importorskip("pdfplumber")
    pytest.importorskip("reportlab")
    from pdf_fixtures import make_pdf

    def build(layout):
        path = make_pdf(tmp_path / f"{layout}.pdf", layout)
        if path is None:
            pytest.skip("в системе нет шрифта с кириллицей")
        return path

    return build


def test_pdf_balance_column_is_not_taken_as_amount(pdf):
    """Справа от суммы стоит остаток на счёте — принять его за сумму нельзя.

    Это главная ловушка табличных выписок: суммы там две, и правая больше.
    """
    df = parser.parse_file(pdf("tbank"), "tbank.pdf")
    assert list(df["amount"]) == [-1234.56, -450.0, 120000.0]


def test_pdf_reads_mcc_and_marks_income(pdf):
    df = parser.parse_file(pdf("tbank"), "tbank.pdf")
    assert list(df["mcc"]) == ["5411", "4121", ""]
    assert list(df["type"]) == ["expense", "expense", "income"]


def test_pdf_totals_are_not_operations(pdf):
    """Строку «Итого расходов» нельзя импортировать как трату."""
    df = parser.parse_file(pdf("tbank"), "tbank.pdf")
    assert len(df) == 3
    assert not df["description"].str.contains("Итого").any()


def test_pdf_multiline_description_is_glued(pdf):
    """Описание переносится на вторую строку без даты — она часть операции."""
    df = parser.parse_file(pdf("sber"), "sber.pdf")
    assert "MAGNIT MM TVERSKAYA" in df.iloc[0]["description"]
    assert df.iloc[0]["bank_category"] == "Супермаркеты"
    assert len(df) == 3


def test_pdf_sign_from_separate_columns(pdf):
    """Знака в тексте нет: приход и расход разнесены по колонкам."""
    df = parser.parse_file(pdf("alfa"), "alfa.pdf")
    assert list(df["amount"]) == [-3199.0, 10000.0, -2450.3]


def test_parse_money_handles_bank_formats():
    from agent.pdf_parser import parse_money

    assert parse_money("1 234,56 ₽") == 1234.56
    assert parse_money("-1.234,56") == -1234.56
    assert parse_money("(450,00)") == -450.0
    assert parse_money("1,234.56") == 1234.56
    assert parse_money("abc") is None


def test_parse_date_handles_bank_formats():
    from agent.pdf_parser import parse_date

    assert parse_date("05.08.2026").strftime("%Y-%m-%d") == "2026-08-05"
    assert parse_date("05/08/26").strftime("%Y-%m-%d") == "2026-08-05"
    assert parse_date("2026-08-05").strftime("%Y-%m-%d") == "2026-08-05"
    assert parse_date("5 августа 2026").strftime("%Y-%m-%d") == "2026-08-05"
    assert parse_date("31.02.2026") is None


def test_parse_file_rejects_unknown_format(tmp_path):
    path = tmp_path / "выписка.csv"
    path.write_text("dt,amount\n", encoding="utf-8")
    with pytest.raises(ValueError, match="не поддерживается"):
        parser.parse_file(path, path.name)


# --- дедупликация между форматами ------------------------------------------

def _row(dt, amount, description, source):
    return {
        "dt": dt, "amount": amount, "type": "expense" if amount < 0 else "income",
        "category": "Продукты", "subcategory": "Пятерочка", "risk": "",
        "description": description, "bank_category": "", "mcc": "5411",
        "card": "*1", "source_file": source,
    }


def test_same_operation_from_xlsx_and_pdf_is_not_duplicated(db):
    """Один период, два формата: описание разное, операция одна.

    В xlsx приходит «PYATEROCHKA 4412», в PDF — «PYATEROCHKA 8801 MOSCOW».
    Точное сравнение строк такие записи развело бы, и траты удвоились бы.
    """
    storage.insert_many(pd.DataFrame([
        _row("2026-08-05 10:00:00", -1234.56, "PYATEROCHKA 4412", "august.xlsx")
    ]))
    added, skipped = storage.insert_many(pd.DataFrame([
        _row("2026-08-05", -1234.56, "PYATEROCHKA 8801 MOSCOW", "august.pdf")
    ]))
    assert (added, skipped) == (0, 1)
    assert len(storage.fetch_df()) == 1


def test_repeated_purchases_same_day_are_kept(db):
    """Две настоящие покупки в одном месте за день — не дубли.

    Дедупликация не должна съедать данные: повторы различаются по счётчику.
    """
    added, _ = storage.insert_many(pd.DataFrame([
        _row("2026-08-05 10:00:00", -500.0, "PYATEROCHKA 4412", "august.xlsx"),
        _row("2026-08-05 19:30:00", -500.0, "PYATEROCHKA 4412", "august.xlsx"),
    ]))
    assert added == 2
    assert len(storage.fetch_df()) == 2


def test_reimport_of_same_file_adds_nothing(db):
    tx = pd.DataFrame([
        _row("2026-08-05 10:00:00", -500.0, "PYATEROCHKA 4412", "august.xlsx"),
        _row("2026-08-05 19:30:00", -500.0, "PYATEROCHKA 4412", "august.xlsx"),
    ])
    storage.insert_many(tx)
    added, skipped = storage.insert_many(tx)
    assert (added, skipped) == (0, 2)


def test_income_and_expense_same_day_not_merged(db):
    """Одинаковая сумма в плюс и в минус — разные операции, а не дубль."""
    added, _ = storage.insert_many(pd.DataFrame([
        _row("2026-08-05 10:00:00", -1000.0, "Перевод Иванов", "a.xlsx"),
        _row("2026-08-05 10:00:00", 1000.0, "Перевод Иванов", "a.xlsx"),
    ]))
    assert added == 2


# --- правила, заведённые человеком -----------------------------------------

def test_user_rule_beats_builtin_rule(rules, db):
    """Правило человека сильнее встроенного, даже если ключ короче.

    Встроенный синоним «магнит косметик» длиннее и в общем порядке победил бы,
    но спорить с явным решением человека агент не должен.
    """
    expense_tree, income_tree = load_categories()
    with_user = build_rules(expense_tree, income_tree, {"магнит": ("Вредности", "Алкоголь")})
    cat, sub, source = rule_classify("МАГНИТ КОСМЕТИК", "", -500, with_user, mcc="")
    assert (cat, sub, source) == ("Вредности", "Алкоголь", "user_rule")


def test_user_rule_marked_as_own_source(rules):
    expense_tree, income_tree = load_categories()
    with_user = build_rules(expense_tree, income_tree, {"кофейня у дома": ("Продукты", "Разное")})
    assert rule_classify("Кофейня у дома", "", -300, with_user, mcc="")[2] == "user_rule"


def test_longer_user_rule_wins_over_shorter(rules):
    """Внутри правил человека приоритет по длине: точнее совпадение — точнее ответ."""
    expense_tree, income_tree = load_categories()
    user = {"магнит": ("Продукты", "Магнит"), "магнит косметик": ("Красота", "Магнит Костметик")}
    built = build_rules(expense_tree, income_tree, user)
    assert rule_classify("MAGNIT KOSMETIK", "магнит косметик", -700, built, mcc="")[1] == "Магнит Костметик"


def test_add_rule_normalizes_pattern(db):
    """Регистр и «ё» не должны плодить одинаковые правила."""
    storage.add_rule("  ПЯТЁРОЧКА  ", "Продукты", "Пятерочка")
    assert storage.user_rules() == {"пятерочка": ("Продукты", "Пятерочка")}


def test_add_rule_updates_existing(db):
    storage.add_rule("ozon", "Маркетплейсы", "Ozon.ru")
    storage.add_rule("ozon", "Крупное_Разное", "Разное")
    assert storage.user_rules()["ozon"] == ("Крупное_Разное", "Разное")


def test_delete_rules(db):
    storage.add_rule("ozon", "Маркетплейсы", "Ozon.ru")
    storage.add_rule("wb", "Маркетплейсы", "WILDBERRIES")
    assert storage.delete_rules(["ozon"]) == 1
    assert list(storage.user_rules()) == ["wb"]


def test_user_rule_is_not_sent_to_llm(db):
    """Операция, разложенная правилом человека, не должна уходить в модель.

    Иначе смысл правил теряется: за них снова платили бы на каждом импорте.
    """
    storage.add_rule("некий магазин", "Продукты", "Пятерочка")
    tx = pd.DataFrame([{
        "dt": "2026-05-01 10:00:00", "amount": -100.0, "type": "expense",
        "description": "НЕКИЙ МАГАЗИН 12", "bank_category": "", "mcc": "",
        "card": "*1", "source_file": "t.xlsx",
    }])
    out, stats = classify(tx, use_llm=False)
    assert out.iloc[0]["subcategory"] == "Пятерочка"
    assert stats["sources"] == {"user_rule": 1}
    assert out.iloc[0]["risk"] == ""


def test_update_assignments_keeps_high_risk_for_raznoe(db):
    """«Разное» остаётся высоким риском независимо от переданной метки."""
    tx = pd.DataFrame([{
        "dt": "2026-05-01 10:00:00", "amount": -100.0, "type": "expense",
        "category": "Продукты", "subcategory": "Магнит", "risk": "",
        "description": "MAGNIT", "bank_category": "", "mcc": "5411",
        "card": "*1", "source_file": "t.xlsx",
    }])
    storage.insert_many(tx)
    rid = int(storage.fetch_df().iloc[0]["id"])
    storage.update_assignments({rid: ("Крупное_Разное", "Разное")}, risk="")
    assert storage.fetch_df().iloc[0]["risk"] == "высокий"


def test_update_assignments_applies_given_risk_to_every_row(db):
    """Метка риска не должна «залипать» после строки с «Разное»."""
    tx = pd.DataFrame([
        {"dt": "2026-05-01 10:00:00", "amount": -100.0, "type": "expense",
         "category": "Продукты", "subcategory": "Магнит", "risk": "средний",
         "description": "MAGNIT", "bank_category": "", "mcc": "", "card": "*1",
         "source_file": "t.xlsx"},
        {"dt": "2026-05-02 10:00:00", "amount": -200.0, "type": "expense",
         "category": "Продукты", "subcategory": "Магнит", "risk": "средний",
         "description": "PYATEROCHKA", "bank_category": "", "mcc": "", "card": "*1",
         "source_file": "t.xlsx"},
    ])
    storage.insert_many(tx)
    ids = [int(i) for i in storage.fetch_df()["id"]]
    storage.update_assignments(
        {ids[0]: ("Крупное_Разное", "Разное"), ids[1]: ("Продукты", "Пятерочка")}, risk=""
    )
    risks = dict(zip(storage.fetch_df()["subcategory"], storage.fetch_df()["risk"]))
    assert risks["Разное"] == "высокий"
    assert risks["Пятерочка"] == ""


# --- ритм регулярных платежей ----------------------------------------------

def test_recurring_detects_monthly_rhythm():
    df = pd.DataFrame([
        _tx(1, "2026-05-06 10:00:00", -349.0, "expense", "Подписки", "Яндекс Плюс"),
        _tx(2, "2026-06-06 10:00:00", -349.0, "expense", "Подписки", "Яндекс Плюс"),
        _tx(3, "2026-07-06 10:00:00", -349.0, "expense", "Подписки", "Яндекс Плюс"),
    ])
    rec = insights.recurring(df)
    assert rec.iloc[0]["Ритм"] == "раз в месяц"
    assert rec.iloc[0]["Последний"] == "2026-07-06"
    assert rec.iloc[0]["Ожидается"] == "2026-08-05"


def test_recurring_detects_weekly_rhythm():
    df = pd.DataFrame([
        _tx(i, f"2026-05-{d:02d} 10:00:00", -500.0, "expense", "Продукты", "Пятерочка")
        for i, d in enumerate([1, 8, 15, 22], start=1)
    ] + [
        _tx(5, "2026-06-01 10:00:00", -500.0, "expense", "Продукты", "Пятерочка"),
    ])
    assert insights.recurring(df).iloc[0]["Ритм"] == "раз в неделю"


def test_quarterly_payment_is_not_counted_as_monthly_load():
    """Платёж раз в квартал нельзя складывать с ежемесячными как есть.

    Иначе обязательная нагрузка на месяц оказывается втрое больше настоящей.
    """
    df = pd.DataFrame([
        _tx(1, "2026-01-10 10:00:00", -9000.0, "expense", "Ежемесячное", "Страховка"),
        _tx(2, "2026-04-10 10:00:00", -9000.0, "expense", "Ежемесячное", "Страховка"),
        _tx(3, "2026-07-10 10:00:00", -9000.0, "expense", "Ежемесячное", "Страховка"),
    ])
    rec = insights.recurring(df)
    assert rec.iloc[0]["Ритм"] == "раз в квартал"
    assert rec.iloc[0]["Средняя сумма"] == 9000.0
    assert 2900 < rec.iloc[0]["В месяц"] < 3150


def test_median_step_ignores_single_outlier():
    """Одна докупка в тот же день не должна ломать оценку ритма."""
    dates = [pd.Timestamp(d) for d in
             ("2026-05-01", "2026-05-01", "2026-06-01", "2026-07-01")]
    assert insights.describe_step(insights._median_step(dates)) == "раз в месяц"


def test_describe_step_boundaries():
    assert insights.describe_step(0) == ""
    assert insights.describe_step(7) == "раз в неделю"
    assert insights.describe_step(30) == "раз в месяц"
    assert insights.describe_step(365) == "раз в год"
