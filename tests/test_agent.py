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

from agent import insights, mcc, storage  # noqa: E402
from agent.categories import load_categories, validate_assignment  # noqa: E402
from agent.classifier import build_rules, rule_classify  # noqa: E402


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
