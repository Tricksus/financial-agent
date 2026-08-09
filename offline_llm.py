"""Классификация «руками» — без обращения к внешним API.

Режим для случая, когда ключа провайдера ещё нет, а разложить спорные операции
уже нужно. Работает в два шага:

    python offline_llm.py export            # выгрузит задачу в data/llm_task.json
    # задачу отдаём человеку или ассистенту, ответ кладём в data/llm_answer.json
    python offline_llm.py apply             # проверит по справочнику и запишет в базу

Формат задачи и ответа совпадает с тем, что уходит в API, — то же поле results,
те же id. Так офлайн-прогон проверяет и промпт, и разбор ответа.
"""

import argparse
import json
import sys

from agent import storage
from agent.categories import load_categories, tree_lines, validate_assignment
from agent.config import ROOT

TASK_PATH = ROOT / "data" / "llm_task.json"
ANSWER_PATH = ROOT / "data" / "llm_answer.json"


def export(only_risky=True):
    df = storage.fetch_df()
    if df.empty:
        sys.exit("База пуста — сначала импортируйте выгрузку (importer.py ... --no-llm)")
    if only_risky:
        df = df[df["risk"].fillna("") != ""]
    if df.empty:
        sys.exit("Спорных операций нет — классифицировать нечего")

    expense_tree, income_tree = load_categories()
    task = {
        "справочник_расходов": tree_lines(expense_tree),
        "справочник_доходов": tree_lines(income_tree),
        "правила": [
            "сумма > 0 — доход, выбирать из справочника доходов",
            "сумма < 0 — расход, выбирать из справочника расходов",
            "категория и подкатегория — строго из справочника",
            "если подходящей подкатегории нет, брать «Разное» внутри верной категории",
        ],
        "операции": [
            {
                "id": int(r.id),
                "описание": r.description,
                "категория_банка": r.bank_category,
                "mcc": r.mcc,
                "сумма": float(r.amount),
            }
            for r in df.itertuples()
        ],
        "формат_ответа": {"results": [{"id": 0, "category": "...", "subcategory": "..."}]},
    }
    TASK_PATH.parent.mkdir(parents=True, exist_ok=True)
    TASK_PATH.write_text(json.dumps(task, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Задача сохранена: {TASK_PATH} (операций: {len(task['операции'])})")


def apply(path=None):
    path = path or ANSWER_PATH
    if not path.exists():
        sys.exit(f"Нет файла с ответом: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))

    expense_tree, income_tree = load_categories()
    tree_map = {"income": income_tree, "expense": expense_tree}
    types = {int(r.id): r.type for r in storage.fetch_df().itertuples()}

    assignments, rejected = {}, []
    for item in data.get("results", []):
        try:
            rid = int(item["id"])
        except (KeyError, TypeError, ValueError):
            rejected.append((item, "нет корректного id"))
            continue
        if rid not in types:
            rejected.append((item, "id отсутствует в базе"))
            continue
        valid = validate_assignment(
            tree_map[types[rid]], str(item.get("category", "")), str(item.get("subcategory", ""))
        )
        if not valid:
            rejected.append((item, "категории нет в справочнике"))
            continue
        assignments[rid] = valid

    # Решение модели, а не человека — помечаем средним риском, как при импорте.
    n = storage.update_assignments(assignments, risk="средний")
    print(f"Обновлено записей: {n}")
    for item, why in rejected:
        print(f"  ⚠ отклонено ({why}): {item}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="выгрузить спорные операции в задачу")
    e.add_argument("--all", action="store_true", help="выгрузить все операции, а не только спорные")
    a = sub.add_parser("apply", help="применить ответ к базе")
    a.add_argument("--answer", default=None, help=f"путь к ответу (по умолчанию {ANSWER_PATH})")
    args = ap.parse_args()

    if args.cmd == "export":
        export(only_risky=not args.all)
    else:
        from pathlib import Path

        apply(Path(args.answer) if args.answer else None)


if __name__ == "__main__":
    main()
