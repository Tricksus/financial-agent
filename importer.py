import argparse
from pathlib import Path

from agent import classifier, parser, storage
from agent.config import DEFAULT_MODEL


def main():
    ap = argparse.ArgumentParser(description="Импорт банковской выгрузки (xlsx) в базу")
    ap.add_argument("files", nargs="+", help="пути к файлам xlsx")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="модель Ollama")
    ap.add_argument("--no-llm", action="store_true", help="классификация только по правилам, без LLM")
    args = ap.parse_args()

    storage.init_db()
    for path in args.files:
        path = Path(path)
        tx = parser.parse_xlsx(path, path.name)
        print(f"{path.name}: операций — {len(tx)}")
        tx, llm_used = classifier.classify(
            tx,
            use_llm=not args.no_llm,
            model=args.model,
            progress_cb=lambda d, t: print(f"\r  классификация {d}/{t}", end="", flush=True),
        )
        print()
        added, skipped = storage.insert_many(tx)
        mode = "LLM" if llm_used else "только правила (LLM недоступна)"
        print(f"  добавлено: {added}, пропущено дублей: {skipped}, режим: {mode}")


if __name__ == "__main__":
    main()
