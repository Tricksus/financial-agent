import argparse
from pathlib import Path

from agent import classifier, llm, parser, storage
from agent.config import PROVIDERS, SOURCE_TITLES


def main():
    ap = argparse.ArgumentParser(description="Импорт банковской выгрузки (xlsx) в базу")
    ap.add_argument("files", nargs="+", help="пути к файлам xlsx")
    ap.add_argument("--provider", choices=PROVIDERS, default=None,
                    help="провайдер LLM (по умолчанию — из .env)")
    ap.add_argument("--model", default=None, help="имя модели (по умолчанию — из .env)")
    ap.add_argument("--no-llm", action="store_true", help="классификация только по правилам, без LLM")
    args = ap.parse_args()

    provider = llm.resolve_provider(args.provider)
    model = args.model or llm.default_model(provider)
    if not args.no_llm:
        print(f"LLM: {provider} / {model}")

    storage.init_db()
    for path in args.files:
        path = Path(path)
        tx = parser.parse_xlsx(path, path.name)
        print(f"{path.name}: операций — {len(tx)}")
        tx, stats = classifier.classify(
            tx,
            use_llm=not args.no_llm,
            provider=provider,
            model=model,
            progress_cb=lambda d, t: print(f"\r  классификация {d}/{t}", end="", flush=True),
        )
        print()
        if stats["error"]:
            print(f"  ⚠ LLM: {stats['error']}")
        added, skipped = storage.insert_many(tx)
        src = ", ".join(f"{SOURCE_TITLES.get(k, k)}: {v}" for k, v in sorted(stats["sources"].items()))
        print(f"  добавлено: {added}, пропущено дублей: {skipped}")
        print(f"  источники — {src}")
        u = stats["usage"]
        if u["input_tokens"] or u["output_tokens"]:
            print(f"  токены: {u['input_tokens']} вход / {u['output_tokens']} выход "
                  f"≈ ${stats['cost_usd']:.4f}")


if __name__ == "__main__":
    main()
