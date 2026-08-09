from pathlib import Path

import pandas as pd

COLUMNS =["dt", "amount", "type", "description", "bank_category", "mcc", "card", "source_file"]

COLUMN_MAP = {
    "Дата операции": "dt",
    "Сумма операции": "amount",
    "Категория": "bank_category",
    "MCC": "mcc",
    "Описание": "description",
    "Номер карты": "card",
    "Статус": "status",
}


def parse_xlsx(source, source_name=""):
    df = pd.read_excel(source, engine="openpyxl")
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in ("Дата операции", "Сумма операции") if c not in df.columns]
    if missing:
        raise ValueError(f"В файле нет обязательных колонок: {', '.join(missing)}")

    df = df.rename(columns=COLUMN_MAP)
    if "status" in df.columns:
        df = df[df["status"].astype(str).str.strip().str.upper() == "OK"]

    df["dt"] = pd.to_datetime(df["dt"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df = df.dropna(subset=["dt", "amount"])
    df = df[df["amount"] != 0]

    for col in ("description", "bank_category", "card", "mcc"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str).str.strip()
        df.loc[df[col].str.lower().isin(("none", "nan")), col] = ""
    df["mcc"] = df["mcc"].str.replace(r"\.0$", "", regex=True)

    df["type"] = df["amount"].map(lambda a: "income" if a > 0 else "expense")
    df["source_file"] = source_name
    return df[COLUMNS].reset_index(drop=True)


def _suffix(source, source_name):
    """Расширение файла: у выгрузки из Streamlit его знает только имя."""
    name = source_name or getattr(source, "name", "") or str(source)
    return Path(str(name)).suffix.lower()


def parse_file(source, source_name=""):
    """Разбирает выгрузку любого поддерживаемого формата.

    Формат определяем по расширению, а не по содержимому: банки отдают xlsx и
    PDF, и перепутать их нельзя. Обе ветки возвращают одинаковый набор колонок,
    поэтому классификация и аналитика ниже по конвейеру про формат не знают.
    """
    suffix = _suffix(source, source_name)
    if suffix == ".pdf":
        from .pdf_parser import parse_pdf

        return parse_pdf(source, source_name)
    if suffix in (".xlsx", ".xlsm", ""):
        return parse_xlsx(source, source_name)
    raise ValueError(f"Формат {suffix or '?'} не поддерживается — нужен xlsx или pdf")
