"""Генератор синтетических PDF-выписок для тестов.

Настоящие выписки в репозиторий не кладём (в них личные данные), поэтому
вёрстки трёх типовых банков воспроизводятся здесь. Каждая содержит ловушку,
на которой наивный парсер ломается:

* ``tbank``  — колонка «Остаток» справа от суммы: её нельзя принять за сумму
  операции, иначе все траты станут размером с баланс счёта;
* ``sber``   — описание переносится на вторую строку без даты, а знак операции
  задан символом при сумме;
* ``alfa``   — знака нет вообще, приход и расход разнесены по разным колонкам.
"""

from pathlib import Path

CYRILLIC_FONTS = (
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
)

FONT_NAME = "Cyr"


def _font():
    """Регистрирует первый найденный шрифт с кириллицей.

    Без него reportlab рисует вместо русских букв чёрные квадраты, и проверять
    разбор описаний становится бессмысленно.
    """
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    if FONT_NAME in pdfmetrics.getRegisteredFontNames():
        return FONT_NAME
    for path in CYRILLIC_FONTS:
        if Path(path).exists():
            pdfmetrics.registerFont(TTFont(FONT_NAME, path))
            return FONT_NAME
    return None


def _draw(path, lines, font):
    """Рисует строки как (x, y, текст) — координаты задаём вручную.

    Колонки должны стоять на предсказуемых x, иначе тест проверял бы не парсер,
    а вёрстку reportlab.
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path), pagesize=A4)
    c.setFont(font, 8)
    for x, y, text in lines:
        if text:
            c.drawString(x, y, text)
    c.showPage()
    c.save()
    return path


def _rows(y0, step, rows):
    """Раскладывает строки таблицы сверху вниз, начиная с y0."""
    out = []
    for i, cells in enumerate(rows):
        y = y0 - i * step
        for x, text in cells:
            out.append((x, y, text))
    return out


def tbank_pdf(path, font):
    """Колонки: Дата | Описание | MCC | Сумма | Остаток."""
    head = [
        (40, 800, "Выписка по счёту дебетовой карты"),
        (40, 788, "Период: 01.08.2026 — 31.08.2026"),
    ]
    table = _rows(
        760,
        16,
        [
            [(40, "Дата"), (110, "Описание"), (330, "MCC"), (380, "Сумма"), (470, "Остаток")],
            [
                (40, "05.08.2026"),
                (110, "PYATEROCHKA 4412 MOSCOW"),
                (330, "5411"),
                (380, "-1 234,56 ₽"),
                (470, "42 000,00 ₽"),
            ],
            [
                (40, "06.08.2026"),
                (110, "YANDEX TAXI"),
                (330, "4121"),
                (380, "-450,00 ₽"),
                (470, "41 550,00 ₽"),
            ],
            [
                (40, "10.08.2026"),
                (110, "Зарплата ООО РОМАШКА"),
                (330, ""),
                (380, "+120 000,00 ₽"),
                (470, "161 550,00 ₽"),
            ],
        ],
    )
    tail = [(40, 690, "Итого расходов: 1 684,56 ₽"), (40, 678, "Итого поступлений: 120 000,00 ₽")]
    return _draw(path, head + table + tail, font)


def sber_pdf(path, font):
    """Описание переносится на вторую строку, знак — символом при сумме."""
    head = [(40, 800, "ВЫПИСКА ПО СЧЁТУ КАРТЫ"), (40, 788, "за период с 01.07.2026 по 31.07.2026")]
    table = _rows(
        760,
        14,
        [
            [(40, "ДАТА ОПЕРАЦИИ"), (150, "КАТЕГОРИЯ"), (400, "СУММА В ВАЛЮТЕ СЧЁТА")],
            [(40, "12.07.2026"), (150, "Супермаркеты"), (400, "-2 100,00")],
            [(150, "MAGNIT MM TVERSKAYA")],
            [(40, "14.07.2026"), (150, "Перевод на карту"), (400, "-5 000,00")],
            [(150, "Иванов И. И.")],
            [(40, "20.07.2026"), (150, "Прочие поступления"), (400, "+3 500,00")],
            [(150, "Возврат BOOKING COM")],
        ],
    )
    return _draw(path, head + table, font)


def alfa_pdf(path, font):
    """Знака нет: приход и расход разнесены по разным колонкам."""
    head = [(40, 800, "Выписка по счёту")]
    table = _rows(
        760,
        16,
        [
            [(40, "Дата"), (110, "Описание"), (330, "Приход"), (410, "Расход"), (490, "Остаток")],
            [
                (40, "03.09.2026"),
                (110, "Оплата OZON RU"),
                (410, "3 199,00"),
                (490, "58 000,00"),
            ],
            [
                (40, "04.09.2026"),
                (110, "Перевод от Петров П."),
                (330, "10 000,00"),
                (490, "68 000,00"),
            ],
            [
                (40, "05.09.2026"),
                (110, "ЖКУ Мосэнергосбыт"),
                (410, "2 450,30"),
                (490, "65 549,70"),
            ],
        ],
    )
    return _draw(path, head + table, font)


LAYOUTS = {"tbank": tbank_pdf, "sber": sber_pdf, "alfa": alfa_pdf}


def make_pdf(path, layout="tbank"):
    """Собирает PDF нужной вёрстки. Возвращает None, если кириллицы нет в системе."""
    font = _font()
    if font is None:
        return None
    return LAYOUTS[layout](path, font)
