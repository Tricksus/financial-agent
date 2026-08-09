"""Оформление графиков: палитра и общий стиль.

Слой представления, ядро (`agent/`) про него не знает.

Палитра не подобрана на глаз: восемь категориальных оттенков проверены на
тёмной подложке `#1a1a19` по полосе светлоты, насыщенности, различимости при
дальтонизме (худшая соседняя пара ΔE 8.4) и контрасту к фону. Порядок слотов —
часть проверки, а не украшение: соседние по списку цвета обязаны различаться,
поэтому переставлять их произвольно нельзя.

Главное правило работы с палитрой: **цвет закреплён за сущностью, а не за
местом в рейтинге**. Если раскрашивать по текущему порядку величин, то смена
фильтра перекрашивает категории, и читатель, запомнивший «еда — синяя»,
оказывается обманут.
"""

# Категориальные слоты для тёмной темы, в проверенном порядке.
SERIES = (
    "#3987e5",  # 1 синий
    "#d95926",  # 2 оранжевый
    "#199e70",  # 3 бирюзовый
    "#c98500",  # 4 жёлтый
    "#d55181",  # 5 пурпурный
    "#008300",  # 6 зелёный
    "#9085e9",  # 7 фиолетовый
    "#e66767",  # 8 красный
)

# Хвост распределения — всё, что не попало в топ. Намеренно серый: это не
# отдельная сущность, а «прочее», и тянуть на себя внимание оно не должно.
OTHER = "#6b6a65"
OTHER_LABEL = "Прочее"

# Больше восьми цветов не бывает: девятый оттенок неразличим от какого-то из
# первых восьми при дальтонизме, поэтому хвост сворачивается в «Прочее».
MAX_SERIES = len(SERIES)

SURFACE = "#1a1a19"
INK = "#ffffff"
INK_SECONDARY = "#c3c2b7"
INK_MUTED = "#898781"
GRID = "#2c2c2a"
AXIS = "#383835"

INCOME = SERIES[2]   # бирюзовый
EXPENSE = SERIES[7]  # красный

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def color_map(names):
    """Закрепляет цвет за каждым именем в переданном порядке.

    Порядок задаёт вызывающий код — и задавать его надо по данным за всё время,
    а не по текущему фильтру, иначе цвета поедут при смене периода.
    """
    mapping = {}
    for i, name in enumerate(names[:MAX_SERIES]):
        mapping[name] = SERIES[i]
    mapping[OTHER_LABEL] = OTHER
    return mapping


def fold_tail(series, limit=MAX_SERIES - 1):
    """Оставляет `limit` крупнейших значений, остальное складывает в «Прочее».

    Возвращает (значения, порядок имён). Без этого график получает девятый и
    десятый оттенок, которые глазом уже не различить.
    """
    if len(series) <= limit:
        return series, list(series.index)
    head = series.iloc[:limit]
    tail_sum = float(series.iloc[limit:].sum())
    names = list(head.index)
    if tail_sum > 0:
        head = head.copy()
        head[OTHER_LABEL] = tail_sum
    return head, names


def style(fig, title=None, y_title=None, x_title=None, legend=True, categorical_x=False):
    """Приводит фигуру к общему виду: тихая сетка, читаемый текст, без рамок."""
    # title передаём только когда он есть: Plotly на `title=None` рисует
    # в углу графика буквальное «undefined».
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=15, color=INK)))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=13, color=INK_SECONDARY),
        margin=dict(t=48 if title else 16, b=8, l=8, r=8),
        hoverlabel=dict(
            bgcolor=SURFACE, bordercolor=AXIS, font=dict(family=FONT, size=13, color=INK)
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.22,
            x=0,
            xanchor="left",
            title_text="",
            font=dict(size=12),
        )
        if legend
        else dict(visible=False),
        showlegend=legend,
    )
    # Сетка — тонкая и одного тона с фоном: она помогает считать значение,
    # но соревноваться с данными за внимание не должна.
    # Месяц вида «2026-05» Plotly иначе принимает за дату и строит непрерывную
    # шкалу: столбцы разъезжаются, а подписи показывают «May 31» вместо июня.
    fig.update_xaxes(
        title_text=x_title,
        type="category" if categorical_x else None,
        showgrid=False,
        zeroline=False,
        linecolor=AXIS,
        tickfont=dict(color=INK_MUTED, size=12),
        title_font=dict(color=INK_MUTED, size=12),
    )
    fig.update_yaxes(
        title_text=y_title,
        gridcolor=GRID,
        griddash="solid",
        zeroline=False,
        linecolor="rgba(0,0,0,0)",
        tickfont=dict(color=INK_MUTED, size=12),
        title_font=dict(color=INK_MUTED, size=12),
    )
    return fig
