import pandas as pd
import plotly.express as px
import streamlit as st

import theme
from agent import advisor, classifier, insights, llm, parser, storage
from agent.categories import load_categories
from agent.config import PROVIDER_TITLES, PROVIDERS, format_sources

st.set_page_config(page_title="Финансовый агент", page_icon="💰", layout="wide")
storage.init_db()

expense_tree, income_tree = load_categories()
expense_cats = [c["name"] for c in expense_tree]
income_cats = [c["name"] for c in income_tree]
all_cats = expense_cats + [c for c in income_cats if c not in expense_cats]


def subcategories_of(name):
    """Подкатегории категории — из справочника расходов или доходов."""
    for tree in (expense_tree, income_tree):
        for cat in tree:
            if cat["name"] == name:
                return list(cat.get("subcategories", [])) or ["Разное"]
    return ["Разное"]

with st.sidebar:
    st.subheader("⚙️ Модель")
    _auto = llm.resolve_provider()
    provider = st.selectbox(
        "Провайдер",
        PROVIDERS,
        index=PROVIDERS.index(_auto),
        format_func=lambda p: PROVIDER_TITLES[p],
        help="Настройки и ключи — в файле .env, см. .env.example",
    )
    # При смене провайдера подставляем его модель по умолчанию: иначе поле
    # хранило бы имя модели от предыдущего провайдера.
    if st.session_state.get("_provider_prev") != provider:
        st.session_state["_provider_prev"] = provider
        st.session_state["llm_model"] = llm.default_model(provider)
    llm_model = st.text_input("Модель", key="llm_model")
    _problem = llm.check(provider, llm_model)
    if _problem:
        st.warning(f"Недоступно: {_problem}")
    else:
        st.success("Провайдер готов")
    if provider != "ollama":
        st.caption("Запросы уходят во внешний API и тарифицируются. "
                   "Сами транзакции остаются в локальной базе — наружу "
                   "передаётся только текст операций для классификации.")

RISK_COLORS = {"высокий": "#ffd6d6", "средний": "#fff3cd"}
# Пустой риск получает собственную подпись: иначе значение "" не совпадало ни с
# одним пунктом фильтра «Риск» и операции без риска вообще не показывались.
RISK_ICONS = {"высокий": "🔴 высокий", "средний": "🟡 средний", "": "без риска"}
RISK_ORDER = {"высокий": 0, "средний": 1, "": 2}


def fmt_money(v):
    return f"{v:,.0f} ₽".replace(",", " ")


def risk_icon(r):
    return RISK_ICONS.get(r or "", "")


def tx_display(tx):
    risk = tx["risk"].fillna("") if "risk" in tx.columns else pd.Series([""] * len(tx))
    return pd.DataFrame(
        {
            "Дата": pd.to_datetime(tx["dt"]).dt.strftime("%Y-%m-%d %H:%M"),
            "Сумма": tx["amount"].astype(float),
            "Категория": tx["category"].astype(str),
            "Подкатегория": tx["subcategory"].astype(str),
            "Описание": tx["description"].astype(str),
            "Риск": risk.map(risk_icon),
        }
    )


def style_risk(display_df, tx):
    risk = tx["risk"].fillna("") if "risk" in tx.columns else pd.Series([""] * len(tx))
    colors = [RISK_COLORS.get(r, "") for r in risk]

    def props(df):
        return pd.DataFrame(
            [[f"background-color: {c}" if c else ""] * df.shape[1] for c in colors],
            index=df.index,
            columns=df.columns,
        )

    return display_df.style.apply(props, axis=None)


def _close_advisor():
    st.session_state["advisor_open"] = False


@st.dialog("🤖 ИИ-аналитик", width="large", on_dismiss=_close_advisor)
def advisor_dialog(df, provider, model):
    st.caption(
        f"Модель видит вашу статистику и отвечает на вопросы о тратах "
        f"({PROVIDER_TITLES[provider]} · {model}). "
        "Например: «Какие статьи расходов можно оптимизировать?»"
    )

    if "advisor_chat" not in st.session_state:
        st.session_state["advisor_chat"] = []
    if "advisor_ctx" not in st.session_state:
        st.session_state["advisor_ctx"] = advisor.build_context(df)

    for msg in st.session_state["advisor_chat"]:
        st.chat_message(msg["role"]).markdown(msg["content"])

    if not st.session_state["advisor_chat"]:
        q1, q2, q3 = st.columns(3)
        for col, q in (
            (q1, "Какие статьи расходов можно оптимизировать?"),
            (q2, "Проанализируй мои привычки трат"),
            (q3, "Где у меня аномальные расходы?"),
        ):
            if col.button(q, key=f"aq_{q}"):
                st.session_state["advisor_prompt"] = q
                st.rerun()

    prompt = st.chat_input("Спросите о ваших расходах…")
    if not prompt:
        prompt = st.session_state.pop("advisor_prompt", None)

    if prompt:
        st.session_state["advisor_chat"].append({"role": "user", "content": prompt})
        st.chat_message("user").markdown(prompt)
        with st.chat_message("assistant"):
            try:
                answer = st.write_stream(
                    advisor.stream_chat(st.session_state["advisor_chat"],
                                        st.session_state["advisor_ctx"],
                                        provider=provider, model=model)
                )
            except Exception as e:
                answer = f"Не удалось получить ответ: {e}"
                st.error(
                    f"{PROVIDER_TITLES[provider]} недоступен. Проверьте провайдера, "
                    "имя модели и ключ в .env — настройки слева на боковой панели."
                )
        st.session_state["advisor_chat"].append({"role": "assistant", "content": answer})
        st.rerun()

    if st.session_state["advisor_chat"] and st.button("🗑 Очистить диалог"):
        st.session_state.pop("advisor_chat", None)
        st.session_state.pop("advisor_ctx", None)
        st.rerun()


tab_import, tab_analytics, tab_tx, tab_rules, tab_memory = st.tabs(
    ["📥 Импорт", "📊 Аналитика", "📝 Транзакции", "📐 Правила", "🧠 Память"]
)

with tab_import:
    st.subheader("Загрузка выгрузки из банка")
    st.caption(
        "Перетащите один или несколько файлов выгрузки (xlsx или pdf) в область ниже "
        "или нажмите, чтобы выбрать. Данные сохраняются в базу автоматически "
        "сразу после обработки — повторный импорт того же файла не создаёт дублей. "
        "Транзакции с риском неверной категории подсвечиваются цветом."
    )
    uploaded = st.file_uploader(
        "Перетащите файлы выгрузки сюда (xlsx, pdf)",
        type=["xlsx", "pdf"],
        accept_multiple_files=True,
    )
    use_llm = st.checkbox(
        f"LLM-классификация — {PROVIDER_TITLES[provider]} · {llm_model}", value=True
    )

    if uploaded and st.button("Обработать", type="primary"):
        frames = []
        total_added = total_skipped = 0
        total_cost = 0.0
        total_sources = {}
        for f in uploaded:
            try:
                with st.spinner(f"Чтение {f.name}..."):
                    tx = parser.parse_file(f, f.name)
            except ValueError as exc:
                # Чаще всего это скан вместо текстового PDF или чужой формат
                # выгрузки: сообщение парсера пользователю понятнее трейсбека.
                st.error(f"{f.name}: {exc}")
                continue
            if tx.empty:
                st.warning(f"{f.name}: нет проведённых операций")
                continue
            bar = st.progress(0, text=f"Классификация {f.name}...")
            tx, stats = classifier.classify(
                tx,
                use_llm=use_llm,
                provider=provider,
                model=llm_model,
                progress_cb=lambda d, t: bar.progress(d / t, text=f"Классификация {f.name}: {d}/{t}"),
            )
            bar.empty()
            if use_llm and not stats["llm_used"]:
                st.warning(f"{f.name}: {stats['error']} — применена классификация по правилам")
            elif stats["error"]:
                st.warning(f"{f.name}: часть операций не дошла до модели ({stats['error']})")
            added, skipped = storage.insert_many(tx)
            total_added += added
            total_skipped += skipped
            total_cost += stats["cost_usd"]
            for k, v in stats["sources"].items():
                total_sources[k] = total_sources.get(k, 0) + v
            frames.append(tx)
            st.success(f"{f.name}: добавлено {added}, пропущено дублей {skipped}")
        if frames:
            st.session_state["last_import"] = pd.concat(frames, ignore_index=True)
            st.session_state["last_sources"] = total_sources
            st.session_state["last_cost"] = total_cost
            st.success(f"Итого сохранено в базу: добавлено {total_added}, пропущено дублей {total_skipped}")

    last = st.session_state.get("last_import")
    if last is not None:
        risk = last["risk"].fillna("") if "risk" in last.columns else pd.Series([""] * len(last))
        n_high = int((risk == "высокий").sum())
        n_mid = int((risk == "средний").sum())
        cost = st.session_state.get("last_cost", 0.0)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Импортировано", len(last))
        m2.metric("🔴 Высокий риск", n_high)
        m3.metric("🟡 Средний риск", n_mid)
        m4.metric("Стоимость запросов", f"${cost:.4f}" if cost else "$0 — без API")

        srcs = st.session_state.get("last_sources", {})
        if srcs:
            parts = format_sources(srcs)
            st.caption(
                "Чем разложено — " + " · ".join(parts) +
                ". В модель уходит только то, что не удалось определить правилами, "
                "справочником MCC и памятью прошлых решений."
            )

        risky = last[risk != ""]
        if not risky.empty:
            st.markdown(
                "**⚠️ Проверьте в первую очередь** — эти операции могут быть "
                "отнесены не в свою категорию (подкатегория «Разное» или определение по LLM):"
            )
            st.dataframe(style_risk(tx_display(risky), risky), width="stretch")

        with st.expander("Все импортированные операции", expanded=risky.empty):
            st.dataframe(style_risk(tx_display(last), last), width="stretch")
        st.caption(
            "Подсветка: 🔴 красный — подкатегория «Разное» (не определено), "
            "🟡 жёлтый — категория предложена LLM. Правки — на вкладке «Транзакции»."
        )

with tab_analytics:
    df = storage.fetch_df()
    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("🔄 Обновить графики", key="refresh_charts"):
        st.rerun()
    if not df.empty and b2.button("🤖 Спросить ИИ-аналитика", type="primary"):
        st.session_state["advisor_open"] = True

    if df.empty:
        st.info("База пуста — импортируйте выгрузку на вкладке «Импорт»")
    else:
        if st.session_state.get("advisor_open"):
            advisor_dialog(df, provider=provider, model=llm_model)

        df["dt"] = pd.to_datetime(df["dt"])
        df["month"] = df["dt"].dt.strftime("%Y-%m")
        months = sorted(df["month"].unique())

        sel = st.multiselect("Период (месяцы)", months, default=months)
        d = df[df["month"].isin(sel)]

        pairs = insights.self_transfers(df)
        if pairs:
            hide = st.checkbox(
                f"Не считать переводы между своими счетами ({len(pairs)} операций)",
                value=True,
                help="Пара «расход и доход на одну сумму в пределах трёх дней» — "
                     "это не заработок и не трата, а перекладывание денег. "
                     "В итогах такие пары завышают и доходы, и расходы.",
            )
            if hide:
                d = d[~d["id"].isin(pairs)]

        income_total = d.loc[d["type"] == "income", "amount"].sum()
        expense_total = -d.loc[d["type"] == "expense", "amount"].sum()
        m1, m2, m3 = st.columns(3)
        m1.metric("Доходы", fmt_money(income_total))
        m2.metric("Расходы", fmt_money(expense_total))
        m3.metric("Баланс", fmt_money(income_total - expense_total))

        level = st.radio("Разбивка расходов", ["Категории", "Подкатегории"], horizontal=True)

        def labels_of(frame):
            out = frame[frame["type"] == "expense"].copy()
            out["label"] = (
                out["category"]
                if level == "Категории"
                else out["category"] + " / " + out["subcategory"]
            )
            return out

        exp = labels_of(d)
        # Порядок цветов считаем по всей базе, а не по выбранному периоду:
        # иначе смена фильтра перекрашивает категории, и «еда — синяя»
        # перестаёт быть правдой.
        order_all = (
            labels_of(df).groupby("label")["amount"].sum().abs().sort_values(ascending=False)
        )
        _, top_names = theme.fold_tail(order_all)
        palette = theme.color_map(top_names)

        def to_label(name):
            return name if name in palette else theme.OTHER_LABEL

        grp = exp.groupby("label")["amount"].sum().abs().sort_values(ascending=False)

        if grp.empty:
            st.info("Расходов за выбранный период нет")
        else:
            shown, _ = theme.fold_tail(grp)
            fig = px.pie(
                values=shown.values,
                names=shown.index,
                hole=0.62,
                color=shown.index,
                color_discrete_map=palette,
            )
            # Подпись только долей: имена уже в легенде, а дублировать их на
            # каждом сегменте — шум, из-за которого мелкие доли не читаются.
            fig.update_traces(
                textinfo="percent",
                texttemplate="%{percent:.0%}",
                textposition="inside",
                insidetextfont=dict(color=theme.SURFACE, size=12),
                marker=dict(line=dict(color=theme.SURFACE, width=2)),
                hovertemplate="%{label}<br>%{value:,.0f} ₽ · %{percent:.1%}<extra></extra>",
                sort=False,
            )
            theme.style(fig, title=f"Структура расходов · {level.lower()}")
            st.plotly_chart(fig, width="stretch")

        st.markdown("##### Траты по месяцам")
        st.caption(
            "Высота столбца — сколько ушло за месяц, цвет — на что именно. "
            "Так видно не только когда потрачено больше, но и за счёт чего."
        )
        if exp.empty:
            st.info("Расходов за выбранный период нет")
        else:
            stacked = exp.copy()
            stacked["label"] = stacked["label"].map(to_label)
            by_month = (
                stacked.groupby(["month", "label"])["amount"].sum().abs().reset_index()
            )
            fig_m = px.bar(
                by_month,
                x="month",
                y="amount",
                color="label",
                color_discrete_map=palette,
                category_orders={"label": top_names + [theme.OTHER_LABEL]},
            )
            fig_m.update_traces(
                # Зазор цвета подложки вместо контурной обводки: сегменты
                # разделены, но лишней линии на графике нет.
                marker_line_color=theme.SURFACE,
                marker_line_width=2,
                hovertemplate="%{fullData.name}<br>%{x} · %{y:,.0f} ₽<extra></extra>",
            )
            fig_m.update_layout(barmode="stack", bargap=0.45)
            theme.style(fig_m, y_title="₽", categorical_x=True)
            st.plotly_chart(fig_m, width="stretch")

            # График показывает форму, таблица — точные числа. Наводить курсор,
            # чтобы узнать значение, должно быть удобством, а не единственным
            # способом его прочитать.
            with st.expander("Те же данные таблицей", expanded=False):
                pivot = (
                    by_month.pivot(index="label", columns="month", values="amount")
                    .fillna(0)
                    .round(0)
                )
                pivot.loc["Итого"] = pivot.sum()
                st.dataframe(pivot, width="stretch")

            st.markdown("##### Сколько раз вы тратили")
            st.caption(
                "Не сумма, а число операций за месяц. Сумма может держаться "
                "ровной, пока много мелких трат заменяет одну крупную — здесь "
                "это видно."
            )
            counts = (
                exp.groupby("month").size().reset_index(name="count").sort_values("month")
            )
            fig_c = px.line(counts, x="month", y="count", markers=True)
            fig_c.update_traces(
                line=dict(color=theme.SERIES[0], width=2),
                marker=dict(size=9, color=theme.SERIES[0],
                            line=dict(color=theme.SURFACE, width=2)),
                hovertemplate="%{x}<br>%{y} операций<extra></extra>",
            )
            # Подписываем только последнюю точку: число над каждой — шум,
            # остальные значения читаются по оси и во всплывающей подсказке.
            last = counts.iloc[-1]
            fig_c.add_annotation(
                x=last["month"],
                y=last["count"],
                text=f"{int(last['count'])}",
                showarrow=False,
                yshift=16,
                font=dict(color=theme.INK, size=13),
            )
            fig_c.update_layout(hovermode="x unified")
            theme.style(fig_c, y_title="операций", legend=False, categorical_x=True)
            st.plotly_chart(fig_c, width="stretch")

        monthly = d.groupby(["month", "type"])["amount"].sum().abs().reset_index()
        monthly["Тип"] = monthly["type"].map({"income": "Доходы", "expense": "Расходы"})
        fig2 = px.bar(
            monthly,
            x="month",
            y="amount",
            color="Тип",
            barmode="group",
            color_discrete_map={"Доходы": theme.INCOME, "Расходы": theme.EXPENSE},
        )
        fig2.update_traces(
            marker_line_color=theme.SURFACE,
            marker_line_width=2,
            hovertemplate="%{fullData.name}<br>%{x} · %{y:,.0f} ₽<extra></extra>",
        )
        fig2.update_layout(bargap=0.45)
        theme.style(fig2, title="Доходы и расходы по месяцам", y_title="₽", categorical_x=True)
        st.plotly_chart(fig2, width="stretch")

        with st.expander("🔁 Регулярные платежи", expanded=False):
            rec = insights.recurring(df)
            if rec.empty:
                st.info(
                    "Регулярных платежей не нашлось. Нужны минимум два списания "
                    "в разные месяцы на близкую сумму — накопите историю за пару месяцев."
                )
            else:
                st.dataframe(rec, width="stretch", hide_index=True)
                sure = rec[rec["Уверенность"] == "подтверждён"]
                c1, c2 = st.columns(2)
                c1.metric(
                    "Обязательная нагрузка в месяц",
                    fmt_money(float(sure["В месяц"].sum())),
                    help="Только подтверждённые платежи — те, где три и более "
                         "списания с постоянным промежутком. Суммы приведены "
                         "к месяцу по ритму: квартальный платёж входит сюда "
                         "третью частью, а не целиком.",
                )
                maybe = rec[rec["Уверенность"] != "подтверждён"]
                if not maybe.empty:
                    c2.metric(
                        "Если считать и предположения",
                        fmt_money(float(rec["В месяц"].sum())),
                        help="Строки «мало данных» — это всего два списания. "
                             "По двум датам ритм не проверить: возможно, это "
                             "годовой платёж, а возможно — случайное совпадение сумм.",
                    )

        with st.expander("🎯 Бюджеты по категориям", expanded=False):
            limits = storage.get_budgets()
            target_month = st.selectbox("Месяц", months, index=len(months) - 1, key="budget_month")
            editor = pd.DataFrame(
                {"Категория": expense_cats,
                 "Лимит в месяц": [float(limits.get(c, 0.0)) for c in expense_cats]}
            )
            edited_limits = st.data_editor(
                editor,
                width="stretch",
                hide_index=True,
                column_config={
                    "Категория": st.column_config.TextColumn("Категория", disabled=True),
                    "Лимит в месяц": st.column_config.NumberColumn(
                        "Лимит в месяц", min_value=0.0, format="%.0f",
                        help="0 — лимит не задан",
                    ),
                },
                key="budget_editor",
            )
            if st.button("Сохранить лимиты"):
                storage.set_budgets(dict(zip(edited_limits["Категория"], edited_limits["Лимит в месяц"])))
                st.success("Лимиты сохранены")
                st.rerun()

            status = insights.budget_status(df, limits, target_month)
            if status.empty:
                st.info("Лимиты не заданы — проставьте их в таблице выше и сохраните.")
            else:
                for row in status.itertuples():
                    icon = {"превышен": "🔴", "на грани": "🟡", "в норме": "🟢"}[row.Статус]
                    st.progress(
                        min(row.Доля, 1.0),
                        text=f"{icon} {row.Категория}: {fmt_money(row.Потрачено)} "
                             f"из {fmt_money(row.Лимит)} ({row.Доля:.0%})",
                    )

with tab_tx:
    df = storage.fetch_df()
    if df.empty:
        st.info("База пуста — импортируйте выгрузку на вкладке «Импорт»")
    else:
        df["dt"] = pd.to_datetime(df["dt"])
        if "risk" not in df.columns:
            df["risk"] = ""
        df["risk"] = df["risk"].fillna("")

        st.markdown("**Фильтры и сортировка**")
        f1, f2, f3, f4 = st.columns([2, 1, 1.5, 1.5])
        search = f1.text_input("🔍 Поиск (описание, категория)", key="tx_search")
        type_sel = f2.multiselect("Тип", ["Расход", "Доход"], default=["Расход", "Доход"], key="tx_type")
        risk_sel = f3.multiselect(
            "Риск", ["🔴 высокий", "🟡 средний", "без риска"],
            default=["🔴 высокий", "🟡 средний", "без риска"], key="tx_risk",
        )
        cat_sel = f4.multiselect("Категория", all_cats, default=[], key="tx_cat")

        d1, d2, d3, d4 = st.columns([1, 1, 1.5, 1])
        min_d, max_d = df["dt"].dt.date.min(), df["dt"].dt.date.max()
        date_from = d1.date_input("С даты", value=min_d, min_value=min_d, max_value=max_d, key="tx_d1")
        date_to = d2.date_input("По дату", value=max_d, min_value=min_d, max_value=max_d, key="tx_d2")
        sort_col = d3.selectbox("Сортировка", ["Дата", "Сумма", "Категория", "Риск", "Описание"], key="tx_sort")
        sort_desc = d4.checkbox("По убыванию", value=True, key="tx_sort_desc")

        view = pd.DataFrame(
            {
                "id": df["id"],
                "Дата": df["dt"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                "_date": df["dt"],
                "Тип": df["type"].map({"income": "Доход", "expense": "Расход"}),
                "Сумма": df["amount"].abs(),
                "Категория": df["category"],
                "Подкатегория": df["subcategory"],
                "Описание": df["description"],
                "Риск": df["risk"].map(risk_icon),
                "_risk_order": df["risk"].map(lambda r: RISK_ORDER.get(r, 2)),
            }
        )

        filtered = view.copy()
        if search:
            s = search.lower()
            mask = (
                filtered["Описание"].str.lower().str.contains(s, na=False)
                | filtered["Категория"].str.lower().str.contains(s, na=False)
                | filtered["Подкатегория"].str.lower().str.contains(s, na=False)
            )
            filtered = filtered[mask]
        filtered = filtered[filtered["Тип"].isin(type_sel)]
        filtered = filtered[filtered["Риск"].isin(risk_sel)]
        if cat_sel:
            filtered = filtered[filtered["Категория"].isin(cat_sel)]
        filtered = filtered[
            (filtered["_date"].dt.date >= date_from) & (filtered["_date"].dt.date <= date_to)
        ]

        key = "_risk_order" if sort_col == "Риск" else sort_col
        filtered = filtered.sort_values(key, ascending=not sort_desc).drop(
            columns=["_date", "_risk_order"]
        )

        n_risky = int((df["risk"] != "").sum())
        filters_active = (
            bool(search) or len(type_sel) != 2 or len(risk_sel) != 3
            or bool(cat_sel) or date_from != min_d or date_to != max_d
        )
        st.caption(
            f"Показано {len(filtered)} из {len(view)} записей · рискованных в базе: {n_risky}. "
            "Сортировка — также кликом по заголовку столбца."
        )
        if filters_active:
            st.info(
                "Фильтр активен: при сохранении скрытые строки не изменяются и не удаляются."
            )

        visible_ids = set(filtered["id"].dropna().astype(int).tolist())
        edited = st.data_editor(
            filtered,
            num_rows="dynamic",
            width="stretch",
            column_config={
                "id": st.column_config.NumberColumn("ID", disabled=True),
                "Дата": st.column_config.TextColumn("Дата"),
                "Тип": st.column_config.SelectboxColumn("Тип", options=["Расход", "Доход"]),
                "Сумма": st.column_config.NumberColumn("Сумма", min_value=0, format="%.2f"),
                "Категория": st.column_config.SelectboxColumn("Категория", options=all_cats),
                "Подкатегория": st.column_config.TextColumn("Подкатегория"),
                "Описание": st.column_config.TextColumn("Описание", width="large"),
                "Риск": st.column_config.TextColumn("Риск", disabled=True),
            },
        )
        if st.button("Сохранить изменения", type="primary"):
            try:
                added, updated, deleted = storage.apply_changes(edited, visible_ids=visible_ids)
            except Exception as e:
                st.error(f"Не удалось сохранить: {e}. Изменения не применены.")
            else:
                st.success(f"Добавлено: {added}, обновлено: {updated}, удалено: {deleted}")
                st.rerun()

with tab_rules:
    st.subheader("Правила классификации")
    st.caption(
        "Правило ловит фрагмент описания и раскладывает операцию бесплатно — "
        "в отличие от памяти, которая помнит конкретные описания, оно сработает "
        "и на точках сети, которых в базе ещё не было. Ваши правила сильнее "
        "встроенных: если завести «магнит → Красота», спорить агент не будет."
    )

    rules_now = storage.rules_df()
    all_tx = storage.fetch_df()

    st.markdown("##### Новое правило")
    r1, r2, r3 = st.columns([2, 1, 1])
    pattern = r1.text_input(
        "Фрагмент описания",
        key="rule_pattern",
        placeholder="magnit",
        help="Регистр и «ё» не важны. Короткий фрагмент ловит больше: «magnit» поймает и MAGNIT MM, и MAGNIT-KOSMETIK.",
    ).strip()
    rule_cat = r2.selectbox("Категория", all_cats, key="rule_category")
    rule_subs = subcategories_of(rule_cat)
    rule_sub = r3.selectbox("Подкатегория", rule_subs, key="rule_subcategory")

    # Показываем, что правило поймает, до того как оно заведено: короткий
    # фрагмент вроде «ka» цепляет пол-базы, и увидеть это надо заранее.
    matched = pd.DataFrame()
    if pattern:
        needle = pattern.lower().replace("ё", "е")
        haystack = (
            all_tx["description"].fillna("").str.lower().str.replace("ё", "е", regex=False)
            if not all_tx.empty
            else pd.Series(dtype=str)
        )
        matched = all_tx[haystack.str.contains(needle, regex=False, na=False)] if not all_tx.empty else pd.DataFrame()
        if matched.empty:
            st.info("В базе пока нет операций с таким фрагментом — правило начнёт работать при импорте.")
        else:
            wrong = matched[
                (matched["category"] != rule_cat) | (matched["subcategory"] != rule_sub)
            ]
            st.success(
                f"Поймает операций: {len(matched)} на {matched['amount'].abs().sum():,.0f} ₽"
                f" · из них сейчас разложено иначе: {len(wrong)}".replace(",", " ")
            )
            with st.expander("Какие именно операции", expanded=False):
                st.dataframe(
                    matched[["dt", "description", "category", "subcategory", "amount"]]
                    .rename(columns={
                        "dt": "Дата", "description": "Описание", "category": "Категория",
                        "subcategory": "Подкатегория", "amount": "Сумма",
                    }),
                    width="stretch",
                    hide_index=True,
                )

    b1, b2 = st.columns([1, 2])
    if b1.button("Добавить правило", type="primary", disabled=not pattern):
        storage.add_rule(pattern, rule_cat, rule_sub)
        st.success(f"Правило «{pattern}» → {rule_cat} / {rule_sub} сохранено.")
        st.rerun()
    apply_now = b2.checkbox(
        "Сразу применить к уже импортированным операциям",
        value=False,
        key="rule_apply_now",
        help="Без этого правило подействует только на следующий импорт.",
    )
    if apply_now and pattern and not matched.empty:
        if b2.button(f"Переразложить {len(matched)} операций"):
            storage.add_rule(pattern, rule_cat, rule_sub)
            storage.update_assignments(
                {int(r.id): (rule_cat, rule_sub) for r in matched.itertuples()}
            )
            st.success(f"Правило сохранено, переразложено операций: {len(matched)}")
            st.rerun()

    st.divider()
    st.markdown("##### Что чаще всего остаётся неразобранным")
    st.caption("Это кандидаты в правила: операции, которые агент не смог разложить сам.")
    if all_tx.empty:
        st.info("База пуста — сначала импортируйте выгрузку.")
    else:
        unresolved = all_tx[(all_tx["subcategory"] == "Разное") | (all_tx["risk"] == "высокий")].copy()
        if unresolved.empty:
            st.success("Все операции разложены по подкатегориям — заводить нечего.")
        else:
            unresolved["Ключ"] = unresolved["description"].map(storage.normalize_key)
            top = (
                unresolved.groupby("Ключ")
                .agg(Операций=("id", "count"), Сумма=("amount", lambda s: round(s.abs().sum(), 2)),
                     Пример=("description", "first"))
                .sort_values(["Операций", "Сумма"], ascending=False)
                .head(15)
                .reset_index()
            )
            st.dataframe(top, width="stretch", hide_index=True)

    st.divider()
    st.markdown("##### Действующие правила")
    if rules_now.empty:
        st.info("Своих правил пока нет. Встроенные продолжают работать.")
    else:
        view_rules = pd.DataFrame(
            {
                "Фрагмент": rules_now["pattern"],
                "Категория": rules_now["category"],
                "Подкатегория": rules_now["subcategory"],
                "Удалить": False,
            }
        )
        edited_rules = st.data_editor(
            view_rules,
            width="stretch",
            hide_index=True,
            column_config={
                "Фрагмент": st.column_config.TextColumn("Фрагмент", disabled=True, width="large"),
                "Категория": st.column_config.TextColumn("Категория", disabled=True),
                "Подкатегория": st.column_config.TextColumn("Подкатегория", disabled=True),
                "Удалить": st.column_config.CheckboxColumn("Удалить"),
            },
            key="rules_editor",
        )
        to_drop = edited_rules.loc[edited_rules["Удалить"], "Фрагмент"].tolist()
        if st.button("Удалить отмеченные", disabled=not to_drop):
            storage.delete_rules(to_drop)
            st.success(f"Удалено правил: {len(to_drop)}")
            st.rerun()

with tab_memory:
    st.subheader("Что агент уже знает")
    st.caption(
        "Сюда попадают решения LLM и ваши правки на вкладке «Транзакции». "
        "Знакомая операция в следующем импорте раскладывается из памяти — "
        "без запроса к модели и без оплаты. Правка человека всегда важнее ответа модели."
    )
    mem = storage.learned_df()
    if mem.empty:
        st.info(
            "Память пуста. Она наполнится сама: после первого импорта с LLM и после "
            "ваших правок категорий на вкладке «Транзакции»."
        )
    else:
        by_user = int((mem["source"] == "user").sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Записей в памяти", len(mem))
        m2.metric("Из них ваших правок", by_user)
        m3.metric("Сэкономлено запросов", int(mem["hits"].sum()))

        view = pd.DataFrame(
            {
                "Ключ": mem["pattern"],
                "Категория": mem["category"],
                "Подкатегория": mem["subcategory"],
                "Источник": mem["source"].map({"user": "👤 правка", "llm": "🤖 модель"}),
                "Попаданий": mem["hits"],
                "Удалить": False,
            }
        )
        edited_mem = st.data_editor(
            view,
            width="stretch",
            hide_index=True,
            column_config={
                "Ключ": st.column_config.TextColumn("Ключ", disabled=True, width="large"),
                "Категория": st.column_config.TextColumn("Категория", disabled=True),
                "Подкатегория": st.column_config.TextColumn("Подкатегория", disabled=True),
                "Источник": st.column_config.TextColumn("Источник", disabled=True),
                "Попаданий": st.column_config.NumberColumn("Попаданий", disabled=True),
                "Удалить": st.column_config.CheckboxColumn("Удалить"),
            },
            key="memory_editor",
        )
        to_forget = edited_mem.loc[edited_mem["Удалить"], "Ключ"].tolist()
        if st.button("Забыть отмеченное", disabled=not to_forget):
            storage.forget(to_forget)
            st.success(f"Удалено записей: {len(to_forget)}")
            st.rerun()
