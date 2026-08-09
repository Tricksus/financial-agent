import pandas as pd
import plotly.express as px
import streamlit as st

from agent import advisor, classifier, parser, storage
from agent.categories import load_categories
from agent.config import DEFAULT_MODEL

st.set_page_config(page_title="Финансовый агент", page_icon="💰", layout="wide")
storage.init_db()

expense_tree, income_tree = load_categories()
expense_cats = [c["name"] for c in expense_tree]
income_cats = [c["name"] for c in income_tree]
all_cats = expense_cats + [c for c in income_cats if c not in expense_cats]

RISK_COLORS = {"высокий": "#ffd6d6", "средний": "#fff3cd"}
RISK_ICONS = {"высокий": "🔴 высокий", "средний": "🟡 средний"}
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
def advisor_dialog(df, model_default):
    st.caption(
        "Локальная LLM видит вашу статистику и отвечает на вопросы о тратах. "
        "Например: «Какие статьи расходов можно оптимизировать?»"
    )
    model = st.text_input("Модель Ollama", model_default, key="advisor_model")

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
                                        st.session_state["advisor_ctx"], model)
                )
            except Exception as e:
                answer = f"Не удалось получить ответ: {e}"
                st.error(
                    "Ollama недоступна или модель не найдена. Проверьте `ollama list` "
                    "и имя модели выше."
                )
        st.session_state["advisor_chat"].append({"role": "assistant", "content": answer})
        st.rerun()

    if st.session_state["advisor_chat"] and st.button("🗑 Очистить диалог"):
        st.session_state.pop("advisor_chat", None)
        st.session_state.pop("advisor_ctx", None)
        st.rerun()


tab_import, tab_analytics, tab_tx = st.tabs(["📥 Импорт", "📊 Аналитика", "📝 Транзакции"])

with tab_import:
    st.subheader("Загрузка выгрузки из банка")
    st.caption(
        "Перетащите один или несколько файлов выгрузки (xlsx) в область ниже "
        "или нажмите, чтобы выбрать. Данные сохраняются в базу автоматически "
        "сразу после обработки — повторный импорт того же файла не создаёт дублей. "
        "Транзакции с риском неверной категории подсвечиваются цветом."
    )
    uploaded = st.file_uploader(
        "Перетащите файлы выгрузки сюда (xlsx)",
        type=["xlsx"],
        accept_multiple_files=True,
    )
    c1, c2 = st.columns([1, 2])
    use_llm = c1.checkbox("LLM-классификация (Ollama)", value=True)
    model = c2.text_input("Модель", DEFAULT_MODEL)

    if uploaded and st.button("Обработать", type="primary"):
        frames = []
        total_added = total_skipped = 0
        for f in uploaded:
            with st.spinner(f"Чтение {f.name}..."):
                tx = parser.parse_xlsx(f, f.name)
            if tx.empty:
                st.warning(f"{f.name}: нет операций со статусом OK")
                continue
            bar = st.progress(0, text=f"Классификация {f.name}...")
            tx, llm_used = classifier.classify(
                tx,
                use_llm=use_llm,
                model=model,
                progress_cb=lambda d, t: bar.progress(d / t, text=f"Классификация {f.name}: {d}/{t}"),
            )
            bar.empty()
            if use_llm and not llm_used:
                st.warning(f"{f.name}: Ollama недоступна — применена классификация по правилам")
            added, skipped = storage.insert_many(tx)
            total_added += added
            total_skipped += skipped
            frames.append(tx)
            st.success(f"{f.name}: добавлено {added}, пропущено дублей {skipped}")
        if frames:
            st.session_state["last_import"] = pd.concat(frames, ignore_index=True)
            st.success(f"Итого сохранено в базу: добавлено {total_added}, пропущено дублей {total_skipped}")

    last = st.session_state.get("last_import")
    if last is not None:
        risk = last["risk"].fillna("") if "risk" in last.columns else pd.Series([""] * len(last))
        n_high = int((risk == "высокий").sum())
        n_mid = int((risk == "средний").sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Импортировано", len(last))
        m2.metric("🔴 Высокий риск", n_high)
        m3.metric("🟡 Средний риск", n_mid)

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
            advisor_dialog(df, model_default=DEFAULT_MODEL)

        df["dt"] = pd.to_datetime(df["dt"])
        df["month"] = df["dt"].dt.strftime("%Y-%m")
        months = sorted(df["month"].unique())

        sel = st.multiselect("Период (месяцы)", months, default=months)
        d = df[df["month"].isin(sel)]

        income_total = d.loc[d["type"] == "income", "amount"].sum()
        expense_total = -d.loc[d["type"] == "expense", "amount"].sum()
        m1, m2, m3 = st.columns(3)
        m1.metric("Доходы", fmt_money(income_total))
        m2.metric("Расходы", fmt_money(expense_total))
        m3.metric("Баланс", fmt_money(income_total - expense_total))

        level = st.radio("Разбивка расходов", ["Категории", "Подкатегории"], horizontal=True)
        exp = d[d["type"] == "expense"].copy()
        if level == "Категории":
            exp["label"] = exp["category"]
        else:
            exp["label"] = exp["category"] + " / " + exp["subcategory"]
        grp = exp.groupby("label")["amount"].sum().abs().sort_values(ascending=False)

        if grp.empty:
            st.info("Расходов за выбранный период нет")
        else:
            fig = px.pie(values=grp.values, names=grp.index, hole=0.5)
            fig.update_traces(textinfo="percent+label")
            fig.update_layout(title="Расходы по категориям", margin=dict(t=40, b=10))
            st.plotly_chart(fig, width="stretch")

        monthly = d.groupby(["month", "type"])["amount"].sum().abs().reset_index()
        monthly["Тип"] = monthly["type"].map({"income": "Доходы", "expense": "Расходы"})
        fig2 = px.bar(
            monthly,
            x="month",
            y="amount",
            color="Тип",
            barmode="group",
            color_discrete_map={"Доходы": "#2ca02c", "Расходы": "#d62728"},
        )
        fig2.update_layout(
            title="Доходы и расходы по месяцам",
            xaxis_title="Месяц",
            yaxis_title="Сумма, ₽",
            margin=dict(t=40, b=10),
        )
        st.plotly_chart(fig2, width="stretch")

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
