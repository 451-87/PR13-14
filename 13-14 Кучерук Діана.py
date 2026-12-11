import numpy as np
import pandas as pd
import streamlit as st


def node_mixer(q_rec: float, c_rec: float, c_raw: float, q_total: float) -> tuple[float, float]:
    q_raw = q_total - q_rec
    c_blend = (q_rec * c_rec + q_raw * c_raw) / q_total
    return q_raw, c_blend


def node_splitter(q_brine: float, split_ratio: float) -> tuple[float, float]:
    q_rec = q_brine * split_ratio
    q_drain = q_brine - q_rec
    return q_rec, q_drain


def node_membrane(q_feed: float, c_feed: float, rejection: float, recovery: float) -> tuple[float, float, float, float]:
    q_perm = q_feed * recovery
    q_brine = q_feed - q_perm
    c_perm = c_feed * (1.0 - rejection)
    c_brine = (q_feed * c_feed - q_perm * c_perm) / q_brine
    return q_perm, c_perm, q_brine, c_brine


def merge_recycles(q_r1: float, c_k1: float, q_r2: float, c_k2: float) -> tuple[float, float]:
    q_sum = q_r1 + q_r2
    if q_sum == 0.0:
        return 0.0, 0.0
    c_sum = (q_r1 * c_k1 + q_r2 * c_k2) / q_sum
    return q_sum, c_sum


def compute_one_stage_ro(c_raw: float, q_feed: float, rejection: float, recovery: float, xr: float, max_iter: int) -> dict:
    c_mix = 1.2 * c_raw
    actual_iters = 0

    for step in range(1, max_iter + 1):
        actual_iters = step
        q_perm, c_perm, q_brine, c_brine = node_membrane(q_feed, c_mix, rejection, recovery)
        q_rec, q_drain = node_splitter(q_brine, xr)
        q_raw, c_mix_next = node_mixer(q_rec, c_brine, c_raw, q_feed)
        if abs(c_mix_next - c_mix) < 1e-11 and step >= 10:
            c_mix = c_mix_next
            break
        c_mix = c_mix_next

    in_salt = q_raw * c_raw
    out_salt = q_perm * c_perm + q_drain * c_brine
    residual = in_salt - out_salt

    return {
        "Cv": c_mix,
        "Cp": c_perm,
        "Ck": c_brine,
        "Gi": q_raw,
        "Gk": q_brine,
        "Gp": q_perm,
        "Gs": q_drain,
        "Gr": q_rec,
        "LP": in_salt,
        "RP": out_salt,
        "delta": residual,
        "iters": actual_iters,
        "ok": abs(residual) <= 1e-4,
    }


def compute_two_stage_ro(
    c_raw: float,
    q_feed: float,
    rejection: float,
    recovery: float,
    xr1: float,
    xr2: float,
    max_iter: int,
) -> dict:
    c_mix1 = 1.1 * c_raw
    actual_iters = 0

    for step in range(1, max_iter + 1):
        actual_iters = step
        gp1, cp1, gk1, ck1 = node_membrane(q_feed, c_mix1, rejection, recovery)
        gp2, cp2, gk2, ck2 = node_membrane(gp1, cp1, rejection, recovery)
        gr1, gs1 = node_splitter(gk1, xr1)
        gr2, gs2 = node_splitter(gk2, xr2)
        gr_tot, ck_tot = merge_recycles(gr1, ck1, gr2, ck2)
        g_in, c_mix1_next = node_mixer(gr_tot, ck_tot, c_raw, q_feed)
        if abs(c_mix1_next - c_mix1) < 1e-11 and step >= 10:
            c_mix1 = c_mix1_next
            break
        c_mix1 = c_mix1_next

    in_salt = g_in * c_raw
    out_salt = gp2 * cp2 + gs1 * ck1 + gs2 * ck2
    residual = in_salt - out_salt

    return {
        "Cv1": c_mix1,
        "Cp1": cp1,
        "Ck1": ck1,
        "Cp2": cp2,
        "Ck2": ck2,
        "Gii": g_in,
        "Gp1": gp1,
        "Gk1": gk1,
        "Gp2": gp2,
        "Gk2": gk2,
        "Gr1": gr1,
        "Gs1": gs1,
        "Gr2": gr2,
        "Gs2": gs2,
        "LP": in_salt,
        "RP": out_salt,
        "delta": residual,
        "iters": actual_iters,
        "ok": abs(residual) <= 1e-4,
    }


def scan_xr2_curve(c_raw: float, q_feed: float, rejection: float, recovery: float, xr1: float, max_iter: int):
    grid = np.linspace(0.0, 0.95, 951)
    cv1_values = []
    best_x = 0.0
    best_gap = float("inf")

    for val in grid:
        sim = compute_two_stage_ro(c_raw, q_feed, rejection, recovery, xr1, float(val), max_iter)
        cv1_values.append(sim["Cv1"])
        gap = abs(sim["Cv1"] - c_raw)
        if gap < best_gap:
            best_gap = gap
            best_x = float(val)

    curve_df = pd.DataFrame({
        "Xr2": grid,
        "Cv1 (мг/л)": cv1_values,
        "Цільова Ci (мг/л)": [c_raw] * len(grid),
    }).set_index("Xr2")

    return best_x, best_gap, curve_df


st.set_page_config(page_title="Розрахунок ЗО — Варіант 2", page_icon="🌊", layout="wide")

st.markdown("## 🌊 Моделювання водопідготовки методом зворотного осмосу")
st.write("Інтерактивний розрахунковий модуль із контролем збіжності ітерацій та аналізом рециркуляції.")

# Єдиний робочий простір із трьома колонками (без вкладок)
col_cfg, col_main, col_bal = st.columns([1.05, 1.85, 1.1], gap="medium")

with col_cfg:
    with st.container(border=True):
        st.markdown("### 1. Вихідні умови")
        topology = st.selectbox(
            "Схема установки",
            ["Одноступенева (1 ступінь)", "Двоступенева (2 ступені)"],
        )
        iter_limit = st.slider("Макс. кількість циклів (N)", 10, 500, 100, step=10)
        c_in = st.number_input("Вхідна концентрація Ci (мг/л)", value=1000.0, step=10.0)
        g_v = st.number_input("Витрата на мембрану Gv (м³/год)", value=100.0, step=5.0)
        x_z = st.slider("Селективність Xz", 0.800, 0.999, 0.990, step=0.005, format="%.3f")
        x_p = st.slider("Відбір перміату Xp", 0.05, 0.50, 0.20, step=0.01, format="%.2f")

        if topology.startswith("Одноступенева"):
            x_r = st.slider("Частка рециклу Xr", 0.00, 0.95, 0.77, step=0.01, format="%.2f")
        else:
            x_r1 = st.slider("Рецикл 1-го ступеня Xr1", 0.00, 0.90, 0.20, step=0.01, format="%.2f")
            if "v2_xr2" not in st.session_state:
                st.session_state.v2_xr2 = 0.25
            x_r2 = st.number_input(
                "Рецикл 2-го ступеня Xr2",
                min_value=0.0,
                max_value=0.95,
                value=st.session_state.v2_xr2,
                step=0.001,
                format="%.4f",
            )
            st.session_state.v2_xr2 = x_r2

with col_main:
    with st.container(border=True):
        st.markdown("### 2. Параметри потоків")
        if topology.startswith("Одноступенева"):
            ans = compute_one_stage_ro(c_in, g_v, x_z, x_p, x_r, iter_limit)
            c1, c2, c3 = st.columns(3)
            c1.metric("Суміш Cv", f"{ans['Cv']:.2f} мг/л")
            c2.metric("Перміат Cp", f"{ans['Cp']:.2f} мг/л")
            c3.metric("Концентрат Ck", f"{ans['Ck']:.2f} мг/л")

            df_one = pd.DataFrame({
                "Індекс": ["Gi (живлення)", "Gv (суміш)", "Gp (перміат)", "Gk (концентрат)", "Gr (рециркулят)", "Gs (скид)"],
                "G, м³/год": [ans["Gi"], g_v, ans["Gp"], ans["Gk"], ans["Gr"], ans["Gs"]],
                "C, мг/л": [c_in, ans["Cv"], ans["Cp"], ans["Ck"], ans["Ck"], ans["Ck"]],
            })
            st.dataframe(
                df_one.style.format({"G, м³/год": "{:.2f}", "C, мг/л": "{:.2f}"}),
                use_container_width=True,
                hide_index=True,
            )
        else:
            ans = compute_two_stage_ro(c_in, g_v, x_z, x_p, x_r1, st.session_state.v2_xr2, iter_limit)
            c1, c2, c3 = st.columns(3)
            c1.metric("Вхід І ст. Cv1", f"{ans['Cv1']:.2f} мг/л", delta=f"{ans['Cv1'] - c_in:.2f}")
            c2.metric("Перміат ІІ ст. Cp2", f"{ans['Cp2']:.4f} мг/л")
            c3.metric("Концентрат ІІ ст. Ck2", f"{ans['Ck2']:.2f} мг/л")

            df_two = pd.DataFrame({
                "Ступінь": ["Ступінь №1", "Ступінь №2"],
                "Gp (м³/год)": [ans["Gp1"], ans["Gp2"]],
                "Cp (мг/л)": [ans["Cp1"], ans["Cp2"]],
                "Gk (м³/год)": [ans["Gk1"], ans["Gk2"]],
                "Ck (мг/л)": [ans["Ck1"], ans["Ck2"]],
                "Gs (м³/год)": [ans["Gs1"], ans["Gs2"]],
            })
            st.dataframe(
                df_two.style.format({
                    "Gp (м³/год)": "{:.2f}",
                    "Cp (мг/л)": "{:.4f}",
                    "Gk (м³/год)": "{:.2f}",
                    "Ck (мг/л)": "{:.2f}",
                    "Gs (м³/год)": "{:.2f}",
                }),
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("#### Підбір Xr2 та графік чутливості Cv1(Xr2)")
            opt_x2, gap_val, curve_df = scan_xr2_curve(c_in, g_v, x_z, x_p, x_r1, iter_limit)
            b_opt, b_txt = st.columns([1.2, 2])
            with b_opt:
                if st.button("🎯 Встановити оптимальний Xr2", type="primary", use_container_width=True):
                    st.session_state.v2_xr2 = opt_x2
                    st.rerun()
            with b_txt:
                st.write(f"Оптимум: **Xr2 = {opt_x2:.4f}** (похибка `|Cv1 - Ci| = {gap_val:.4f} мг/л`)")

            st.line_chart(curve_df, height=210)

with col_bal:
    with st.container(border=True):
        st.markdown("### 3. Баланс мас")
        st.metric("Прихід солей LP", f"{ans['LP']:.2f} мг·м³/год")
        st.metric("Витрата солей RP", f"{ans['RP']:.2f} мг·м³/год")
        st.metric("Нев'язка Δ = LP - RP", f"{ans['delta']:.2e}")
        st.caption(f"Фактично виконано ітерацій: **{ans['iters']}**")

        if ans["ok"]:
            st.success("Баланс зійшовся (|Δ| ≤ 0.0001)")
        else:
            st.error("Баланс не зійшовся (|Δ| > 0.0001)")
