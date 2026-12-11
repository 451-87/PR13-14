import numpy as np
import pandas as pd
import streamlit as st


class MembraneMathCore:
    """Ядро математичного моделювання каскаду зворотного осмосу."""

    @staticmethod
    def mix(flow_rec: float, conc_rec: float, conc_feed: float, flow_total: float) -> tuple[float, float]:
        flow_raw = flow_total - flow_rec
        conc_mix = (flow_rec * conc_rec + flow_raw * conc_feed) / flow_total
        return flow_raw, conc_mix

    @staticmethod
    def split(flow_conc: float, ratio_rec: float) -> tuple[float, float]:
        flow_rec = flow_conc * ratio_rec
        flow_out = flow_conc - flow_rec
        return flow_rec, flow_out

    @staticmethod
    def separate(flow_in: float, conc_in: float, sel: float, rec: float) -> tuple[float, float, float, float]:
        flow_p = flow_in * rec
        flow_c = flow_in - flow_p
        conc_p = conc_in * (1.0 - sel)
        conc_c = (flow_in * conc_in - flow_p * conc_p) / flow_c
        return flow_p, conc_p, flow_c, conc_c

    @staticmethod
    def unite_recycles(f1: float, c1: float, f2: float, c2: float) -> tuple[float, float]:
        f_sum = f1 + f2
        if f_sum <= 0.0:
            return 0.0, 0.0
        c_sum = (f1 * c1 + f2 * c2) / f_sum
        return f_sum, c_sum

    @classmethod
    def run_1_stage(cls, ci: float, gv: float, xz: float, xp: float, xr: float, n: int) -> dict:
        cv = 1.2 * ci
        for _ in range(n):
            gp, cp, gk, ck = cls.separate(gv, cv, xz, xp)
            gr, gs = cls.split(gk, xr)
            gi, cv = cls.mix(gr, ck, ci, gv)

        lp = gi * ci
        rp = gp * cp + gs * ck
        diff = lp - rp
        return {
            "Cv": cv, "Cp": cp, "Ck": ck,
            "Gi": gi, "Gk": gk, "Gp": gp, "Gs": gs, "Gr": gr,
            "LP": lp, "RP": rp, "delta": diff, "valid": abs(diff) <= 0.0001,
        }

    @classmethod
    def run_2_stage(cls, ci: float, gv: float, xz: float, xp: float, xr1: float, xr2: float, n: int) -> dict:
        cv1 = 1.1 * ci
        for _ in range(n):
            gp1, cp1, gk1, ck1 = cls.separate(gv, cv1, xz, xp)
            gp2, cp2, gk2, ck2 = cls.separate(gp1, cp1, xz, xp)
            gr1, gs1 = cls.split(gk1, xr1)
            gr2, gs2 = cls.split(gk2, xr2)
            grr, ckk = cls.unite_recycles(gr1, ck1, gr2, ck2)
            gii, cv1 = cls.mix(grr, ckk, ci, gv)

        lp = gii * ci
        rp = gp2 * cp2 + gs1 * ck1 + gs2 * ck2
        diff = lp - rp
        return {
            "Cv1": cv1, "Cp1": cp1, "Ck1": ck1,
            "Cp2": cp2, "Ck2": ck2,
            "Gii": gii, "Gp1": gp1, "Gk1": gk1, "Gp2": gp2, "Gk2": gk2,
            "Gr1": gr1, "Gs1": gs1, "Gr2": gr2, "Gs2": gs2,
            "Grr": grr, "Ckk": ckk,
            "LP": lp, "RP": rp, "delta": diff, "valid": abs(diff) <= 0.0001,
        }

    @classmethod
    def solve_xr2_bisection(cls, ci: float, gv: float, xz: float, xp: float, xr1: float, n: int) -> tuple[float, float]:
        # Перевірка знаку на краях інтервалу [0.0, 0.95] для монотонного пошуку кореня Cv1(Xr2) - Ci = 0
        lo, hi = 0.0, 0.95
        f_lo = cls.run_2_stage(ci, gv, xz, xp, xr1, lo, n)["Cv1"] - ci
        f_hi = cls.run_2_stage(ci, gv, xz, xp, xr1, hi, n)["Cv1"] - ci

        if f_lo * f_hi <= 0:
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                f_mid = cls.run_2_stage(ci, gv, xz, xp, xr1, mid, n)["Cv1"] - ci
                if abs(f_mid) < 1e-7:
                    return mid, abs(f_mid)
                if f_lo * f_mid <= 0:
                    hi = mid
                    f_hi = f_mid
                else:
                    lo = mid
                    f_lo = f_mid
            best = 0.5 * (lo + hi)
            err = abs(cls.run_2_stage(ci, gv, xz, xp, xr1, best, n)["Cv1"] - ci)
            return best, err

        # Резервний точний перебір, якщо корінь на межі
        candidates = np.linspace(0.0, 0.95, 1901)
        best = 0.0
        min_err = float("inf")
        for cand in candidates:
            err = abs(cls.run_2_stage(ci, gv, xz, xp, xr1, float(cand), n)["Cv1"] - ci)
            if err < min_err:
                min_err = err
                best = float(cand)
        return best, min_err


def metric_card(title: str, value: str, subtitle: str, accent: str = "#1f77b4"):
    st.markdown(
        f"""
        <div style="border-left: 4px solid {accent}; background: rgba(128, 128, 128, 0.07);
                    padding: 12px 16px; border-radius: 6px; margin-bottom: 8px;">
            <div style="font-size: 0.85rem; opacity: 0.8;">{title}</div>
            <div style="font-size: 1.45rem; font-weight: 700; margin: 2px 0;">{value}</div>
            <div style="font-size: 0.8rem; opacity: 0.75;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(page_title="RO Calculator | Варіант 3", page_icon="💠", layout="wide")

st.markdown(
    """
    <div style="padding: 14px 20px; border-radius: 10px; background: linear-gradient(90deg, #0f4c81, #1b7fa8); color: white; margin-bottom: 18px;">
        <h2 style="margin: 0; color: white;">💠 Калькулятор мембранного розділення (Зворотний осмос)</h2>
        <p style="margin: 4px 0 0 0; opacity: 0.9;">Ітераційне моделювання 1- та 2-ступеневих схем з автоматичним балансуванням потоків</p>
    </div>
    """,
    unsafe_allow_html=True,
)

nav_col1, nav_col2 = st.columns([2.2, 1])
with nav_col1:
    stage_mode = st.selectbox(
        "Режим технологічної лінії",
        options=["1-ступенева схема (ЗО-1)", "2-ступенева схема (ЗО-2)"],
    )
with nav_col2:
    n_steps = st.number_input("Кількість ітераційних кроків (N)", min_value=1, max_value=1000, value=100, step=10)

st.markdown("### Вхідні дані установки")
in1, in2, in3 = st.columns(3)
with in1:
    ci_val = st.number_input("Початкова концентрація Ci, мг/л", value=1000.0, step=10.0)
    gv_val = st.number_input("Витрата суміші на мембрану Gv, м³/год", value=100.0, step=5.0)
with in2:
    xz_val = st.slider("Селективність мембрани Xz", 0.800, 0.999, 0.990, step=0.005, format="%.3f")
    xp_val = st.slider("Частка відбору перміату Xp", 0.05, 0.50, 0.20, step=0.01, format="%.2f")
with in3:
    if stage_mode.startswith("1-ступенева"):
        xr_val = st.slider("Частка рециркуляту Xr", 0.00, 0.95, 0.77, step=0.01, format="%.2f")
    else:
        xr1_val = st.slider("Рециркуляція 1-го ступеня Xr1", 0.00, 0.90, 0.20, step=0.01, format="%.2f")
        if "v3_xr2" not in st.session_state:
            st.session_state.v3_xr2 = 0.25
        xr2_val = st.number_input(
            "Рециркуляція 2-го ступеня Xr2",
            min_value=0.0,
            max_value=0.95,
            value=st.session_state.v3_xr2,
            step=0.001,
            format="%.4f",
        )
        st.session_state.v3_xr2 = xr2_val

st.markdown("---")

if stage_mode.startswith("1-ступенева"):
    out = MembraneMathCore.run_1_stage(ci_val, gv_val, xz_val, xp_val, xr_val, int(n_steps))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Вхідний потік Gi", f"{out['Gi']:.2f} м³/год", f"Концентрація Ci = {ci_val:.1f} мг/л", "#2b8cbe")
    with c2:
        metric_card("Суміш перед мембраною Cv", f"{out['Cv']:.2f} мг/л", f"Загальна витрата Gv = {gv_val:.1f} м³/год", "#1f77b4")
    with c3:
        metric_card("Очищений перміат Cp", f"{out['Cp']:.2f} мг/л", f"Вихід фільтрату Gp = {out['Gp']:.2f} м³/год", "#2ca02c")
    with c4:
        metric_card("Концентрат Ck", f"{out['Ck']:.2f} мг/л", f"Скид Gs = {out['Gs']:.2f} | Рецикл Gr = {out['Gr']:.2f}", "#d95f02")

    st.markdown("#### Повна характеристика потоків (ЗО-1)")
    summary_table = pd.DataFrame({
        "Код потоку": ["Gi", "Gv", "Gp", "Gk", "Gr", "Gs"],
        "Опис": ["Початкова вода", "Живлення мембрани", "Перміат", "Загальний концентрат", "Рециркулят", "Скид концентрату"],
        "Об'ємна витрата, м³/год": [out["Gi"], gv_val, out["Gp"], out["Gk"], out["Gr"], out["Gs"]],
        "Концентрація солей, мг/л": [ci_val, out["Cv"], out["Cp"], out["Ck"], out["Ck"], out["Ck"]],
    })
    st.table(summary_table.style.format({"Об'ємна витрата, м³/год": "{:.2f}", "Концентрація солей, мг/л": "{:.2f}"}))

else:
    out = MembraneMathCore.run_2_stage(ci_val, gv_val, xz_val, xp_val, xr1_val, st.session_state.v3_xr2, int(n_steps))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Суміш на 1-й ступінь Cv1", f"{out['Cv1']:.2f} мг/л", f"Різниця (Cv1 - Ci): {out['Cv1'] - ci_val:+.2f} мг/л", "#1f77b4")
    with c2:
        metric_card("Перміат 1-го ступеня Cp1", f"{out['Cp1']:.2f} мг/л", f"Витрата Gp1 = {out['Gp1']:.2f} м³/год", "#3182bd")
    with c3:
        metric_card("Кінцевий перміат Cp2", f"{out['Cp2']:.4f} мг/л", f"Витрата Gp2 = {out['Gp2']:.2f} м³/год", "#2ca02c")
    with c4:
        metric_card("Концентрат 2-го ступеня Ck2", f"{out['Ck2']:.2f} мг/л", f"Скид Gs2 = {out['Gs2']:.2f} м³/год", "#d95f02")

    opt_box1, opt_box2 = st.columns([1.3, 2.7])
    with opt_box1:
        if st.button("⚙️ Автоматично підібрати Xr2", type="primary", use_container_width=True):
            found_xr2, residual_err = MembraneMathCore.solve_xr2_bisection(ci_val, gv_val, xz_val, xp_val, xr1_val, int(n_steps))
            st.session_state.v3_xr2 = float(found_xr2)
            st.rerun()
    with opt_box2:
        st.info(
            f"Умова оптимізації **Cv1 ≈ Ci**: поточне `Xr2 = {st.session_state.v3_xr2:.4f}`, "
            f"відхилення `|Cv1 - Ci| = {abs(out['Cv1'] - ci_val):.4f} мг/л`."
        )

    st.markdown("#### Порівняльна таблиця параметрів І та ІІ ступенів")
    summary_table = pd.DataFrame({
        "Ступінь очищення": ["1-й ступінь", "2-й ступінь"],
        "Gp, м³/год": [out["Gp1"], out["Gp2"]],
        "Cp, мг/л": [out["Cp1"], out["Cp2"]],
        "Gk, м³/год": [out["Gk1"], out["Gk2"]],
        "Ck, мг/л": [out["Ck1"], out["Ck2"]],
        "Gr, м³/год": [out["Gr1"], out["Gr2"]],
        "Gs, м³/год": [out["Gs1"], out["Gs2"]],
    })
    st.table(summary_table.style.format({
        "Gp, м³/год": "{:.2f}",
        "Cp, мг/л": "{:.4f}",
        "Gk, м³/год": "{:.2f}",
        "Ck, мг/л": "{:.2f}",
        "Gr, м³/год": "{:.2f}",
        "Gs, м³/год": "{:.2f}",
    }))

st.markdown("### Перевірка збіжності матеріального балансу")
bal1, bal2, bal3 = st.columns(3)
with bal1:
    metric_card("Прихід солей (LP)", f"{out['LP']:.2f}", "мг·м³/год", "#4a5568")
with bal2:
    metric_card("Витрата солей (RP)", f"{out['RP']:.2f}", "мг·м³/год", "#4a5568")
with bal3:
    status_label = "Баланс виконано (OK)" if out["valid"] else "Похибка перевищує допуск"
    status_color = "#2ca02c" if out["valid"] else "#e53e3e"
    metric_card("Нев'язка (LP - RP)", f"{out['delta']:.2e}", status_label, status_color)
