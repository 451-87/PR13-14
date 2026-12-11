import io
from dataclasses import dataclass
import numpy as np
import pandas as pd
import streamlit as st


@dataclass
class StreamState:
    flow_rate: float
    concentration: float

    @property
    def salt_load(self) -> float:
        return self.flow_rate * self.concentration


@dataclass
class MembraneStageOutput:
    feed: StreamState
    permeate: StreamState
    concentrate: StreamState
    recycle: StreamState
    reject_waste: StreamState


class ReverseOsmosisPlant:
    """Об'єктно-орієнтована модель розрахунку мембранного опріснення."""

    def __init__(self, feed_conc: float, membrane_feed_flow: float, selectivity: float, recovery: float):
        self.c_in = float(feed_conc)
        self.q_mem = float(membrane_feed_flow)
        self.r_sel = float(selectivity)
        self.y_rec = float(recovery)

    def _evaluate_stage(self, q_in: float, c_in: float, recycle_fraction: float) -> MembraneStageOutput:
        q_perm = q_in * self.y_rec
        q_conc = q_in - q_perm
        c_perm = c_in * (1.0 - self.r_sel)
        c_conc = (q_in * c_in - q_perm * c_perm) / q_conc

        q_rec = q_conc * recycle_fraction
        q_waste = q_conc - q_rec

        return MembraneStageOutput(
            feed=StreamState(q_in, c_in),
            permeate=StreamState(q_perm, c_perm),
            concentrate=StreamState(q_conc, c_conc),
            recycle=StreamState(q_rec, c_conc),
            reject_waste=StreamState(q_waste, c_conc),
        )

    def _mix_two_streams(self, s1: StreamState, s2: StreamState) -> StreamState:
        total_q = s1.flow_rate + s2.flow_rate
        if total_q <= 0.0:
            return StreamState(0.0, 0.0)
        mixed_c = (s1.salt_load + s2.salt_load) / total_q
        return StreamState(total_q, mixed_c)

    def solve_single_stage(self, recycle_ratio: float, max_cycles: int) -> dict:
        c_mix = 1.2 * self.c_in
        stage = None
        fresh_feed = StreamState(0.0, self.c_in)

        for _ in range(max_cycles):
            stage = self._evaluate_stage(self.q_mem, c_mix, recycle_ratio)
            q_fresh = self.q_mem - stage.recycle.flow_rate
            fresh_feed = StreamState(q_fresh, self.c_in)
            mixed = self._mix_two_streams(fresh_feed, stage.recycle)
            c_mix = mixed.concentration

        mass_in = fresh_feed.salt_load
        mass_out = stage.permeate.salt_load + stage.reject_waste.salt_load
        imbalance = mass_in - mass_out

        return {
            "fresh_feed": fresh_feed,
            "stage1": stage,
            "c_mix": c_mix,
            "mass_in": mass_in,
            "mass_out": mass_out,
            "imbalance": imbalance,
            "is_balanced": abs(imbalance) <= 1e-4,
        }

    def solve_double_stage(self, recycle_1: float, recycle_2: float, max_cycles: int) -> dict:
        c_mix_1 = 1.1 * self.c_in
        st1 = None
        st2 = None
        fresh_feed = StreamState(0.0, self.c_in)
        combined_recycle = StreamState(0.0, 0.0)

        for _ in range(max_cycles):
            st1 = self._evaluate_stage(self.q_mem, c_mix_1, recycle_1)
            st2 = self._evaluate_stage(st1.permeate.flow_rate, st1.permeate.concentration, recycle_2)
            combined_recycle = self._mix_two_streams(st1.recycle, st2.recycle)
            q_fresh = self.q_mem - combined_recycle.flow_rate
            fresh_feed = StreamState(q_fresh, self.c_in)
            mixed_feed = self._mix_two_streams(fresh_feed, combined_recycle)
            c_mix_1 = mixed_feed.concentration

        mass_in = fresh_feed.salt_load
        mass_out = st2.permeate.salt_load + st1.reject_waste.salt_load + st2.reject_waste.salt_load
        imbalance = mass_in - mass_out

        return {
            "fresh_feed": fresh_feed,
            "stage1": st1,
            "stage2": st2,
            "combined_recycle": combined_recycle,
            "c_mix_1": c_mix_1,
            "mass_in": mass_in,
            "mass_out": mass_out,
            "imbalance": imbalance,
            "is_balanced": abs(imbalance) <= 1e-4,
        }

    def optimize_second_recycle(self, recycle_1: float, max_cycles: int) -> tuple[float, float]:
        # Двоетапний пошук оптимального Xr2: груба сітка + уточнення
        coarse_grid = np.linspace(0.0, 0.95, 96)
        best_r2 = 0.0
        best_err = float("inf")

        for candidate in coarse_grid:
            out = self.solve_double_stage(recycle_1, float(candidate), max_cycles)
            err = abs(out["c_mix_1"] - self.c_in)
            if err < best_err:
                best_err = err
                best_r2 = float(candidate)

        low = max(0.0, best_r2 - 0.02)
        high = min(0.95, best_r2 + 0.02)
        fine_grid = np.linspace(low, high, 401)
        for candidate in fine_grid:
            out = self.solve_double_stage(recycle_1, float(candidate), max_cycles)
            err = abs(out["c_mix_1"] - self.c_in)
            if err < best_err:
                best_err = err
                best_r2 = float(candidate)

        return best_r2, best_err


def render_app():
    st.set_page_config(
        page_title="RO Process Simulator | Варіант 1",
        page_icon="🧪",
        layout="wide",
    )

    st.title("🧪 Інженерний симулятор мембранного опріснення")
    st.caption("Розрахунок гідродинамічних та концентраційних параметрів одно- та двоступеневих установок зворотного осмосу")

    # Верхня панель керування замість класичної бічної панелі
    top_c1, top_c2 = st.columns([2, 1])
    with top_c1:
        scheme = st.radio(
            "Конфігурація технологічної схеми:",
            ["Одноступенева установка (1 ступінь)", "Двоступенева установка (2 ступені)"],
            horizontal=True,
        )
    with top_c2:
        iterations = st.number_input("Гранична кількість ітерацій", min_value=5, max_value=1000, value=100, step=5)

    is_single = scheme.startswith("Одноступенева")

    with st.expander("🔧 Технологічні параметри процесу", expanded=True):
        p1, p2, p3 = st.columns(3)
        with p1:
            c_in = st.number_input("Вихідна мінералізація води Ci, мг/л", min_value=10.0, value=1000.0, step=25.0)
            q_mem = st.number_input("Подача на мембранний модуль Gv, м³/год", min_value=1.0, value=100.0, step=5.0)
        with p2:
            r_sel = st.slider("Коефіцієнт затримання солей Xz", 0.800, 0.999, 0.990, step=0.005, format="%.3f")
            y_rec = st.slider("Ступінь вилучення фільтрату Xp", 0.05, 0.50, 0.20, step=0.01, format="%.2f")
        with p3:
            if is_single:
                xr_single = st.slider("Коефіцієнт рециркуляції Xr", 0.00, 0.95, 0.77, step=0.01, format="%.2f")
            else:
                xr_1 = st.slider("Рециркуляція 1-го ступеня Xr1", 0.00, 0.90, 0.20, step=0.01, format="%.2f")
                if "opt_xr2_state" not in st.session_state:
                    st.session_state.opt_xr2_state = 0.25
                xr_2 = st.number_input(
                    "Рециркуляція 2-го ступеня Xr2",
                    min_value=0.00,
                    max_value=0.95,
                    value=st.session_state.opt_xr2_state,
                    step=0.001,
                    format="%.4f",
                )
                st.session_state.opt_xr2_state = xr_2

    plant = ReverseOsmosisPlant(c_in, q_mem, r_sel, y_rec)

    if is_single:
        data = plant.solve_single_stage(xr_single, int(iterations))
        s1 = data["stage1"]

        st.subheader("📈 Ключові технологічні показники")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Свіжа вода (Gi)", f"{data['fresh_feed'].flow_rate:.2f} м³/год")
        k2.metric("Суміш перед модулем (Cv)", f"{data['c_mix']:.2f} мг/л")
        k3.metric("Очищений перміат (Cp)", f"{s1.permeate.concentration:.2f} мг/л")
        k4.metric("Розсіл / концентрат (Ck)", f"{s1.concentrate.concentration:.2f} мг/л")

        table_df = pd.DataFrame({
            "Назва потоку": ["Вихідна вода (Gi)", "Потік на модуль (Gv)", "Перміат (Gp)", "Концентрат (Gk)", "Рецикл (Gr)", "Дренажний скид (Gs)"],
            "Витрата, м³/год": [data["fresh_feed"].flow_rate, q_mem, s1.permeate.flow_rate, s1.concentrate.flow_rate, s1.recycle.flow_rate, s1.reject_waste.flow_rate],
            "Концентрація, мг/л": [c_in, data["c_mix"], s1.permeate.concentration, s1.concentrate.concentration, s1.recycle.concentration, s1.reject_waste.concentration],
            "Сольове навантаження, г/год": [
                data["fresh_feed"].salt_load,
                q_mem * data["c_mix"],
                s1.permeate.salt_load,
                s1.concentrate.salt_load,
                s1.recycle.salt_load,
                s1.reject_waste.salt_load,
            ],
        })

        left_view, right_view = st.columns([3, 2])
        with left_view:
            st.markdown("#### Матеріальна відомість потоків")
            st.dataframe(
                table_df.style.format({
                    "Витрата, м³/год": "{:.2f}",
                    "Концентрація, мг/л": "{:.2f}",
                    "Сольове навантаження, г/год": "{:.2f}",
                }),
                use_container_width=True,
                hide_index=True,
            )
        with right_view:
            st.markdown("#### Розподіл витрат (м³/год)")
            chart_df = pd.DataFrame({
                "Потік": ["Gi", "Gp", "Gr", "Gs"],
                "Витрата": [data["fresh_feed"].flow_rate, s1.permeate.flow_rate, s1.recycle.flow_rate, s1.reject_waste.flow_rate],
            }).set_index("Потік")
            st.bar_chart(chart_df)

    else:
        data = plant.solve_double_stage(xr_1, st.session_state.opt_xr2_state, int(iterations))
        s1 = data["stage1"]
        s2 = data["stage2"]

        st.subheader("📈 Результати двоступеневого очищення")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Концентрація живлення Cv1", f"{data['c_mix_1']:.2f} мг/л", delta=f"{data['c_mix_1'] - c_in:+.2f} мг/л")
        k2.metric("Перміат І ступеня (Cp1)", f"{s1.permeate.concentration:.2f} мг/л")
        k3.metric("Фінальний перміат (Cp2)", f"{s2.permeate.concentration:.4f} мг/л")
        k4.metric("Концентрат ІІ ступеня (Ck2)", f"{s2.concentrate.concentration:.2f} мг/л")

        # Блок оптимізації вбудовано безпосередньо під метриками
        with st.container(border=True):
            opt_c1, opt_c2 = st.columns([1, 3])
            with opt_c1:
                if st.button("⚡ Знайти Xr2 (Cv1 → Ci)", use_container_width=True):
                    best_r2, diff = plant.optimize_second_recycle(xr_1, int(iterations))
                    st.session_state.opt_xr2_state = float(best_r2)
                    st.rerun()
            with opt_c2:
                delta_c = abs(data["c_mix_1"] - c_in)
                st.markdown(
                    f"**Пошук режиму без розбавлення/концентрування на вході:** "
                    f"активне значення `Xr2 = {st.session_state.opt_xr2_state:.4f}`, "
                    f"нев'язка `|Cv1 - Ci| = {delta_c:.4f} мг/л`."
                )

        table_df = pd.DataFrame({
            "Ступінь": ["І ступінь", "ІІ ступінь"],
            "Перміат Gp, м³/год": [s1.permeate.flow_rate, s2.permeate.flow_rate],
            "Перміат Cp, мг/л": [s1.permeate.concentration, s2.permeate.concentration],
            "Концентрат Gk, м³/год": [s1.concentrate.flow_rate, s2.concentrate.flow_rate],
            "Концентрат Ck, мг/л": [s1.concentrate.concentration, s2.concentrate.concentration],
            "Рецикл Gr, м³/год": [s1.recycle.flow_rate, s2.recycle.flow_rate],
            "Скид Gs, м³/год": [s1.reject_waste.flow_rate, s2.reject_waste.flow_rate],
        })

        st.markdown("#### Зведена таблиця по ступенях")
        st.dataframe(
            table_df.style.format({
                "Перміат Gp, м³/год": "{:.2f}",
                "Перміат Cp, мг/л": "{:.4f}",
                "Концентрат Gk, м³/год": "{:.2f}",
                "Концентрат Ck, мг/л": "{:.2f}",
                "Рецикл Gr, м³/год": "{:.2f}",
                "Скид Gs, м³/год": "{:.2f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    b1, b2, b3, b4 = st.columns([1, 1, 1, 1.2])
    b1.metric("Надходження солей (LP)", f"{data['mass_in']:.2f}")
    b2.metric("Відведення солей (RP)", f"{data['mass_out']:.2f}")
    b3.metric("Похибка балансу (Δ)", f"{data['imbalance']:.2e}")
    with b4:
        csv_buffer = io.StringIO()
        table_df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="📥 Завантажити таблицю (CSV)",
            data=csv_buffer.getvalue(),
            file_name="ro_simulation_report.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if data["is_balanced"]:
        st.success("Збіжність підтверджено: матеріальний баланс виконується з точністю ≤ 0.0001.")
    else:
        st.warning("Увага: збільште кількість ітерацій для досягнення повної збіжності балансу.")


if __name__ == "__main__":
    render_app()
