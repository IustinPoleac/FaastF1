"""Tab 03 — Strategy Timeline."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..charts import build_strategy_gantt
from ..components import cached_figure, compound_badge, kpi_row, section_card_close, section_card_open, safe_warn
from ..session import SessionData
from ._metrics import total_pits as _total_pits
from ._metrics import total_stints as _total_stints


def render(state: dict, data: SessionData, feat_view: pd.DataFrame) -> None:
    laps     = data.all_laps
    label_df = data.label_df
    total_pits = _total_pits(laps)
    sc_laps_n  = len(data.sc_laps)
    vsc_laps_n = len(data.vsc_laps)
    stints_n   = _total_stints(laps)

    undercuts_val = (
        str(int(label_df["UndercutLap"].sum()))
        if label_df is not None and "UndercutLap" in label_df.columns else "–"
    )
    kpi_row([
        dict(label="Total Pits", value=str(total_pits), unit="this race",
             foot_left="across field"),
        dict(label="SC Laps", value=str(sc_laps_n), unit="safety car",
             tone="accent" if sc_laps_n > 0 else "default",
             foot_left=f"VSC laps: {vsc_laps_n}"),
        dict(label="Total Stints", value=str(stints_n), unit="field",
             foot_left="all drivers"),
        dict(label="Undercuts", value=undercuts_val, unit="detected",
             foot_left="gap < 2.5s"),
    ])

    legend = compound_badge("SOFT") + compound_badge("MEDIUM") + compound_badge("HARD")
    section_card_open(
        "Strategy Timeline · Full Field",
        "Stints per driver · colored by compound",
        right_html=legend,
    )
    observed_min_lap = int(laps["LapNumber"].min()) if "LapNumber" in laps.columns and not laps.empty else 1
    if observed_min_lap > 1:
        st.caption(
            f"Displayed from lap 1 (raw input starts at lap {observed_min_lap})."
        )
    try:
        _key = f"gantt_nlegend_v7_{state['season']}_{state['gp']}"
        fig = cached_figure(_key, lambda: build_strategy_gantt(data))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption(
            "Bars = stints, coloured by tyre compound (legend above). "
            "The thin strip at the left of each row is the driver's **team colour** — "
            "hover it to see the team name."
        )
    except (KeyError, ValueError) as e:
        safe_warn("Chart error", e)
    section_card_close()

    required_uc = {"Driver", "LapNumber", "Compound", "GapAhead", "TyreAge", "UndercutLap"}
    if label_df is not None and required_uc.issubset(label_df.columns):
        uc = (
            label_df[label_df["UndercutLap"] == 1][
                ["Driver", "LapNumber", "Compound", "GapAhead", "TyreAge"]
            ]
            .sort_values("LapNumber")
            .head(20)
        )
        if not uc.empty:
            section_card_open(
                "Undercut Opportunities",
                "|Gap ahead| < 2.5 s · pit imminent (pit window) · excludes SC laps · up to 20 rows",
            )
            uc = uc.reset_index(drop=True)
            for col in ("LapNumber", "TyreAge"):
                if col in uc.columns:
                    uc[col] = pd.to_numeric(uc[col], errors="coerce").astype("Int64")
            st.dataframe(
                uc,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Driver": st.column_config.TextColumn("Driver"),
                    "LapNumber": st.column_config.NumberColumn("Lap", format="%d"),
                    "Compound": st.column_config.TextColumn("Compound"),
                    "GapAhead": st.column_config.NumberColumn(
                        "Gap ahead (s)", format="%.2f"
                    ),
                    "TyreAge": st.column_config.NumberColumn("Tyre age", format="%d"),
                },
            )
            section_card_close()
