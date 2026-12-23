
import numpy as np
import pandas as pd
import pydeck as pdk
import matplotlib as mpl
import matplotlib.colors as mcolors
import streamlit as st
from sqlalchemy import create_engine, text
from sidebar_links import PAGE_ICON, sidebar_links

############################
# Reads Neon, like the other pages. After any re-upload there, GRANT SELECT to streamlit_reader again.
st.set_page_config(page_icon=PAGE_ICON, layout="wide")
st.markdown("""
    <style>
    .block-container { max-width: 75%; margin-left: auto; margin-right: auto; }
    </style>
""", unsafe_allow_html=True)

# same cool-to-warm colormap as the Probability of Default Map
CMAP = mpl.colormaps["coolwarm"]
RAMP = [mcolors.to_hex(CMAP(x)) for x in np.linspace(0, 1, 9)]  # for the legend bar

MEASURES = {
    "underwater": ("Balance underwater",
                   "Full balance of loans whose balance would exceed the home's value"),
    "shortfall": ("Shortfall",
                  "How far underwater: balance minus home value, summed. Gross, before sale costs and MI"),
    "risk": ("PD-weighted dollars", "Loan balance × model PD index. Not tied to a price-drop scenario"),
}
SQL = """
SELECT d.*, g.state_name, g.latitude, g.longitude
FROM public.hmda_merton_county_dollar_risk_vw d
LEFT JOIN (SELECT county_fips, MAX(state_name) AS state_name, MAX(latitude) AS latitude, MAX(longitude) AS longitude
           FROM public.hmda_merton_primary_residence_pd_summary_by_county_vw
           GROUP BY county_fips) g ON g.county_fips = d.county_fips
"""
# one year and price drop at a time: the whole table is 774k rows, too heavy for Streamlit Cloud
SCENARIO_SQL = text("""
SELECT county_fips, dollars_underwater, shortfall_dollars
FROM public.hmda_merton_county_dollar_risk_by_drop_mv
WHERE activity_year = :year AND drop_pct = :drop_pct
""")


@st.cache_resource
def get_engine():
    # Pin the psycopg2 driver; SQLAlchemy 2.1+ defaults postgresql:// to psycopg (v3)
    return create_engine(st.secrets["neon"].replace("postgresql://", "postgresql+psycopg2://", 1), pool_pre_ping=True)


@st.cache_data(show_spinner="Loading counties…")
def load_counties():
    return pd.read_sql(SQL, get_engine())


@st.cache_data(show_spinner="Loading scenario…")
def load_scenario(year, drop_pct):
    return pd.read_sql(SCENARIO_SQL, get_engine(), params={"year": year, "drop_pct": drop_pct})


st.title("County Dollar Exposure")
sidebar_links()
st.caption("Mortgage dollars at risk by county if home prices fell. Dot size is loan dollars, "
           "color is exposure.")

df = load_counties()

############################ filters
st.subheader("Filters")
f1, f2, f3 = st.columns(3)
years = sorted(df["activity_year"].unique(), reverse=True)
year = f1.selectbox("Year", years, index=years.index(2025) if 2025 in years else 0)
state = f2.selectbox("State", ["All"] + sorted(df["state_name"].dropna().unique()))
county_pool = df if state == "All" else df[df["state_name"] == state]
county = f3.selectbox("County Name", ["All"] + sorted(county_pool["county_name"].dropna().unique()),
                      disabled=(state == "All"))

f4, f5, f6 = st.columns(3)
measure = f4.selectbox("Measure", list(MEASURES), format_func=lambda k: MEASURES[k][0])
drop = f5.slider("Home price drop (%)", 0, 30, 20, 1, disabled=(measure == "risk"),
                 help="0% = today's prices (FHFA HPI). Any whole-percent drop up to 30%")
color_by = f6.selectbox("Color by", ["% of county loan dollars", "Dollars"])
st.caption(MEASURES[measure][1] + ".")

col = {"underwater": "dollars_underwater", "shortfall": "shortfall_dollars", "risk": "risk_weighted_dollars"}[measure]

############################ data
d = df[df["activity_year"] == year].drop(columns=["dollars_underwater", "shortfall_dollars"], errors="ignore")
scen = load_scenario(int(year), int(drop))
d = d.merge(scen[["county_fips", "dollars_underwater", "shortfall_dollars"]], on="county_fips", how="left")
if state != "All":
    d = d[d["state_name"] == state]
d["value"] = d[col].fillna(0)
d["pct"] = d["value"] / d["loan_dollars"]
missing = d["latitude"].isna().sum()
m = d.dropna(subset=["latitude", "longitude"]).copy()

# color: % on a 0..95th-percentile scale (a few tiny counties would wash everything else out), $ on log
if color_by == "Dollars":
    raw = np.log10(m["value"].clip(lower=1))
else:
    raw = m["pct"]
lo, hi = float(raw.min()), float(np.nanpercentile(raw, 95)) if len(raw) else 1.0
t = ((raw - lo) / (hi - lo if hi > lo else 1)).clip(0, 1).to_numpy()
m["color"] = [[int(r * 255), int(g * 255), int(b * 255), 180] for r, g, b, _ in CMAP(t)]

# size: loan dollars, sqrt so area tracks dollars
r = np.sqrt(m["loan_dollars"] / df["loan_dollars"].max())
m["radius"] = 3_000 + r * 60_000
if county != "All":
    m["line"] = [[0, 0, 0, 255] if c == county else [0, 0, 0, 0] for c in m["county_name"]]
else:
    m["line"] = [[0, 0, 0, 0]] * len(m)

m["value_label"] = m["value"].map(lambda v: f"${v / 1e6:,.1f}M")
m["pct_label"] = m["pct"].map(lambda v: f"{v:.1%}")
m["loan_label"] = m["loan_dollars"].map(lambda v: f"${v / 1e6:,.1f}M")
m["loans_label"] = m["loans"].map(lambda v: f"{v:,}")
m["cushion_label"] = m["median_equity_cushion"].map(lambda v: f"{v:.1%}")

############################ headline
sel = d if county == "All" else d[d["county_name"] == county]
where = county + ", " + state if county != "All" else (state if state != "All" else "United States")
k1, k2, k3, k4 = st.columns(4)
k1.metric(MEASURES[measure][0], f"${sel['value'].sum() / 1e9:,.2f}B", help=where)
k2.metric("Loan dollars", f"${sel['loan_dollars'].sum() / 1e9:,.2f}B")
k3.metric("% of loan dollars", f"{sel['value'].sum() / sel['loan_dollars'].sum():.1%}")
k4.metric("Loans", f"{sel['loans'].sum():,}")

############################ map
if county != "All" and (sel["latitude"].notna().any()):
    view = pdk.ViewState(latitude=float(sel["latitude"].iloc[0]), longitude=float(sel["longitude"].iloc[0]), zoom=8)
elif state != "All":
    view = pdk.ViewState(latitude=float(m["latitude"].mean()), longitude=float(m["longitude"].mean()), zoom=5.5)
else:
    view = pdk.ViewState(latitude=38.5, longitude=-96.5, zoom=3.6)

layer = pdk.Layer(
    "ScatterplotLayer", data=m, get_position=["longitude", "latitude"],
    get_fill_color="color", get_radius="radius", get_line_color="line",
    stroked=True, line_width_min_pixels=2, radius_min_pixels=2, radius_max_pixels=120, pickable=True,
)
tooltip = {
    "html": f"""<b>{{county_name}}</b>, {{state_abbrev}}<br/>
        {MEASURES[measure][0]}: {{value_label}}<br/>
        % of loan dollars: {{pct_label}}<br/>
        Loan dollars: {{loan_label}}<br/>
        Loans: {{loans_label}}<br/>
        Median equity cushion today: {{cushion_label}}""",
    "style": {"backgroundColor": "steelblue", "color": "white", "fontSize": "13px"},
}
st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, tooltip=tooltip), height=620)

lo_lab = f"{lo:.0%}" if color_by != "Dollars" else f"${10 ** lo / 1e6:,.1f}M"
hi_lab = f"{hi:.0%}" if color_by != "Dollars" else f"${10 ** hi / 1e6:,.0f}M"
st.markdown(
    f"<div style='display:flex;align-items:center;gap:8px;font-size:13px'>{lo_lab}"
    f"<div style='width:260px;height:12px;border-radius:2px;background:linear-gradient(90deg,{','.join(RAMP)})'></div>"
    f"{hi_lab}+ <span style='opacity:.7'>· color: {color_by.lower()} · size: loan dollars</span></div>",
    unsafe_allow_html=True)
note = f" {missing} counties have no coordinates and are left off the map (still in the totals)." if missing else ""
st.caption("Gross figures: every underwater loan is assumed to default, before sale costs and mortgage insurance. "
           "Home values are marked to today with FHFA HPI. Exposure index, not a loss forecast." + note)

############################ table
st.subheader("Largest exposures")
top = d.sort_values("value", ascending=False).head(15)[
    ["state_abbrev", "county_name", "loans", "loan_dollars", "value", "pct"]]
top.columns = ["State", "County", "Loans", "Loan dollars", MEASURES[measure][0], "% of loan dollars"]
top.index = range(1, len(top) + 1)
st.dataframe(top.style.format({MEASURES[measure][0]: lambda v: f"${v / 1e6:,.1f}M",
                               "Loan dollars": lambda v: f"${v / 1e6:,.1f}M",
                               "% of loan dollars": "{:.1%}", "Loans": "{:,}"}), width="stretch")
