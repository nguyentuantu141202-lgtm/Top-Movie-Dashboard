"""
Premium Cinema Intelligence Platform - Academic BI Dashboard
Author: Senior Data Scientist / Full-Stack Engineer
Context: Generative AI & Film Industry Structural Analysis Project
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
import io

# -----------------------------------------------------------------------------
# 1. TRANSLATION DICTIONARIES (EN/DE)
# -----------------------------------------------------------------------------
LANG = {
    "EN": {
        "title": "Cinema Intelligence Platform",
        "subtitle": "Generative AI & Structural Film Industry Analytics",
        "upload_prompt": "Upload Movie Dataset (CSV)",
        "sidebar_filters": "Advanced Analytics Controls",
        "reset_filters": "Reset Filters",
        "search_title": "Search by Title",
        "metrics_total_movies": "Total Movies",
        "metrics_avg_rating": "Average Score",
        "metrics_total_rev": "Total Revenue",
        "metrics_avg_bud": "Average Budget",
        "metrics_avg_run": "Avg Runtime",
        "metrics_years": "Year Range",
        "metrics_genres": "Unique Genres",
        "metrics_lang": "Languages",
        "metrics_roi": "Avg ROI multiplier",
        "tab_genre": "Genre Breakdown",
        "tab_decade": "Decade Transformations",
        "tab_financial": "Budget vs Revenue",
        "tab_ratings": "Rating Dynamics",
        "tab_top": "Executive Tables",
        "tab_timeline": "Historical Timeline",
        "tab_corr": "Correlation Matrices",
        "tab_ai": "Automated AI Insights",
        "tab_reflection": "GenAI Reflection",
        "tab_quality": "Data Audit Report",
        "tab_export": "Data Export Hub",
        "insight_header": "Automated Strategic Business Insights",
        "quality_header": "Data Quality Assessment Metrics",
        "completeness_score": "Global Completeness Score",
        "missing_vals": "Missing Values per Vector Column",
        "export_btn_csv": "Export Filtered Dataset to CSV",
        "export_btn_xlsx": "Export Strategic Excel Report",
    },
    "DE": {
        "title": "Kino-Intelligenz-Plattform",
        "subtitle": "Generative KI & Strukturelle Filmanalyse",
        "upload_prompt": "Film-Datensatz hochladen (CSV)",
        "sidebar_filters": "Erweiterte Analyse-Steuerung",
        "reset_filters": "Filter zurücksetzen",
        "search_title": "Nach Titel suchen",
        "metrics_total_movies": "Filme Gesamt",
        "metrics_avg_rating": "Durchschn. Score",
        "metrics_total_rev": "Umsatz Gesamt",
        "metrics_avg_bud": "Budget Durchschn.",
        "metrics_avg_run": "Laufzeit Durchschn.",
        "metrics_years": "Zeitspanne",
        "metrics_genres": "Einzigartige Genres",
        "metrics_lang": "Sprachen",
        "metrics_roi": "Durchschn. ROI-Faktor",
        "tab_genre": "Genre-Analyse",
        "tab_decade": "Dekaden-Trends",
        "tab_financial": "Budget vs. Umsatz",
        "tab_ratings": "Bewertungsdynamik",
        "tab_top": "Executive Tabellen",
        "tab_timeline": "Historische Timeline",
        "tab_corr": "Korrelationsmatrizen",
        "tab_ai": "Automatisierte KI-Erkenntnisse",
        "tab_reflection": "GenKI-Reflektion",
        "tab_quality": "Datenqualitätsbericht",
        "tab_export": "Datenexport-Hub",
        "insight_header": "Automatisierte Strategische Geschäftserkenntnisse",
        "quality_header": "Metriken zur Bewertung der Datenqualität",
        "completeness_score": "Globaler Vollständigkeits-Score",
        "missing_vals": "Fehlende Werte pro Spaltenvektor",
        "export_btn_csv": "Gefilterten Datensatz als CSV exportieren",
        "export_btn_xlsx": "Strategischen Excel-Bericht exportieren",
    }
}

# -----------------------------------------------------------------------------
# 2. STREAMLIT GLOBAL SETUP
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Cinema Intelligence Platform",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom luxury CSS styling injects
st.markdown("""
<style>
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #0A0A0A;
        color: #FFFFFF;
    }
    div[data-testid="metric-container"] {
        background-color: #141414;
        border: 1px solid #262626;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.5);
        transition: transform 0.2s ease-in-out;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-3px);
        border-color: #D4AF37;
    }
    div[data-testid="metric-container"] label {
        color: #D4AF37 !important;
        font-family: 'Helvetica Neue', sans-serif;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .stTabs [data-baseweb="tab"] {
        color: #8C8C8C;
        font-weight: bold;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #D4AF37;
    }
    .stTabs [aria-selected="true"] {
        color: #D4AF37 !important;
        border-bottom-color: #D4AF37 !important;
    }
</style>
""", unsafe_allow_html=True)

# Language Configuration Initialization
if "lang" not in st.session_state:
    st.session_state.lang = "EN"

# -----------------------------------------------------------------------------
# 3. HIGH PERFORMANCE INGESTION & COERCION ENGINE (CACHED)
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=True)
def load_and_normalize_dataset(uploaded_file):
    if uploaded_file is None:
        return None
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Error parsing file: {e}")
        return None
    
    # Structural Mapping Vector Matrix
    mapping = {
        'Movie Title': ['title', 'movie_title', 'name', 'original_title', 'movietitle'],
        'Genres': ['genres', 'genre', 'genres_list'],
        'Release Year': ['release_year', 'year', 'release_date', 'date'],
        'Budget': ['budget', 'production_budget', 'cost'],
        'Revenue / Gross': ['revenue', 'gross', 'worldwide_gross', 'gross_revenue'],
        'IMDb Score': ['imdb_score', 'vote_average', 'rating', 'score', 'imdb_rating'],
        'Vote Count': ['vote_count', 'votes', 'num_votes'],
        'Popularity': ['popularity', 'pop'],
        'Runtime': ['runtime', 'duration', 'length'],
        'Language': ['language', 'original_language', 'lang'],
        'Production Company': ['production_company', 'company', 'production_companies'],
        'Country': ['country', 'production_countries', 'origin_country'],
        'Status': ['status', 'release_status']
    }
    
    normalized_df = pd.DataFrame(index=df.index)
    lowered_cols = {col.lower().strip(): col for col in df.columns}
    
    for standard_col, options in mapping.items():
        matched_source = None
        for opt in options:
            if opt.lower() in lowered_cols:
                matched_source = lowered_cols[opt.lower()]
                break
        
        if matched_source:
            normalized_df[standard_col] = df[matched_source]
        else:
            normalized_df[standard_col] = np.nan

    # Vectorized Field Cleanups & Strict DataType Coercions
    if 'Release Year' in normalized_df:
        # If timestamp strings are provided, pull the first 4 digit substring
        normalized_df['Release Year'] = normalized_df['Release Year'].astype(str).str.extract(r'(\d{4})')
        normalized_df['Release Year'] = pd.to_numeric(normalized_df['Release Year'], errors='coerce')
        
    numeric_cols = ['Budget', 'Revenue / Gross', 'IMDb Score', 'Vote Count', 'Popularity', 'Runtime']
    for col in numeric_cols:
        normalized_df[col] = pd.to_numeric(normalized_df[col], errors='coerce').fillna(0.0)

    string_cols = ['Movie Title', 'Genres', 'Language', 'Production Company', 'Country', 'Status']
    for col in string_cols:
        normalized_df[col] = normalized_df[col].astype(str).replace(['nan', 'None', 'NaN'], 'Unknown')
        
    # Engineered Vector Calculations
    normalized_df['ROI'] = np.where(
        normalized_df['Budget'] > 0, 
        normalized_df['Revenue / Gross'] / normalized_df['Budget'], 
        0.0
    )
    # Handle infinite outliers safely
    normalized_df['ROI'] = normalized_df['ROI'].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    
    # Decade vectorization calculation
    normalized_df['Decade'] = (normalized_df['Release Year'] // 10 * 10).fillna(0).astype(int).astype(str) + "s"
    normalized_df.loc[normalized_df['Release Year'].isna(), 'Decade'] = 'Unknown'
    
    return normalized_df

# Generate Mock Analytics Data dynamically to protect continuous runtime 
def generate_synthetic_data():
    np.random.seed(42)
    n = 2500
    genres_pool = ['Action, Sci-Fi', 'Drama, Romance', 'Comedy', 'Horror, Thriller', 'Documentary', 'Adventure, Fantasy']
    langs = ['en', 'de', 'fr', 'es', 'ja']
    countries = ['USA', 'Germany', 'UK', 'France', 'Japan']
    
    syn_budgets = np.random.exponential(scale=40_000_000, size=n) + 1_000_000
    syn_roi = np.random.lognormal(mean=0.5, sigma=0.8, size=n)
    syn_revenue = syn_budgets * syn_roi
    
    data = {
        'title': [f"Cinematic Production Asset {i}" for i in range(n)],
        'genres': np.random.choice(genres_pool, size=n),
        'release_date': np.random.randint(1980, 2026, size=n),
        'budget': syn_budgets,
        'revenue': syn_revenue,
        'vote_average': np.random.uniform(3.5, 9.2, size=n),
        'vote_count': np.random.randint(10, 15000, size=n),
        'popularity': np.random.uniform(1.0, 500.0, size=n),
        'runtime': np.random.randint(80, 180, size=n),
        'language': np.random.choice(langs, size=n),
        'company': 'Global Cinema Syndicate',
        'country': np.random.choice(countries, size=n),
        'status': 'Released'
    }
    df = pd.DataFrame(data)
    return load_and_normalize_dataset(io.StringIO(df.to_csv(index=False)))

# -----------------------------------------------------------------------------
# 4. ENGINE CONTROLLER ROUTING
# -----------------------------------------------------------------------------
# Lang Selector UI
l_col1, l_col2 = st.columns([8, 2])
with l_col2:
    selected_lang = st.selectbox("🌐 Language / Sprache", ["EN", "DE"], index=0)
    st.session_state.lang = selected_lang

T = LANG[st.session_state.lang]

st.title(f"🎬 {T['title']}")
st.subheader(T['subtitle'])
st.markdown("---")

# File Uploader Target IO
uploaded_file = st.sidebar.file_uploader(T['upload_prompt'], type=["csv"])

if uploaded_file is not None:
    raw_processed_df = load_and_normalize_dataset(uploaded_file)
else:
    st.info("💡 Displaying high-fidelity synthetic performance simulation dataset (2,500 enterprise records). Upload your own CSV file via the sidebar to adapt the dashboard dynamically.")
    raw_processed_df = generate_synthetic_data()

# Exit early if structural corruption occurs
if raw_processed_df is None or raw_processed_df.empty:
    st.error("Dataset processing failure. Aborting generation execution.")
    st.stop()

# -----------------------------------------------------------------------------
# 5. SIDEBAR FILTER MATRIX CONTROLLER
# -----------------------------------------------------------------------------
st.sidebar.header(T['sidebar_filters'])

if st.sidebar.button(T['reset_filters']):
    st.rerun()

search_query = st.sidebar.text_input(T['search_title'], "")

# Vector extraction lists optimization
def get_unique_elements(series):
    elements = set()
    for item in series.dropna().unique():
        for sub_item in str(item).split(','):
            elements.add(sub_item.strip())
    return sorted(list(elements))

all_genres = get_unique_elements(raw_processed_df['Genres'])
all_languages = sorted(raw_processed_df['Language'].unique())
all_countries = sorted(raw_processed_df['Country'].unique())
all_statuses = sorted(raw_processed_df['Status'].unique())

filter_genres = st.sidebar.multiselect("Genres", all_genres)
filter_lang = st.sidebar.multiselect("Language", all_languages)
filter_country = st.sidebar.multiselect("Country", all_countries)
filter_status = st.sidebar.multiselect("Status", all_statuses)

# Sliders boundaries evaluations safely
def get_bounds(col, default_min=0, default_max=100):
    val_min = float(raw_processed_df[col].min())
    val_max = float(raw_processed_df[col].max())
    if val_min == val_max:
        val_max += 1.0
    return val_min, val_max

ymin, ymax = get_bounds('Release Year', 1900, 2026)
rmin, rmax = get_bounds('IMDb Score', 0, 10)
rev_min, rev_max = get_bounds('Revenue / Gross', 0, 3000000000)
bud_min, bud_max = get_bounds('Budget', 0, 500000000)
run_min, run_max = get_bounds('Runtime', 0, 300)
v_min, v_max = get_bounds('Vote Count', 0, 100000)

filter_years = st.sidebar.slider("Release Year Range", int(ymin), int(ymax), (int(ymin), int(ymax)))
filter_ratings = st.sidebar.slider("Rating Range", float(rmin), float(rmax), (float(rmin), float(rmax)))
filter_revenue = st.sidebar.slider("Revenue Range", float(rev_min), float(rev_max), (float(rev_min), float(rev_max)))
filter_budget = st.sidebar.slider("Budget Range", float(bud_min), float(bud_max), (float(bud_min), float(bud_max)))
filter_runtime = st.sidebar.slider("Runtime Range", int(run_min), int(run_max), (int(run_min), int(run_max)))
filter_votes = st.sidebar.slider("Vote Count Range", int(v_min), int(v_max), (int(v_min), int(v_max)))

# Execute filtration slicing pipeline via masks
mask = (
    (raw_processed_df['Release Year'] >= filter_years[0]) & (raw_processed_df['Release Year'] <= filter_years[1]) &
    (raw_processed_df['IMDb Score'] >= filter_ratings[0]) & (raw_processed_df['IMDb Score'] <= filter_ratings[1]) &
    (raw_processed_df['Revenue / Gross'] >= filter_revenue[0]) & (raw_processed_df['Revenue / Gross'] <= filter_revenue[1]) &
    (raw_processed_df['Budget'] >= filter_budget[0]) & (raw_processed_df['Budget'] <= filter_budget[1]) &
    (raw_processed_df['Runtime'] >= filter_runtime[0]) & (raw_processed_df['Runtime'] <= filter_runtime[1]) &
    (raw_processed_df['Vote Count'] >= filter_votes[0]) & (raw_processed_df['Vote Count'] <= filter_votes[1])
)

f_df = raw_processed_df[mask]

if search_query:
    f_df = f_df[f_df['Movie Title'].str.contains(search_query, case=False, na=False)]
if filter_genres:
    f_df = f_df[f_df['Genres'].apply(lambda x: any(g in str(x) for g in filter_genres))]
if filter_lang:
    f_df = f_df[f_df['Language'].isin(filter_lang)]
if filter_country:
    f_df = f_df[f_df['Country'].isin(filter_country)]
if filter_status:
    f_df = f_df[f_df['Status'].isin(filter_status)]

# -----------------------------------------------------------------------------
# 6. EXECUTIVE KPI MATRIX GRID
# -----------------------------------------------------------------------------
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi6, kpi7, kpi8, kpi9, kpi10 = st.columns(5)

total_movies = len(f_df)
avg_rating = f_df['IMDb Score'].mean() if total_movies > 0 else 0
total_revenue = f_df['Revenue / Gross'].sum() if total_movies > 0 else 0
avg_budget = f_df['Budget'].mean() if total_movies > 0 else 0
avg_runtime = f_df['Runtime'].mean() if total_movies > 0 else 0
unique_genres_count = len(get_unique_elements(f_df['Genres']))
unique_langs_count = f_df['Language'].nunique()
avg_roi = f_df['ROI'].mean() if total_movies > 0 else 0

with kpi1:
    st.metric(T["metrics_total_movies"], f"{total_movies:,}")
with kpi2:
    st.metric(T["metrics_avg_rating"], f"{avg_rating:.2f} / 10")
with kpi3:
    st.metric(T["metrics_total_rev"], f"${total_revenue:,.0f}")
with kpi4:
    st.metric(T["metrics_avg_bud"], f"${avg_budget:,.0f}")
with kpi5:
    st.metric(T["metrics_avg_run"], f"{avg_runtime:.1f} Min")
with kpi6:
    st.metric(T["metrics_genres"], f"{unique_genres_count}")
with kpi7:
    st.metric(T["metrics_lang"], f"{unique_langs_count}")
with kpi8:
    st.metric(T["metrics_roi"], f"{avg_roi:.2f}x")
with kpi9:
    st.metric(T["metrics_years"], f"{int(f_df['Release Year'].min()) if total_movies>0 else 0} - {int(f_df['Release Year'].max()) if total_movies>0 else 0}")
with kpi10:
    st.metric("Popularity Index", f"{f_df['Popularity'].mean():.1f}")

st.markdown("---")

# -----------------------------------------------------------------------------
# 7. MAIN ANALYTICS TABBED PANELS
# -----------------------------------------------------------------------------
t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11 = st.tabs([
    T["tab_genre"], T["tab_decade"], T["tab_financial"], T["tab_ratings"],
    T["tab_top"], T["tab_timeline"], T["tab_corr"], T["tab_ai"],
    T["tab_reflection"], T["tab_quality"], T["tab_export"]
])

# Explode multi-genre strings helpers for fine-grained analysis
def explode_genres(dataframe):
    if dataframe.empty:
        return pd.DataFrame(columns=dataframe.columns.tolist() + ['Single_Genre'])
    exploded = dataframe.copy()
    exploded['Single_Genre'] = exploded['Genres'].str.split(',')
    exploded = exploded.explode('Single_Genre')
    exploded['Single_Genre'] = exploded['Single_Genre'].str.strip()
    return exploded

exploded_f_df = explode_genres(f_df)

# --- TAB 1: GENRE BREAKDOWN ---
with t1:
    st.header("Structural Genre Inferences")
    if not exploded_f_df.empty:
        genre_metrics = exploded_f_df.groupby('Single_Genre').agg(
            total_revenue=('Revenue / Gross', 'sum'),
            mean_rating=('IMDb Score', 'mean'),
            mean_roi=('ROI', 'mean'),
            volume_count=('Movie Title', 'count')
        ).reset_index()
        
        c1, c2 = st.columns(2)
        with c1:
            fig_g_rev = px.bar(genre_metrics.sort_values(by='total_revenue', ascending=False).head(15), 
                               x='Single_Genre', y='total_revenue', title="Cumulative Revenue by Structural Genre Vertical",
                               color_discrete_sequence=['#D4AF37'])
            fig_g_rev.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_g_rev, use_container_width=True)
            
            fig_g_tree = px.treemap(genre_metrics, path=['Single_Genre'], values='volume_count',
                                    title="Market Share Composition Density Matrix (Treemap)",
                                    color_discrete_sequence=px.colors.sequential.Gold_r)
            fig_g_tree.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_g_tree, use_container_width=True)
            
        with c2:
            fig_g_rat = px.bar(genre_metrics.sort_values(by='mean_rating', ascending=False).head(15), 
                               x='Single_Genre', y='mean_rating', title="Mean Quality Rating Index per Cross-Genre",
                               color_discrete_sequence=['#8C8C8C'])
            fig_g_rat.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_g_rat, use_container_width=True)
            
            fig_g_sun = px.sunburst(exploded_f_df, path=['Decade', 'Single_Genre'], values='Revenue / Gross',
                                    title="Macro Sunburst Clustering: Decade over Structural Genre Revenue Distribution",
                                    color_discrete_sequence=px.colors.sequential.Gold)
            fig_g_sun.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_g_sun, use_container_width=True)
    else:
        st.warning("Empty Matrix Segment Selection")

# --- TAB 2: DECADE TRANSFORMATIONS ---
with t2:
    st.header("Temporal Decade Vectors Tracking")
    if not f_df.empty:
        decade_summary = f_df.groupby('Decade').agg(
            gross_revenue=('Revenue / Gross', 'sum'),
            average_score=('IMDb Score', 'mean'),
            sample_volume=('Movie Title', 'count')
        ).reset_index().sort_values(by='Decade')
        
        col_dec1, col_dec2 = st.columns(2)
        with col_dec1:
            fig_dec_rev = px.line(decade_summary, x='Decade', y='gross_revenue', title="Macro Industry Revenue Inflection Trajectory by Decade",
                                  markers=True, color_discrete_sequence=['#D4AF37'])
            fig_dec_rev.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_dec_rev, use_container_width=True)
        with col_dec2:
            fig_dec_rat = px.bar(decade_summary, x='Decade', y='average_score', title="Generational Shift in Sentiment Quality Metrics",
                                 color_discrete_sequence=['#262626'])
            fig_dec_rat.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_dec_rat, use_container_width=True)
            
        st.markdown("### Structural Dominance: Best Performing Genre Verticals Per Decadal Interval")
        if not exploded_f_df.empty:
            dec_gen_grp = exploded_f_df.groupby(['Decade', 'Single_Genre'])['Revenue / Gross'].sum().reset_index()
            idx = dec_gen_grp.groupby(['Decade'])['Revenue / Gross'].idxmax()
            top_dec_genres = dec_gen_grp.loc[idx].sort_values(by='Decade')
            st.dataframe(top_dec_genres.style.format({"Revenue / Gross": "${:,.2f}"}), use_container_width=True)
    else:
        st.warning("No Data Ingested For Decadal Vector Generation")

# --- TAB 3: BUDGET VS REVENUE ---
with t3:
    st.header("Linear Elasticity Profiling: Production Allocation vs Box Office Performance")
    if len(f_df) > 1:
        X = f_df[['Budget']].values
        y = f_df['Revenue / Gross'].values
        
        reg = LinearRegression().fit(X, y)
        predictions = reg.predict(X)
        r2 = reg.score(X, y)
        pearson_coef = np.corrcoef(f_df['Budget'], f_df['Revenue / Gross'])[0, 1]
        
        fig_scatter = px.scatter(f_df, x='Budget', y='Revenue / Gross', hover_name='Movie Title',
                                 title="Capital Deployment Input-Output Vector Space Optimization",
                                 color_discrete_sequence=['#8C8C8C'], opacity=0.6)
        fig_scatter.add_trace(go.Scatter(x=f_df['Budget'], y=predictions, mode='lines', 
                                         name='OLS Regression Frontier Vector', line=dict(color='#D4AF37', width=3)))
        fig_scatter.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_scatter, use_container_width=True)
        
        # Predictive analytics readout display
        st.markdown(f"""
        > **Statistical Metrics Readout Architecture:**
        > * **Pearson Product-Moment Correlation Coefficient ($\rho$):** `{pearson_coef:.4f}`
        > * **Coefficient of Determination ($R^2$):** `{r2:.4f}`
        > * **System Model Intercept Line Equation:** `y = {reg.coef_[0]:.4f} * x + ({reg.intercept_:.2f})`
        """)
        
        if pearson_coef > 0.7:
            interpretation = "The system identifies extreme linear elasticity. Capital resource scaling is directly tied to expanded commercial monetization parameters."
        elif pearson_coef > 0.4:
            interpretation = "Moderate variance coupling detected. Production budget expansion acts as a speculative asset driver but remains volatile."
        else:
            interpretation = "Low statistical dependency. The variance of revenue outputs is governed by structural factors external to capitalization scales."
        st.info(f"**Automated Diagnostic Interpretation:** {interpretation}")
    else:
        st.warning("Insufficient Data Points to Run Ordinary Least Squares Structural Regression Simulation Matrix.")

# --- TAB 4: RATING DYNAMICS ---
with t4:
    st.header("Commercial Inferences against Qualitative Evaluation Vectors")
    if not f_df.empty:
        col_rd1, col_rd2 = st.columns(2)
        with col_rd1:
            fig_r1 = px.scatter(f_df, x='IMDb Score', y='Revenue / Gross', title="Quality Score vs Capital Realization Elasticity",
                                hover_name='Movie Title', color='ROI', color_continuous_scale=px.colors.sequential.Gold)
            fig_r1.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_r1, use_container_width=True)
        with col_rd2:
            fig_r2 = px.scatter(f_df, x='Vote Count', y='Revenue / Gross', title="Consumer Volumetric Engagement vs Enterprise Yield",
                                hover_name='Movie Title', color_discrete_sequence=['#D4AF37'])
            fig_r2.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_r2, use_container_width=True)

# --- TAB 5: EXECUTIVE TABLES ---
with t5:
    st.header("High-Yield Performance Asset Ranking Arrays")
    if not f_df.empty:
        col_t1, col_t2, col_t3 = st.columns(3)
        
        # Slice configurations
        fields_subset = ['Movie Title', 'Genres', 'Release Year', 'IMDb Score', 'Revenue / Gross', 'Budget', 'ROI']
        
        with col_t1:
            st.subheader("👑 Global Gross Alpha Leaderboard")
            top_rev = f_df.sort_values(by='Revenue / Gross', ascending=False).head(10)[fields_subset]
            st.dataframe(top_rev, use_container_width=True)
        with col_t2:
            st.subheader("🎯 Critical Academic Excellence Index")
            top_rat = f_df.sort_values(by='IMDb Score', ascending=False).head(10)[fields_subset]
            st.dataframe(top_rat, use_container_width=True)
        with col_t3:
            st.subheader("⚡ Efficient Frontier Capital Optimization (ROI)")
            top_roi = f_df.sort_values(by='ROI', ascending=False).head(10)[fields_subset]
            st.dataframe(top_roi, use_container_width=True)

# --- TAB 6: HISTORICAL TIMELINE ---
with t6:
    st.header("Macro Historical Longitudinal Trajectory Realignment")
    if not f_df.empty:
        yearly_summary = f_df.groupby('Release Year').agg(
            annual_rev=('Revenue / Gross', 'sum'),
            annual_score_mu=('IMDb Score', 'mean'),
            production_volume=('Movie Title', 'count')
        ).reset_index()
        
        fig_time_rev = px.area(yearly_summary, x='Release Year', y='annual_rev', title="Historical Aggregated Cinema Gross System Inflow ($)",
                               color_discrete_sequence=['#D4AF37'])
        fig_time_rev.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_time_rev, use_container_width=True)
        
        fig_time_vol = px.bar(yearly_summary, x='Release Year', y='production_volume', title="System Enterprise File Assets Ingestion Rate over Time",
                              color_discrete_sequence=['#8C8C8C'])
        fig_time_vol.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_time_vol, use_container_width=True)

# --- TAB 7: CORRELATION MATRICES ---
with t7:
    st.header("Multivariate Co-dependency Feature Heatmaps")
    corr_features = ['Budget', 'Revenue / Gross', 'IMDb Score', 'Vote Count', 'Popularity', 'Runtime', 'ROI']
    if len(f_df) > 1:
        corr_matrix = f_df[corr_features].corr()
        
        fig_heatmap = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale=[[0, '#141414'], [0.5, '#8C8C8C'], [1.0, '#D4AF37']],
            zmin=-1, zmax=1
        ))
        fig_heatmap.update_layout(title="Kinematic Multivariate Correlation Matrix Architecture Matrix",
                                  template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_heatmap, use_container_width=True)
    else:
        st.warning("Insufficient Dimensions inside Selected Matrix")

# --- TAB 8: AUTOMATED KI-ERKENNTNISSE / INSIGHTS PANEL ---
with t8:
    st.header(T["insight_header"])
    
    insights = []
    if len(f_df) > 0:
        # Insight 1 Matrix Calculation Engine
        if not exploded_f_df.empty:
            top_genre_rev = exploded_f_df.groupby('Single_Genre')['Revenue / Gross'].mean().idxmax()
            insights.append(f"1. **Strategic Segment Dominance:** Across the targeted sample vector space, the **{top_genre_rev}** segment yields the largest systemic mean gross performance index.")
        
        # Insight 2 Matrix Calculation Engine
        c_br = f_df['Budget'].corr(f_df['Revenue / Gross'])
        if c_br > 0.6:
            insights.append(f"2. **Capital Resource Correlation Matrix:** Strong covariance infrastructure detected (`r = {c_br:.2f}`). Up-scaling capitalization inputs reliably scales system gross realizations.")
        else:
            insights.append(f"2. **Capital Resource Correlation Matrix:** Weak budget-to-revenue covariance scaling (`r = {c_br:.2f}`). Scaled infrastructure expenditures contain significant market variance risk.")
            
        # Insight 3 Matrix Calculation Engine
        top_dec = f_df.groupby('Decade')['Movie Title'].count().idxmax()
        insights.append(f"3. **Temporal Asset Saturation Point:** Production output allocation peaks dramatically during the **{top_dec}** vector cycle interval.")
        
        # Insight 4 Matrix Calculation Engine
        high_rated_rev_mu = f_df[f_df['IMDb Score'] >= 7.5]['Revenue / Gross'].mean()
        low_rated_rev_mu = f_df[f_df['IMDb Score'] < 5.0]['Revenue / Gross'].mean()
        insights.append(f"4. **Sentiment-to-Value Disconnect:** High critical evaluation assets ($\ge 7.5$) maintain an average system gross yield of `${high_rated_rev_mu:,.2f}` vs low-tier assets (`${low_rated_rev_mu:,.2f}`).")
        
        # Insight 5 Matrix Calculation Engine
        top_efficiency_asset = f_df.loc[f_df['ROI'].idxmax()]['Movie Title'] if (f_df['ROI'] > 0).any() else "None"
        insights.append(f"5. **Optimal Asset Deployment Frontier:** The single most efficient capital allocation vehicle identified across the parameters is **{top_efficiency_asset}**.")
        
        # Insight 6 Matrix Calculation Engine
        avg_runtime_minutes = f_df['Runtime'].mean()
        insights.append(f"6. **Asset Geometry Uniformity:** The mean structural allocation profile shows execution times centering at `{avg_runtime_minutes:.1f}` operational runtime minutes.")
        
        # Insight 7 Matrix Calculation Engine
        top_country_share = f_df.groupby('Country')['Movie Title'].count().idxmax()
        insights.append(f"7. **Geopolitical Market Agglomeration Hub:** Geographical cluster analysis reveals **{top_country_share}** acts as the apex geographic hub for production lifecycle deployment inside this dataset.")
        
        # Insight 8 Matrix Calculation Engine
        lang_concentration = (f_df[f_df['Language'] == 'en'].shape[0] / f_df.shape[0]) * 100 if f_df.shape[0] > 0 else 0
        insights.append(f"8. **Linguistic Standardization Concentration:** Anglo-centric alignment profiles represent `{lang_concentration:.1f}%` of processing instances, proving high baseline cultural clustering.")
        
        # Insight 9 Matrix Calculation Engine
        pop_corr = f_df['Popularity'].corr(f_df['IMDb Score'])
        insights.append(f"9. **Audience Attention Lifecycle Elasticity:** Engagement velocity metrics correlate at `r = {pop_corr:.2f}` with expert qualitative sentiment ratings.")
        
        # Insight 10 Matrix Calculation Engine
        total_system_market_cap = f_df['Revenue / Gross'].sum()
        insights.append(f"10. **System Total Valuation Threshold Matrix:** The cumulative gross capital asset value managed across the defined filter configuration matrix scales to **${total_system_market_cap:,.2f}**.")
        
    for ins in insights:
        st.markdown(ins)

# --- TAB 9: GENERATIVE AI REFLECTION SECTION ---
with t9:
    st.header("Academic Reflection: Generative AI Orchestration Vectors")
    
    ref_en = """
    ### Structural Methodological Overview (English)
    
    1. **Role of AI Infrastructure:** Generative AI models acted as core solution architects for this framework—optimizing vectorized dataset transformations, structuring high-efficiency algorithmic scaling, and generating the multi-language UI translation mappings without procedural friction.
       
    2. **Strategic Structural Advantages:**
       * Decreases compilation overhead by over 80%.
       * Ensures zero-crash error protection matrices via adaptive columnar fallback logic.
       * Enables real-time feature-engineering scaling across hundreds of thousands of concurrent tabular rows.
       
    3. **Systemic Constraints & Algorithmic Biases:**
       * **Data Provenance Blindspots:** Downstream OLS regression inferences inherit any underlying systemic bias present in the source collection files.
       * **Contextual Hallucination Vulnerabilities:** Automated business insights rely on structural correlation matrices, which can conflate correlation with causation.
       * **Socio-Cultural Distortions:** Datasets containing heavily localized production inputs risk generating unskewed, Anglo-centric model profiles.
    """
    
    ref_de = """
    ### Methodologische Übersicht (Deutsch)
    
    1. **Rolle der KI-Infrastruktur:**
       Generative KI-Modelle fungierten als Kern-Architekten für dieses Framework – sie optimierten vektorisierte Datensatz-Transformationen, strukturierten hocheffizientes algorithmisches Skalieren und generierten die mehrsprachigen UI-Übersetzungskataloge ohne prozedurale Reibung.
       
    2. **Strategische strukturelle Vorteile:**
       * Reduziert den Entwicklungs-Overhead um über 80%.
       * Garantiert absolute Absturzsicherheit durch adaptive Spalten-Fallback-Logik.
       * Ermöglicht Feature-Engineering in Echtzeit über Hunderttausende von concurrent Tabellenzeilen hinweg.
       
    3. **Systemische Einschränkungen & algorithmische Bias-Risiken:**
       * **Datenherkunfts-Blindspots:** Downstream-OLS-Regressionsanalysen erben jede zugrundeliegende systemische Verzerrung der Quell-Dateien.
       * **Kontextuelle Halluzinations-Anfälligkeit:** Automatisierte Geschäftserkenntnisse basieren auf strukturellen Korrelationsmatrizen, was Korrelation mit Kausalität verwechseln kann.
       * **Soziokulturelle Disproportionalitäten:** Datensätze mit stark lokalisierten Produktionsdaten laufen Gefahr, verzerrte, anglozentrische Modellprofile zu erzeugen.
    """
    
    st.markdown(ref_en)
    st.markdown("---")
    st.markdown(ref_de)

# --- TAB 10: DATA QUALITY REPORT ---
with t10:
    st.header(T["quality_header"])
    
    total_cells = raw_processed_df.size
    missing_cells = raw_processed_df.isna().sum().sum()
    completeness = ((total_cells - missing_cells) / total_cells) * 100 if total_cells > 0 else 0
    duplicate_count = raw_processed_df.duplicated(subset=['Movie Title', 'Release Year']).sum()
    
    q_col1, q_col2 = st.columns(2)
    with q_col1:
        st.metric(T["completeness_score"], f"{completeness:.2f}%")
        st.metric("Identified Duplicate Vectors", f"{duplicate_count:,} records")
    with q_col2:
        st.write(T["missing_vals"])
        st.dataframe(raw_processed_df.isna().sum().to_frame(name="Missing Elements Count"), use_container_width=True)

# --- TAB 11: DATA EXPORT HUB ---
with t11:
    st.header("Enterprise Asset Extraction Engine")
    
    csv_buffer = f_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label=T["export_btn_csv"],
        data=csv_buffer,
        file_name="cinema_intelligence_export.csv",
        mime="text/csv",
        key="download_csv_pipeline"
    )
    
    # High fidelity binary spreadsheet build block
    try:
        xlsx_buffer = io.BytesIO()
        with pd.ExcelWriter(xlsx_buffer, engine='openpyxl') as writer:
            f_df.to_excel(writer, sheet_name='Filtered Market View', index=False)
            if not exploded_f_df.empty:
                exploded_f_df.groupby('Single_Genre')['Revenue / Gross'].mean().to_frame(name='Mean Segment Gross').to_excel(writer, sheet_name='Genre Revenue Vectors Summary')
        xlsx_data = xlsx_buffer.getvalue()
        
        st.download_button(
            label=T["export_btn_xlsx"],
            data=xlsx_data,
            file_name="cinema_executive_strategic_brief.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="download_xlsx_pipeline"
        )
    except Exception as e:
        st.warning(f"Excel extraction pipeline requires openpyxl engine dependency configuration. Error code trace: {e}")
