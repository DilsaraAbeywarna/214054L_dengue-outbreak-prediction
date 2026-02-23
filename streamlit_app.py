# ============================================================
# Dengue Outbreak Prediction - Streamlit Web App
# MSc AI - Machine Learning Assignment (Bonus)
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# ── Page config ─────────────────────────────────────────────
st.set_page_config(
    page_title="Dengue Outbreak Predictor | Sri Lanka",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .main {
        background-color: #0d1117;
        color: #e6edf3;
    }

    h1, h2, h3 {
        font-family: 'Syne', sans-serif !important;
    }

    .hero-title {
        font-family: 'Syne', sans-serif;
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #ff6b6b, #feca57, #ff9f43);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        line-height: 1.1;
        margin-bottom: 0.3rem;
    }

    .hero-sub {
        font-size: 1.05rem;
        color: #8b949e;
        margin-bottom: 2rem;
        font-weight: 300;
    }

    .metric-card {
        background: linear-gradient(145deg, #161b22, #1c2128);
        border: 1px solid #30363d;
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        transition: transform 0.2s;
    }

    .metric-card:hover {
        transform: translateY(-3px);
        border-color: #ff6b6b55;
    }

    .metric-label {
        font-size: 0.75rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-weight: 500;
    }

    .metric-value {
        font-family: 'Syne', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        color: #ff9f43;
    }

    .outbreak-box-yes {
        background: linear-gradient(135deg, #ff000022, #ff000011);
        border: 2px solid #ff4757;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
    }

    .outbreak-box-no {
        background: linear-gradient(135deg, #00ff8822, #00ff8811);
        border: 2px solid #2ed573;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
    }

    .prediction-label {
        font-family: 'Syne', sans-serif;
        font-size: 2rem;
        font-weight: 800;
    }

    .section-header {
        font-family: 'Syne', sans-serif;
        font-size: 1.3rem;
        font-weight: 700;
        color: #e6edf3;
        border-left: 4px solid #ff9f43;
        padding-left: 0.75rem;
        margin: 1.5rem 0 1rem 0;
    }

    .info-pill {
        display: inline-block;
        background: #21262d;
        border: 1px solid #30363d;
        border-radius: 20px;
        padding: 0.25rem 0.75rem;
        font-size: 0.78rem;
        color: #8b949e;
        margin: 0.2rem;
    }

    div[data-testid="stSidebar"] {
        background: #161b22;
        border-right: 1px solid #30363d;
    }

    div[data-testid="stSidebar"] label {
        color: #c9d1d9 !important;
        font-family: 'DM Sans', sans-serif;
    }

    .stSelectbox > div > div {
        background: #21262d;
        border: 1px solid #30363d;
        border-radius: 8px;
        color: #e6edf3;
    }

    .stSlider > div > div > div {
        color: #ff9f43;
    }

    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ============================================================
# Load & Train Model (cached so it runs only once)
# ============================================================
@st.cache_resource
def load_and_train():
    df = pd.read_excel('Dengue_Data__2010-2021_.xlsx')

    name_fixes = {
        'N eliya': 'Nuwara Eliya', 'Battocolo': 'Batticaloa',
        'Mulative': 'Mulativu', 'Puttalama': 'Puttalam',
        'Anuradapura': 'Anuradhapura', 'Rathnapura': 'Ratnapura',
        'Kegalla': 'Kegalle', 'Kalminai': 'Kalmunai',
    }
    df['City'] = df['City'].replace(name_fixes)
    df['Date']  = pd.to_datetime(df['Date'])
    df['Year']  = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['is_monsoon'] = df['Month'].apply(lambda m: 1 if m in [5,6,7,8,9,11,12,1] else 0)
    df = df.sort_values(['City','Date']).reset_index(drop=True)
    df['cases_lag1'] = df.groupby('City')['Value'].shift(1)
    df['cases_lag2'] = df.groupby('City')['Value'].shift(2)
    df['cases_lag3'] = df.groupby('City')['Value'].shift(3)
    df['rolling_mean_3'] = df.groupby('City')['Value'].transform(
        lambda x: x.shift(1).rolling(3).mean())
    thresholds = df.groupby('City')['Value'].quantile(0.75)
    df['threshold'] = df['City'].map(thresholds)
    df['outbreak'] = (df['Value'] > df['threshold']).astype(int)

    le = LabelEncoder()
    df['City_encoded'] = le.fit_transform(df['City'])
    df_clean = df.dropna().reset_index(drop=True)

    features = ['City_encoded','Year','Month','is_monsoon',
                'cases_lag1','cases_lag2','cases_lag3','rolling_mean_3']
    X = df_clean[features]
    y = df_clean['outbreak']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)

    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        use_label_encoder=False, eval_metric='logloss', random_state=42
    )
    model.fit(X_train, y_train, verbose=False)

    return model, le, df, thresholds, features, X_test, y_test

model, le, df, thresholds, features, X_test, y_test = load_and_train()
districts = sorted(df['City'].unique().tolist())


# ============================================================
# SIDEBAR – Input Controls
# ============================================================
with st.sidebar:
    st.markdown("### 🦟 Prediction Inputs")
    st.markdown("---")

    selected_district = st.selectbox("📍 District", districts)
    selected_year     = st.slider("📅 Year", 2010, 2030, 2026)
    selected_month    = st.selectbox("🗓 Month", list(range(1, 13)),
                                     format_func=lambda m: pd.Timestamp(2023, m, 1).strftime('%B'))
    cases_last_month  = st.number_input("📊 Cases Last Month (lag 1)", min_value=0, value=150)
    cases_2mo_ago     = st.number_input("📊 Cases 2 Months Ago (lag 2)", min_value=0, value=100)
    cases_3mo_ago     = st.number_input("📊 Cases 3 Months Ago (lag 3)", min_value=0, value=80)

    rolling_avg = round((cases_last_month + cases_2mo_ago + cases_3mo_ago) / 3, 1)
    st.markdown(f"**Rolling 3-Month Avg:** `{rolling_avg}`")
    st.markdown("---")
    predict_btn = st.button("🔮 Predict Outbreak Risk", use_container_width=True)


# ============================================================
# MAIN CONTENT
# ============================================================
st.markdown('<div class="hero-title">🦟 Dengue Outbreak<br>Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Sri Lanka District-Level Outbreak Risk • XGBoost + SHAP Explainability • 2010–2021 Data</div>', unsafe_allow_html=True)

# ── Model metrics row ────────────────────────────────────────
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
y_pred      = model.predict(X_test)
y_pred_prob = model.predict_proba(X_test)[:,1]
acc  = accuracy_score(y_test, y_pred)
f1   = f1_score(y_test, y_pred)
auc  = roc_auc_score(y_test, y_pred_prob)

c1, c2, c3, c4 = st.columns(4)
for col, label, val in zip(
    [c1, c2, c3, c4],
    ["Accuracy", "F1 Score", "AUC-ROC", "Training Records"],
    [f"{acc:.1%}", f"{f1:.3f}", f"{auc:.3f}", "3,744"]
):
    col.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{val}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ─────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📈 District Trends", "🔍 SHAP Explainability"])

# ── TAB 1: Prediction ────────────────────────────────────────
with tab1:
    if predict_btn:
        is_monsoon = 1 if selected_month in [5,6,7,8,9,11,12,1] else 0
        city_enc   = le.transform([selected_district])[0]

        input_data = pd.DataFrame([{
            'City_encoded'  : city_enc,
            'Year'          : selected_year,
            'Month'         : selected_month,
            'is_monsoon'    : is_monsoon,
            'cases_lag1'    : cases_last_month,
            'cases_lag2'    : cases_2mo_ago,
            'cases_lag3'    : cases_3mo_ago,
            'rolling_mean_3': rolling_avg
        }])

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]
        district_threshold = thresholds.get(selected_district, 100)

        col_pred, col_info = st.columns([1, 1])

        with col_pred:
            if prediction == 1:
                st.markdown(f"""
                <div class="outbreak-box-yes">
                    <div style="font-size:3rem">🚨</div>
                    <div class="prediction-label" style="color:#ff4757">OUTBREAK LIKELY</div>
                    <div style="color:#ff6b81; margin-top:0.5rem; font-size:1.1rem">
                        Risk Probability: <b>{probability:.1%}</b>
                    </div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="outbreak-box-no">
                    <div style="font-size:3rem">✅</div>
                    <div class="prediction-label" style="color:#2ed573">NO OUTBREAK</div>
                    <div style="color:#7bed9f; margin-top:0.5rem; font-size:1.1rem">
                        Risk Probability: <b>{probability:.1%}</b>
                    </div>
                </div>""", unsafe_allow_html=True)

        with col_info:
            st.markdown('<div class="section-header">📋 Input Summary</div>', unsafe_allow_html=True)
            summary = {
                "District": selected_district,
                "Year": selected_year,
                "Month": pd.Timestamp(2023, selected_month, 1).strftime('%B'),
                "Monsoon Season": "Yes 🌧" if is_monsoon else "No ☀️",
                "Cases Last Month": cases_last_month,
                "District Outbreak Threshold": int(district_threshold),
                "Prediction": "⚠️ Outbreak" if prediction == 1 else "✅ Safe"
            }
            for k, v in summary.items():
                st.markdown(f"**{k}:** {v}")

        # SHAP force plot for this prediction
        st.markdown('<div class="section-header">🔍 Why This Prediction?</div>', unsafe_allow_html=True)
        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(input_data)

        # SHAP bar chart for this prediction (more reliable than force plot)
        shap_df = pd.DataFrame({
            'Feature': features,
            'SHAP Value': shap_values[0]
        }).sort_values('SHAP Value')

        colors = ['#ff4757' if v > 0 else '#2ed573' for v in shap_df['SHAP Value']]
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#161b22')
        ax.barh(shap_df['Feature'], shap_df['SHAP Value'], color=colors)
        ax.axvline(0, color='white', linewidth=0.8)
        ax.set_xlabel('SHAP Value (impact on prediction)', color='#8b949e')
        ax.tick_params(colors='#8b949e')
        ax.spines['bottom'].set_color('#30363d')
        ax.spines['left'].set_color('#30363d')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_title('Feature Impact on This Prediction\n🔴 Increases outbreak risk | 🟢 Decreases risk',
                     color='#e6edf3', fontsize=11, pad=10)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    else:
        st.markdown("""
        <div style="text-align:center; padding: 4rem 2rem; color:#8b949e;">
            <div style="font-size:4rem">🦟</div>
            <div style="font-family:'Syne',sans-serif; font-size:1.3rem; color:#c9d1d9; margin:1rem 0">
                Fill in the inputs on the left and click <b>Predict</b>
            </div>
            <div style="font-size:0.9rem">
                The model will predict whether a dengue outbreak is likely<br>
                and explain which factors influenced the prediction.
            </div>
        </div>""", unsafe_allow_html=True)


# ── TAB 2: District Trends ───────────────────────────────────
with tab2:
    st.markdown('<div class="section-header">📈 Monthly Dengue Cases by District</div>', unsafe_allow_html=True)

    selected_cities = st.multiselect(
        "Select districts to compare",
        districts,
        default=['Colombo', 'Gampaha', 'Kandy', 'Ratnapura']
    )

    if selected_cities:
        fig, ax = plt.subplots(figsize=(13, 5))
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#161b22')

        colors = ['#ff6b6b','#feca57','#48dbfb','#ff9f43','#1dd1a1','#54a0ff']
        for i, city in enumerate(selected_cities):
            sub = df[df['City'] == city].sort_values('Date')
            ax.plot(sub['Date'], sub['Value'],
                    label=city, color=colors[i % len(colors)],
                    linewidth=2, alpha=0.9)
            ax.fill_between(sub['Date'], sub['Value'],
                            alpha=0.08, color=colors[i % len(colors)])

        ax.set_xlabel('Date', color='#8b949e')
        ax.set_ylabel('Monthly Cases', color='#8b949e')
        ax.tick_params(colors='#8b949e')
        ax.spines['bottom'].set_color('#30363d')
        ax.spines['left'].set_color('#30363d')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(facecolor='#21262d', labelcolor='#e6edf3', edgecolor='#30363d')
        ax.set_title('Monthly Dengue Cases', color='#e6edf3',
                     fontsize=13, fontweight='bold', pad=12)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Heatmap: district vs month
    st.markdown('<div class="section-header">🗺 Seasonal Pattern Heatmap</div>', unsafe_allow_html=True)
    heatmap_data = df.groupby(['City', 'Month'])['Value'].mean().unstack()
    month_names  = ['Jan','Feb','Mar','Apr','May','Jun',
                    'Jul','Aug','Sep','Oct','Nov','Dec']
    heatmap_data.columns = month_names

    fig2, ax2 = plt.subplots(figsize=(13, 9))
    fig2.patch.set_facecolor('#0d1117')
    sns_cmap = plt.cm.get_cmap('YlOrRd')
    im = ax2.imshow(heatmap_data.values, aspect='auto', cmap=sns_cmap)
    ax2.set_xticks(range(12))
    ax2.set_xticklabels(month_names, color='#8b949e')
    ax2.set_yticks(range(len(heatmap_data.index)))
    ax2.set_yticklabels(heatmap_data.index, color='#8b949e', fontsize=9)
    ax2.set_facecolor('#0d1117')
    plt.colorbar(im, ax=ax2, label='Avg Monthly Cases')
    ax2.set_title('Average Dengue Cases by District & Month',
                  color='#e6edf3', fontsize=13, fontweight='bold', pad=10)
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()


# ── TAB 3: SHAP Global Explainability ───────────────────────
with tab3:
    st.markdown('<div class="section-header">🔍 Global Feature Importance (SHAP)</div>', unsafe_allow_html=True)
    st.markdown("SHAP shows which features drive the model's predictions globally across the test set.")

    with st.spinner("Computing SHAP values..."):
        explainer_g   = shap.TreeExplainer(model)
        shap_vals_g   = explainer_g.shap_values(X_test)

    fig3, ax3 = plt.subplots(figsize=(10, 5))
    fig3.patch.set_facecolor('#0d1117')
    shap.summary_plot(shap_vals_g, X_test, feature_names=features,
                      plot_type='bar', show=False)
    ax3.set_facecolor('#161b22')
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close()

    st.markdown('<div class="section-header">🌈 SHAP Beeswarm Plot</div>', unsafe_allow_html=True)
    st.markdown("Each dot is one prediction. Color shows feature value (red = high, blue = low).")

    fig4, ax4 = plt.subplots(figsize=(10, 6))
    fig4.patch.set_facecolor('#0d1117')
    shap.summary_plot(shap_vals_g, X_test, feature_names=features, show=False)
    plt.tight_layout()
    st.pyplot(fig4)
    plt.close()


# ── Footer ───────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#8b949e; font-size:0.8rem; padding:1rem 0">
    🦟 <b>Dengue Outbreak Predictor</b> • Sri Lanka •
    MSc in AI — Machine Learning Assignment •
    XGBoost + SHAP • Dataset: Epidemiology Unit, Ministry of Health Sri Lanka (2010–2021)
</div>
""", unsafe_allow_html=True)
