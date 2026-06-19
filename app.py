"""
═══════════════════════════════════════════════════════════════════════════
  RFM INTELLIGENCE — Application de Segmentation Client
  KEYCE Informatique & IA | IABD3 | Apprentissage Non Supervisé
  Utilise le VRAI modèle K-Means entraîné dans le notebook (scaler.pkl + kmeans_model.pkl)
═══════════════════════════════════════════════════════════════════════════
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
import os

# ─────────────────────────────────────────────────────────────────────────
# CONFIGURATION DE LA PAGE
# ─────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RFM Intelligence",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────
# DESIGN SYSTEM — CSS
# ─────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-deep:      #0B0E14;
    --bg-surface:   #141925;
    --bg-card:      #1A2030;
    --border:       #262E42;
    --border-light: #323B52;
    --text-primary: #E8EAED;
    --text-secondary: #8B93A7;
    --text-muted:   #5A6378;
    --emerald:      #10B981;
    --emerald-glow: rgba(16, 185, 129, 0.15);
    --amber:        #F59E0B;
    --amber-glow:   rgba(245, 158, 11, 0.15);
    --violet:       #8B5CF6;
    --violet-glow:  rgba(139, 92, 246, 0.15);
    --rose:         #F43F5E;
    --rose-glow:    rgba(244, 63, 94, 0.15);
    --sky:          #38BDF8;
    --sky-glow:     rgba(56, 189, 248, 0.15);
}

.stApp {
    background: radial-gradient(ellipse 80% 50% at 50% -10%, rgba(16,185,129,0.06), transparent),
                radial-gradient(ellipse 60% 40% at 90% 10%, rgba(139,92,246,0.05), transparent),
                var(--bg-deep);
}
html, body, [class*="css"] { font-family: 'Inter', -apple-system, sans-serif; color: var(--text-primary); }
#MainMenu, footer, header {visibility: hidden;}
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px; }
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: var(--bg-deep); }
::-webkit-scrollbar-thumb { background: var(--border-light); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: var(--emerald); }

h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -0.02em; }

.hero-eyebrow {
    font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; font-weight: 500;
    letter-spacing: 0.18em; text-transform: uppercase; color: var(--emerald);
    display: flex; align-items: center; gap: 10px; margin-bottom: 14px;
}
.hero-eyebrow::before {
    content: ''; width: 7px; height: 7px; background: var(--emerald); border-radius: 50%;
    box-shadow: 0 0 12px var(--emerald); animation: pulse-dot 2s ease-in-out infinite;
}
@keyframes pulse-dot { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.4; transform: scale(0.8); } }

.hero-title {
    font-family: 'Space Grotesk', sans-serif; font-size: 3.1rem; font-weight: 700;
    line-height: 1.05; margin: 0 0 12px 0;
    background: linear-gradient(180deg, #FFFFFF 0%, #C8CDD9 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
.hero-title .accent {
    background: linear-gradient(135deg, var(--emerald) 0%, var(--sky) 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
.hero-sub { font-size: 1.02rem; color: var(--text-secondary); max-width: 640px; line-height: 1.6; margin-bottom: 0; }

.section-label {
    font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; font-weight: 500;
    letter-spacing: 0.14em; text-transform: uppercase; color: var(--text-muted);
    margin: 0 0 4px 0; display: flex; align-items: center; gap: 10px;
}
.section-label::after { content: ''; flex: 1; height: 1px; background: linear-gradient(90deg, var(--border-light), transparent); }
.section-title { font-family: 'Space Grotesk', sans-serif; font-size: 1.5rem; font-weight: 600; color: var(--text-primary); margin: 0 0 22px 0; }

.kpi-card {
    background: linear-gradient(155deg, var(--bg-card) 0%, var(--bg-surface) 100%);
    border: 1px solid var(--border); border-radius: 16px; padding: 22px 24px;
    position: relative; overflow: hidden; transition: all 0.35s cubic-bezier(0.16, 1, 0.3, 1); height: 100%;
}
.kpi-card::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, var(--kpi-color, var(--emerald)), transparent); opacity: 0.8;
}
.kpi-card:hover {
    border-color: var(--border-light); transform: translateY(-3px);
    box-shadow: 0 16px 40px -12px rgba(0,0,0,0.5), 0 0 0 1px var(--border-light);
}
.kpi-icon {
    width: 38px; height: 38px; border-radius: 10px; display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem; margin-bottom: 14px; background: var(--kpi-glow, var(--emerald-glow)); color: var(--kpi-color, var(--emerald));
}
.kpi-label {
    font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; font-weight: 500;
    letter-spacing: 0.1em; text-transform: uppercase; color: var(--text-muted); margin-bottom: 8px;
}
.kpi-value { font-family: 'Space Grotesk', sans-serif; font-size: 2.1rem; font-weight: 700; color: var(--text-primary); line-height: 1; margin-bottom: 8px; }
.kpi-delta { font-size: 0.82rem; font-weight: 500; color: var(--text-secondary); display: flex; align-items: center; gap: 6px; }

.glass-card {
    background: linear-gradient(155deg, var(--bg-card) 0%, var(--bg-surface) 100%);
    border: 1px solid var(--border); border-radius: 18px; padding: 28px 30px; margin-bottom: 4px;
}

.segment-result {
    background: linear-gradient(155deg, var(--bg-card) 0%, var(--bg-surface) 100%);
    border: 1px solid var(--border-light); border-radius: 20px; padding: 36px 38px;
    position: relative; overflow: hidden;
}
.segment-result::after {
    content: ''; position: absolute; top: -50%; right: -20%; width: 320px; height: 320px;
    background: radial-gradient(circle, var(--seg-glow, var(--emerald-glow)) 0%, transparent 70%); pointer-events: none;
}
.segment-tag {
    display: inline-flex; align-items: center; gap: 8px; font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem; font-weight: 500; letter-spacing: 0.12em; text-transform: uppercase;
    padding: 7px 14px; border-radius: 100px; background: var(--seg-glow, var(--emerald-glow));
    color: var(--seg-color, var(--emerald)); border: 1px solid color-mix(in srgb, var(--seg-color, var(--emerald)) 30%, transparent);
    margin-bottom: 18px;
}
.segment-name { font-family: 'Space Grotesk', sans-serif; font-size: 2.2rem; font-weight: 700; color: var(--text-primary); margin: 0 0 10px 0; position: relative; z-index: 1; }
.segment-desc { font-size: 0.98rem; color: var(--text-secondary); line-height: 1.65; max-width: 560px; margin-bottom: 22px; position: relative; z-index: 1; }
.action-box {
    background: rgba(255,255,255,0.025); border: 1px solid var(--border); border-left: 3px solid var(--seg-color, var(--emerald));
    border-radius: 10px; padding: 16px 20px; font-size: 0.9rem; color: var(--text-primary); position: relative; z-index: 1;
}
.action-box strong {
    color: var(--seg-color, var(--emerald)); font-family: 'JetBrains Mono', monospace; font-size: 0.7rem;
    letter-spacing: 0.08em; text-transform: uppercase; display: block; margin-bottom: 6px;
}

.rfm-stat { text-align: center; padding: 18px 12px; background: rgba(255,255,255,0.02); border: 1px solid var(--border); border-radius: 12px; }
.rfm-stat-label { font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; letter-spacing: 0.1em; text-transform: uppercase; color: var(--text-muted); margin-bottom: 6px; }
.rfm-stat-value { font-family: 'Space Grotesk', sans-serif; font-size: 1.6rem; font-weight: 700; color: var(--text-primary); }
.rfm-stat-unit { font-size: 0.78rem; color: var(--text-secondary); font-weight: 400; }

section[data-testid="stSidebar"] { background: var(--bg-surface); border-right: 1px solid var(--border); }
section[data-testid="stSidebar"] .block-container { padding-top: 2rem; }
.sidebar-brand { display: flex; align-items: center; gap: 10px; margin-bottom: 6px; }
.sidebar-brand-mark {
    width: 32px; height: 32px; background: linear-gradient(135deg, var(--emerald), var(--sky)); border-radius: 9px;
    display: flex; align-items: center; justify-content: center; font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 1rem; color: #06120D;
}
.sidebar-brand-text { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 1.05rem; color: var(--text-primary); }
.sidebar-brand-sub { font-size: 0.74rem; color: var(--text-muted); margin-bottom: 28px; padding-left: 42px; margin-top: -4px; }
.nav-item { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--text-muted); margin: 22px 0 10px 0; }

div[data-baseweb="select"] > div, .stNumberInput input, .stTextInput input {
    background: var(--bg-card) !important; border-color: var(--border) !important; border-radius: 10px !important; color: var(--text-primary) !important;
}
div[data-baseweb="select"] > div:hover, .stNumberInput input:hover { border-color: var(--emerald) !important; }
.stSlider [data-baseweb="slider"] { margin-top: 8px; }
.stSlider [role="slider"] { background: var(--emerald) !important; box-shadow: 0 0 0 4px var(--emerald-glow) !important; }

div.stButton > button, div.stFormSubmitButton > button {
    background: linear-gradient(135deg, var(--emerald) 0%, #0D9668 100%) !important; color: #06120D !important; border: none !important;
    border-radius: 11px !important; font-family: 'Inter', sans-serif !important; font-weight: 600 !important; font-size: 0.92rem !important;
    padding: 0.65rem 1.4rem !important; transition: all 0.25s ease !important; box-shadow: 0 4px 16px -4px var(--emerald-glow) !important; width: 100%;
}
div.stButton > button:hover, div.stFormSubmitButton > button:hover { transform: translateY(-2px); box-shadow: 0 8px 24px -6px rgba(16,185,129,0.4) !important; }

.stTabs [data-baseweb="tab-list"] { gap: 6px; background: var(--bg-surface); padding: 5px; border-radius: 12px; border: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] { font-family: 'Inter', sans-serif; font-weight: 500; font-size: 0.88rem; color: var(--text-secondary); border-radius: 8px; padding: 8px 18px; }
.stTabs [aria-selected="true"] { background: var(--bg-card) !important; color: var(--text-primary) !important; }

[data-testid="stMetricValue"] { font-family: 'Space Grotesk', sans-serif; color: var(--text-primary); }
div[data-testid="stExpander"] { background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px; }
hr { border-color: var(--border) !important; }
.stDataFrame { border-radius: 12px; overflow: hidden; }

.footer-mark { text-align: center; padding: 28px 0 8px 0; font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: var(--text-muted); letter-spacing: 0.06em; }
.stSelectbox label, .stSlider label, .stNumberInput label { font-family: 'Inter', sans-serif !important; font-weight: 500 !important; font-size: 0.85rem !important; color: var(--text-secondary) !important; }

.model-badge {
    display: inline-flex; align-items: center; gap: 8px; background: var(--emerald-glow); border: 1px solid rgba(16,185,129,0.3);
    color: var(--emerald); font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; padding: 6px 12px; border-radius: 100px; margin-bottom: 18px;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────
# CHARGEMENT DU VRAI MODÈLE ENTRAÎNÉ (scaler.pkl + kmeans_model.pkl)
# ─────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model_artifacts():
    """Charge le Scaler et le K-Means EXACTEMENT tels qu'entraînés dans le notebook."""
    if not os.path.exists("scaler.pkl") or not os.path.exists("kmeans_model.pkl"):
        return None, None
    scaler = joblib.load("scaler.pkl")
    kmeans = joblib.load("kmeans_model.pkl")
    return scaler, kmeans


@st.cache_data
def load_data():
    """Charge la table RFM et les profils générés par le notebook."""
    if not os.path.exists("rfm_clusters.csv"):
        return None, None
    df = pd.read_csv("rfm_clusters.csv")
    if os.path.exists("profil_clusters.csv"):
        profil = pd.read_csv("profil_clusters.csv", index_col=0)
    else:
        profil = df.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()
    return df, profil


def get_segment_meta(cluster_id, profil):
    """Détermine le nom/couleur/description d'un cluster selon son profil RFM relatif."""
    r_rank = profil["Recency"].rank(ascending=True)[cluster_id]
    f_rank = profil["Frequency"].rank(ascending=False)[cluster_id]
    m_rank = profil["Monetary"].rank(ascending=False)[cluster_id]
    n_clusters = len(profil)

    if m_rank == 1 and f_rank == 1:
        return {
            "name": "Très Gros Comptes", "color": "var(--violet)", "glow": "var(--violet-glow)", "icon": "◆",
            "desc": "Clients à très haute valeur, achats fréquents et montants exceptionnels. "
                    "Probablement des comptes professionnels ou grossistes.",
            "action": "Attribuer un gestionnaire de compte dédié (Key Account Manager) et un suivi commercial individualisé."
        }
    elif r_rank == 1 and f_rank <= max(2, n_clusters // 2):
        return {
            "name": "Clients Premium", "color": "var(--emerald)", "glow": "var(--emerald-glow)", "icon": "★",
            "desc": "Clients récents, réguliers et à forte valeur ajoutée. Le segment le plus rentable et le plus engagé.",
            "action": "Programme de fidélité VIP, accès anticipé aux nouveautés, offres exclusives personnalisées."
        }
    elif r_rank == n_clusters:
        return {
            "name": "Clients à Risque", "color": "var(--rose)", "glow": "var(--rose-glow)", "icon": "▼",
            "desc": "Clients inactifs depuis longtemps. Risque élevé de perte définitive si aucune action n'est engagée.",
            "action": "Campagne de réactivation ciblée : email de relance, promotion incitative à durée limitée."
        }
    else:
        return {
            "name": "Clients Standards", "color": "var(--sky)", "glow": "var(--sky-glow)", "icon": "●",
            "desc": "Le cœur du portefeuille client. Achats occasionnels et réguliers, valeur modérée mais volume important.",
            "action": "Stimuler la fréquence d'achat via du cross-selling et des recommandations personnalisées."
        }


def predict_segment(scaler, kmeans, profil, recency, frequency, monetary):
    """Utilise le VRAI scaler + VRAI modèle K-Means du notebook pour prédire."""
    X_new = scaler.transform([[recency, frequency, monetary]])
    cluster_id = int(kmeans.predict(X_new)[0])
    meta = get_segment_meta(cluster_id, profil)
    return cluster_id, meta


def fmt_money(x):
    if x >= 1_000_000: return f"£{x/1_000_000:.1f}M"
    if x >= 1_000: return f"£{x/1_000:.1f}k"
    return f"£{x:.0f}"


def fmt_num(x):
    return f"{x:,.0f}".replace(",", " ")


# ─────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-brand-mark">R</div>
        <div class="sidebar-brand-text">RFM Intelligence</div>
    </div>
    <div class="sidebar-brand-sub">Segmentation client e-commerce</div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="nav-item">Navigation</div>', unsafe_allow_html=True)
    page = st.radio("Navigation", ["Vue d'ensemble", "Prédire un segment", "Explorer les clusters"], label_visibility="collapsed")

    st.markdown("---")
    st.markdown('<div class="nav-item">À propos</div>', unsafe_allow_html=True)
    st.caption(
        "Application développée dans le cadre de l'épreuve "
        "**Framework Machine Learning — Apprentissage Non Supervisé**, "
        "KEYCE Informatique & IA, Classe IABD3."
    )
    st.caption("Modèle : K-Means entraîné dans le notebook, chargé via `scaler.pkl` et `kmeans_model.pkl`.")


# ─────────────────────────────────────────────────────────────────────────
# CHARGEMENT DES DONNÉES + DU MODÈLE (avec garde-fous clairs)
# ─────────────────────────────────────────────────────────────────────────
df, profil = load_data()
scaler, kmeans_model = load_model_artifacts()

if df is None:
    st.markdown("""
    <div class="hero-eyebrow">SYSTÈME</div>
    <div class="hero-title">Fichier de données <span class="accent">introuvable</span></div>
    <p class="hero-sub">
        Le fichier <code>rfm_clusters.csv</code> est introuvable. Exécute la cellule de
        sauvegarde finale de ton notebook, puis place ce fichier dans le même dossier que <code>app.py</code>.
    </p>
    """, unsafe_allow_html=True)
    st.stop()

if scaler is None or kmeans_model is None:
    st.markdown("""
    <div class="hero-eyebrow">SYSTÈME</div>
    <div class="hero-title">Modèle <span class="accent">introuvable</span></div>
    <p class="hero-sub">
        Les fichiers <code>scaler.pkl</code> et <code>kmeans_model.pkl</code> sont introuvables.
        Exécute la cellule de sauvegarde du modèle dans ton notebook (voir Étape 3 du guide),
        puis place ces fichiers dans le même dossier que <code>app.py</code>.
    </p>
    """, unsafe_allow_html=True)
    st.code(
        'import joblib\n'
        'joblib.dump(scaler, "scaler.pkl")\n'
        'joblib.dump(kmeans_final, "kmeans_model.pkl")',
        language="python"
    )
    st.stop()

total_clients = len(df)
n_clusters = df["Cluster"].nunique()

PALETTE = ["#38BDF8", "#F43F5E", "#8B5CF6", "#10B981", "#F59E0B", "#EC4899"]
cluster_colors = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(sorted(df["Cluster"].unique()))}
cluster_names = {c: get_segment_meta(c, profil)["name"] for c in profil.index}


# ═══════════════════════════════════════════════════════════════════════
# PAGE 1 — VUE D'ENSEMBLE
# ═══════════════════════════════════════════════════════════════════════
if page == "Vue d'ensemble":

    st.markdown("""
    <div class="hero-eyebrow">DASHBOARD · DONNÉES EN TEMPS RÉEL</div>
    <div class="hero-title">Comprendre votre base client<br><span class="accent">en un coup d'œil</span></div>
    <p class="hero-sub">
        Segmentation automatique de votre clientèle selon le modèle RFM
        (Récence, Fréquence, Montant) à l'aide du modèle K-Means entraîné dans le notebook.
    </p>
    """, unsafe_allow_html=True)

    st.write("")
    st.write("")

    total_revenue = df["Monetary"].sum()
    avg_frequency = df["Frequency"].mean()
    avg_recency = df["Recency"].mean()

    k1, k2, k3, k4 = st.columns(4)
    kpis = [
        (k1, "Clients analysés", fmt_num(total_clients), "TOTAL BASE", "var(--sky)", "var(--sky-glow)", "◇"),
        (k2, "Chiffre d'affaires total", fmt_money(total_revenue), "CUMULÉ", "var(--emerald)", "var(--emerald-glow)", "▲"),
        (k3, "Fréquence d'achat moyenne", f"{avg_frequency:.1f}", "COMMANDES / CLIENT", "var(--violet)", "var(--violet-glow)", "↻"),
        (k4, "Récence moyenne", f"{avg_recency:.0f} j", "DEPUIS DERNIER ACHAT", "var(--amber)", "var(--amber-glow)", "◷"),
    ]
    for col, label, value, delta, color, glow, icon in kpis:
        with col:
            st.markdown(f"""
            <div class="kpi-card" style="--kpi-color:{color}; --kpi-glow:{glow};">
                <div class="kpi-icon">{icon}</div>
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-delta">{delta}</div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")
    st.write("")

    col_left, col_right = st.columns([1, 1.55], gap="large")

    with col_left:
        st.markdown('<div class="section-label">Répartition</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Segments clients</div>', unsafe_allow_html=True)

        seg_counts = df["Cluster"].map(cluster_names).value_counts()
        color_map = {cluster_names[c]: cluster_colors[c] for c in profil.index}

        fig_donut = go.Figure(data=[go.Pie(
            labels=seg_counts.index, values=seg_counts.values, hole=0.68,
            marker=dict(colors=[color_map[l] for l in seg_counts.index], line=dict(color="#0B0E14", width=3)),
            textinfo="none",
            hovertemplate="<b>%{label}</b><br>%{value} clients (%{percent})<extra></extra>",
        )])
        fig_donut.add_annotation(
            text=f"<b style='font-size:28px; font-family:Space Grotesk'>{total_clients:,}</b><br>"
                 f"<span style='font-size:11px; color:#8B93A7; letter-spacing:1px'>CLIENTS</span>",
            showarrow=False, font=dict(color="#E8EAED", family="Inter")
        )
        fig_donut.update_layout(
            showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=10, b=10, l=10, r=10), height=300,
        )
        st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})

        for seg_name, count in seg_counts.items():
            pct = count / total_clients * 100
            color = color_map[seg_name]
            st.markdown(f"""
            <div style="display:flex; align-items:center; justify-content:space-between; padding:9px 4px; border-bottom:1px solid var(--border);">
                <div style="display:flex; align-items:center; gap:10px;">
                    <div style="width:9px;height:9px;border-radius:3px;background:{color};"></div>
                    <span style="font-size:0.88rem; color:var(--text-primary);">{seg_name}</span>
                </div>
                <div style="font-family:'JetBrains Mono'; font-size:0.82rem; color:var(--text-secondary);">
                    {count:,} <span style="color:var(--text-muted)">· {pct:.1f}%</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="section-label">Cartographie</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Positionnement Récence × Fréquence</div>', unsafe_allow_html=True)

        plot_df = df.copy()
        plot_df["Segment"] = plot_df["Cluster"].map(cluster_names)
        plot_sample = plot_df.sample(min(2500, len(plot_df)), random_state=42)

        fig_scatter = go.Figure()
        for c in sorted(profil.index):
            seg_name = cluster_names[c]
            sub = plot_sample[plot_sample["Cluster"] == c]
            fig_scatter.add_trace(go.Scatter(
                x=sub["Recency"], y=sub["Frequency"], mode="markers", name=seg_name,
                marker=dict(
                    size=np.clip(sub["Monetary"] / sub["Monetary"].max() * 22 + 5, 5, 26),
                    color=cluster_colors[c], opacity=0.65, line=dict(width=0.5, color="rgba(255,255,255,0.3)")
                ),
                hovertemplate=f"<b>{seg_name}</b><br>Récence: %{{x}} j<br>Fréquence: %{{y}}<extra></extra>"
            ))

        fig_scatter.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.015)",
            font=dict(family="Inter", color="#8B93A7", size=11),
            xaxis=dict(title="Récence (jours)", gridcolor="#1A2030", zerolinecolor="#262E42"),
            yaxis=dict(title="Fréquence (achats)", gridcolor="#1A2030", zerolinecolor="#262E42"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10.5), bgcolor="rgba(0,0,0,0)"),
            margin=dict(t=40, b=10, l=10, r=10), height=300,
        )
        st.plotly_chart(fig_scatter, use_container_width=True, config={"displayModeBar": False})
        st.caption("La taille des points reflète le montant total dépensé (Monetary).")

    st.write("")

    st.markdown('<div class="section-label">Comparaison</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Profils RFM moyens par segment</div>', unsafe_allow_html=True)

    metric_choice = st.tabs(["Récence", "Fréquence", "Montant"])
    metrics_config = [("Recency", "jours", " j"), ("Frequency", "achats", ""), ("Monetary", "£ dépensés", "£")]
    for tab, (col, unit_label, suffix) in zip(metric_choice, metrics_config):
        with tab:
            bar_data = profil[[col]].copy()
            bar_data["Segment"] = bar_data.index.map(cluster_names)
            bar_data["Color"] = bar_data.index.map(cluster_colors)
            bar_data = bar_data.sort_values(col, ascending=True)

            fig_bar = go.Figure(go.Bar(
                x=bar_data[col], y=bar_data["Segment"], orientation="h",
                marker=dict(color=bar_data["Color"], line=dict(width=0)),
                text=[f"{v:,.0f}{suffix}" for v in bar_data[col]], textposition="outside",
                textfont=dict(family="JetBrains Mono", size=12, color="#E8EAED"),
            ))
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", color="#8B93A7", size=12),
                xaxis=dict(title=unit_label, gridcolor="#1A2030", zerolinecolor="#262E42"),
                yaxis=dict(title=""), margin=dict(t=20, b=10, l=10, r=60), height=230,
            )
            st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

    st.markdown(f'<div class="footer-mark">RFM INTELLIGENCE · {n_clusters} SEGMENTS · MODÈLE K-MEANS CHARGÉ DEPUIS kmeans_model.pkl</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════
# PAGE 2 — PRÉDIRE UN SEGMENT (utilise le VRAI modèle)
# ═══════════════════════════════════════════════════════════════════════
elif page == "Prédire un segment":

    st.markdown("""
    <div class="hero-eyebrow">MOTEUR DE PRÉDICTION</div>
    <div class="hero-title">À quel segment appartient<br><span class="accent">ce client ?</span></div>
    <p class="hero-sub">
        Renseignez les indicateurs RFM d'un client pour découvrir instantanément
        son profil et la stratégie commerciale recommandée.
    </p>
    """, unsafe_allow_html=True)

    st.markdown('<div class="model-badge">⬢ Modèle K-Means chargé depuis kmeans_model.pkl — prédiction en temps réel</div>', unsafe_allow_html=True)

    st.write("")

    col_form, col_result = st.columns([0.85, 1.15], gap="large")

    with col_form:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Paramètres client</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title" style="font-size:1.15rem;">Variables RFM</div>', unsafe_allow_html=True)

        r_max = int(max(df["Recency"].max(), 400))
        f_max = int(max(df["Frequency"].max(), 50))
        m_max = float(max(df["Monetary"].max(), 5000))

        recency_in = st.slider(
            "Récence — jours depuis le dernier achat", min_value=0, max_value=r_max,
            value=int(df["Recency"].median()),
            help="Plus la valeur est basse, plus le client a acheté récemment."
        )
        frequency_in = st.slider(
            "Fréquence — nombre total d'achats", min_value=1, max_value=f_max,
            value=int(df["Frequency"].median()),
            help="Nombre de factures distinctes passées par ce client."
        )
        monetary_in = st.number_input(
            "Montant — total dépensé (£)", min_value=0.0, max_value=m_max * 2,
            value=float(round(df["Monetary"].median(), 2)), step=50.0,
            help="Somme totale des achats du client en livres sterling."
        )

        st.write("")
        st.button("Analyser ce client →", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_result:
        # Prédiction avec le VRAI modèle chargé depuis kmeans_model.pkl
        cluster_id, meta = predict_segment(scaler, kmeans_model, profil, recency_in, frequency_in, monetary_in)

        st.markdown(f"""
        <div class="segment-result" style="--seg-color:{meta['color']}; --seg-glow:{meta['glow']};">
            <div class="segment-tag">{meta['icon']} &nbsp;Segment identifié</div>
            <div class="segment-name">{meta['name']}</div>
            <div class="segment-desc">{meta['desc']}</div>
            <div class="action-box">
                <strong>Action recommandée</strong>
                {meta['action']}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        s1, s2, s3 = st.columns(3)
        seg_avg = profil.loc[cluster_id]
        comp = [
            (s1, "Récence saisie", f"{recency_in}", "jours"),
            (s2, "Fréquence saisie", f"{frequency_in}", "achats"),
            (s3, "Montant saisi", fmt_money(monetary_in), ""),
        ]
        for col, label, val, unit in comp:
            with col:
                st.markdown(f"""
                <div class="rfm-stat">
                    <div class="rfm-stat-label">{label}</div>
                    <div class="rfm-stat-value">{val}<span class="rfm-stat-unit"> {unit}</span></div>
                </div>
                """, unsafe_allow_html=True)

        st.write("")
        st.caption(
            f"Prédiction réalisée par `kmeans_model.predict()` après normalisation via `scaler.transform()` — "
            f"le modèle exact entraîné dans le notebook sur {total_clients:,} clients (K={n_clusters})."
        )


# ═══════════════════════════════════════════════════════════════════════
# PAGE 3 — EXPLORER LES CLUSTERS
# ═══════════════════════════════════════════════════════════════════════
elif page == "Explorer les clusters":

    st.markdown("""
    <div class="hero-eyebrow">EXPLORATION DÉTAILLÉE</div>
    <div class="hero-title">Chaque segment, <span class="accent">en détail</span></div>
    <p class="hero-sub">
        Parcourez les caractéristiques précises de chaque cluster identifié
        par le modèle et consultez un échantillon de clients représentatifs.
    </p>
    """, unsafe_allow_html=True)

    st.write("")

    cluster_options = {f"{cluster_names[c]} (Cluster {c})": c for c in sorted(profil.index)}
    selected_label = st.selectbox("Sélectionner un segment à explorer", list(cluster_options.keys()))
    selected_cluster = cluster_options[selected_label]
    meta = get_segment_meta(selected_cluster, profil)
    seg_df = df[df["Cluster"] == selected_cluster]

    st.write("")

    st.markdown(f"""
    <div class="segment-result" style="--seg-color:{meta['color']}; --seg-glow:{meta['glow']};">
        <div class="segment-tag">{meta['icon']} &nbsp;Cluster {selected_cluster}</div>
        <div class="segment-name">{meta['name']}</div>
        <div class="segment-desc">{meta['desc']}</div>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    c1, c2, c3, c4 = st.columns(4)
    stats = [
        (c1, "Clients", f"{len(seg_df):,}", f"{len(seg_df)/total_clients*100:.1f}% de la base"),
        (c2, "Récence moy.", f"{seg_df['Recency'].mean():.0f} j", f"médiane {seg_df['Recency'].median():.0f} j"),
        (c3, "Fréquence moy.", f"{seg_df['Frequency'].mean():.1f}", f"médiane {seg_df['Frequency'].median():.0f}"),
        (c4, "Montant moy.", fmt_money(seg_df['Monetary'].mean()), f"total {fmt_money(seg_df['Monetary'].sum())}"),
    ]
    for col, label, value, sub in stats:
        with col:
            st.markdown(f"""
            <div class="kpi-card" style="--kpi-color:{meta['color']}; --kpi-glow:{meta['glow']};">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value" style="font-size:1.65rem;">{value}</div>
                <div class="kpi-delta">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")
    st.write("")

    col_dist, col_table = st.columns([1, 1.3], gap="large")

    with col_dist:
        st.markdown('<div class="section-label">Distribution</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title" style="font-size:1.15rem;">Répartition du Montant (£)</div>', unsafe_allow_html=True)

        fig_hist = go.Figure(go.Histogram(
            x=seg_df["Monetary"], marker=dict(color=meta["color"], line=dict(color="#0B0E14", width=1)),
            opacity=0.85, nbinsx=25,
        ))
        fig_hist.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.015)",
            font=dict(family="Inter", color="#8B93A7", size=11),
            xaxis=dict(title="Montant (£)", gridcolor="#1A2030"),
            yaxis=dict(title="Nombre de clients", gridcolor="#1A2030"),
            margin=dict(t=20, b=10, l=10, r=10), height=300, bargap=0.08,
        )
        st.plotly_chart(fig_hist, use_container_width=True, config={"displayModeBar": False})

    with col_table:
        st.markdown('<div class="section-label">Échantillon</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title" style="font-size:1.15rem;">Clients représentatifs</div>', unsafe_allow_html=True)

        sample = seg_df.sample(min(8, len(seg_df)), random_state=1)[["CustomerID", "Recency", "Frequency", "Monetary"]].sort_values("Monetary", ascending=False)
        sample["Monetary"] = sample["Monetary"].apply(lambda x: f"£{x:,.0f}")
        sample["Recency"] = sample["Recency"].apply(lambda x: f"{x:.0f} j")
        sample.columns = ["ID Client", "Récence", "Fréquence", "Montant"]

        st.dataframe(sample, use_container_width=True, hide_index=True, height=300)

    st.write("")
    with st.expander("Voir tous les clients de ce segment"):
        full_view = seg_df[["CustomerID", "Recency", "Frequency", "Monetary"]].sort_values("Monetary", ascending=False).reset_index(drop=True)
        full_view.columns = ["ID Client", "Récence (j)", "Fréquence", "Montant (£)"]
        st.dataframe(full_view, use_container_width=True, hide_index=True, height=350)

    st.markdown(f'<div class="footer-mark">RFM INTELLIGENCE · CLUSTER {selected_cluster} · {len(seg_df):,} CLIENTS</div>', unsafe_allow_html=True)
