"""SCNHI Prediction - plateforme interactive de prédiction des défaillances (Streamlit). Lancer : streamlit run app.py"""
import os, json, time
import numpy as np, pandas as pd, streamlit as st
import plotly.express as px, plotly.graph_objects as go
from sklearn.metrics import roc_curve, precision_recall_curve
import engine as E

APP_NAME = "SCNHI Prediction"
TAGLINE = "Prédiction des pannes industrielles"
HERE = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title=f"{APP_NAME} · {TAGLINE}", page_icon="🛡️", layout="wide")
S = st.session_state
S.setdefault("theme", "Système")

LIGHT = dict(bg="#FFFFFF", card="#FFFFFF", side="#FFFFFF", pale="#EAF6FB", mint="#E4F4F4", cream="#FCF0E0", line="#D5E6EE", navy="#12304F", text="#4A5A6A", steel="#2F6B8E", deep="#12304F")
DARK = dict(bg="#0A1928", card="#102338", side="#0D2034", pale="#14304A", mint="#10383F", cream="#3A2B15", line="#27496B", navy="#E8F3FA", text="#B7C9D8", steel="#7CC4E4", deep="#1A4670")


def theme_css(vars_, inputs):
    css = ":root{" + "".join(f"--{k}:{v};" for k, v in vars_.items()) + "}"
    if inputs:  # widgets natifs Streamlit : on les recolore pour qu'ils suivent le thème choisi
        v = vars_
        css += (f".stApp,[data-testid=stHeader]{{background:{v['bg']}!important;color:{v['text']}}}"
                f".stApp p,.stApp span,.stApp label,.stApp li,.stApp small,.stApp [data-testid=stMarkdownContainer]{{color:{v['text']}}}"
                f"[data-baseweb=input],[data-baseweb=input] input,[data-baseweb=select]>div,[data-baseweb=textarea],textarea,input{{background:{v['card']}!important;color:{v['navy']}!important;border-color:{v['line']}!important}}"
                f"[data-baseweb=popover] *,[data-baseweb=menu],ul[role=listbox]{{background:{v['card']};color:{v['navy']}}}"
                f"[data-testid=stExpander],[data-testid=stFileUploaderDropzone],[data-testid=stNotification],[data-testid=stAlert]{{background:{v['pale']}!important;border-color:{v['line']}!important}}"
                f"[data-testid=stNotification] *,[data-testid=stAlert] *{{color:{v['navy']}!important}}"
                f".stTabs [data-baseweb=tab]{{color:{v['text']}}}.stTabs [data-baseweb=tab-list]{{border-color:{v['line']}}}"
                f"[data-testid=stMetricValue],[data-testid=stMetricLabel]{{color:{v['navy']}!important}}"
                f".stApp .stButton>button:not([data-testid=stBaseButton-primary]){{background:{v['card']};color:{v['navy']};border-color:{v['line']}}}"
                f"[data-testid=stSidebar] .stButton>button:not([data-testid=stBaseButton-primary]){{background:transparent}}"
                f"[data-testid=stSidebar] .stButton>button:not([data-testid=stBaseButton-primary]):hover{{background:{v['pale']}}}")
    return css


try:
    ACTUAL = st.context.theme.type or "light"  # thème réellement affiché par Streamlit (suit le navigateur)
except Exception:
    ACTUAL = "light"
MODE = S.theme
EFF = ACTUAL if MODE == "Système" else ("dark" if MODE == "Sombre" else "light")
if MODE == "Système":
    TCSS = "@media (prefers-color-scheme:dark){" + theme_css(DARK, False) + "}"
else:
    TCSS = theme_css(DARK if MODE == "Sombre" else LIGHT, True)
    if EFF != ACTUAL:  # les tableaux (canvas) gardent le thème de Streamlit : on les inverse pour les accorder
        TCSS += "[data-testid=stDataFrame]{filter:invert(1) hue-rotate(180deg)}"
st.markdown(f"<style>{open(os.path.join(HERE, 'styles.css'), encoding='utf-8').read()}{TCSS}</style>", unsafe_allow_html=True)

DK = EFF == "dark"
NAVY, STEEL, TURQ, SKY, ORANGE, ELEC = ("#E8F3FA" if DK else "#12304F"), "#2F6B8E", "#10A0B0", "#7CC4E4", "#F08818", "#1565D8"
SEQ = [ELEC, TURQ, ORANGE, STEEL, SKY, NAVY, "#5FD0DE"]
PAGES = ["🏠 Accueil", "📥 Importation", "🔎 Exploration", "⚙️ Prétraitement", "🧪 Model Studio", "🚀 Entraînement",
         "🏆 Performance Arena", "🔮 Prédiction des pannes", "🎯 Live Prediction"]
METRICS = ["F1", "Recall", "Precision", "Accuracy", "Spécificité", "AUC", "MCC"]
S.setdefault("df", None); S.setdefault("dsname", "Aucun dataset"); S.setdefault("results", {}); S.setdefault("applied", None)
S.setdefault("cmp", {}); S.setdefault("verdict", None); S.setdefault("page", PAGES[0]); S.setdefault("mparams", {})
S.setdefault("sel", ["Random Forest", "MLP profond"]); S.setdefault("autostart", False)
S.setdefault("cfg", dict(features=[], target="Machine failure", iqr=True, iqr_k=1.5, scale=True, tr=70, va=15, te=15, seed=42,
                         stratify=True, balance="ROS", minority=30, smote_k=5, dedup=True, missing=E.MISSING[0]))
C = S.cfg
C.setdefault("dedup", True); C.setdefault("missing", E.MISSING[0])


def goto(p): S.page = p
def start_train(): S.page, S.autostart = PAGES[5], True


def train_all():
    """Sélectionne les 7 modèles (les 3 modèles Deep Learning seulement si TensorFlow est installé) et lance l'entraînement."""
    S.sel = [n for n in E.SPECS if E.tf_available() or n not in E.DL]
    S.page, S.autostart = PAGES[5], True


def fig_style(f, h=340):
    f.update_layout(template="plotly_dark" if DK else "plotly_white", height=h, margin=dict(l=10, r=10, t=50, b=10), colorway=SEQ, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=NAVY, family="DM Sans, Segoe UI, sans-serif"), title_font=dict(family="Bricolage Grotesque, DM Sans, sans-serif", size=17), hoverlabel=dict(bgcolor="#102338" if DK else "#fff", font_color=NAVY))
    return f


def kpi(ico, val, lab, tone="blue"):
    return f'<div class="kpi {tone}"><span class="ico">{ico}</span><div><b>{val}</b><small>{lab}</small></div></div>'


def verdict():
    """Prédiction finale des pannes : dernière machine testée, sinon bilan du meilleur modèle sur le jeu de test."""
    v = S.verdict
    if v:
        if v["panne"]: return "⚠️", "bad", "Panne probable", f"{v['p']:.0%} de risque · {v['name']}"
        return "✅", "good", "Aucune panne prévue", f"{v['p']:.0%} de risque · {v['name']}"
    if S.results:
        n, r = max(S.results.items(), key=lambda kv: kv[1]["mt"]["F1"]); m = r["mt"]
        return "🎯", "", f"{m['TP']}/{m['TP'] + m['FN']} pannes repérées", f"Bilan test · {n}"
    return "🛡️", "", "Verdict en attente", "Entraînez un modèle, puis prédisez"


def topbar(title, sub):
    ok = S.df is not None
    vi, vc, vt, vd = verdict()
    pill = f'<span class="pill"><i class="dot {"" if ok else "off"}"></i>{"Prêt" if ok else "En attente de données"}</span><span class="pill">🗄️ {S.dsname}</span><span class="pill v">{vi} {vt}</span>'
    st.markdown(f'<div class="top"><div><h2>{title}</h2><p>{sub}</p></div><div>{pill}</div></div>', unsafe_allow_html=True)
    st.markdown(path_html(), unsafe_allow_html=True)


def need_data():
    if S.df is None:
        st.info("Aucun dataset chargé. Importez un CSV ou chargez AI4I 2020 pour commencer.")
        st.button("Aller à l'importation", on_click=goto, args=(PAGES[1],), type="primary")
        return True
    return False


STEPS = ["Importer", "Explorer", "Prétraiter", "Configurer", "Entraîner", "Comparer", "Prédire"]


def progress():
    f = [S.df is not None, bool(S.get("seen_Exploration")), S.applied is not None, bool(S.mparams), bool(S.results),
         bool(S.results) and bool(S.get("seen_Performance Arena")), bool(S.get("last_pred"))]
    return next((i for i, x in enumerate(f) if not x), len(f))


def path_html():
    n = progress()
    return '<div class="path">' + "".join(f'<span class="st {"done" if i < n else "now" if i == n else ""}"><i>{"✓" if i < n else i + 1}</i>{t}</span>' for i, t in enumerate(STEPS)) + "</div>"


def next_step():
    if S.df is None: return "Chargez vos données", "Importez votre CSV ou chargez AI4I 2020 : tout le parcours démarre ici.", 1
    if S.applied is None: return "Réglez le prétraitement", "Choisissez les variables, le bornage IQR, la séparation et ROS ou SMOTE, puis cliquez sur « Appliquer le prétraitement ».", 3
    if not S.results: return "Entraînez vos premiers modèles", "Sélectionnez-les dans Model Studio, modifiez leurs paramètres, puis lancez l'entraînement.", 4
    if not S.get("last_pred"): return "Testez une machine", "Comparez les modèles dans Performance Arena, puis essayez une prédiction en direct.", 8
    return "Expérimentez", "Passez de ROS à SMOTE ou changez un hyperparamètre, relancez, puis comparez les résultats dans Performance Arena.", 3


def reading():
    if not S.results: return "Dès qu'un modèle est entraîné, SCNHI Prediction vous explique ici ses résultats en mots simples."
    n, r = max(S.results.items(), key=lambda kv: kv[1]["mt"]["Recall"]); m = r["mt"]
    return f"<b>{n}</b> repère <b>{m['TP']} pannes sur {m['TP'] + m['FN']}</b> sur le jeu de test, mais déclenche <b>{m['FP']} fausses alertes</b> sur {m['TN'] + m['FP']} machines saines. Plus vous baissez le seuil, plus il détecte de pannes, et plus il se trompe."


def set_df(df, name):
    S.df, S.dsname, S.applied = df, name, None
    cols, tgt = E.detect_columns(df)
    C["features"] = [c for c in cols.values() if c]
    if tgt: C["target"] = tgt


def params_of(name):
    p = S.mparams.setdefault(name, {})
    for k, v in E.defaults_of(name).items(): p.setdefault(k, v)
    return p


def safe_prepare():
    if S.df is None: return None, "Aucun dataset chargé."
    if not C["features"]: return None, "Sélectionnez au moins une variable explicative (page Prétraitement)."
    if C["target"] not in S.df: return None, f"Colonne cible « {C['target']} » absente : l'entraînement est impossible sans cible."
    if C["tr"] + C["va"] + C["te"] != 100: return None, "La somme des proportions de séparation doit être égale à 100 %."
    try: return E.prepare(S.df, C), None
    except Exception as e: return None, f"Configuration incompatible : {e}"


# ------------------------------------------------------------------ barre latérale
PROVERBES = [("Anticiper la panne aujourd'hui, c'est éviter l'arrêt de demain.", "Maintenance prédictive · SCNHI Prediction")]
S.setdefault("auth", False); S.setdefault("pv", 0); S.setdefault("user", "")


def next_proverb(): S.pv = (S.pv + 1) % len(PROVERBES)
def log_in(): S.auth, S.user = True, (S.get("lg_name") or "").strip()
def log_out(): S.auth = False


def login_page():
    st.markdown("<style>[data-testid=stSidebar],[data-testid=stSidebarCollapsedControl],[data-testid=stHeader]{display:none!important}.block-container{padding-top:.8rem!important;padding-bottom:.5rem!important}[data-testid=stVerticalBlock]{gap:.5rem}.stTextInput{margin-top:.5rem}</style>", unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 2.2, 1])
    q, sub = PROVERBES[S.pv]
    with mid:
        st.markdown(f'''<div class="lg"><div class="orb o1"></div><div class="orb o2"></div>
<svg width="54" height="52" viewBox="0 0 64 62" style="position:relative"><path d="M32 3 L58 12 V32 C58 46 46 56 32 60 C18 56 6 46 6 32 V12 Z" fill="#12304F"/><path d="M32 8 L53 15 V32 C53 43 44 52 32 55 C20 52 11 43 11 32 V15 Z" fill="#1565D8"/><path d="M14 40H24L28 33L34 49L39 37L42 40H50" stroke="#fff" stroke-width="3.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/><circle cx="49" cy="14" r="5" fill="#F08818"/><text x="32" y="30" text-anchor="middle" font-weight="800" font-size="9" fill="#fff" style="fill:#fff">SCNHI</text></svg>
<h1>SCNHI <i>Prediction</i></h1><p class="tag">{TAGLINE}</p>
<svg class="ecgl" viewBox="0 0 300 50" height="30"><path pathLength="420" d="M0 28H90L104 8L122 46L138 14L152 34L162 28H300" fill="none" stroke="#10A0B0" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/></svg>
<q>{q}</q><small>{sub}</small></div>''', unsafe_allow_html=True)
        st.text_input("Votre prénom (facultatif)", key="lg_name", placeholder="Pour personnaliser votre accueil")
        st.button("Connexion  →", on_click=log_in, type="primary", width="stretch", key="login_btn")
        st.caption("Accès libre : aucun mot de passe n'est demandé.")


if not S.auth:
    login_page(); st.stop()


with st.sidebar:
    st.markdown(f'''<div class="logo"><svg width="64" height="62" viewBox="0 0 64 62"><path d="M32 3 L58 12 V32 C58 46 46 56 32 60 C18 56 6 46 6 32 V12 Z" fill="#12304F"/><path d="M32 8 L53 15 V32 C53 43 44 52 32 55 C20 52 11 43 11 32 V15 Z" fill="#1565D8"/><path d="M14 40H24L28 33L34 49L39 37L42 40H50" stroke="#fff" stroke-width="3.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/><circle cx="49" cy="14" r="5" fill="#F08818"/><text x="32" y="30" text-anchor="middle" font-family="Bricolage Grotesque,Segoe UI,sans-serif" font-weight="800" font-size="9" fill="#fff" letter-spacing=".5">SCNHI</text></svg><b>SCNHI <i>Prediction</i></b><small>{TAGLINE}</small></div>''', unsafe_allow_html=True)
    vi, vc, vt, vd = verdict()
    st.markdown(f'<div class="verdict {vc}"><span class="vi">{vi}</span><div><b>{vt}</b><small>{vd}</small></div></div>', unsafe_allow_html=True)
    st.button("Voir la prédiction en direct →", key="nav_verdict", on_click=goto, args=(PAGES[8],), width="stretch")
    if S.user: st.markdown(f"👋 **Bonjour {S.user}**")
    st.button("🔒 Se déconnecter", on_click=log_out, key="logout", width="stretch")
    st.caption("Apparence")
    if hasattr(st, "segmented_control"):
        st.segmented_control("Apparence", ["Clair", "Sombre", "Système"], key="theme", label_visibility="collapsed", selection_mode="single", default="Système")
    else:
        st.radio("Apparence", ["Clair", "Sombre", "Système"], key="theme", horizontal=True, label_visibility="collapsed")
    for pg in PAGES:
        st.button(pg, key=f"nav_{PAGES.index(pg)}", on_click=goto, args=(pg,), type="primary" if pg == S.page else "secondary", width="stretch")
    n = progress()
    st.markdown(f'<div class="sidecard"><b>Parcours {n}/7</b><div class="bar"><i style="width:{n / 7 * 100:.0f}%"></i></div>🛡️ Une solution intelligente pour une industrie plus fiable</div>', unsafe_allow_html=True)
P = S.page.split(" ", 1)[1]


HERO = f"""<div class="hero"><div class="orb o1"></div><div class="orb o2"></div><div class="hcopy"><span class="pill"><i class="dot"></i>Maintenance prédictive</span>
<h1>Bienvenue sur<br><em>{APP_NAME}</em></h1><p>{TAGLINE} : importez, réglez, entraînez, comparez. Chaque curseur relance un vrai apprentissage : testez vos idées et voyez les pannes venir avant qu'elles n'arrivent.</p></div>
<svg class="pulse" viewBox="0 0 240 240"><circle class="ring" cx="120" cy="120" r="108" fill="none" stroke="#7CC4E4" stroke-width="2" stroke-dasharray="3 9"/><circle cx="120" cy="120" r="86" style="fill:var(--card);stroke:var(--line)" stroke-width="2"/>
<path class="ecg" d="M32 124H78L92 84L110 164L126 66L142 136L152 124H208" fill="none" style="stroke:var(--navy)" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>
<g class="gear"><circle cx="176" cy="178" r="17" fill="none" style="stroke:var(--navy)" stroke-width="10" stroke-dasharray="6.7 6.7"/><circle cx="176" cy="178" r="21" fill="none" stroke="#1565D8" stroke-width="7"/><circle cx="176" cy="178" r="7" fill="#F08818"/></g>
<circle class="blip" cx="190" cy="62" r="8" fill="#1FA463"/></svg></div>"""


# ------------------------------------------------------------------ Accueil
def page_home():
    st.markdown(HERO, unsafe_allow_html=True)
    topbar("Command Center", "Indicateurs calculés à partir de vos données et de vos entraînements")
    df, tgt = S.df, C["target"]
    ok = df is not None
    y = df[tgt] if ok and tgt in df else None
    pf = f"{y.mean() * 100:.2f} %" if y is not None else "—"
    c = st.columns(4)
    c[0].markdown(kpi("🗄️", f"{len(df):,}".replace(",", " ") if ok else "—", "Observations"), unsafe_allow_html=True)
    c[1].markdown(kpi("🧮", len(C["features"]) if ok else "—", "Variables explicatives"), unsafe_allow_html=True)
    c[2].markdown(kpi("⚠️", pf, "Machines avec panne", "warn"), unsafe_allow_html=True)
    c[3].markdown(kpi("✅", f"{100 - y.mean() * 100:.2f} %" if y is not None else "—", "Machines sans panne", "ok"), unsafe_allow_html=True)
    m = st.selectbox("Métrique du meilleur modèle (jeu de test)", METRICS, key="home_metric")
    best = max(S.results.items(), key=lambda kv: kv[1]["mt"][m]) if S.results else None
    vi, vc, vt, vd = verdict()
    c = st.columns(3)
    c[0].markdown(kpi("🤖", len(S.results), "Modèles entraînés (session)", "plain"), unsafe_allow_html=True)
    c[1].markdown(kpi("🥇", f"{best[0]} ({best[1]['mt'][m]:.3f})" if best else "—", f"Meilleur modèle · {m}", "plain"), unsafe_allow_html=True)
    c[2].markdown(kpi(vi, vt, f"Verdict final · {vd}", "warn" if vc == "bad" else "ok" if vc == "good" else "plain"), unsafe_allow_html=True)
    ti, tx, pg = next_step()
    a, b = st.columns(2)
    a.markdown(f'<div class="next"><small>Prochaine étape conseillée</small><h4>{ti}</h4><p>{tx}</p></div>', unsafe_allow_html=True)
    a.button("Y aller →", on_click=goto, args=(PAGES[pg],), type="primary", key="go_next")
    b.markdown(f'<div class="read"><small>Lecture en mots simples</small><p>{reading()}</p></div>', unsafe_allow_html=True)
    with st.container(border=True):
        a, b = st.columns([3, 1])
        a.markdown("#### Commencer une nouvelle expérience\nImportez votre dataset pour démarrer le processus de prédiction.")
        b.button("⬆️ Importer un dataset", on_click=goto, args=(PAGES[1],), type="primary", width="stretch")
        if b.button("Charger AI4I 2020", width="stretch"):
            with st.spinner("Chargement…"):
                try: set_df(E.load_ai4i(HERE), "AI4I 2020"); st.rerun()
                except Exception as e: st.error(f"Chargement impossible ({e}). Placez ai4i2020.csv dans le dossier de l'application ou importez-le.")
    st.markdown("#### ⚡ Accès rapide")
    q = st.columns(3)
    for col, (t, d, p) in zip(q, [("Explorer les données", "Visualisez et analysez votre dataset", 2), ("Configurer les modèles", "Choisissez et personnalisez vos modèles", 4),
                                  ("Consulter les performances", "Comparez les résultats obtenus", 6)]):
        ic = {2: "🔎", 4: "🧪", 6: "🏆"}[p]
        col.button(f"{ic} **{t}**  \n{d}", on_click=goto, args=(PAGES[p],), width="stretch", key=f"q{p}")
    g = st.columns(3)
    if y is not None:
        g[0].plotly_chart(fig_style(px.pie(names=["Sans panne", "Avec panne"], values=[(y == 0).sum(), (y == 1).sum()], hole=.55, title="Classes", color_discrete_sequence=[TURQ, ORANGE]), 280), width="stretch")
    else: g[0].info("Les classes s'afficheront après l'import.")
    if S.results:
        d = pd.DataFrame({n: r["mt"] for n, r in S.results.items()}).T[[m]].reset_index()
        g[1].plotly_chart(fig_style(px.bar(d, x="index", y=m, title=f"{m} par modèle (test)", labels={"index": ""}), 280), width="stretch")
    else: g[1].info("Entraînez des modèles pour comparer.")
    if S.results:
        d = pd.DataFrame({n: r["mt"] for n, r in S.results.items()}).T[["TP", "FN", "FP"]].reset_index().melt("index", var_name="Type", value_name="Nombre")
        g[2].plotly_chart(fig_style(px.bar(d, x="index", y="Nombre", color="Type", barmode="group", title="Pannes repérées / manquées / fausses alertes", labels={"index": ""}, color_discrete_sequence=[TURQ, ORANGE, SKY]), 280), width="stretch")
    else: g[2].info("Le bilan des pannes apparaîtra ici.")


# ------------------------------------------------------------------ Importation
def page_import():
    topbar("Importation des données", "CSV personnel ou jeu AI4I 2020")
    a, b = st.columns([3, 1])
    up = a.file_uploader("Glissez-déposez un fichier CSV", type=["csv"])
    if up is not None and S.get("_up") != up.name + str(up.size):
        try:
            S._up = up.name + str(up.size)
            set_df(pd.read_csv(up, sep=None, engine="python", encoding="utf-8-sig"), up.name)
        except Exception as e: st.error(f"Lecture impossible : {e}. Vérifiez le séparateur et l'encodage (UTF-8).")
    b.write(""); b.write("")
    if b.button("Charger AI4I 2020", type="primary", width="stretch"):
        try: set_df(E.load_ai4i(HERE), "AI4I 2020"); st.rerun()
        except Exception as e: st.error(f"Chargement impossible ({e}). Copiez ai4i2020.csv dans le dossier de l'application.")
    if S.df is None: return
    df = S.df
    st.success(f"**{S.dsname}** · {df.shape[0]} lignes × {df.shape[1]} colonnes")
    cols, tgt = E.detect_columns(df)
    miss = [k for k, v in cols.items() if v is None]
    rows = [("Variables de référence (air, process, vitesse, couple, usure)", "❌ Manquantes : " + ", ".join(miss) if miss else "✅ Présentes", "Renommez vos colonnes ou choisissez vos variables dans Prétraitement." if miss else ""),
            ("Colonne cible « Machine failure »", "✅ Présente" if tgt else "⚠️ Absente", "" if tgt else "Entraînement impossible ; prédiction possible avec un modèle déjà entraîné."),
            ("Valeurs manquantes", f"{'✅ Aucune' if df.isna().sum().sum() == 0 else '⚠️ ' + str(int(df.isna().sum().sum()))}", "Les lignes incomplètes seront ignorées à l'entraînement."),
            ("Doublons", f"{'✅ Aucun' if df.duplicated().sum() == 0 else '⚠️ ' + str(int(df.duplicated().sum()))}", ""),
            ("Types non numériques", ", ".join(df.select_dtypes(exclude="number").columns) or "✅ Aucun", "Ces colonnes ne sont pas utilisées comme variables.")]
    st.dataframe(pd.DataFrame(rows, columns=["Vérification", "Résultat", "Indication"]), hide_index=True, width="stretch")
    t1, t2 = st.tabs(["Aperçu", "Colonnes et types"])
    t1.dataframe(df.head(50), width="stretch")
    t2.dataframe(pd.DataFrame({"Colonne": df.columns, "Type": df.dtypes.astype(str).values}), hide_index=True, width="stretch")
    st.button("Continuer vers l'exploration", on_click=goto, args=(PAGES[2],), type="primary")


# ------------------------------------------------------------------ Exploration
def page_explore():
    topbar("Exploration des données", "Statistiques, distributions, valeurs aberrantes et corrélations")
    if need_data(): return
    df, tgt = S.df, C["target"]
    num = list(df.select_dtypes("number").columns)
    var = [v for v in C["features"] if v in df] or num[:5]
    t = st.tabs(["Statistiques", "Distributions", "Valeurs aberrantes", "Corrélation", "Classes"])
    with t[0]:
        st.dataframe(df[num].describe().T, width="stretch")
        a, b = st.columns(2)
        a.dataframe(df.isna().sum().rename("Valeurs manquantes"), width="stretch")
        b.metric("Doublons", int(df.duplicated().sum()))
    with t[1]:
        v = st.selectbox("Variable", num, index=num.index(var[0]) if var[0] in num else 0)
        bins = st.slider("Nombre de classes (bins)", 5, 100, 40)
        col = df[tgt].astype(str) if tgt in df else None
        st.plotly_chart(fig_style(px.histogram(df, x=v, nbins=bins, color=col, barmode="overlay", opacity=.75, color_discrete_sequence=[TURQ, ORANGE], title=f"Histogramme – {v}")), width="stretch")
        st.plotly_chart(fig_style(px.box(df, x=col, y=v, color=col, color_discrete_sequence=[TURQ, ORANGE], title=f"Boxplot – {v}")), width="stretch")
    with t[2]:
        C["iqr_k"] = st.slider("Coefficient IQR", .5, 5.0, float(C["iqr_k"]), .25, key="iqr_slider")
        X = df[var].astype(float); lo, hi = E.outlier_bounds(X, C["iqr_k"])
        o = pd.DataFrame({"Borne inf.": lo, "Borne sup.": hi, "Aberrantes": ((X < lo) | (X > hi)).sum()})
        o["%"] = (o["Aberrantes"] / len(X) * 100).round(2)
        st.dataframe(o, width="stretch")
        st.plotly_chart(fig_style(px.bar(o.reset_index(), x="index", y="Aberrantes", labels={"index": ""}, title="Valeurs aberrantes par variable")), width="stretch")
    with t[3]:
        st.plotly_chart(fig_style(px.imshow(df[num].corr(), text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale=[[0, ORANGE], [.5, "#fff"], [1, ELEC]], title="Matrice de corrélation (Pearson)"), 520), width="stretch")
    with t[4]:
        if tgt in df:
            vc = df[tgt].value_counts().sort_index()
            st.plotly_chart(fig_style(px.bar(x=["Sans panne", "Avec panne"][:len(vc)], y=vc.values, color=["Sans panne", "Avec panne"][:len(vc)], color_discrete_sequence=[TURQ, ORANGE], text=vc.values, title="Répartition de la cible")), width="stretch")
        else: st.warning("Colonne cible absente.")


# ------------------------------------------------------------------ Prétraitement
def page_prep():
    topbar("Prétraitement", "Nettoyage, séparation des données et rééquilibrage")
    if need_data(): return
    df = S.df
    t = st.tabs(["1 · Qualité des données", "2 · Nettoyage et standardisation", "3 · Séparation", "4 · Rééquilibrage"])
    with t[0]:
        num0 = [c for c in df.select_dtypes("number").columns if not E.is_excluded(c) and c != C["target"]]
        q = E.quality_report(df, C["features"] or num0, C["target"])
        k = st.columns(4)
        k[0].metric("Lignes", f"{q['rows']:,}".replace(",", " ")); k[1].metric("Colonnes", q["cols"])
        k[2].metric("Valeurs manquantes", q["miss_total"], f"{q['miss_rows']} ligne(s) concernée(s)" if q["miss_total"] else "aucune", delta_color="inverse" if q["miss_total"] else "off")
        k[3].metric("Lignes dupliquées", q["dup_full"], f"{q['dup_meas']} sur les seules mesures" if q["dup_meas"] != q["dup_full"] else "aucune" if not q["dup_full"] else None, delta_color="inverse" if q["dup_full"] else "off")
        a, b = st.columns(2)
        with a:
            st.markdown("**Valeurs manquantes par colonne**")
            mt = pd.DataFrame({"Manquantes": q["missing"], "% de la colonne": (q["missing"] / max(q["rows"], 1) * 100).round(2), "Type": q["dtypes"]})
            st.dataframe(mt, width="stretch", height=290)
        with b:
            st.markdown("**Que faire ?**")
            C["dedup"] = st.toggle("Supprimer les lignes dupliquées", C["dedup"], help="Comme dans le notebook : une ligne est dupliquée si toutes ses colonnes sont identiques.")
            C["missing"] = st.selectbox("Valeurs manquantes", E.MISSING, index=E.MISSING.index(C["missing"]),
                                        help="L'imputation utilise la médiane ou la moyenne de l'entraînement uniquement, pour éviter toute fuite de données.")
            if C["features"] and C["target"] in df:
                _, info = E.clean(df, C)
                st.success(f"Après nettoyage : {q['rows'] - info['dup_removed'] - info['missing_removed']:,} lignes conservées sur {q['rows']:,} "
                           f"({info['dup_removed']} doublon(s) retiré(s), {info['missing_removed']} ligne(s) incomplète(s) retirée(s)).".replace(",", " "))
            else: st.info("Choisissez les variables dans l'onglet suivant pour voir l'effet du nettoyage.")
        if not q["miss_total"]: st.success("✅ Aucune valeur manquante dans ce jeu de données.")
        else: st.warning(f"⚠️ {q['miss_total']} valeur(s) manquante(s) dans {q['miss_rows']} ligne(s).")
        if not q["dup_full"]: st.success("✅ Aucune ligne dupliquée.")
        else:
            st.warning(f"⚠️ {q['dup_full']} ligne(s) dupliquée(s).")
            with st.expander("Voir les lignes dupliquées"): st.dataframe(df[df.duplicated(keep=False)].head(200), width="stretch")
        if q["miss_rows"]:
            with st.expander("Voir les lignes incomplètes"): st.dataframe(df[df.isnull().any(axis=1)].head(200), width="stretch")
    with t[1]:
        num = [c for c in df.select_dtypes("number").columns if not E.is_excluded(c) and c != C["target"]]
        C["features"] = st.multiselect("Variables explicatives (UDI, Product ID et types de panne exclus)", num, default=[f for f in C["features"] if f in num])
        a, b = st.columns(2)
        C["iqr"] = a.toggle("Détection IQR + bornage (clip)", C["iqr"])
        C["iqr_k"] = a.number_input("Coefficient IQR", .5, 5.0, float(C["iqr_k"]), .25, disabled=not C["iqr"])
        C["scale"] = b.toggle("Standardisation (StandardScaler)", C["scale"])
        b.caption("Bornes IQR et scaler ajustés sur l'entraînement uniquement, puis appliqués à la validation, au test et aux prédictions.")
        if st.button("Appliquer le prétraitement", type="primary", key="apply_prep"):
            if not C["features"]: st.error("Sélectionnez au moins une variable.")
            else: S.applied = E.preprocess_report(df, C)
        r = S.applied
        if r:
            st.success(f"Opérations : {'bornage IQR (×' + str(r['k']) + ')' if r['iqr'] else 'aucun bornage'} · {'standardisation' if r['scale'] else 'sans standardisation'} · lignes conservées : {r['rows']} / {len(df)} (aucune suppression)")
            st.dataframe(pd.DataFrame({"Valeurs aberrantes": r["n_out"], "Traitées": r["n_out"] if r["iqr"] else 0}), width="stretch")
            v = st.selectbox("Distribution avant / après", list(r["before"].columns))
            f = go.Figure()
            f.add_histogram(x=r["before"][v], name="Avant", marker_color=SKY, opacity=.7)
            f.add_histogram(x=r["after"][v], name="Après", marker_color=ORANGE, opacity=.7)
            f.update_layout(barmode="overlay", title=f"{v} : avant / après")
            st.plotly_chart(fig_style(f), width="stretch")
    with t[2]:
        a, b, c = st.columns(3)
        C["tr"] = a.number_input("Entraînement (%)", 1, 98, int(C["tr"]))
        C["va"] = b.number_input("Validation (%)", 1, 98, int(C["va"]))
        C["te"] = c.number_input("Test (%)", 1, 98, int(C["te"]))
        s = C["tr"] + C["va"] + C["te"]
        (st.success if s == 100 else st.error)(f"Somme = {s} %" + ("" if s == 100 else " : elle doit être égale à 100 %."))
        a, b = st.columns(2)
        C["seed"] = a.number_input("Graine aléatoire", 0, 99999, int(C["seed"]))
        C["stratify"] = b.toggle("Séparation stratifiée", C["stratify"])
        D, err = safe_prepare()
        if err: st.warning(err)
        else:
            cn = D["counts"]
            tb = pd.DataFrame({k: cn[k] for k in ("Entraînement (avant)", "Validation", "Test")}).T
            tb.insert(0, "Observations", tb.sum(axis=1)); tb["% panne"] = (tb["Avec panne"] / tb["Observations"] * 100).round(2)
            st.dataframe(tb, width="stretch")
    with t[3]:
        C["balance"] = st.radio("Méthode", ["Aucun", "ROS", "SMOTE"], index=["Aucun", "ROS", "SMOTE"].index(C["balance"]), horizontal=True,
                                format_func=lambda x: {"Aucun": "Aucun", "ROS": "ROS (duplication)", "SMOTE": "SMOTE (synthétique)"}[x])
        a, b = st.columns(2)
        C["minority"] = a.slider("Part cible de la classe « panne » (%)", 5, 50, int(C["minority"]), disabled=C["balance"] == "Aucun")
        C["smote_k"] = b.number_input("Voisins SMOTE", 1, 20, int(C["smote_k"]), disabled=C["balance"] != "SMOTE")
        D, err = safe_prepare()
        if err: st.warning(err)
        else:
            cn = D["counts"]
            d = pd.DataFrame([dict(Jeu=k, Classe=c, Effectif=v) for k in ("Entraînement (avant)", "Entraînement (après)") for c, v in cn[k].items()])
            st.plotly_chart(fig_style(px.bar(d, x="Jeu", y="Effectif", color="Classe", barmode="group", text="Effectif", color_discrete_sequence=[TURQ, ORANGE], title="Effectifs avant / après")), width="stretch")
            st.caption("Validation et test ne sont jamais rééquilibrés.")


# ------------------------------------------------------------------ Model Studio
def widget(name, s, p):
    key, label, kind, default, ex = s
    k, v = f"mp_{name}_{key}", p.get(key, default)
    if kind == "int": r = st.number_input(label, int(ex[0]), int(ex[1]), int(v), 1, key=k)
    elif kind == "float": r = st.number_input(label, float(ex[0]), float(ex[1]), float(v), float(ex[2]), format="%g", key=k)
    elif kind == "sel": r = st.selectbox(label, ex, index=ex.index(v) if v in ex else 0, key=k)
    elif kind == "bool": r = st.toggle(label, bool(v), key=k)
    else: r = st.text_input(label, str(v), key=k)
    p[key] = r


def reset_params(name):
    S.mparams.pop(name, None)
    for k in [k for k in S.keys() if k.startswith(f"mp_{name}_")]: del S[k]


def save_conf():
    json.dump(dict(cfg=C, models=S.mparams), open(os.path.join(HERE, "configs.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    st.toast("Configuration enregistrée (configs.json)", icon="💾")


def page_studio():
    topbar("Model Studio", "Choisissez vos modèles et modifiez leurs hyperparamètres")
    S.sel = st.multiselect("Modèles à entraîner", list(E.SPECS), default=S.sel)
    if not S.sel: st.info("Sélectionnez au moins un modèle."); return
    for t, name in zip(st.tabs(S.sel), S.sel):
        with t:
            p = params_of(name)
            if name in E.REFS: st.caption(E.REFS[name])
            cols = st.columns(2)
            for i, s in enumerate(E.specs_of(name)):
                with cols[i % 2]: widget(name, s, p)
            st.button("↺ Paramètres par défaut", key=f"rs_{name}", on_click=reset_params, args=(name,))
    a, b, c = st.columns(3)
    a.button("💾 Enregistrer la configuration", on_click=save_conf, width="stretch")
    b.button("🚀 Entraîner la sélection", on_click=start_train, type="primary", width="stretch")
    c.button("⚡ Entraîner tous les modèles", on_click=train_all, width="stretch")


# ------------------------------------------------------------------ Entraînement
def live_fig(L):
    f = go.Figure()
    for k, col in (("loss", NAVY), ("val_loss", ORANGE), ("accuracy", TURQ), ("val_accuracy", ELEC)):
        if L.get(k): f.add_scatter(y=L[k], name=k, line=dict(color=col), yaxis="y2" if "acc" in k else "y")
    f.update_layout(yaxis=dict(title="loss"), yaxis2=dict(title="accuracy", overlaying="y", side="right"), xaxis_title="Époque")
    return fig_style(f, 300)


def record(name, res):
    S.cmp[f"{name}|{res['cfg']['balance']}"] = dict(Modèle=name, Rééquilibrage=res["cfg"]["balance"], F1=round(float(res["mt"]["F1"]), 4))


def page_train():
    topbar("Entraînement et suivi", "Chaque lancement réentraîne réellement les modèles avec vos paramètres")
    if need_data(): return
    if not S.sel:
        st.info("Choisissez des modèles dans Model Studio, ou entraînez-les tous d'un clic.")
        a, b = st.columns(2); a.button("Aller au Model Studio", on_click=goto, args=(PAGES[4],), width="stretch")
        b.button("⚡ Entraîner tous les modèles", on_click=train_all, type="primary", width="stretch"); return
    with st.container(border=True):
        st.markdown(f"**Modèles :** {', '.join(S.sel)}  \n**Prétraitement :** IQR {'×' + str(C['iqr_k']) if C['iqr'] else 'non'}, standardisation {'oui' if C['scale'] else 'non'} · **Séparation :** {C['tr']}/{C['va']}/{C['te']} (graine {C['seed']}) · **Rééquilibrage :** {C['balance']}")
    a, b = st.columns(2)
    run = a.button("🚀 Entraîner la sélection", type="primary", width="stretch") or S.pop("autostart", False)
    b.button("⚡ Entraîner tous les modèles", on_click=train_all, width="stretch", help="Random Forest, SVM, KNN, MLP classique, MLP profond, LSTM et CNN 1D")
    if not E.tf_available(): st.caption("TensorFlow n'est pas installé : les trois modèles Deep Learning (MLP profond, LSTM, CNN 1D) seront ignorés.")
    if run:
        S.verdict = None
        D, err = safe_prepare()
        if err: st.error(err); return
        st.button("⏹ Annuler", help="Interrompt l'entraînement en cours")
        gp = st.progress(0.0, "Progression globale")
        for i, name in enumerate(S.sel):
            if name in E.DL and not E.tf_available():
                st.warning(f"{name} ignoré : TensorFlow n'est pas installé (pip install tensorflow)."); gp.progress((i + 1) / len(S.sel)); continue
            with st.status(f"{name} : entraînement en cours…", expanded=True) as stt:
                bar, info, ch, t0, L = st.progress(0.0), st.empty(), st.empty(), time.time(), {}

                def cb(ep, tot, logs):
                    for k, v in logs.items(): L.setdefault(k, []).append(float(v))
                    bar.progress(min(ep / tot, 1.0))
                    info.markdown(f"Époque **{ep}/{tot}** · loss {logs.get('loss', 0):.4f} · val_loss {logs.get('val_loss', 0):.4f} · {time.time() - t0:.1f} s")
                    ch.plotly_chart(live_fig(L), width="stretch")
                try:
                    if name not in E.DL: info.write("Entraînement du modèle classique…")
                    res = E.train(name, params_of(name), D, cb)
                except Exception as e:
                    stt.update(label=f"{name} : échec", state="error"); st.error(f"Configuration incompatible ou erreur d'entraînement : {e}"); continue
                bar.progress(1.0)
                res["saved"] = E.save_model(res, os.path.join(HERE, "models"))
                S.results[name] = res; record(name, res)
                stt.update(label=f"{name} : terminé en {res['time']:.1f} s" + (f" · {len(res['hist']['loss'])} époques" if res["hist"] else ""), state="complete")
            gp.progress((i + 1) / len(S.sel), f"Progression globale : {i + 1}/{len(S.sel)}")
        st.success("Entraînement terminé. Les métriques et graphiques sont recalculés.")
        st.button("Voir la comparaison", on_click=goto, args=(PAGES[6],), type="primary")
    results_block()



GROUP = lambda n: "Deep Learning" if n in E.DL else "Machine Learning"
COLS = ["Accuracy", "F1", "Recall", "Spécificité", "Precision", "AUC", "FP", "FN", "TP", "TN"]
LBL = {"F1": "F1-score", "Recall": "Sensibilité"}


def cm_fig(m, title):
    z = [[m["TN"], m["FP"]], [m["FN"], m["TP"]]]
    f = go.Figure(go.Heatmap(z=z, x=["Sans panne", "Avec panne"], y=["Sans panne", "Avec panne"], text=z, texttemplate="%{text}", textfont=dict(size=22),
                             colorscale=[[0, "#14304A" if DK else "#EAF6FB"], [1, ELEC]], showscale=False, hovertemplate="Réel : %{y}<br>Prédit : %{x}<br>%{z} machines<extra></extra>"))
    f.update_layout(title=title, xaxis_title="Prédit", yaxis_title="Réel", yaxis_autorange="reversed")
    return fig_style(f, 300)


def rank_key(m): return (m["F1"], m["Precision"], m["Recall"])


def summary_df(key):
    rows = [dict(Modèle=n, Famille=GROUP(n), **{LBL.get(c, c): r[key][c] for c in COLS}) for n, r in S.results.items()]
    d = pd.DataFrame(rows).sort_values(["F1-score", "Precision", "Sensibilité"], ascending=False).reset_index(drop=True)
    d.insert(0, "Rang", [("🏆 " if i == 0 else "") + str(i + 1) for i in range(len(d))])
    return d


def results_block():
    if not S.results: return
    st.markdown("### Résultats de tous les modèles entraînés")
    jeu = st.radio("Jeu d'évaluation", ["Validation", "Test"], horizontal=True, key="rb_jeu")
    key = "mv" if jeu == "Validation" else "mt"
    t = st.tabs(["📋 Tableau récapitulatif", "🧮 Matrices de confusion", "🔍 Détails"])
    with t[0]:
        d = summary_df(key)
        st.dataframe(d.style.format({c: "{:.4f}" for c in ["Accuracy", "F1-score", "Sensibilité", "Spécificité", "Precision", "AUC"]}).highlight_max(subset=["F1-score", "Precision", "Sensibilité"], color="#BFE8EE" if not DK else "#1B5A66"),
                     width="stretch", hide_index=True)
        st.caption("Classement : F1-score, puis Precision, puis Sensibilité (comme dans le notebook). FP = fausses alertes, FN = pannes manquées, TP = pannes détectées, TN = machines saines reconnues.")
        long = d.melt(id_vars=["Modèle"], value_vars=["Accuracy", "F1-score", "Sensibilité", "Spécificité", "Precision"], var_name="Métrique", value_name="Score")
        st.plotly_chart(fig_style(px.bar(long, x="Métrique", y="Score", color="Modèle", barmode="group", color_discrete_sequence=SEQ, title=f"Comparaison des modèles · {jeu.lower()}", range_y=[0, 1])), width="stretch")
    with t[1]:
        names = list(S.results)
        for i in range(0, len(names), 3):
            for col, n in zip(st.columns(3), names[i:i + 3]):
                col.plotly_chart(cm_fig(S.results[n][key], f"{n} · {jeu.lower()}"), width="stretch", key=f"rb_cm_{n}_{key}")
    with t[2]:
        for n, r in S.results.items():
            with st.expander(f"{n} · F1 {jeu.lower()} {r[key]['F1']:.4f} · {r['time']:.1f} s"):
                st.json(r["params"]); st.caption(f"Sauvegarde : {r.get('saved') or 'non effectuée'}")
                st.dataframe(pd.DataFrame({"Validation": r["mv"], "Test": r["mt"]}).loc[["Accuracy", "Precision", "Recall", "Spécificité", "F1", "AUC"]].round(4), width="stretch")
                if r["hist"]: st.plotly_chart(live_fig(r["hist"]), width="stretch", key=f"rb_hist_{n}")


# ------------------------------------------------------------------ Performance Arena
def page_arena():
    topbar("Performance Arena", "Évaluation et comparaison des modèles")
    if not S.results:
        st.info("Aucun modèle entraîné pour le moment."); st.button("Aller à l'entraînement", on_click=goto, args=(PAGES[5],), type="primary"); return
    a, b, c = st.columns(3)
    ev = a.radio("Jeu d'évaluation", ["Test", "Validation"], horizontal=True)
    thr = b.slider("Seuil de décision", .05, .95, .5, .05)
    sortm = c.selectbox("Trier par", METRICS + ["Durée (s)"])
    if ev == "Test": a.caption("Le test sert à l'évaluation finale, pas au réglage.")
    names = st.multiselect("Modèles comparés", list(S.results), default=list(S.results))
    if not names: return
    yk, pk = ("yte", "pt") if ev == "Test" else ("yva", "pv")
    M = {n: E.metrics(S.results[n][yk], S.results[n][pk], thr) | {"Durée (s)": S.results[n]["time"]} for n in names}
    T = pd.DataFrame(M).T[METRICS[:5] + ["AUC", "Durée (s)"]].sort_values(sortm, ascending=sortm == "Durée (s)")
    st.dataframe(T.style.format("{:.4f}").highlight_max(subset=METRICS[:5] + ["AUC"], color="#D5E6EE").highlight_min(subset=["Durée (s)"], color="#FCF0E0"), width="stretch")
    st.download_button("⬇️ Télécharger ce tableau (CSV)", T.to_csv().encode("utf-8-sig"), "resultats_scnhi_prediction.csv", "text/csv")
    pm = pd.DataFrame(M).T
    tb = pm.loc[pm["Recall"].idxmax()]
    st.markdown(f'<div class="insight">💡 <b>En mots simples</b> · Pour ne manquer aucune panne, choisissez <b>{pm["Recall"].idxmax()}</b> : il détecte {pm["Recall"].max():.0%} des pannes, avec {int(tb["FP"])} fausses alertes. Pour déranger les équipes le moins possible, préférez <b>{pm["FP"].idxmin()}</b> ({int(pm["FP"].min())} fausses alertes). Meilleur compromis (F1) : <b>{pm["F1"].idxmax()}</b> ({pm["F1"].max():.3f}). Le plus rapide : <b>{pm["Durée (s)"].idxmin()}</b> ({pm["Durée (s)"].min():.1f} s).</div>', unsafe_allow_html=True)
    t = st.tabs(["Métriques", "Matrice de confusion", "ROC / PR", "Probabilités", "Apprentissage DL", "ROS vs SMOTE", "Variables"])
    with t[0]:
        long = T.reset_index().melt("index", METRICS[:5] + ["AUC"], "Métrique", "Score")
        st.plotly_chart(fig_style(px.bar(long, x="Métrique", y="Score", color="index", barmode="group", labels={"index": "Modèle"}), 380), width="stretch")
    with t[1]:
        n = st.selectbox("Modèle", names, key="cm_model"); m = M[n]
        z = [[m["TN"], m["FP"]], [m["FN"], m["TP"]]]; lab = [[f"TN<br>{m['TN']}", f"FP<br>{m['FP']}"], [f"FN<br>{m['FN']}", f"TP<br>{m['TP']}"]]
        f = go.Figure(go.Heatmap(z=z, x=["Prédit : sans panne", "Prédit : panne"], y=["Réel : sans panne", "Réel : panne"], text=lab, texttemplate="%{text}",
                                 colorscale=[[0, "#EAF6FB"], [1, SKY]], showscale=False, textfont=dict(size=20, color=NAVY)))
        f.update_yaxes(autorange="reversed"); f.update_layout(title=f"Matrice de confusion – {n} ({ev}, seuil {thr:.2f})")
        st.plotly_chart(fig_style(f, 380), width="stretch")
    with t[2]:
        f1, f2 = go.Figure(), go.Figure()
        for n in names:
            r = S.results[n]; fp, tp, _ = roc_curve(r[yk], r[pk]); pr, rc, _ = precision_recall_curve(r[yk], r[pk])
            f1.add_scatter(x=fp, y=tp, name=f"{n} (AUC {M[n]['AUC']:.3f})"); f2.add_scatter(x=rc, y=pr, name=n)
        f1.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dot", color="#A8BCCC"), showlegend=False)
        f1.update_layout(title="Courbes ROC", xaxis_title="Taux de faux positifs", yaxis_title="Taux de vrais positifs")
        f2.update_layout(title="Courbes Precision-Recall", xaxis_title="Recall", yaxis_title="Precision")
        a, b = st.columns(2); a.plotly_chart(fig_style(f1, 400), width="stretch"); b.plotly_chart(fig_style(f2, 400), width="stretch")
    with t[3]:
        n = st.selectbox("Modèle", names, key="pr_model"); r = S.results[n]
        st.plotly_chart(fig_style(px.histogram(x=r[pk], color=np.where(r[yk] == 1, "Panne réelle", "Sans panne"), nbins=40, barmode="overlay", opacity=.75, color_discrete_sequence=[TURQ, ORANGE], labels={"x": "Probabilité prédite de panne"}, title=f"Probabilités prédites – {n}")), width="stretch")
    with t[4]:
        dl = [n for n in names if S.results[n]["hist"]]
        if not dl: st.info("Entraînez MLP profond, LSTM ou CNN 1D pour voir les courbes d'apprentissage.")
        for n in dl: st.markdown(f"**{n}**"); st.plotly_chart(live_fig(S.results[n]["hist"]), width="stretch")
    with t[5]:
        h = pd.DataFrame(list(S.cmp.values()))
        h = h[h["Rééquilibrage"].isin(["ROS", "SMOTE"])] if len(h) else h
        if not len(h) or h["Rééquilibrage"].nunique() < 2: st.info("Entraînez un même modèle avec ROS puis avec SMOTE (page Prétraitement) pour comparer.")
        if len(h): st.plotly_chart(fig_style(px.bar(h, x="Modèle", y="F1", color="Rééquilibrage", barmode="group", text="F1", color_discrete_sequence=[ELEC, ORANGE], title="F1 test : dernière exécution par méthode")), width="stretch")
    with t[6]:
        v = st.selectbox("Variable", C["features"]); tg = C["target"]
        st.plotly_chart(fig_style(px.histogram(S.df, x=v, color=S.df[tg].astype(str), barmode="overlay", opacity=.75, nbins=40, color_discrete_sequence=[TURQ, ORANGE], title=f"Distribution de {v} selon la cible")), width="stretch")


# ------------------------------------------------------------------ Prédiction des pannes
RES = {(1, 1): "Panne détectée (VP)", (1, 0): "Fausse alerte (FP)", (0, 1): "Panne manquée (FN)", (0, 0): "Sans panne confirmé (VN)"}


def best_of(names):
    return max(names, key=lambda n: rank_key(S.results[n]["mv"]))  # sélection sur la validation, comme dans le notebook


def classify(name, jeu, thr):
    res = S.results[name]; X, y = res["raw"][jeu]
    p = E.predict_proba(res, X); pred = (p >= thr).astype(int)
    out = X.copy()
    for c in ("Product ID", "UDI"):
        if S.df is not None and c in S.df: out.insert(0, c, S.df.loc[X.index, c].values)
    out["Probabilité de panne"] = p
    out["Prédiction"] = np.where(pred == 1, "Panne", "Sans panne")
    out["Réel"] = np.where(np.asarray(y) == 1, "Panne", "Sans panne")
    out["Résultat"] = [RES[(a, b)] for a, b in zip(pred, np.asarray(y))]
    out.index.name = "Ligne"
    return out, E.metrics(np.asarray(y), p, thr)


def show_tables(out, name, jeu):
    pan, sans = out[out["Prédiction"] == "Panne"], out[out["Prédiction"] == "Sans panne"]
    err = out[out["Résultat"].isin([RES[(1, 0)], RES[(0, 1)]])]
    cfg = {"Probabilité de panne": st.column_config.ProgressColumn("Probabilité de panne", min_value=0.0, max_value=1.0, format="%.2f")}
    t = st.tabs([f"🔴 Machines en panne ({len(pan)})", f"🟢 Machines sans panne ({len(sans)})", f"⚠️ Erreurs ({len(err)})"])
    for tab, d, sub in zip(t, (pan, sans, err), ("Machines que le modèle classe en panne, de la plus risquée à la moins risquée.",
                                                    "Machines que le modèle classe sans panne, les plus risquées en premier.",
                                                    "Pannes manquées (FN) et fausses alertes (FP).")):
        with tab:
            st.caption(sub)
            if len(d): st.dataframe(d.sort_values("Probabilité de panne", ascending=False), width="stretch", column_config=cfg, height=min(560, 60 + 35 * len(d)))
            else: st.info("Aucune machine dans cette catégorie.")
    st.download_button("⬇️ Télécharger toutes les prédictions (CSV)", out.to_csv().encode("utf-8-sig"), f"predictions_{name.replace(' ', '_')}_{jeu.replace(' ', '_')}.csv", "text/csv")


def show_model(name, jeu, thr):
    out, m = classify(name, jeu, thr)
    c = st.columns(4)
    c[0].markdown(kpi("🎯", m["TP"], "Pannes détectées (VP)", "ok"), unsafe_allow_html=True)
    c[1].markdown(kpi("🕳️", m["FN"], "Pannes manquées (FN)", "warn"), unsafe_allow_html=True)
    c[2].markdown(kpi("🔔", m["FP"], "Fausses alertes (FP)", "plain"), unsafe_allow_html=True)
    c[3].markdown(kpi("✅", m["TN"], "Sans panne confirmé (VN)", "ok"), unsafe_allow_html=True)
    a, b = st.columns([1, 1])
    a.plotly_chart(cm_fig(m, f"Matrice de confusion · {name} · {jeu.lower()}"), width="stretch")
    b.markdown("**Métriques**")
    b.dataframe(pd.DataFrame({"Valeur": {LBL.get(k, k): m[k] for k in ["Accuracy", "F1", "Recall", "Spécificité", "Precision", "AUC", "MCC"]}}).round(4), width="stretch")
    show_tables(out, name, jeu)
    return m


def page_pred():
    topbar("Prédiction des pannes", "Classification du jeu de données par un modèle ML ou DL, avec la liste des machines")
    if not S.results:
        st.info("Entraînez d'abord un ou plusieurs modèles : cette page classe ensuite chaque machine en panne ou sans panne.")
        a, b = st.columns(2); a.button("Aller à l'entraînement", on_click=goto, args=(PAGES[5],), width="stretch")
        b.button("⚡ Entraîner tous les modèles", on_click=train_all, type="primary", width="stretch"); return
    vue = st.radio("Vue", ["Un modèle", "Meilleur ML contre meilleur DL"], horizontal=True)
    a, b, c = st.columns([1, 1, 2])
    jeu = a.selectbox("Jeu à classer", ["Test", "Validation", "Jeu complet"], help="Le jeu complet contient aussi les machines vues à l'entraînement : les résultats y sont trop optimistes.")
    thr = b.slider("Seuil de décision", 0.05, 0.95, 0.5, 0.01)
    if jeu == "Jeu complet": st.warning("Le jeu complet inclut les données d'entraînement : à utiliser pour lister les machines, pas pour juger le modèle.")
    if vue == "Un modèle":
        name = c.selectbox("Modèle", list(S.results), format_func=lambda n: f"{n} ({GROUP(n)})")
        show_model(name, jeu, thr)
        return
    ml = [n for n in S.results if n not in E.DL]; dl = [n for n in S.results if n in E.DL]
    if not ml or not dl:
        st.info("Cette vue compare un modèle Machine Learning et un modèle Deep Learning : entraînez-en au moins un de chaque famille (⚡ Entraîner tous les modèles)."
                + ("" if E.tf_available() else " TensorFlow n'est pas installé ici : installez-le pour le Deep Learning."))
        return
    bm, bd = best_of(ml), best_of(dl)
    c.caption(f"Meilleurs modèles choisis sur la validation : **{bm}** (ML) et **{bd}** (DL).")
    (om, mm), (od, md) = classify(bm, jeu, thr), classify(bd, jeu, thr)
    cmpd = pd.DataFrame({f"ML · {bm}": mm, f"DL · {bd}": md}).loc[["Accuracy", "F1", "Recall", "Spécificité", "Precision", "FP", "FN", "TP", "TN"]]
    cmpd.index = [LBL.get(i, i) for i in cmpd.index]
    st.dataframe(cmpd.round(4), width="stretch")
    x, y = st.columns(2)
    x.plotly_chart(cm_fig(mm, f"ML · {bm}"), width="stretch"); y.plotly_chart(cm_fig(md, f"DL · {bd}"), width="stretch")
    glob = bm if rank_key(mm) >= rank_key(md) else bd
    st.success(f"Meilleur modèle global sur ce jeu : **{glob}** ({GROUP(glob)}). Ses listes de machines sont ci-dessous.")
    show_tables(om if glob == bm else od, glob, jeu)


# ------------------------------------------------------------------ Live Prediction
def page_live():
    topbar("Live Prediction", "Testez une nouvelle machine avec un modèle entraîné")
    if not S.results:
        st.info("Entraînez d'abord un modèle."); st.button("Aller à l'entraînement", on_click=goto, args=(PAGES[5],), type="primary"); return
    a, b = st.columns([2, 1])
    name = a.selectbox("Modèle entraîné", list(S.results))
    thr = b.slider("Seuil de décision", .05, .95, .5, .05)
    res = S.results[name]; pr = res["prep"]; mean = pr["means"]
    cols = st.columns(len(pr["features"]))
    row = {f: col.number_input(f, value=float(round(mean[f], 2)), key=f"lv_{name}_{f}") for f, col in zip(pr["features"], cols)}
    if st.button("▶ Prédire la défaillance", type="primary"):
        S.last_pred = (name, thr, row)
        p0 = float(E.predict_proba(res, pd.DataFrame([row]))[0])
        S.verdict = dict(name=name, p=p0, panne=p0 >= thr, thr=thr)
        st.rerun()
    if S.get("last_pred") and S.last_pred[0] == name:
        _, thr0, r0 = S.last_pred
        X = pd.DataFrame([r0]); p = float(E.predict_proba(res, X)[0]); panne = p >= thr
        c1, c2 = st.columns([1, 1])
        c1.markdown(f'<div class="res {"bad" if panne else "good"}"><span class="big">{"⚠️" if panne else "✅"}</span><div><b style="font-size:1.4rem">{"Avec panne" if panne else "Sans panne"}</b><br>Probabilité estimée : <b>{p:.2%}</b> · Modèle : {name} · Seuil : {thr0:.2f}<br>Risque : <b>{"Élevé" if panne else "Modéré" if p >= thr0 / 2 else "Faible"}</b></div></div>', unsafe_allow_html=True)
        st.caption("La probabilité est une estimation du modèle, pas une certitude de panne. Le seuil appliqué est celui choisi au moment du clic.")
        g = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": " %"}, gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=ORANGE if panne else TURQ),
                      steps=[dict(range=[0, thr0 * 100], color="#E4F4F4"), dict(range=[thr0 * 100, 100], color="#FCF0E0")], threshold=dict(line=dict(color=NAVY, width=3), value=thr0 * 100))))
        c2.plotly_chart(fig_style(g, 230), width="stretch")
        contrib = {}
        for f in pr["features"]:
            X2 = X.copy(); X2[f] = mean[f]; contrib[f] = p - float(E.predict_proba(res, X2)[0])
        d = pd.Series(contrib).sort_values()
        st.plotly_chart(fig_style(px.bar(x=d.values, y=d.index, orientation="h", color=d.values > 0, color_discrete_sequence=[TURQ, ORANGE], labels={"x": "Effet sur la probabilité de panne", "y": ""},
                                         title="Variables influentes (explication locale : variable remplacée par sa moyenne d'entraînement)"), 300).update_layout(showlegend=False), width="stretch")


S["seen_" + P] = True
{"Accueil": page_home, "Importation": page_import, "Exploration": page_explore, "Prétraitement": page_prep, "Model Studio": page_studio,
 "Entraînement": page_train, "Performance Arena": page_arena, "Prédiction des pannes": page_pred, "Live Prediction": page_live}[P]()
