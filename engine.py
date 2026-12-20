"""PREDICT AI - moteur de calcul (chargement, prétraitement, séparation, rééquilibrage, modèles, métriques)."""
import io, os, json, time, zipfile, urllib.request
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, matthews_corrcoef, confusion_matrix)
from imblearn.over_sampling import RandomOverSampler, SMOTE

EXCLUDED = {"UDI", "PRODUCT ID", "TWF", "HDF", "PWF", "OSF", "RNF"}
URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
DL = ["MLP profond", "LSTM", "CNN 1D"]
ACT = ["relu", "tanh", "sigmoid", "elu"]
SEED = ("seed", "Graine aléatoire", "int", 42, (0, 99999))
LR = ("lr", "Learning rate", "float", 0.001, (0.00001, 0.1, 0.0005))
DRP = ("dropout", "Dropout", "float", 0.2, (0.0, 0.9, 0.05))
# (clé, libellé, type, défaut, bornes | options)
SPECS = {
    "Random Forest": [("n_estimators", "Nombre d'arbres", "int", 200, (10, 1000)),
                      ("max_depth", "Profondeur max (0 = illimitée)", "int", 0, (0, 60)),
                      ("min_samples_split", "Min. échantillons pour division", "int", 2, (2, 100)),
                      ("min_samples_leaf", "Min. échantillons par feuille", "int", 1, (1, 100)),
                      ("criterion", "Critère", "sel", "gini", ["gini", "entropy", "log_loss"]), SEED],
    "SVM": [("kernel", "Noyau", "sel", "rbf", ["rbf", "linear", "poly", "sigmoid"]),
            ("C", "C", "float", 1.0, (0.01, 1000.0, 0.5)),
            ("gamma", "Gamma", "sel", "scale", ["scale", "auto"]),
            ("shape", "Stratégie de décision", "sel", "ovr", ["ovr", "ovo"]), SEED],
    "KNN": [("k", "Nombre de voisins", "int", 5, (1, 100)),
            ("metric", "Distance", "sel", "euclidean", ["euclidean", "manhattan", "chebyshev", "minkowski"]),
            ("weights", "Pondération", "sel", "uniform", ["uniform", "distance"])],
    "MLP classique": [("layers", "Couches cachées", "int", 1, (1, 6)), ("neurons", "Neurones par couche", "int", 100, (2, 512)),
                      ("activation", "Activation", "sel", "relu", ["relu", "tanh", "logistic", "identity"]), LR,
                      ("solver", "Optimiseur", "sel", "adam", ["adam", "sgd", "lbfgs"]),
                      ("epochs", "Itérations max", "int", 500, (10, 1000)),
                      ("early", "Early Stopping", "bool", True, None), SEED],
    "MLP profond": [("neurons", "Neurones par couche (ex. 64,32)", "text", "64,32", None),
                    ("activation", "Activation", "sel", "relu", ACT), DRP, LR],
    "LSTM": [("units", "Unités LSTM", "int", 32, (4, 256)), DRP, ("dense", "Neurones Dense", "int", 16, (2, 256)),
             ("activation", "Activation Dense", "sel", "relu", ACT), LR],
    "CNN 1D": [("f1", "Filtres convolution 1", "int", 32, (4, 256)), ("f2", "Filtres convolution 2", "int", 64, (4, 256)),
               ("kernel", "Taille du noyau", "int", 2, (1, 5)), ("pool", "Pooling", "sel", "max", ["max", "average"]),
               ("dense", "Neurones Dense", "int", 32, (2, 256)), DRP, LR],
}
COMMON_DL = [("epochs", "Époques", "int", 100, (1, 500)), ("batch", "Batch size", "int", 64, (8, 2048)),
             ("early", "Early Stopping", "bool", True, None), ("patience", "Patience", "int", 10, (1, 100)),
             ("restore", "Restaurer les meilleurs poids", "bool", True, None), SEED]
REFS = {"MLP profond": "Référence du projet : 64 et 32 neurones, ReLU, dropout 0,2, sortie sigmoïde.",
        "LSTM": "Référence : 32 unités, dropout 0,2, Dense 16 ReLU, sortie sigmoïde.",
        "CNN 1D": "Référence : conv. 32 filtres, MaxPooling, conv. 64 filtres, GlobalMaxPooling, Dense 32, dropout 0,2."}


def specs_of(name):
    return SPECS[name] + (COMMON_DL if name in DL else [])


def defaults_of(name):
    return {s[0]: s[3] for s in specs_of(name)}


# ---------------------------------------------------------------- données
def load_ai4i(folder="."):
    for p in (os.path.join(folder, "ai4i2020.csv"), os.path.join(folder, "data", "ai4i2020.csv")):
        if os.path.exists(p):
            return pd.read_csv(p)
    with urllib.request.urlopen(URL, timeout=30) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    return pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(".csv"))))


def detect_columns(df):
    cols = {h: next((c for c in df.columns if h in str(c).lower()), None) for h in ("air", "process", "rotational", "torque", "tool")}
    tgt = next((c for c in df.columns if str(c).lower().replace("_", " ").strip() == "machine failure"), None)
    return cols, tgt


def is_excluded(c):
    return str(c).upper() in EXCLUDED


def outlier_bounds(X, k):
    q1, q3 = X.quantile(.25), X.quantile(.75)
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


MISSING = ["Supprimer les lignes", "Imputer par la médiane", "Imputer par la moyenne"]


def tf_available():
    import importlib.util
    return importlib.util.find_spec("tensorflow") is not None


def quality_report(df, features, target):
    """Valeurs manquantes et doublons (cellules 5, 6 et 9 du notebook)."""
    cols = [c for c in list(features) + [target] if c in df]
    miss = df.isnull().sum()
    return dict(rows=len(df), cols=df.shape[1], missing=miss, miss_total=int(miss.sum()), miss_rows=int(df.isnull().any(axis=1).sum()),
                dup_full=int(df.duplicated().sum()), dup_meas=int(df.duplicated(subset=cols).sum()) if cols else 0, dtypes=df.dtypes.astype(str))


def clean(df, cfg):
    """Doublons puis valeurs manquantes, avant toute séparation."""
    f, t = cfg["features"], cfg["target"]
    d0 = df.drop_duplicates() if cfg.get("dedup", True) else df
    d = d0[f + [t]]
    n1 = len(d)
    d = d.dropna(subset=[t])
    if cfg.get("missing", MISSING[0]) == MISSING[0]:
        d = d.dropna()
    return d, dict(dup_removed=len(df) - len(d0), missing_removed=n1 - len(d))


def preprocess_report(df, cfg):
    X = df[cfg["features"]].astype(float)
    lo, hi = outlier_bounds(X, cfg["iqr_k"])
    n_out = ((X < lo) | (X > hi)).sum()
    Xc = X.clip(lo, hi, axis=1) if cfg["iqr"] else X
    return dict(rows=len(df), n_out=n_out, before=X, after=Xc, scale=cfg["scale"], iqr=cfg["iqr"], k=cfg["iqr_k"])


# ---------------------------------------------------------------- pipeline
def balance(X, y, cfg):
    m = cfg["balance"]
    p = cfg["minority"] / 100
    if m == "Aucun" or np.mean(y) >= p:
        return X, y
    strat = p / (1 - p)
    s = RandomOverSampler(sampling_strategy=strat, random_state=cfg["seed"]) if m == "ROS" else \
        SMOTE(sampling_strategy=strat, k_neighbors=cfg["smote_k"], random_state=cfg["seed"])
    return s.fit_resample(X, y)


def prepare(df, cfg):
    f, t = cfg["features"], cfg["target"]
    d, info = clean(df, cfg)
    X, y = d[f].astype(float), d[t].astype(int)
    seed, tr, va, te = cfg["seed"], cfg["tr"], cfg["va"], cfg["te"]
    s1 = y if cfg["stratify"] else None
    Xtr, Xt, ytr, yt = train_test_split(X, y, test_size=(va + te) / 100, random_state=seed, stratify=s1)
    s2 = yt if cfg["stratify"] else None
    Xva, Xte, yva, yte = train_test_split(Xt, yt, test_size=te / (va + te), random_state=seed, stratify=s2)
    fill = None
    if cfg.get("missing", MISSING[0]) != MISSING[0]:  # imputation : statistiques de l'entraînement uniquement
        fill = Xtr.median() if "médiane" in cfg["missing"] else Xtr.mean()
        Xtr, Xva, Xte = [x.fillna(fill) for x in (Xtr, Xva, Xte)]
    raw = {"Validation": (Xva.copy(), yva.copy()), "Test": (Xte.copy(), yte.copy()),
           "Jeu complet": (X.fillna(fill) if fill is not None else X, y)}
    bounds = None
    if cfg["iqr"]:  # bornes calculées sur l'entraînement uniquement
        bounds = outlier_bounds(Xtr, cfg["iqr_k"])
        Xtr, Xva, Xte = [x.clip(bounds[0], bounds[1], axis=1) for x in (Xtr, Xva, Xte)]
    scaler = StandardScaler().fit(Xtr) if cfg["scale"] else None  # ajusté sur l'entraînement uniquement
    tf = (lambda x: scaler.transform(x)) if scaler is not None else (lambda x: x.values)
    A, B, C = tf(Xtr), tf(Xva), tf(Xte)
    Xb, yb = balance(A, ytr.values, cfg)  # rééquilibrage de l'entraînement uniquement
    cnt = lambda a: {"Sans panne": int((np.asarray(a) == 0).sum()), "Avec panne": int((np.asarray(a) == 1).sum())}
    return dict(Xtr=Xb, ytr=yb, Xva=B, yva=yva.values, Xte=C, yte=yte.values, features=f, bounds=bounds, scaler=scaler, fill=fill, raw=raw, info=info,
                means=Xtr.mean(), cfg=dict(cfg), dropped=len(df) - len(d),
                counts={"Entraînement (avant)": cnt(ytr), "Entraînement (après)": cnt(yb), "Validation": cnt(yva), "Test": cnt(yte)})


# ---------------------------------------------------------------- modèles
def parse_layers(s):
    v = tuple(int(x) for x in str(s).replace(";", ",").split(",") if x.strip())
    if not v or min(v) < 1:
        raise ValueError("Neurones invalides : utilisez des entiers séparés par des virgules (ex. 64,32).")
    return v


def build_sk(name, p):
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"] or None,
                                      min_samples_split=p["min_samples_split"], min_samples_leaf=p["min_samples_leaf"],
                                      criterion=p["criterion"], random_state=p["seed"], n_jobs=-1)
    if name == "SVM":
        return SVC(kernel=p["kernel"], C=p["C"], gamma=p["gamma"], decision_function_shape=p["shape"], probability=True, random_state=p["seed"])
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=p["k"], metric=p["metric"], weights=p["weights"], n_jobs=-1)
    return MLPClassifier(hidden_layer_sizes=(p["neurons"],) * p["layers"], activation=p["activation"], solver=p["solver"],
                         learning_rate_init=p["lr"], max_iter=p["epochs"], early_stopping=p["early"], random_state=p["seed"])


def build_dl(name, p, n):
    from tensorflow import keras
    L = keras.layers
    keras.utils.set_random_seed(int(p["seed"]))
    m = keras.Sequential()
    if name == "MLP profond":
        m.add(keras.Input((n,)))
        for u in parse_layers(p["neurons"]):
            m.add(L.Dense(u, activation=p["activation"]))
            m.add(L.Dropout(p["dropout"]))
    elif name == "LSTM":
        m.add(keras.Input((n, 1)))
        m.add(L.LSTM(p["units"]))
        m.add(L.Dropout(p["dropout"]))
        m.add(L.Dense(p["dense"], activation=p["activation"]))
    else:
        m.add(keras.Input((n, 1)))
        m.add(L.Conv1D(p["f1"], p["kernel"], activation="relu", padding="same"))
        m.add(L.MaxPooling1D(2, padding="same") if p["pool"] == "max" else L.AveragePooling1D(2, padding="same"))
        m.add(L.Conv1D(p["f2"], p["kernel"], activation="relu", padding="same"))
        m.add(L.GlobalMaxPooling1D())
        m.add(L.Dense(p["dense"], activation="relu"))
        m.add(L.Dropout(p["dropout"]))
    m.add(L.Dense(1, activation="sigmoid"))
    m.compile(keras.optimizers.Adam(p["lr"]), "binary_crossentropy", metrics=["accuracy"])
    return m


def _shape(name, A):
    return A if name in ("MLP profond",) else A.reshape(len(A), -1, 1)


def _proba(res, A):
    if res["kind"] == "dl":
        return res["model"].predict(_shape(res["name"], A), verbose=0).ravel()
    return res["model"].predict_proba(A)[:, 1]


def train(name, p, D, on_epoch=None):
    t0, hist = time.time(), None
    if name in DL:
        from tensorflow import keras
        m = build_dl(name, p, D["Xtr"].shape[1])
        cbs = []
        if p["early"]:
            cbs.append(keras.callbacks.EarlyStopping(monitor="val_loss", patience=p["patience"], restore_best_weights=p["restore"]))

        class CB(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                if on_epoch:
                    on_epoch(epoch + 1, p["epochs"], logs or {})
        cbs.append(CB())
        h = m.fit(_shape(name, D["Xtr"]), D["ytr"], validation_data=(_shape(name, D["Xva"]), D["yva"]),
                  epochs=p["epochs"], batch_size=p["batch"], callbacks=cbs, verbose=0)
        hist = {k: [float(v) for v in vs] for k, vs in h.history.items()}
        kind = "dl"
    else:
        m = build_sk(name, p).fit(D["Xtr"], D["ytr"])
        kind = "sk"
    res = dict(name=name, kind=kind, model=m, params=dict(p), hist=hist, cfg=D["cfg"],
               prep=dict(features=D["features"], bounds=D["bounds"], scaler=D["scaler"], means=D["means"], fill=D["fill"]), raw=D["raw"],
               yva=D["yva"], yte=D["yte"])
    res["pv"], res["pt"] = _proba(res, D["Xva"]), _proba(res, D["Xte"])
    res["time"] = time.time() - t0
    res["mv"], res["mt"] = metrics(res["yva"], res["pv"]), metrics(res["yte"], res["pt"])
    return res


def predict_proba(res, row):
    pr = res["prep"]
    X = row[pr["features"]].astype(float)
    X = X.fillna(pr["fill"] if pr.get("fill") is not None else pr["means"])  # sécurité : jamais de NaN en entrée du modèle
    if pr["bounds"] is not None:
        X = X.clip(pr["bounds"][0], pr["bounds"][1], axis=1)
    A = pr["scaler"].transform(X) if pr["scaler"] is not None else X.values
    return _proba(res, A)


def metrics(y, p, thr=0.5):
    yp = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    try:
        auc, ap = roc_auc_score(y, p), average_precision_score(y, p)
    except ValueError:
        auc = ap = float("nan")
    return dict(Accuracy=accuracy_score(y, yp), Precision=precision_score(y, yp, zero_division=0),
                Recall=recall_score(y, yp, zero_division=0), Spécificité=tn / (tn + fp) if tn + fp else 0.0,
                F1=f1_score(y, yp, zero_division=0), AUC=auc, AP=ap, MCC=matthews_corrcoef(y, yp),
                TP=int(tp), TN=int(tn), FP=int(fp), FN=int(fn))


def save_model(res, folder):
    try:
        os.makedirs(folder, exist_ok=True)
        slug = res["name"].replace(" ", "_").lower()
        meta = dict(prep=res["prep"], params=res["params"], cfg=res["cfg"])
        if res["kind"] == "dl":
            res["model"].save(os.path.join(folder, slug + ".keras"))
            joblib.dump(meta, os.path.join(folder, slug + "_prep.joblib"))
        else:
            joblib.dump(dict(model=res["model"], **meta), os.path.join(folder, slug + ".joblib"))
        return os.path.join(folder, slug)
    except Exception:
        return None


def load_history(path):
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return []


def save_history(rows, path):
    json.dump(rows, open(path, "w", encoding="utf-8"), ensure_ascii=False, default=float)
