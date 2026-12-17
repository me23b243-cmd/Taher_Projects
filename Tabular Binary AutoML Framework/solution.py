"""DA5401 course project: reusable end-to-end framework for binary tabular classification (solution.py).

Pipeline (everything is decided from the data + `metadata`; nothing is dataset specific)
---------------------------------------------------------------------------------------
 1. PROFILE      _Schema inspects the raw features: drops constant / all-missing / identifier-like columns,
                 separates numeric from categorical columns (numbers stored as text are recovered), and learns
                 medians, clipping bounds, skew flags and category levels.  It renders the data in four views:
                     "nan"      - raw numerics with NaN kept, ordinal-coded categoricals  (XGBoost / LightGBM / HGB)
                     "filled"   - median imputation + missing indicators, ordinal categoricals (bagged trees)
                     "linear"   - log-transform of skewed columns, clipping, standardising, one-hot  (logistic reg.)
                     "catboost" - DataFrame: numerics with NaN kept + RAW string categoricals passed through
                                  `cat_features`, so CatBoost uses its own ordered target statistics
                 Unseen categories / missing values at prediction time are handled in every view.
 2. OBJECTIVE    One scorer (lower = better) follows metadata["objective"] and is used for every CV decision
                 (for decision_cost the smooth log loss drives selection; cost is optimised by threshold):
                     roc_auc       -> -AUC
                     log_loss      -> log loss
                     decision_cost -> normalised cost at the Bayes threshold c_FP/(c_FP+c_FN)
                                      (+ small log-loss term to settle near-ties)
 3. SCREEN       Heuristic: one untuned baseline per family - linear (logistic regression), bagging (random
                 forest) and boosting (XGBoost; LightGBM / HistGradientBoosting if unavailable) - is
                 cross-validated (4 or 5 stratified folds depending on data size).  The two best families advance.
 4. TUNE         Seeded random search (trial 0 = the default configuration) over each model's search space.
                 Number of trials per model: XGBoost 5, LightGBM 4, CatBoost 4, logistic regression 2,
                 random forest 3 (capped by `max_trials`; `time_per_model` is only a safety cut-off between trials).
                 The NUMBER OF TREES is not tuned: boosters train with early stopping on a held-out slice of each
                 training fold (AUC for roc_auc, log loss otherwise); the final refit uses the mean best round
                 count of the folds (+10%).
                 Savings: (a) the screening result of a family is reused as trial 0 (no recomputation);
                 (b) trials are pruned after 2 folds if clearly worse than the best trial on the same folds;
                 (c) CatBoost is tuned last and, when the data has no categoricals, only continues past its
                 default trial if that trial is competitive with the best tuned booster; (d) fewer refit seeds on
                 large data.
 5. ENSEMBLE     Greedy forward selection (with replacement) over the OOF predictions of all tuned models.
 6. CALIBRATE    For probability-sensitive objectives, none / Platt / isotonic is chosen by cross-validated
                 log loss on the OOF ensemble predictions.
 7. THRESHOLD    decision_cost only: smoothed + bootstrapped cost curve on calibrated OOF probabilities, compared
                 with the Bayes threshold; the empirical one is used only if it clearly wins.
 8. REFIT        The selected configurations are refit on all development data; predict_proba works on raw rows.

Allowed libraries only: numpy / pandas / scikit-learn, plus XGBoost, LightGBM, CatBoost when importable.
No network, no stored predictions, no dataset fingerprints.
"""
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

try:  # optional libraries; every one of them is guarded
    import xgboost as _xgb
except Exception:  # pragma: no cover
    _xgb = None
try:
    import lightgbm as _lgb
except Exception:  # pragma: no cover
    _lgb = None
try:
    import catboost as _cb
except Exception:  # pragma: no cover
    _cb = None

warnings.filterwarnings("ignore")

SEED = 42
EPS = 1e-6
MISSING = "__missing__"
MAX_TREES = 2000        # cap for early-stopped boosters
ES_ROUNDS = 50          # early-stopping patience
ES_FRACTION = 0.15      # share of each training fold held out to decide the number of trees
FALLBACK_TREES = 300    # used only if early stopping itself fails
N_TRIALS = dict(xgb= 3, lgbm= 4, cat= 3, linear=2, bagging=2)   # random-search trials per model (see TUNE above)
PRUNE_FOLD = 1          # prune check happens after this fold index (i.e. after 2 folds)
PRUNE_REL = 0.03        # a trial is pruned if its running score is worse than the best's by > 3% (relative) ...
PRUNE_ABS = 0.002       # ... and by more than this absolute amount
GATE_REL = 0.01         # CatBoost (no categoricals) continues tuning only if within 1% of the best tuned booster
LARGE_N = 20000         # "large" dataset: fewer refit seeds


class _Pruned(Exception):
    """Raised by the CV report hook to abandon a clearly hopeless trial."""


# =====================================================================================================
# 1. Data profiling and preprocessing
# =====================================================================================================
def _to_numeric(s):
    """Any column -> float Series (datetime -> days, text -> NaN when not parseable, inf -> NaN)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        out = (s - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)
    elif pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        out = s.astype(float)
    else:
        out = pd.to_numeric(s, errors="coerce")
    out = out.astype(float)
    return out.replace([np.inf, -np.inf], np.nan)


def _to_text(s):
    return s.astype(object).where(s.notna(), MISSING).astype(str)


def _rows(M, idx):
    """Row selection that works for both numpy matrices and the DataFrame used by the CatBoost view."""
    return M.iloc[idx] if hasattr(M, "iloc") else M[idx]


class _Schema:
    """Learns the structure of the raw features once; renders them as a numeric matrix in several views."""

    HIGH_CARD = 20          # categoricals with more levels also get a frequency column / no native categorical
    MAX_NATIVE_CAT = 30     # at most this many levels -> treated as a native categorical by HistGradientBoosting

    def fit(self, X):
        n = len(X)
        self.columns_ = list(X.columns)
        self.num_, self.cat_, self.dropped_ = [], [], {}
        self.stats_, self.levels_ = {}, {}
        for c in self.columns_:
            s = X[c]
            nn = s.notna().sum()
            if nn == 0:
                self.dropped_[c] = "all missing"
                continue
            numeric = pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s) \
                or pd.api.types.is_datetime64_any_dtype(s)
            if not numeric:  # numbers stored as text?
                conv = pd.to_numeric(s, errors="coerce")
                numeric = conv.notna().sum() >= 0.95 * nn
            if numeric:
                v = _to_numeric(s)
                if v.nunique(dropna=True) <= 1:
                    self.dropped_[c] = "constant"
                    continue
                self.num_.append(c)
                self.stats_[c] = self._numeric_stats(v)
            else:
                t = _to_text(s)
                vc = t.value_counts()
                if len(vc) <= 1:
                    self.dropped_[c] = "constant"
                    continue
                if n >= 50 and len(vc) > 0.9 * n:
                    self.dropped_[c] = "identifier-like"
                    continue
                keep = [l for l, k in vc.items() if k >= max(5, 0.005 * n)][:25]
                self.cat_.append(c)
                self.levels_[c] = {
                    "all": list(vc.index),                       # frequency ordered -> ordinal codes
                    "onehot": keep,                              # frequent levels only -> one-hot
                    "freq": (vc / n).to_dict(),
                }
        return self

    @staticmethod
    def _numeric_stats(v):
        f = v.dropna()
        st = {"median": float(f.median()), "missing_rate": float(v.isna().mean())}
        lo, hi = f.quantile(0.005), f.quantile(0.995)
        skew = float(f.skew()) if len(f) > 2 else 0.0
        mode = None
        if f.nunique() > 10:
            if f.min() >= 0 and skew > 1.5:
                mode = "log1p"
            elif abs(skew) > 3:
                mode = "slog"
        st["log"] = mode
        g = _SchemaTransform.apply_log(f.clip(lo, hi), mode)
        st["lo"], st["hi"] = float(lo), float(hi)
        st["mean"], st["std"] = float(g.mean()), float(g.std() or 1.0)
        st["indicator"] = st["missing_rate"] >= 0.005
        return st

    # ---------------------------------------------------------------- views
    def transform(self, X, mode):
        return _SchemaTransform.run(self, X, mode)

    def cat_mask(self, mode):
        """Categorical-column information for a view.
        "nan"      -> boolean mask of native-categorical columns (for HistGradientBoosting)
        "catboost" -> list of categorical column positions (for CatBoost `cat_features`)
        others     -> None"""
        if mode == "catboost":
            idx = list(range(len(self.num_), len(self.num_) + len(self.cat_)))
            return idx or None
        if mode != "nan":
            return None
        mask = [False] * len(self.num_)
        for c in self.cat_:
            mask.append(len(self.levels_[c]["all"]) <= self.MAX_NATIVE_CAT)
            if len(self.levels_[c]["all"]) > self.HIGH_CARD:
                mask.append(False)                               # extra frequency column
        return np.array(mask) if any(mask) else None


class _SchemaTransform:
    @staticmethod
    def apply_log(v, mode):
        if mode == "log1p":
            return np.log1p(v.clip(lower=0))
        if mode == "slog":
            return np.sign(v) * np.log1p(np.abs(v))
        return v

    @staticmethod
    def run(sch, X, mode):
        X = X.reindex(columns=sch.columns_)                      # robust to column order / missing / extra
        if mode == "catboost":
            # numerics first (NaN kept), then raw string categoricals -> matches cat_mask("catboost") positions
            cols = [_to_numeric(X[c]).values for c in sch.num_] + [_to_text(X[c]).values for c in sch.cat_]
            if not cols:
                return pd.DataFrame({"_const": np.zeros(len(X))})
            return pd.DataFrame({f"f{i}": v for i, v in enumerate(cols)})
        parts = []
        for c in sch.num_:
            st = sch.stats_[c]
            v = _to_numeric(X[c])
            if mode == "nan":
                parts.append(v.values)
            elif mode == "filled":
                parts.append(v.fillna(st["median"]).values)
                if st["indicator"]:
                    parts.append(v.isna().astype(float).values)
            else:  # linear
                w = v.fillna(st["median"]).clip(st["lo"], st["hi"])
                w = (_SchemaTransform.apply_log(w, st["log"]) - st["mean"]) / st["std"]
                parts.append(w.values)
                if st["indicator"]:
                    parts.append(v.isna().astype(float).values)
        for c in sch.cat_:
            t = _to_text(X[c])
            lv = sch.levels_[c]
            if mode == "linear":
                for level in lv["onehot"]:
                    parts.append((t == level).astype(float).values)
            else:
                code = {l: i for i, l in enumerate(lv["all"])}
                codes = t.map(code).astype(float)                # unseen level -> NaN
                if mode == "filled":
                    codes = codes.fillna(-1.0)
                parts.append(codes.values)
                if len(lv["all"]) > sch.HIGH_CARD:
                    parts.append(t.map(lv["freq"]).astype(float).fillna(0.0).values)
        if not parts:
            return np.zeros((len(X), 1))
        return np.column_stack(parts).astype(float)


# =====================================================================================================
# 2. Models: defaults (= baseline), Optuna search spaces, construction and early-stopped boosting
# =====================================================================================================
FAMILIES = ("linear", "bagging", "boosting")
_VIEW = {"linear": "linear", "bagging": "filled", "xgb": "nan", "lgbm": "nan", "hgb": "nan", "cat": "catboost"}
_BOOSTERS = ("xgb", "lgbm", "hgb", "cat")


def _primary_booster():
    """Booster used in screening: XGBoost, else LightGBM, else scikit-learn's HistGradientBoosting."""
    return "xgb" if _xgb is not None else ("lgbm" if _lgb is not None else "hgb")


def _boosters_to_tune():
    """When boosting survives screening, every installed gradient-boosting library is tuned."""
    keys = [k for k, lib in (("xgb", _xgb), ("lgbm", _lgb), ("cat", _cb)) if lib is not None]
    return keys or ["hgb"]


def _defaults(key, imbalance_ok):
    """Sensible untuned configuration (also the first random-search trial).  No tree count: it is early-stopped."""
    if key == "linear":
        d = dict(C=1.0, penalty="l2")
    elif key == "bagging":
        d = dict(kind="rf", min_samples_leaf=3, max_features=0.4, limit_depth=False, criterion="gini",
                 max_samples=1.0)
    elif key == "xgb":
        d = dict(learning_rate=0.05, max_depth=4, min_child_weight=5.0, subsample=0.8, colsample_bytree=0.7,
                 reg_lambda=5.0, reg_alpha=1e-3, gamma=0.0)
    elif key == "lgbm":
        d = dict(learning_rate=0.05, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.7,
                 reg_lambda=5.0, reg_alpha=1e-3)
    elif key == "cat":
        d = dict(learning_rate=0.05, depth=6, l2_leaf_reg=3.0, subsample=0.8, rsm=0.7, random_strength=1.0)
    else:  # hgb
        d = dict(learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
                 limit_depth=False)
    if imbalance_ok:
        d["balanced"] = False
    return d


def _suggest(key, t, imbalance_ok):
    """Search space for the tuned models (linear / bagging / xgb / lgbm / cat / hgb).
    `t` is a _RandomTrial - it offers suggest_float / suggest_int / suggest_categorical."""
    f, i, c = t.suggest_float, t.suggest_int, t.suggest_categorical
    if key == "linear":
        p = dict(C=f("C", 1e-4, 1e2, log=True), penalty=c("penalty", ["l2", "l1"]))
    elif key == "bagging":
        p = dict(kind=c("kind", ["rf", "et"]), min_samples_leaf=i("min_samples_leaf", 1, 30, log=True),
                 max_features=f("max_features", 0.2, 0.8), limit_depth=c("limit_depth", [False, True]),
                 criterion=c("criterion", ["gini", "entropy"]), max_samples=f("max_samples", 0.5, 1.0))
        if p["limit_depth"]:
            p["max_depth"] = i("max_depth", 4, 20)
    elif key == "xgb":
        p = dict(learning_rate=f("learning_rate", 0.02, 0.2, log=True), max_depth=i("max_depth", 2, 9),
                 min_child_weight=f("min_child_weight", 1.0, 50.0, log=True),
                 subsample=f("subsample", 0.5, 1.0), colsample_bytree=f("colsample_bytree", 0.4, 1.0),
                 reg_lambda=f("reg_lambda", 1e-2, 50.0, log=True), reg_alpha=f("reg_alpha", 1e-3, 10.0, log=True),
                 gamma=f("gamma", 0.0, 5.0))
    elif key == "lgbm":
        p = dict(learning_rate=f("learning_rate", 0.02, 0.2, log=True),
                 num_leaves=i("num_leaves", 4, 128, log=True),
                 min_child_samples=i("min_child_samples", 5, 200, log=True),
                 subsample=f("subsample", 0.5, 1.0), colsample_bytree=f("colsample_bytree", 0.4, 1.0),
                 reg_lambda=f("reg_lambda", 1e-2, 50.0, log=True), reg_alpha=f("reg_alpha", 1e-3, 10.0, log=True))
    elif key == "cat":
        p = dict(learning_rate=f("learning_rate", 0.02, 0.2, log=True), depth=i("depth", 3, 8),
                 l2_leaf_reg=f("l2_leaf_reg", 0.1, 50.0, log=True),
                 subsample=f("subsample", 0.5, 1.0), rsm=f("rsm", 0.4, 1.0),
                 random_strength=f("random_strength", 1e-2, 10.0, log=True))
    else:  # hgb
        p = dict(learning_rate=f("learning_rate", 0.01, 0.2, log=True),
                 max_leaf_nodes=i("max_leaf_nodes", 4, 64, log=True),
                 min_samples_leaf=i("min_samples_leaf", 5, 200, log=True),
                 l2_regularization=f("l2_regularization", 1e-3, 50.0, log=True),
                 limit_depth=c("limit_depth", [False, True]))
        if p["limit_depth"]:
            p["max_depth"] = i("max_depth", 3, 10)
    if imbalance_ok:
        p["balanced"] = c("balanced", [False, True])
    return p


def _make(key, params, seed, cat_mask, pos_weight, n_rows, n_estimators=None, es_metric=None):
    """Build an unfitted estimator.  For xgb / lgbm / cat: `es_metric` ("auc" or "logloss") -> early-stopping mode
    (cap MAX_TREES trees, to be fitted with an eval_set); otherwise exactly `n_estimators` trees.
    `cat_mask`: boolean mask for hgb, list of categorical column positions for cat (ignored by the others)."""
    p = dict(params)
    bal = bool(p.pop("balanced", False))
    if key == "linear":
        pen = p.pop("penalty", "l2")
        kw = dict(class_weight="balanced" if bal else None, random_state=seed, **p)
        if pen == "l1":
            return LogisticRegression(penalty="l1", solver="liblinear", max_iter=1000, **kw)
        return LogisticRegression(solver="lbfgs", max_iter=3000, **kw)
    if key == "bagging":
        cls = ExtraTreesClassifier if p.pop("kind", "rf") == "et" else RandomForestClassifier
        depth = p.pop("max_depth", None) if p.pop("limit_depth", False) else None
        p.pop("max_depth", None)
        ms = p.pop("max_samples", 1.0)
        kw = dict(n_estimators=200 if n_rows <= 20000 else 100, max_depth=depth, n_jobs=-1, random_state=seed,
                  class_weight="balanced" if bal else None, **p)
        if cls is RandomForestClassifier:
            kw["max_samples"] = ms if ms < 0.999 else None
        return cls(**kw)
    spw = pos_weight if bal else 1.0
    n_est = MAX_TREES if es_metric else (n_estimators or FALLBACK_TREES)
    if key == "xgb":
        kw = dict(tree_method="hist", n_jobs=-1, verbosity=0, random_state=seed, scale_pos_weight=spw,
                  n_estimators=n_est, eval_metric=es_metric or "logloss", **p)
        if es_metric:
            kw["early_stopping_rounds"] = ES_ROUNDS
        return _xgb.XGBClassifier(**kw)
    if key == "lgbm":
        kw = dict(subsample_freq=1, verbose=-1, n_jobs=-1, random_state=seed, scale_pos_weight=spw,
                  n_estimators=n_est, **p)
        if es_metric:
            kw["metric"] = "auc" if es_metric == "auc" else "binary_logloss"
        return _lgb.LGBMClassifier(**kw)
    if key == "cat":
        kw = dict(iterations=n_est, bootstrap_type="Bernoulli", random_seed=seed, thread_count=-1,
                  verbose=False, allow_writing_files=False, scale_pos_weight=spw,
                  eval_metric="AUC" if es_metric == "auc" else "Logloss",
                  cat_features=cat_mask, **p)                    # raw-string categoricals -> CatBoost target stats
        if es_metric:
            kw["early_stopping_rounds"] = ES_ROUNDS
        return _cb.CatBoostClassifier(**kw)
    depth = p.pop("max_depth", None) if p.pop("limit_depth", False) else None      # hgb: stops by itself
    p.pop("max_depth", None)
    return HistGradientBoostingClassifier(max_iter=600, early_stopping=True, validation_fraction=0.12,
                                          n_iter_no_change=30, max_depth=depth, categorical_features=cat_mask,
                                          class_weight="balanced" if bal else None, random_state=seed, **p)


def _fit_booster(key, params, seed, X, y, es_metric, pos_weight, n_rows, cat_mask=None):
    """Fit an xgb / lgbm / cat model whose number of trees is chosen by validation loss.
    X may be a numpy matrix or (CatBoost view) a DataFrame.
    Returns (fitted model, number of trees used).  Falls back to a fixed tree count if early stopping fails."""
    try:
        Xa, Xb, ya, yb = train_test_split(X, y, test_size=ES_FRACTION, stratify=y, random_state=seed)
        mdl = _make(key, params, seed, cat_mask, pos_weight, n_rows, es_metric=es_metric)
        if key == "xgb":
            mdl.fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False)
            n_used = int(mdl.best_iteration) + 1
        elif key == "cat":
            mdl.fit(Xa, ya, eval_set=(Xb, yb), use_best_model=True, verbose=False)
            n_used = int(mdl.get_best_iteration()) + 1
        else:
            mdl.fit(Xa, ya, eval_set=[(Xb, yb)],
                    callbacks=[_lgb.early_stopping(ES_ROUNDS, first_metric_only=True, verbose=False)])
            n_used = int(mdl.best_iteration_) if mdl.best_iteration_ else MAX_TREES
        return mdl, max(n_used, 1)
    except Exception:
        return _make(key, params, seed, cat_mask, pos_weight, n_rows, n_estimators=FALLBACK_TREES).fit(X, y), \
            FALLBACK_TREES


def _predict(key, mdl, X, n_used=None):
    """Positive-class probability, using exactly the early-stopped number of trees when it is known."""
    if n_used is not None and key == "xgb":
        try:
            return mdl.predict_proba(X, iteration_range=(0, n_used))[:, 1]
        except TypeError:
            pass
    if n_used is not None and key == "lgbm":
        try:
            return mdl.predict_proba(X, num_iteration=n_used)[:, 1]
        except TypeError:
            pass
    if n_used is not None and key == "cat":
        try:
            return mdl.predict_proba(X, ntree_end=n_used)[:, 1]
        except TypeError:
            pass
    return mdl.predict_proba(X)[:, 1]


class _RandomTrial:
    """Random-search trial: draws from the search space (trial 0 passes the defaults, which are returned as is)."""

    def __init__(self, rng, defaults=None):
        self.rng, self.defaults = rng, defaults or {}

    def suggest_float(self, name, lo, hi, log=False):
        if name in self.defaults:
            return self.defaults[name]
        return float(np.exp(self.rng.uniform(np.log(lo), np.log(hi)))) if log else float(self.rng.uniform(lo, hi))

    def suggest_int(self, name, lo, hi, log=False):
        if name in self.defaults:
            return self.defaults[name]
        v = np.exp(self.rng.uniform(np.log(lo), np.log(hi + 1))) if log else self.rng.uniform(lo, hi + 1)
        return int(min(max(int(v), lo), hi))

    def suggest_categorical(self, name, choices):
        return self.defaults[name] if name in self.defaults else choices[self.rng.randint(len(choices))]


# =====================================================================================================
# 3. Objective-aware scoring (internally always "lower is better")
# =====================================================================================================
def _make_scorer(objective, greater_is_better, c_fp=1.0, c_fn=1.0):
    ll = lambda y, p: log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])
    if objective == "roc_auc" or (objective not in ("log_loss", "decision_cost") and greater_is_better):
        return lambda y, p: -roc_auc_score(y, p)
    if objective == "decision_cost":
        bayes = c_fp / (c_fp + c_fn)

        def cost_score(y, p):
            alert = p >= bayes
            fp, fn = np.sum(alert & (y == 0)), np.sum(~alert & (y == 1))
            denom = max(min(c_fn * y.sum(), c_fp * (len(y) - y.sum())), 1e-12)
            return float((c_fp * fp + c_fn * fn) / denom) + 0.1 * ll(y, p)   # small log-loss tie-breaker
        return cost_score
    return ll


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


# =====================================================================================================
# 4. Calibration and threshold selection
# =====================================================================================================
class _Calibrator:
    def __init__(self, kind="none"):
        self.kind = kind
        self.model = None

    def fit(self, p, y):
        if self.kind == "platt":
            self.model = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p).reshape(-1, 1), y)
        elif self.kind == "isotonic":
            self.model = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y)
        return self

    def transform(self, p):
        p = np.asarray(p, dtype=float)
        if self.kind == "platt":
            return self.model.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
        if self.kind == "isotonic":
            return self.model.predict(p)
        return p


def _choose_calibrator(p, y, seed=SEED):
    """Pick none / platt / isotonic by 5-fold cross-validated log loss on the OOF predictions."""
    scores = {}
    for kind in ("none", "platt", "isotonic"):
        pred = np.zeros(len(p))
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(p.reshape(-1, 1), y):
            pred[va] = _Calibrator(kind).fit(p[tr], y[tr]).transform(p[va])
        scores[kind] = log_loss(y, np.clip(pred, 1e-4, 1 - 1e-4), labels=[0, 1])
    best = min(scores, key=scores.get)
    if scores[best] > scores["none"] * (1 - 0.002):              # require a real gain over doing nothing
        best = "none"
    return _Calibrator(best).fit(p, y), scores


def _cost_curve(y, p, grid, c_fp, c_fn):
    order = np.argsort(p)
    ps, ys = p[order], y[order]
    pos_cum = np.concatenate([[0], np.cumsum(ys)])               # positives with score below index
    neg_cum = np.concatenate([[0], np.cumsum(1 - ys)])
    idx = np.searchsorted(ps, grid, side="left")                 # rows with p < t are not alerted
    fn = pos_cum[idx]
    fp = neg_cum[-1] - neg_cum[idx]
    return c_fp * fp + c_fn * fn


def _choose_threshold(p, y, c_fp, c_fn, seed=SEED, n_boot=200):
    """Cost-optimal threshold: smoothed + bootstrapped empirical optimum, compared against the Bayes one."""
    bayes = c_fp / (c_fp + c_fn)
    grid = np.unique(np.concatenate([np.quantile(p, np.linspace(0, 1, 401)), [bayes]]))
    grid = grid[(grid > 0) & (grid < 1)]
    base = _cost_curve(y, p, grid, c_fp, c_fn)
    w = max(3, len(grid) // 40)
    smooth = np.convolve(np.pad(base, w // 2, mode="edge"), np.ones(w) / w, mode="valid")[:len(grid)]
    t_curve = grid[int(np.argmin(smooth))]
    rng = np.random.RandomState(seed)
    picks = []
    for _ in range(n_boot):
        b = rng.randint(0, len(y), len(y))
        picks.append(grid[int(np.argmin(_cost_curve(y[b], p[b], grid, c_fp, c_fn)))])
    t_emp = float(0.5 * t_curve + 0.5 * np.median(picks))
    cost = lambda t: float(_cost_curve(y, p, np.array([t]), c_fp, c_fn)[0])
    gain = (cost(bayes) - cost(t_emp)) / max(cost(bayes), 1e-12)
    chosen = t_emp if gain >= 0.01 else bayes
    info = dict(bayes=bayes, empirical=t_emp, relative_gain_over_bayes=gain, oof_cost_at_chosen=cost(chosen),
                chosen=float(chosen))
    return float(np.clip(chosen, 0.0, 1.0)), info


# =====================================================================================================
# 5. The framework
# =====================================================================================================
class StudentSolution:
    def __init__(self, time_per_model=90, max_trials=15, verbose=None):
        # Random-search budget: N_TRIALS[model] trials per model (capped by `max_trials`);
        # `time_per_model` seconds is only a safety cut-off checked between trials.
        self.time_per_model = time_per_model
        self.max_trials = max_trials
        # progress printing: pass verbose=True, or set the environment variable DA5401_VERBOSE=1
        self.verbose = os.environ.get("DA5401_VERBOSE") == "1" if verbose is None else verbose
        self.threshold_ = 0.5
        self.report_ = {}

    # ------------------------------------------------------------------------------------ helpers
    def _log(self, *a):
        if self.verbose:
            print(*a, flush=True)

    @staticmethod
    def _meta(metadata):
        m = dict(metadata or {})
        obj = m.get("objective") or ("roc_auc" if m.get("greater_is_better") else "log_loss")
        c_fp = m.get("cost_false_positive") or 1.0
        c_fn = m.get("cost_false_negative") or 1.0
        return obj, bool(m.get("greater_is_better", obj == "roc_auc")), bool(m.get("requires_threshold", False)), \
            float(c_fp), float(c_fn)

    @staticmethod
    def _make_splits(y):
        """4 folds for large data (speed), 5 otherwise; never more folds than minority-class rows."""
        n = len(y)
        minority = int(min(y.sum(), n - y.sum()))
        k = int(max(2, min(5 if n <= 20000 else 4, minority)))
        return list(StratifiedKFold(k, shuffle=True, random_state=SEED).split(np.zeros(n), y)), k

    def _cv_eval(self, key, params, ctx, report=None):
        """K-fold CV of one configuration -> (mean fold score, OOF probabilities, mean number of trees).
        `report(i, running_mean)` lets Optuna prune a hopeless trial after a few folds."""
        M, y, score = ctx["views"][_VIEW[key]], ctx["y"], ctx["score"]
        mask = self.schema_.cat_mask(_VIEW[key])
        oof, fold_scores, trees = np.zeros(len(y)), [], []
        for i, (tr, va) in enumerate(ctx["splits"]):
            Mtr, Mva = _rows(M, tr), _rows(M, va)
            if key in ("xgb", "lgbm", "cat"):                # number of trees decided by validation loss
                mdl, n_used = _fit_booster(key, params, SEED + i, Mtr, y[tr], ctx["es_metric"],
                                           ctx["pos_weight"], len(y), cat_mask=mask)
                oof[va] = _predict(key, mdl, Mva, n_used)
                trees.append(n_used)
            else:
                mdl = _make(key, params, SEED + i, mask, ctx["pos_weight"], len(y)).fit(Mtr, y[tr])
                oof[va] = mdl.predict_proba(Mva)[:, 1]
            fold_scores.append(score(y[va], oof[va]))
            if report is not None:
                report(i, float(np.mean(fold_scores)))
        return float(np.mean(fold_scores)), oof, (float(np.mean(trees)) if trees else None)

    @staticmethod
    def _pruner(done, ctx):
        """Report hook for _cv_eval: after PRUNE_FOLD+1 folds, abandon the trial if its running score is clearly
        worse than the best finished trial's score on the very same folds (taken from that trial's OOF)."""
        if not done or len(ctx["splits"]) <= PRUNE_FOLD + 1:
            return None
        best = min(done, key=lambda k: done[k][1])
        best_oof, y, score = done[best][2], ctx["y"], ctx["score"]
        first = ctx["splits"][:PRUNE_FOLD + 1]

        def report(i, running):
            if i != PRUNE_FOLD:
                return
            ref = float(np.mean([score(y[va], best_oof[va]) for _, va in first]))
            if running > ref + max(PRUNE_REL * abs(ref), PRUNE_ABS):
                raise _Pruned()
        return report

    def _tune(self, key, ctx, n_trials, timeout, seed_result=None, gate=None):
        """Random search for one model (trial 0 = defaults).  Returns (params, score, OOF, trials run, mean trees).
        seed_result: (score, oof, trees) of the identical default config already cross-validated in screening,
                     reused as trial 0 instead of recomputing it.
        gate:        (reference_score, tolerance); if trial 0 is worse than reference + tolerance the model is not
                     tuned further (its default result is still kept as an ensemble candidate)."""
        imb = ctx["imbalance_ok"]
        defaults = _defaults(key, imb)
        rng, t0 = np.random.RandomState(SEED), time.time()
        done, n_run, n_pruned = {}, 0, 0                       # trial id -> (params, score, oof, trees)
        for k in range(n_trials):
            if k > 0 and time.time() - t0 > timeout:
                break
            params = _suggest(key, _RandomTrial(rng, defaults if k == 0 else None), imb)
            n_run += 1
            if k == 0 and seed_result is not None:             # saving 1: no recomputation of the baseline
                done[0] = (params,) + tuple(seed_result)
            else:
                try:
                    s, oof, trees = self._cv_eval(key, params, ctx, self._pruner(done, ctx) if k > 0 else None)
                    done[k] = (params, s, oof, trees)
                except _Pruned:                                # saving 4: hopeless trial abandoned early
                    n_pruned += 1
                except Exception:
                    pass
            if k == 0 and gate is not None and 0 in done and done[0][1] > gate[0] + gate[1]:
                self._log(f"[tune] {key} not competitive after its default trial -> no further trials")
                break
        if n_pruned:
            self._log(f"[tune] {key} pruned {n_pruned} trial(s) early")
        if not done:
            raise RuntimeError(f"no {key} trial completed")
        params, s, oof, trees = done[min(done, key=lambda k: done[k][1])]
        return params, s, oof, n_run, trees

    # ------------------------------------------------------------------------------------ fit
    def fit(self, X, y, metadata):
        t_start = time.time()
        objective, greater, needs_thr, c_fp, c_fn = self._meta(metadata)
        X = pd.DataFrame(X).reset_index(drop=True)
        y = np.asarray(pd.Series(y).astype(int))
        # decision_cost: the thresholded cost is a noisy, step-like score, so model selection / tuning / ensembling
        # use the smooth log loss instead; the cost itself is optimised afterwards by calibration + threshold.
        score = _make_scorer("log_loss" if objective == "decision_cost" else objective, greater, c_fp, c_fn)

        # 1. profile ------------------------------------------------------------------------------
        self.schema_ = _Schema().fit(X)
        views = {m: self.schema_.transform(X, m) for m in ("nan", "filled", "linear", "catboost")}
        pos_rate = float(y.mean())
        splits, k = self._make_splits(y)
        primary = _primary_booster()
        auc_obj = objective == "roc_auc" or (objective not in ("log_loss", "decision_cost") and greater)
        ctx = dict(views=views, y=y, score=score, splits=splits, pos_weight=(1 - pos_rate) / max(pos_rate, 1e-9),
                   es_metric="auc" if auc_obj else "logloss",
                   imbalance_ok=(objective == "roc_auc" and pos_rate < 0.15))   # weighting only helps ranking
        self.report_ = dict(n_rows=len(y), n_features_raw=X.shape[1], numeric=len(self.schema_.num_),
                            categorical=len(self.schema_.cat_), dropped=self.schema_.dropped_,
                            positive_rate=pos_rate, objective=objective, cv_folds=k,
                            tuner="random-search")
        self._log(f"[profile] rows={len(y)} numeric={len(self.schema_.num_)} categorical="
                  f"{len(self.schema_.cat_)} dropped={self.schema_.dropped_} pos_rate={pos_rate:.3f} folds={k} "
                  f"tuner={self.report_['tuner']}")

        # 2. screen: one baseline per family, keep the best two ---------------------------------------
        screen_key = {"linear": "linear", "bagging": "bagging", "boosting": primary}
        screen_res, baseline = {}, {}                          # screen_res keeps (score, oof, trees)
        for fam in FAMILIES:
            try:
                screen_res[fam] = self._cv_eval(screen_key[fam], _defaults(screen_key[fam], ctx["imbalance_ok"]),
                                                ctx)
                baseline[fam] = screen_res[fam][0]
            except Exception as e:
                self._log(f"[screen] {fam} failed ({type(e).__name__}: {str(e)[:60]})")
            else:
                self._log(f"[screen] {fam:<9} baseline score={baseline[fam]:.5f}"
                          + (f"  ({primary})" if fam == "boosting" else ""))
        ranked = sorted(baseline, key=baseline.get)
        chosen = ranked[:2]
        tune_keys = []
        for fam in chosen:                                     # boosting expands to every installed booster
            tune_keys += _boosters_to_tune() if fam == "boosting" else [fam]
        self._log(f"[screen] families kept: {chosen} -> tuning models: {tune_keys}")

        # 3. tune each surviving model (random search, per-model trial budget N_TRIALS) --------------
        tune_keys.sort(key=lambda k: k == "cat")                # stable sort: CatBoost last (needs a reference booster)
        screen_by_key = {screen_key[f]: screen_res[f] for f in screen_res}   # saving 1: baselines reused as trial 0
        tuned = {}
        for key in tune_keys:
            n_trials = min(N_TRIALS.get(key, 4), self.max_trials)
            gate = None
            if key == "cat" and not self.schema_.cat_:          # saving 2: no categoricals -> CatBoost must earn its time
                refs = [tuned[k][1] for k in ("xgb", "lgbm", "hgb") if k in tuned]
                if refs:
                    ref = min(refs)
                    gate = (ref, max(GATE_REL * abs(ref), 0.002))
            try:
                params, s, oof, n_run, trees = self._tune(key, ctx, n_trials, self.time_per_model,
                                                          screen_by_key.get(key), gate)
            except Exception as e:
                self._log(f"[tune] {key} failed ({type(e).__name__}: {str(e)[:60]})")
                continue
            tuned[key] = (params, s, oof, n_run, trees)
            self._log(f"[tune] {key:<8} best score={s:.5f} ({n_run} trials"
                      + (f", ~{trees:.0f} trees" if trees else "") + ")")
        if not tuned:                                           # extreme fallback: untuned screening winner
            key = screen_key[ranked[0]]
            p0 = _defaults(key, ctx["imbalance_ok"])
            s, oof, trees = screen_res[ranked[0]]
            tuned[key] = (p0, s, oof, 0, trees)

        # 4. greedy ensemble over all tuned models (OOF) ----------------------------------------------
        names = list(tuned)
        oofs = {n: tuned[n][2] for n in names}
        first = min(names, key=lambda n: tuned[n][1])
        counts, total, best_s = {first: 1}, oofs[first].copy(), score(y, oofs[first])
        for it in range(2, 16):
            trial = {n: score(y, (total + oofs[n]) / it) for n in names}
            n_best = min(trial, key=trial.get)
            if trial[n_best] >= best_s - 1e-6:
                break
            best_s, total = trial[n_best], total + oofs[n_best]
            counts[n_best] = counts.get(n_best, 0) + 1
        weights = {n: v / sum(counts.values()) for n, v in counts.items()}
        ens_oof = sum(weights[n] * oofs[n] for n in weights)
        self._log(f"[ensemble] weights={ {n: round(v, 2) for n, v in weights.items()} } score={best_s:.5f}")

        # 5. calibration (only when probabilities matter) --------------------------------------------
        if objective in ("log_loss", "decision_cost") or needs_thr:
            self.calibrator_, cal_scores = _choose_calibrator(ens_oof, y)
        else:
            self.calibrator_, cal_scores = _Calibrator("none"), {}
        cal_oof = self.calibrator_.transform(ens_oof)
        self._log(f"[calibration] chosen={self.calibrator_.kind} cv_logloss={cal_scores}")

        # 6. decision threshold ----------------------------------------------------------------------
        thr_info = {}
        if needs_thr:
            self.threshold_, thr_info = _choose_threshold(cal_oof, y, c_fp, c_fn)
            denom = min(c_fn * y.sum(), c_fp * (len(y) - y.sum()))
            thr_info["oof_normalized_cost"] = float(thr_info["oof_cost_at_chosen"] / denom)
            self._log(f"[threshold] {thr_info}")
        else:
            self.threshold_ = 0.5

        # 7. refit selected configurations on all development data -----------------------------------
        self.members_ = []
        for key, wgt in weights.items():
            params, _, _, _, trees = tuned[key]
            mask = self.schema_.cat_mask(_VIEW[key])
            big = len(y) > LARGE_N                                                            # saving 3
            n_seeds = ((3 if big else 5) if objective == "decision_cost" else 2) if key in _BOOSTERS else 1
            models = []
            for s in range(n_seeds):
                if key in ("xgb", "lgbm", "cat") and trees:         # tree count from validation-loss early stopping
                    n_final = max(int(round(1.1 * trees)), 1)
                    m = _make(key, params, SEED + 1000 * s, mask, ctx["pos_weight"], len(y), n_estimators=n_final)
                else:
                    m = _make(key, params, SEED + 1000 * s, mask, ctx["pos_weight"], len(y))
                models.append(m.fit(views[_VIEW[key]], y))
            self.members_.append((_VIEW[key], models, wgt))
        self.report_.update(baseline_scores=baseline, families_kept=chosen, models_tuned=tune_keys,
                            tuned={n: dict(score=v[1], trials=v[3], mean_trees=v[4], params=v[0])
                                   for n, v in tuned.items()},
                            ensemble_weights=weights, ensemble_oof_score=best_s,
                            calibrator=self.calibrator_.kind, calibration_cv_logloss=cal_scores,
                            threshold=thr_info, seconds=time.time() - t_start)
        self._log(f"[done] {time.time() - t_start:.0f}s")
        return self

    # ------------------------------------------------------------------------------------ predict
    def predict_proba(self, X, metadata=None):
        X = pd.DataFrame(X).reset_index(drop=True)
        cache, p = {}, np.zeros(len(X))
        for mode, models, wgt in self.members_:
            if mode not in cache:
                cache[mode] = self.schema_.transform(X, mode)
            p += wgt * np.mean([m.predict_proba(cache[mode])[:, 1] for m in models], axis=0)
        p = self.calibrator_.transform(p)
        p = np.nan_to_num(p, nan=0.5)
        if self.calibrator_.kind != "none" or (metadata or {}).get("objective") in ("log_loss", "decision_cost"):
            p = np.clip(p, 1e-5, 1 - 1e-5)                       # avoid infinite log loss
        return np.clip(p, 0.0, 1.0)

    def get_threshold(self):
        return float(self.threshold_)