"""헛스윙 확률 모델: 2023-2024 학습 → 2025 설정 선택 → 2023-2025 재학습 → 2026 평가."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prep import KOR, load

OUT = Path("model_output")
MIN_SWINGS = 50
STUFF = ["velo", "hb", "vb", "rel_z", "rel_side", "same_hand"]     # 구위: 위치·카운트 제외
FULL = STUFF + ["loc_in", "loc_z", "balls", "strikes"]
TYPES = list(KOR.values())


def features(d):
    s = d[d["swing"]].copy()
    s["velo"] = s["release_speed_kmh"]
    s["rel_z"] = s["release_pos_z"]
    s["same_hand"] = (s["stand"] == s["throws"]).astype(int)
    # plate_x는 포수 시점: 우타자에게는 음수가 몸쪽
    s["loc_in"] = s["plate_x"] * np.where(s["stand"] == "L", 1, -1)
    s["loc_z"] = (s["plate_z"] - s["sz_bot"]) / (s["sz_top"] - s["sz_bot"])
    s["type_id"] = s["구종"].map({t: i for i, t in enumerate(TYPES)})
    return s.dropna(subset=FULL + ["stand"])


def design_logit(s, cols):
    """로지스틱용: 구종 더미, 위치의 2차항."""
    X = s[cols].astype(float).copy()
    if "loc_in" in cols:
        X["loc_in2"] = X["loc_in"] ** 2
        X["loc_z2"] = X["loc_z"] ** 2
        X["loc_in_z"] = X["loc_in"] * X["loc_z"]
    for t in TYPES[1:]:                      # 기준: 직구
        X[f"구종_{t}"] = (s["구종"] == t).astype(float)
    return X


def fit(kind, tr, cols, params=None):
    if kind == "logit":
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        m.fit(design_logit(tr, cols), tr["whiff"])
        return m, lambda s: m.predict_proba(design_logit(s, cols))[:, 1]
    names = cols + ["type_id"]
    m = HistGradientBoostingClassifier(categorical_features=["type_id"], early_stopping=False,
                                       random_state=0, **params)
    m.fit(tr[names], tr["whiff"])
    return m, lambda s: m.predict_proba(s[names])[:, 1]


def scores(y, p):
    return {"AUC": roc_auc_score(y, p), "LogLoss": log_loss(y, p),
            "Brier": brier_score_loss(y, p), "평균예측": float(np.mean(p)), "실제": float(np.mean(y))}


def recalibrate(p, y):
    """평균 예측이 그 시즌 실제 비율과 같아지도록 로짓을 평행 이동."""
    z = np.log(p / (1 - p))
    lo, hi = -2.0, 2.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (1 / (1 + np.exp(-(z + mid)))).mean() < y.mean() else (lo, mid)
    return 1 / (1 + np.exp(-(z + mid)))


def main():
    OUT.mkdir(exist_ok=True)
    s = features(load())
    fit_yr, valid = s[s["season"] <= 2024], s[s["season"] == 2025]
    train, test = s[s["season"] <= 2025], s[s["season"] == 2026].copy()

    # 부스팅 설정은 2025로만 고른다 (2026은 마지막에 한 번만 사용)
    grid = [dict(learning_rate=lr, max_iter=n, max_leaf_nodes=leaf, min_samples_leaf=200)
            for lr, n in [(0.05, 300), (0.05, 600)] for leaf in [15, 31, 63]]
    search = []
    for g in grid:
        _, pred = fit("gbm", fit_yr, FULL, g)
        search.append((log_loss(valid["whiff"], pred(valid)), g))
    best = min(search, key=lambda x: x[0])[1]

    rows = []
    base = train.groupby("구종")["whiff"].mean()
    rows.append({"모델": "기준선(구종 평균)", **scores(test["whiff"], test["구종"].map(base))})
    models = {}
    for label, kind, cols in [("로지스틱 (구위)", "logit", STUFF), ("부스팅 (구위)", "gbm", STUFF),
                              ("로지스틱 (전체)", "logit", FULL), ("부스팅 (전체)", "gbm", FULL)]:
        m, pred = fit(kind, train, cols, best)
        p = pred(test)
        test[label] = p
        models[label] = (m, pred)
        rows.append({"모델": label, **scores(test["whiff"], p)})
    pd.DataFrame(rows).to_csv(OUT / "scores.csv", index=False, encoding="utf-8-sig")

    # calibration: 예측 확률 10분위별 실제 비율
    cal = []
    for label in ["로지스틱 (전체)", "부스팅 (전체)"]:
        q = pd.qcut(test[label], 10, labels=False, duplicates="drop")
        g = test.groupby(q).agg(pred=(label, "mean"), actual=("whiff", "mean"), n=("whiff", "size"))
        cal.append(g.assign(model=label))
    pd.concat(cal).to_csv(OUT / "calibration.csv", index=False, encoding="utf-8-sig")

    # 해석: 로지스틱 계수(표준화), 부스팅 순열 중요도
    logit = models["로지스틱 (전체)"][0]
    coef = pd.Series(logit[-1].coef_[0], index=design_logit(test, FULL).columns)
    coef.rename("coef").to_csv(OUT / "logit_coef.csv", encoding="utf-8-sig")
    sample = test.sample(min(30000, len(test)), random_state=0)
    imp = permutation_importance(models["부스팅 (전체)"][0], sample[FULL + ["type_id"]], sample["whiff"],
                                 scoring="neg_log_loss", n_repeats=3, random_state=0)
    pd.Series(imp.importances_mean, index=FULL + ["type_id"], name="importance") \
        .sort_values(ascending=False).to_csv(OUT / "importance.csv", encoding="utf-8-sig")

    # 투수 × 구종: 실제 - 기대, 경험적 베이즈 축소
    keys = ["pitch_team", "pitcher", "pitcher_name", "구종"]
    parts = []
    for label, tag in [("부스팅 (전체)", "full"), ("부스팅 (구위)", "stuff")]:
        # 시즌 전체 수준 차이를 없애, 2026 리그 평균 대비로 비교한다 (위 평가 점수에는 적용하지 않음)
        p = recalibrate(test[label], test["whiff"])
        t = test.assign(p=p, v=p * (1 - p))
        g = t.groupby(keys).agg(스윙=("whiff", "size"), 실제=("whiff", "mean"),
                                기대=("p", "mean"), v=("v", "sum"))
        g = g[g["스윙"] >= MIN_SWINGS].copy()
        g["차이"] = g["실제"] - g["기대"]
        g["se"] = np.sqrt(g["v"]) / g["스윙"]
        # 리그 전체 조합에서 '진짜 차이'의 분산을 추정
        tau2 = max(((g["차이"] - g["차이"].mean()) ** 2 - g["se"] ** 2).mean(), 0)
        w = tau2 / (tau2 + g["se"] ** 2)
        g["축소차이"] = g["차이"].mean() + w * (g["차이"] - g["차이"].mean())
        parts.append(g.drop(columns="v").assign(model=tag, tau=np.sqrt(tau2)))
    pd.concat(parts).reset_index().to_csv(OUT / "pitcher_residual.csv", index=False, encoding="utf-8-sig")

    meta = {"best_params": best, "n_train": len(train), "n_test": len(test),
            "valid_logloss": [round(x[0], 5) for x in search]}
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    print(meta)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(pd.concat(cal).round(3).to_string(index=False))
    print(coef.sort_values().round(3).to_string())
    print(pd.read_csv(OUT / "importance.csv").round(4).to_string(index=False))
    r = pd.concat(parts).reset_index()
    for tag in ["full", "stuff"]:
        h = r[(r.model == tag) & (r.pitch_team == "HH")].sort_values("축소차이")
        print(tag, "tau", round(h.tau.iloc[0], 4))
        cols = ["pitcher_name", "구종", "스윙", "실제", "기대", "차이", "축소차이"]
        print(h.head(8)[cols].round(3).to_string(index=False))
        print(h.tail(8)[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
