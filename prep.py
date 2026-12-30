"""리포트와 모델이 함께 쓰는 전처리."""
import numpy as np
import pandas as pd

G = 32.174                      # ft/s^2
FRONT_Y = 17 / 12               # 홈플레이트 앞면 (ft)
HALF_X, Z_PAD = 0.89, 0.10      # 존 좌우 반폭, 위아래 여유 (ft)
KOR = {"4-Seam Fastball": "직구", "Slider": "슬라이더", "Sinker": "투심/싱커",
       "Forkball": "포크", "Changeup": "체인지업", "Curveball": "커브",
       "Cutter": "커터", "Sweeper": "스위퍼"}


def load(path="kbo_pitches.parquet"):
    df = pd.read_parquet(path)
    d = df[df["pitch_result"].notna() & df["pitch_name"].isin(KOR)].copy()
    d["season"] = pd.to_datetime(d["game_date"]).dt.year
    d["구종"] = d["pitch_name"].map(KOR)

    # 결과 구분: 번트 시도(V, W)는 스윙에서 제외
    d["swing"] = d["pitch_result"].isin(["S", "F", "H"])
    d["whiff"] = d["pitch_result"].eq("S")
    d["csw"] = d["pitch_result"].isin(["S", "T"])

    # 존 판정 (위치 결측은 분모에서 제외)
    has_loc = d["plate_x"].notna() & d["plate_z"].notna()
    inz = (d["plate_x"].abs() <= HALF_X) & d["plate_z"].between(d["sz_bot"] - Z_PAD, d["sz_top"] + Z_PAD)
    d["in_zone"] = inz.astype(float).where(has_loc)
    d["out_zone"] = has_loc & ~inz
    d["chase"] = d["swing"] & d["out_zone"]

    # 무브먼트: 중력과 항력을 뺀 가속도(마그누스 성분)로 계산
    v0 = d[["vx0", "vy0", "vz0"]].to_numpy()
    a = d[["ax", "ay", "az"]].to_numpy()
    y0 = d["release_pos_y"].to_numpy()
    t = (-v0[:, 1] - np.sqrt(v0[:, 1] ** 2 - 2 * a[:, 1] * (y0 - FRONT_Y))) / a[:, 1]
    v_mean = v0 + a * t[:, None] / 2
    u = v_mean / np.linalg.norm(v_mean, axis=1)[:, None]
    ag = a + np.array([0, 0, G])
    magnus = ag - (ag * u).sum(axis=1)[:, None] * u
    move = 0.5 * magnus * t[:, None] ** 2 * 30.48          # cm
    valid = d["az"] <= 0                                   # 물리적으로 불가능한 값 제외

    # 던지는 손은 릴리스 좌우 위치로 추정, 가로 값은 팔 쪽이 +
    side = np.sign(d.groupby("pitcher")["release_pos_x"].transform("median"))
    d["hb"] = (move[:, 0] * side).where(valid)
    d["vb"] = pd.Series(move[:, 2], index=d.index).where(valid)
    d["rel_side"] = -d["release_pos_x"] * side
    d["throws"] = np.where(side < 0, "R", "L")

    # 투수 팀: 초(top)에는 홈팀이 수비
    d["pitch_team"] = d["home_team"].where(d["inning_topbot"].eq("top"), d["away_team"])
    return d
