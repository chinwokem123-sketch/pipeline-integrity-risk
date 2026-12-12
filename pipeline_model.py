"""
Pipeline integrity risk screen from public PHMSA data.

Rebuilds every table, figure and number in Pipeline_Integrity_Memo.pdf from the
three PHMSA downloads:
  PHMSA_Pipeline_Safety_Flagged_Incidents/            (incident flagged files)
  annual_hazardous_liquid_2010_present/               (annual report xlsx, 2010-2025)
  annual_gas_transmission_gathering_2010_present/     (annual report xlsx, 2010-2025)

Usage:
  python pipeline_model.py --data /path/to/Pipeline_Integrity_Model --out outputs

Unit of analysis: operator x state x system (hazardous liquid, gas transmission) x year.
Target: integrity incidents (PHMSA eight-cause groups corrosion, material failure of
pipe or weld, equipment failure) in the following year.
"""
import argparse, json, os, re, zipfile, warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2, beta
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_poisson_deviance

warnings.filterwarnings("ignore")

INC_DIR = "PHMSA_Pipeline_Safety_Flagged_Incidents"
HL_DIR = "annual_hazardous_liquid_2010_present"
GT_DIR = "annual_gas_transmission_gathering_2010_present"
KEY = ["OPERATOR_ID", "REPORT_YEAR", "STATE_NAME"]
YEARS = range(2010, 2026)
ITERS = 100

ST = {'AL':'ALABAMA','AK':'ALASKA','AZ':'ARIZONA','AR':'ARKANSAS','CA':'CALIFORNIA','CO':'COLORADO','CT':'CONNECTICUT',
      'DE':'DELAWARE','DC':'WASHINGTON DC','FL':'FLORIDA','GA':'GEORGIA','HI':'HAWAII','ID':'IDAHO','IL':'ILLINOIS',
      'IN':'INDIANA','IA':'IOWA','KS':'KANSAS','KY':'KENTUCKY','LA':'LOUISIANA','ME':'MAINE','MD':'MARYLAND',
      'MA':'MASSACHUSETTS','MI':'MICHIGAN','MN':'MINNESOTA','MS':'MISSISSIPPI','MO':'MISSOURI','MT':'MONTANA',
      'NE':'NEBRASKA','NV':'NEVADA','NH':'NEW HAMPSHIRE','NJ':'NEW JERSEY','NM':'NEW MEXICO','NY':'NEW YORK',
      'NC':'NORTH CAROLINA','ND':'NORTH DAKOTA','OH':'OHIO','OK':'OKLAHOMA','OR':'OREGON','PA':'PENNSYLVANIA',
      'RI':'RHODE ISLAND','SC':'SOUTH CAROLINA','SD':'SOUTH DAKOTA','TN':'TENNESSEE','TX':'TEXAS','UT':'UTAH',
      'VT':'VERMONT','VA':'VIRGINIA','WA':'WASHINGTON','WV':'WEST VIRGINIA','WI':'WISCONSIN','WY':'WYOMING',
      'PR':'PUERTO RICO'}


# ---------------------------------------------------------------- loading
def num(df, cols):
    return df.reindex(columns=cols).apply(pd.to_numeric, errors="coerce").fillna(0)


def size_parts(H):
    hcols = [c for c in H.columns if re.fullmatch(r"PARTHON(\d+)(LESS|OVER)?", str(c))]
    nps = np.array([int(re.findall(r"\d+", c)[0]) for c in hcols], float)
    hv = num(H, hcols)
    h = H[KEY].copy()
    h["mi_size"] = hv.sum(axis=1).values
    h["nps_x_mi"] = (hv.values * nps).sum(axis=1)
    h["mi_ge20"] = hv.loc[:, nps >= 20].sum(axis=1).values
    return h.groupby(KEY).sum().reset_index()


def load_hl(data, y):
    f = f"{data}/{HL_DIR}/annual_hazardous_liquid_{y}.xlsx"
    s = pd.read_excel(f, sheet_name=["HL AR Part F to G", "HL AR Part H", "HL AR Part I", "HL AR Part L", "HL AR Part P"], header=2)
    P, I, H, L, F = (s["HL AR Part P"], s["HL AR Part I"], s["HL AR Part H"], s["HL AR Part L"], s["HL AR Part F to G"])
    p = P[KEY + ["PARTA5COMMODITY"]].copy()
    v = num(P, ["PARTPONCPB", "PARTPONCPC", "PARTPONCUB", "PARTPONCUC", "PARTPONCUP", "PARTPONCUO", "PARTPONTOTAL"])
    p[["cp_bare", "cp_coated", "unprot_bare", "unprot_coated", "unprot_other1", "unprot_other2", "miles_on"]] = v.values
    pats = {"CRUDE": "CRUDE", "RPP": "REFINED|PETROLEUM|NON-HVL|PRODUCT", "HVL": "^HVL|HIGHLY", "CO2": "CO2"}
    for c, pat in pats.items():
        p["mi_" + c] = np.where(p.PARTA5COMMODITY.astype(str).str.upper().str.contains(pat), p.miles_on, 0)
    p = p.drop(columns="PARTA5COMMODITY").groupby(KEY).sum().reset_index()
    icols = {"UNK": ["PARTIUNKWN"], "PRE40": ["PARTIPRE20", "PARTI192029", "PARTI193039"], "1940": ["PARTI194049"],
             "1950": ["PARTI195059"], "1960": ["PARTI196069"], "1970": ["PARTI197079"], "1980": ["PARTI198089"],
             "1990": ["PARTI199099"], "2000": ["PARTI200009"], "2010": ["PARTI201019"], "2020": ["PARTI202029"]}
    i = I[KEY].copy()
    for d, cs in icols.items():
        i["dec_" + d] = num(I, cs).sum(axis=1).values
    i = i.groupby(KEY).sum().reset_index()
    l = L[KEY].copy()
    l["hca_mi"] = num(L, ["PARTLSEGMILESTOTALON"]).values.ravel()
    l = l.groupby(KEY).sum().reset_index()
    fr = F[KEY].copy()
    fr["ili_mi"] = num(F, ["PARTF1A", "PARTF1B", "PARTF1C", "PARTF1D"]).sum(axis=1).values
    fr["ili_repairs"] = num(F, ["PARTF2B", "PARTF2CTOT"]).sum(axis=1).values
    fr = fr.groupby(KEY).sum().reset_index()
    out = p
    for t in (i, size_parts(H), l, fr):
        out = out.merge(t, on=KEY, how="left")
    out["system"] = "HL"
    return out


def load_gt(data, y):
    f = f"{data}/{GT_DIR}/annual_gas_transmission_gathering_{y}.xlsx"
    s = pd.read_excel(f, sheet_name=["GT AR Part F to G", "GT AR Part H", "GT AR Part J", "GT AR Part L", "GT AR Part M", "GT AR Part P"], header=2)
    P, J, H, L, M, F = (s["GT AR Part P"], s["GT AR Part J"], s["GT AR Part H"], s["GT AR Part L"], s["GT AR Part M"], s["GT AR Part F to G"])
    p = P[KEY].copy()
    v = num(P, ["PARTPTONCPB", "PARTPTONCPC", "PARTPTONCUB", "PARTPTONCUC", "PARTPTONCI", "PARTPTONWI", "PARTPTONTOTAL"])
    p[["cp_bare", "cp_coated", "unprot_bare", "unprot_coated", "unprot_other1", "unprot_other2", "miles_on"]] = v.values
    p = p.groupby(KEY).sum().reset_index()
    jm = {"UNK": "UNKWN", "PRE40": "PRE1940", "1940": "194049", "1950": "195059", "1960": "196069", "1970": "197079",
          "1980": "198089", "1990": "199099", "2000": "200009", "2010": "201019", "2020": "202029"}
    j = J[KEY].copy()
    for d, c in jm.items():
        j["dec_" + d] = num(J, ["PARTJTON" + c]).values.ravel()
    j = j.groupby(KEY).sum().reset_index()
    l = L[KEY].copy()
    lv = num(L, ["PARTLTRONHCA", "PARTLTONC3", "PARTLTONC4"])
    l["hca_mi"] = lv["PARTLTRONHCA"].values
    l["class34_mi"] = (lv["PARTLTONC3"] + lv["PARTLTONC4"]).values
    l = l.groupby(KEY).sum().reset_index()
    mc = [c for c in M.columns if re.fullmatch(r"PARTMTC[A-Z]+ONHCA", str(c))]
    m = M[KEY].copy()
    m["leaks_hca"] = num(M, mc).sum(axis=1).values
    m = m.groupby(KEY).sum().reset_index()
    fr = F[KEY].copy()
    fr["ili_mi"] = num(F, ["PARTF1A", "PARTF1B", "PARTF1C", "PARTF1D"]).sum(axis=1).values
    fr = fr.groupby(KEY).sum().reset_index()
    out = p
    for t in (j, size_parts(H), l, m, fr):
        out = out.merge(t, on=KEY, how="left")
    out["system"] = "GT"
    return out


def load_incidents(data, log):
    hl = pd.read_excel(f"{data}/{INC_DIR}/hl2010toPresent.xlsx", sheet_name="hl2010toPresent")
    gt = pd.read_excel(f"{data}/{INC_DIR}/gtggungs2010toPresent.xlsx", sheet_name="gtggungs2010toPresent")

    def clean(df, sysn):
        d = df.copy(); n0 = len(d)
        if sysn == "GT":
            d = d[d.SYSTEM_TYPE.str.startswith("GT")]
            log.append((sysn, "not gas transmission (gathering/storage)", n0 - len(d))); n0 = len(d)
        d = d[d.ON_OFF_SHORE == "ONSHORE"]; log.append((sysn, "offshore", n0 - len(d))); n0 = len(d)
        d = d[d.IYEAR.between(2010, 2025)]; log.append((sysn, "incident year 2026 (partial)", n0 - len(d)))
        d["STATE_NAME"] = d.ONSHORE_STATE_ABBREVIATION.map(ST)
        log.append((sysn, "no onshore state", int(d.STATE_NAME.isna().sum())))
        d = d[d.STATE_NAME.notna()].copy()
        d["cause"] = d.MAP_EIGHT_CAUSE; d["subcause"] = d.MAP_EIGHT_SUBCAUSE
        d["integrity"] = d.cause.isin(["CORROSION", "MATERIAL FAILURE OF PIPE OR WELD", "EQUIPMENT FAILURE"])
        d["corr_mat"] = d.cause.isin(["CORROSION", "MATERIAL FAILURE OF PIPE OR WELD"])
        d["line_pipe"] = d.SYSTEM_PART_INVOLVED.str.contains("PIPELINE", na=False)
        d["significant"] = d.SIGNIFICANT.eq("YES")
        d["cost_cur"] = pd.to_numeric(d.TOTAL_COST_CURRENT, errors="coerce")
        d["inst_year"] = pd.to_numeric(d.INSTALLATION_YEAR, errors="coerce")
        d["coating"] = d.PIPE_COATING_TYPE if "PIPE_COATING_TYPE" in d else np.nan
        d["system"] = sysn; d["year"] = d.IYEAR.astype(int); d["OPERATOR_ID"] = d.OPERATOR_ID.astype(int)
        return d[["system", "OPERATOR_ID", "STATE_NAME", "year", "cause", "subcause", "integrity", "corr_mat",
                  "line_pipe", "significant", "cost_cur", "inst_year", "coating"]]
    return pd.concat([clean(hl, "HL"), clean(gt, "GT")], ignore_index=True)


# ---------------------------------------------------------------- panel
def build_panel(ar, inc):
    pan = ar[((ar.system == "HL") & (ar.REPORT_YEAR >= 2014)) | ((ar.system == "GT") & (ar.REPORT_YEAR >= 2012))].copy()
    pan = pan[~pan.STATE_NAME.astype(str).str.startswith("OCS")]
    pan = pan[pan.miles_on > 0.5].rename(columns={"REPORT_YEAR": "year"})
    pan["OPERATOR_ID"] = pan.OPERATOR_ID.astype(int)
    keys = ["system", "OPERATOR_ID", "STATE_NAME", "year"]
    g = lambda m: inc[m].groupby(keys).size()
    cnt = pd.DataFrame({"n_int": g(inc.integrity), "n_cm": g(inc.corr_mat), "n_all": g(inc.integrity | ~inc.integrity),
                        "n_sig_int": g(inc.integrity & inc.significant)}).fillna(0).reset_index()

    def lagjoin(df, shift, suffix):
        c = cnt.copy(); c["year"] = c["year"] - shift
        return df.merge(c.rename(columns={k: k + suffix for k in ["n_int", "n_cm", "n_all", "n_sig_int"]}), on=keys, how="left")
    pan = lagjoin(pan, 1, "_next")
    for k in (0, -1, -2):
        pan = lagjoin(pan, k, f"_l{-k}")
    for c in [c for c in pan.columns if c.startswith("n_")]:
        pan[c] = pan[c].fillna(0)
    pan["hist_int_3y"] = pan[["n_int_l0", "n_int_l1", "n_int_l2"]].sum(axis=1)
    pan["hist_all_3y"] = pan[["n_all_l0", "n_all_l1", "n_all_l2"]].sum(axis=1)
    op = pan.groupby(["system", "OPERATOR_ID", "year"]).agg(op_miles=("miles_on", "sum"), op_states=("STATE_NAME", "nunique"),
                                                            op_hist=("hist_int_3y", "sum")).reset_index()
    pan = pan.merge(op, on=["system", "OPERATOR_ID", "year"])
    pan["op_hist_rate"] = pan.op_hist / (pan.op_miles / 1000)
    dec_cols = [c for c in pan.columns if c.startswith("dec_")]
    dt = pan[dec_cols].sum(axis=1).replace(0, np.nan)
    for c in dec_cols:
        pan["sh_" + c] = pan[c] / dt
    pan["sh_pre1970"] = pan[["dec_PRE40", "dec_1940", "dec_1950", "dec_1960"]].sum(axis=1) / dt
    mid = {"PRE40": 1930, "1940": 1945, "1950": 1955, "1960": 1965, "1970": 1975, "1980": 1985, "1990": 1995,
           "2000": 2005, "2010": 2015, "2020": 2022}
    known = pan[["dec_" + k for k in mid]].sum(axis=1).replace(0, np.nan)
    pan["pipe_age"] = pan.year - sum(pan["dec_" + k] * v for k, v in mid.items()) / known
    m = pan.miles_on
    pan["sh_bare"] = (pan.cp_bare + pan.unprot_bare) / m
    pan["sh_unprotected"] = (pan.unprot_bare + pan.unprot_coated) / m
    pan["mean_nps"] = pan.nps_x_mi / pan.mi_size.replace(0, np.nan)
    pan["sh_ge20in"] = pan.mi_ge20 / pan.mi_size.replace(0, np.nan)
    pan["sh_hca"] = (pan.hca_mi / m).clip(0, 1.5)
    pan["sh_class34"] = pan.class34_mi / m
    pan["sh_ili"] = (pan.ili_mi / m).clip(0, 5)
    pan["ili_repairs_per100mi"] = np.where(pan.system == "HL", pan.ili_repairs / m * 100, np.nan)
    pan["leaks_hca_per100mi"] = np.where(pan.system == "GT", pan.leaks_hca / pan.hca_mi.replace(0, np.nan) * 100, np.nan)
    for c in ["CRUDE", "RPP", "HVL", "CO2"]:
        pan["sh_" + c] = np.where(pan.system == "HL", pan["mi_" + c] / m, np.nan)
    pan["log_miles"] = np.log1p(m); pan["log_op_miles"] = np.log1p(pan.op_miles)
    pan["is_HL"] = (pan.system == "HL").astype(int)
    pan["log_ili_rep"] = np.log1p(pan.ili_repairs_per100mi)
    pan["log_leaks"] = np.log1p(pan.leaks_hca_per100mi)
    return pan


FEATS = ["is_HL", "log_miles", "log_op_miles", "op_states", "pipe_age", "sh_pre1970", "sh_dec_UNK", "sh_dec_2010",
         "sh_bare", "sh_unprotected", "mean_nps", "sh_ge20in", "sh_hca", "sh_class34", "sh_ili", "log_ili_rep",
         "log_leaks", "sh_CRUDE", "sh_RPP", "sh_HVL", "sh_CO2", "hist_int_3y", "hist_all_3y", "n_int_l0", "op_hist_rate"]
HIST = ["hist_int_3y", "hist_all_3y", "n_int_l0", "op_hist_rate"]


# ---------------------------------------------------------------- helpers
def pci(k, e):
    lo = chi2.ppf(0.025, 2 * k) / 2 if k > 0 else 0.0
    hi = chi2.ppf(0.975, 2 * k + 2) / 2
    return k / e, lo / e, hi / e


def fit(df, feats, target="n_int_next", iters=ITERS):
    m = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=iters, max_leaf_nodes=15,
                                      min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=0)
    m.fit(df[feats], df[target] / df.miles_on, sample_weight=df.miles_on)
    return m


def pred(m, df, feats):
    return m.predict(df[feats]) * df.miles_on.values


def capture(y, p, frac=0.10):
    k = int(np.ceil(frac * len(y)))
    idx = np.argsort(-p, kind="stable")[:k]
    return y[idx].sum() / y.sum()


# ---------------------------------------------------------------- main
def main(data, out):
    os.makedirs(f"{out}/figures", exist_ok=True); os.makedirs(f"{out}/tables", exist_ok=True); os.makedirs(f"{out}/app", exist_ok=True)
    T = f"{out}/tables"
    log = []
    print("loading incidents"); inc = load_incidents(data, log)
    print("loading annual reports (takes a few minutes)")
    ar = pd.concat([f(data, y) for y in YEARS for f in (load_hl, load_gt)], ignore_index=True)
    pan = build_panel(ar, inc)

    # ---- failure rates by decade installed (line pipe)
    dec_edges = [("PRE40", 0, 1939), ("1940", 1940, 1949), ("1950", 1950, 1959), ("1960", 1960, 1969), ("1970", 1970, 1979),
                 ("1980", 1980, 1989), ("1990", 1990, 1999), ("2000", 2000, 2009), ("2010", 2010, 2019), ("2020", 2020, 2029)]
    win = {"HL": (2014, 2024), "GT": (2012, 2024)}
    rows = []
    for sysn, (y0, y1) in win.items():
        ex = pan[(pan.system == sysn) & pan.year.between(y0, y1)]
        ii = inc[(inc.system == sysn) & inc.year.between(y0, y1) & inc.line_pipe]
        for grp, mask in [("Corrosion", ii.cause == "CORROSION"), ("Pipe/weld material", ii.cause == "MATERIAL FAILURE OF PIPE OR WELD"), ("All integrity", ii.integrity)]:
            for d, a, b in dec_edges:
                k = int((mask & ii.inst_year.between(a, b)).sum()); e = ex["dec_" + d].sum() / 1000
                rows.append((sysn, grp, d, k, e, *pci(k, e)))
    rates = pd.DataFrame(rows, columns=["system", "cause", "decade", "incidents", "k_mile_years", "rate_per_1000mi_yr", "lo95", "hi95"])
    rates.to_csv(f"{T}/failure_rates_by_decade.csv", index=False)

    # ---- coating (gas, external corrosion, line pipe)
    gti = inc[(inc.system == "GT") & inc.year.between(2012, 2024) & (inc.cause == "CORROSION") & inc.line_pipe & (inc.subcause == "EXTERNAL")]
    k_bare = int((gti.coating == "NONE").sum()); k_coat = int(gti.coating.notna().sum() - k_bare)
    exg = pan[(pan.system == "GT") & pan.year.between(2012, 2024)]
    e_bare = (exg.cp_bare + exg.unprot_bare).sum() / 1000; e_coat = (exg.cp_coated + exg.unprot_coated).sum() / 1000
    cb, cc = pci(k_bare, e_bare), pci(k_coat, e_coat)
    n = k_bare + k_coat
    p_lo = beta.ppf(0.025, k_bare, n - k_bare + 1); p_hi = beta.ppf(0.975, k_bare + 1, n - k_bare)
    rr = cb[0] / cc[0]; rr_lo = p_lo / (1 - p_lo) * e_coat / e_bare; rr_hi = p_hi / (1 - p_hi) * e_coat / e_bare
    pd.DataFrame([("bare", k_bare, e_bare, *cb), ("coated", k_coat, e_coat, *cc)],
                 columns=["coating", "incidents", "k_mile_years", "rate", "lo95", "hi95"]).assign(rate_ratio=rr, rr_lo=rr_lo, rr_hi=rr_hi).to_csv(f"{T}/gas_external_corrosion_by_coating.csv", index=False)

    # ---- failure mode by location
    ii = inc[inc.integrity & (((inc.system == "HL") & inc.year.between(2014, 2024)) | ((inc.system == "GT") & inc.year.between(2012, 2024)))].copy()
    ii["where"] = np.where(ii.line_pipe, "Line pipe", "Stations, tanks, terminals")
    ii["mode"] = np.select([ii.subcause.eq("EXTERNAL") & ii.cause.eq("CORROSION"), ii.subcause.eq("INTERNAL") & ii.cause.eq("CORROSION"),
                            ii.cause.eq("MATERIAL FAILURE OF PIPE OR WELD"), ii.cause.eq("EQUIPMENT FAILURE")],
                           ["External corrosion", "Internal corrosion", "Pipe/weld material", "Equipment failure"], "Other corrosion")
    mix = ii.groupby(["system", "where", "mode"]).size().unstack("mode").fillna(0).astype(int)
    mix.to_csv(f"{T}/integrity_incident_mix.csv")

    # ---- model: train <=2019, test 2020-2023
    P = pan[pan.year <= 2023].copy()
    tr = P[P.year <= 2019].copy(); te = P[P.year.between(2020, 2023)].copy()
    model = fit(tr, FEATS); te["p_model"] = pred(model, te, FEATS)
    nat = tr.groupby("system").apply(lambda d: d.n_int_next.sum() / d.miles_on.sum())
    te["p_national"] = te.system.map(nat) * te.miles_on
    bins = [-1, 10, 20, 30, 40, 50, 60, 200]
    tr["agebin"] = pd.cut(tr.pipe_age, bins).astype(str); te["agebin"] = pd.cut(te.pipe_age, bins).astype(str)
    ager = tr.groupby(["system", "agebin"]).apply(lambda d: d.n_int_next.sum() / d.miles_on.sum())
    te["p_age"] = [ager.get((s, b), nat[s]) * mi for s, b, mi in te[["system", "agebin", "miles_on"]].values]
    HFE = ["is_HL", "log_miles"] + HIST
    te["p_hist"] = pred(fit(tr, HFE), te, HFE)
    FNOH = [f for f in FEATS if f not in HIST]
    mnh = fit(tr, FNOH); te["p_nohist"] = pred(mnh, te, FNOH)
    y = te.n_int_next.values
    cols_ = ["p_model", "p_nohist", "p_hist", "p_age", "p_national"]
    names = {"p_model": "Gradient boosting (all features)", "p_nohist": "Same model without incident history",
             "p_hist": "History only (size + past incidents)", "p_age": "Pipe-age rate", "p_national": "National rate per mile"}
    res = pd.DataFrame([(names[c], capture(y, te[c].values), capture(y, te[c].values, 0.05),
                         mean_poisson_deviance(y, np.maximum(te[c].values, 1e-9)), te[c].sum() / y.sum()) for c in cols_],
                       columns=["method", "top10_capture", "top5_capture", "poisson_deviance", "pred_over_actual"])
    res.to_csv(f"{T}/test_metrics_2020_2023.csv", index=False)
    rng = np.random.default_rng(42)
    ops = te.OPERATOR_ID.values; uops = np.unique(ops); idx_by = {o: np.where(ops == o)[0] for o in uops}
    boot = np.zeros((1000, len(cols_)))
    for b in range(1000):
        ix = np.concatenate([idx_by[o] for o in rng.choice(uops, len(uops), replace=True)])
        boot[b] = [capture(y[ix], te[c].values[ix]) for c in cols_]
    ci = pd.DataFrame({"method": cols_, "capture": [capture(y, te[c].values) for c in cols_],
                       "lo": np.percentile(boot, 2.5, 0), "hi": np.percentile(boot, 97.5, 0)})
    ci.to_csv(f"{T}/top10_capture_bootstrap.csv", index=False)
    d_mn = boot[:, 0] - boot[:, 4]; d_nh = boot[:, 1] - boot[:, 4]
    sens = []
    for tgt in ["n_cm_next", "n_sig_int_next"]:
        mm = fit(tr, FEATS, target=tgt); ys = te[tgt].values
        pn = te.system.map(tr.groupby("system").apply(lambda d_: d_[tgt].sum() / d_.miles_on.sum())) * te.miles_on
        sens.append((tgt, int(ys.sum()), capture(ys, pred(mm, te, FEATS)), capture(ys, pn.values)))
    sens = pd.DataFrame(sens, columns=["target", "test_incidents", "model_top10", "national_top10"])
    sens.to_csv(f"{T}/sensitivity_targets.csv", index=False)
    rngp = np.random.default_rng(0); base_d = mean_poisson_deviance(y, np.maximum(te.p_model, 1e-9)); imp = []
    for f in FEATS:
        ds = []
        for _ in range(10):
            t2 = te.copy(); t2[f] = rngp.permutation(t2[f].values)
            ds.append(mean_poisson_deviance(y, np.maximum(pred(model, t2, FEATS), 1e-9)) - base_d)
        imp.append((f, np.mean(ds), np.std(ds)))
    pd.DataFrame(imp, columns=["feature", "deviance_increase", "sd"]).sort_values("deviance_increase", ascending=False).to_csv(f"{T}/permutation_importance.csv", index=False)

    # ---- consequence and forward 2025 ranking
    ic = inc[inc.integrity].merge(pan[["system", "OPERATOR_ID", "STATE_NAME", "year", "sh_hca"]], on=["system", "OPERATOR_ID", "STATE_NAME", "year"], how="inner")
    ic = ic[ic.cost_cur.notna() & (ic.cost_cur > 0)].copy()
    ic["cost_w"] = ic.cost_cur.clip(upper=ic.cost_cur.quantile(0.99))
    hcag = lambda s: pd.cut(s.fillna(0), [-0.01, 0.0001, 0.4, 10], labels=["No HCA exposure", "HCA <40%", "HCA >=40%"]).astype(str)
    ic["hca_grp"] = hcag(ic.sh_hca)
    cons = ic[ic.year <= 2023].groupby(["system", "hca_grp"]).agg(n=("cost_w", "size"), mean_cost_w=("cost_w", "mean"), median_cost=("cost_cur", "median")).reset_index()
    cons.to_csv(f"{T}/consequence_cost_by_group.csv", index=False)
    fin = fit(pan[pan.year <= 2023], FEATS)
    calib = te.n_int_next.sum() / te.p_model.sum()
    f24 = pan[pan.year == 2024].copy()
    f24["lam"] = pred(fin, f24, FEATS) * calib
    f24["p_fail"] = 1 - np.exp(-f24.lam)
    f24["hca_grp"] = hcag(f24.sh_hca)
    f24 = f24.merge(cons[["system", "hca_grp", "mean_cost_w"]], on=["system", "hca_grp"], how="left")
    f24["exp_loss"] = f24.lam * f24.mean_cost_w
    f24["lik_cat"] = pd.cut(f24.p_fail, [0, 0.01, 0.05, 0.20, 0.50, 1.0], labels=range(1, 6), include_lowest=True).astype(int)
    f24["cons_exposure"] = np.where(f24.system == "GT", np.fmax(f24.sh_hca.fillna(0), f24.sh_class34.fillna(0)), f24.sh_hca.fillna(0)).clip(0, 1)
    f24["con_cat"] = pd.cut(f24.cons_exposure, [-0.01, 0.0001, 0.10, 0.30, 0.60, 1.01], labels=range(1, 6)).astype(int)
    f24["risk_score"] = f24.lik_cat * f24.con_cat
    f24["risk_band"] = pd.cut(f24.risk_score, [0, 4, 9, 14, 25], labels=["Low", "Medium", "High", "Very high"])
    bands = ["Low", "Medium", "High", "Very high"]
    g_ = f24.groupby("risk_band", observed=True).agg(rows=("year", "size"), miles=("miles_on", "sum"), inc2025=("n_int_next", "sum")).loc[bands]
    g_["per_1000mi"] = g_.inc2025 / (g_.miles / 1000)
    ct = pd.crosstab(f24.lik_cat, f24.con_cat)
    rs = np.random.default_rng(2026); uo = np.array(sorted(pan.OPERATOR_ID.unique())); perm = rs.permutation(len(uo))
    opmap = {o: f"Operator {perm[i] + 1:04d}" for i, o in enumerate(uo)}
    f24["operator_anon"] = f24.OPERATOR_ID.map(opmap)
    rmiles = lambda m: float(round(m, -1)) if m >= 100 else float(max(10, round(m, -1)))
    rk_cols = ["system", "STATE_NAME", "miles_on", "pipe_age", "sh_pre1970", "sh_bare", "mean_nps", "cons_exposure", "lam", "p_fail",
               "lik_cat", "con_cat", "risk_score", "risk_band", "mean_cost_w", "exp_loss", "n_int_next"]
    rk = f24.sort_values(["risk_score", "exp_loss"], ascending=False)
    rk[["OPERATOR_ID", "operator_anon"] + rk_cols].to_csv(f"{T}/risk_ranking_2025_LOCAL.csv", index=False)
    pub = rk[["operator_anon"] + rk_cols].rename(columns={"n_int_next": "actual_2025_incidents"}).copy()
    pub["miles_on"] = [rmiles(m) for m in pub.miles_on]
    pub.to_csv(f"{T}/risk_ranking_2025_anonymised.csv", index=False)
    keep = ["system", "OPERATOR_ID", "STATE_NAME", "year", "miles_on", "pipe_age", "sh_pre1970", "sh_bare", "sh_unprotected", "mean_nps",
            "sh_hca", "sh_class34", "sh_ili", "ili_repairs_per100mi", "leaks_hca_per100mi", "sh_CRUDE", "sh_RPP", "sh_HVL", "sh_CO2",
            "hist_int_3y", "op_hist_rate", "n_int_next", "n_cm_next", "n_sig_int_next"]
    pan[keep].to_csv(f"{T}/operator_state_year_panel_LOCAL.csv", index=False)
    pd.DataFrame(log, columns=["system", "excluded", "rows"]).to_csv(f"{T}/exclusion_log.csv", index=False)
    with zipfile.ZipFile(f"{T}/pipeline_model_tables.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(T)):
            if f.endswith(".csv") and "LOCAL" not in f: z.write(f"{T}/{f}", f)
    with zipfile.ZipFile(f"{T}/pipeline_model_tables_LOCAL_with_operator_ids.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(T)):
            if f.endswith(".csv"): z.write(f"{T}/{f}", f)
    app = pub.rename(columns={"operator_anon": "op", "STATE_NAME": "state"})[
        ["op", "system", "state", "miles_on", "pipe_age", "sh_pre1970", "sh_bare", "mean_nps", "cons_exposure", "p_fail",
         "lik_cat", "con_cat", "risk_score", "risk_band", "exp_loss", "lam"]].copy()
    app["risk_band"] = app.risk_band.astype(str)
    for c, dp in [("pipe_age", 1), ("sh_pre1970", 3), ("sh_bare", 3), ("mean_nps", 1), ("cons_exposure", 3), ("p_fail", 3), ("exp_loss", 0), ("lam", 3)]:
        app[c] = app[c].round(dp)
    nat25 = capture(f24.n_int_next.values, (f24.system.map(nat) * f24.miles_on).values)
    meta = {"calib": round(float(calib), 3), "test": {"model": round(float(ci.capture[0]), 3), "national": round(float(ci.capture[4]), 3)},
            "check2025": {"pred": round(float(f24.lam.sum())), "actual": int(f24.n_int_next.sum()),
                          "top10": round(float(capture(f24.n_int_next.values, f24.lam.values)), 3), "national_top10": round(float(nat25), 3)},
            "bands": {b: {"systems": int(g_.loc[b, "rows"]), "inc": int(g_.loc[b, "inc2025"]), "per1000": round(float(g_.loc[b, "per_1000mi"]), 3)} for b in bands}}
    json.dump({"meta": meta, "rows": json.loads(app.to_json(orient="records"))}, open(f"{out}/app/risk_data.json", "w"))

    S = dict(rates=rates, mix=mix, cb=cb, cc=cc, k_bare=k_bare, k_coat=k_coat, e_bare=e_bare, e_coat=e_coat, rr=rr, rr_lo=rr_lo, rr_hi=rr_hi,
             te=te, ci=ci, res=res, d_mn=d_mn, d_nh=d_nh, sens=sens, calib=calib, f24=f24, g_=g_, ct=ct, meta=meta, P=P, tr=tr)
    make_figures(out, S)
    make_memo(out, S)
    summary = {"rows_model": len(P), "train_rows": len(tr), "train_inc": int(tr.n_int_next.sum()), "test_rows": len(te),
               "test_inc": int(te.n_int_next.sum()), "capture": ci.set_index("method").capture.round(4).to_dict(),
               "model_minus_national": round(float(ci.capture[0] - ci.capture[4]), 4), "rate_ratio_bare": round(float(rr), 2), **meta}
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


# ---------------------------------------------------------------- figures
def make_figures(out, S):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "legend.frameon": False, "axes.titlelocation": "left"})
    F = f"{out}/figures"
    letter = lambda ax, s, dx=-0.18: ax.text(dx, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    rates = S["rates"]
    labs = ["<1940", "1940s", "1950s", "1960s", "1970s", "1980s", "1990s", "2000s", "2010s"]
    decs = ["PRE40", "1940", "1950", "1960", "1970", "1980", "1990", "2000", "2010"]
    series = [("All integrity", "#1f3b73", "o-"), ("Corrosion", "#a37b5c", "s--"), ("Pipe/weld material", "#4f7a5a", "^--")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True); x = np.arange(len(decs))
    for ax, (sysn, title) in zip(axes, [("HL", "Liquid lines: new and old pipe fail most"), ("GT", "Gas transmission: failures rise with age")]):
        for j, (s, c, f) in enumerate(series):
            r = rates[(rates.system == sysn) & (rates.cause == s)].set_index("decade").loc[decs]
            ax.errorbar(x + (j - 1) * 0.18, r.rate_per_1000mi_yr, yerr=[r.rate_per_1000mi_yr - r.lo95, r.hi95 - r.rate_per_1000mi_yr],
                        fmt=f, color=c, ms=4 if j == 0 else 3.5, lw=1.4 if j == 0 else 0.9, elinewidth=0.7, capsize=0, label=s)
        ax.set_xticks(x); ax.set_xticklabels(labs, rotation=45, ha="right"); ax.set_xlabel("Decade pipe was installed")
        ax.set_title(title); ax.set_ylim(0, None)
    axes[0].set_ylabel("Line-pipe incidents per\n1,000 mile-years"); axes[1].legend(loc="upper right")
    letter(axes[0], "a"); letter(axes[1], "b", -0.08); fig.tight_layout(w_pad=2.0)
    fig.savefig(f"{F}/fig_failure_by_decade.png"); plt.close(fig)

    mix = S["mix"]; modes = ["External corrosion", "Internal corrosion", "Pipe/weld material", "Equipment failure"]
    mcol = {"External corrosion": "#8c510a", "Internal corrosion": "#d8b365", "Pipe/weld material": "#5ab4ac", "Equipment failure": "#9a9a9a"}
    hatch = {"External corrosion": "", "Internal corrosion": "///", "Pipe/weld material": "...", "Equipment failure": "xx"}
    rowsm = [("HL", "Line pipe"), ("HL", "Stations, tanks, terminals"), ("GT", "Line pipe"), ("GT", "Stations, tanks, terminals")]
    ylab = ["Liquid: line pipe", "Liquid: stations, tanks", "Gas: line pipe", "Gas: stations"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.7, 1]}); yy = np.arange(4)[::-1]
    for yv, (s, w) in zip(yy, rowsm):
        left = 0; tot = mix.loc[(s, w)].sum()
        for md in modes:
            v = mix.loc[(s, w)].get(md, 0)
            a1.barh(yv, v / tot * 100, left=left, color=mcol[md], hatch=hatch[md], edgecolor="white", lw=0.5, label=md if yv == yy[0] else None)
            left += v / tot * 100
        a1.text(101, yv, f"n={tot:,}", va="center", fontsize=7)
    a1.set_yticks(yy); a1.set_yticklabels(ylab); a1.set_xlim(0, 100); a1.set_xlabel("Share of integrity incidents (%)")
    a1.set_title("Stations fail by equipment; pipe by corrosion and defects", x=-0.35)
    a1.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.4, -0.3))
    for i, (nm, (r, lo, hi), k) in enumerate([("Bare", S["cb"], S["k_bare"]), ("Coated", S["cc"], S["k_coat"])]):
        a2.errorbar(i, r, yerr=[[r - lo], [hi - r]], fmt="o", color="#1f3b73" if i == 0 else "#7f8fa6", ms=5, elinewidth=1, capsize=0)
        a2.text(i + 0.12, r + 0.02, f"{r:.3f}\n({k} incidents)", va="bottom", fontsize=7)
    a2.set_xticks([0, 1]); a2.set_xticklabels(["Bare", "Coated"]); a2.set_xlim(-0.5, 1.9); a2.set_ylim(0, 0.36)
    a2.set_ylabel("External corrosion per\n1,000 mile-years"); a2.set_title(f"Gas: bare pipe ~{S['rr']:.0f}x coated")
    fig.tight_layout(w_pad=3); letter(a1, "a", -0.45); letter(a2, "b", -0.42)
    fig.savefig(f"{F}/fig_cause_and_coating.png"); plt.close(fig)

    ci = S["ci"].set_index("method"); te = S["te"]
    lab3 = {"p_model": "Boosting, all features", "p_hist": "Size + incident history", "p_nohist": "Boosting, no history",
            "p_age": "Pipe-age rate", "p_national": "National rate per mile"}
    order = ["p_model", "p_hist", "p_nohist", "p_age", "p_national"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.25, 1]}); yv = np.arange(5)[::-1]
    for yi, mth in zip(yv, order):
        r = ci.loc[mth]; c = "#1f3b73" if mth == "p_model" else ("#4a7ab0" if mth in ("p_hist", "p_nohist") else "#8a8a8a")
        a1.errorbar(r.capture * 100, yi, xerr=[[(r.capture - r.lo) * 100], [(r.hi - r.capture) * 100]], fmt="o", color=c, ms=5, elinewidth=1, capsize=0)
        a1.text(r.hi * 100 + 1, yi, f"{r.capture * 100:.1f}%", va="center", fontsize=7)
    a1.set_yticks(yv); a1.set_yticklabels([lab3[m] for m in order]); a1.set_xlim(50, 86)
    a1.set_xlabel("Incidents in top 10% of systems (%)"); a1.set_title("Incident history drives most of the gain")
    te = te.copy(); te["dec"] = pd.qcut(te.p_model.rank(method="first"), 10, labels=False)
    cal = te.groupby("dec").agg(pred=("p_model", "sum"), act=("n_int_next", "sum")); pos = cal.act > 0
    a2.plot(cal.pred[pos], cal.act[pos], "o-", color="#1f3b73", ms=4, lw=1)
    if (~pos).any():
        a2.plot(cal.pred[~pos], [1.0] * int((~pos).sum()), "o", mfc="white", mec="#1f3b73", ms=4)
        a2.text(cal.pred[~pos].max() * 1.3, 1.0, "0 actual", fontsize=7, va="center")
    mx = cal.pred.max() * 1.3
    a2.plot([0.3, mx], [0.3, mx], ls=":", color="#6b6b6b", lw=0.8); a2.text(150, 420, "perfect\ncalibration", fontsize=7, color="#6b6b6b", ha="right")
    a2.set_xscale("log"); a2.set_yscale("log"); a2.set_ylim(0.7, 2000); a2.set_xlim(0.3, mx)
    a2.set_xlabel("Predicted incidents per decile"); a2.set_ylabel("Actual incidents"); a2.set_title("Ranks well; over-predicts ~15%")
    fig.tight_layout(w_pad=2.5); letter(a1, "a", -0.5); letter(a2, "b", -0.3)
    fig.savefig(f"{F}/fig_model_vs_baselines.png"); plt.close(fig)

    band_col = {"Low": "#e8eef5", "Medium": "#b9cbe0", "High": "#6f93bf", "Very high": "#1f3b73"}; ct = S["ct"]; g_ = S["g_"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.15, 1]})
    for li in range(1, 6):
        for cj in range(1, 6):
            sc = li * cj; band = "Low" if sc <= 4 else "Medium" if sc <= 9 else "High" if sc <= 14 else "Very high"
            a1.add_patch(plt.Rectangle((cj - 0.5, li - 0.5), 1, 1, color=band_col[band], ec="white", lw=1))
            nn = ct.loc[li, cj] if (li in ct.index and cj in ct.columns) else 0
            a1.text(cj, li, f"{nn}", ha="center", va="center", fontsize=7, color="white" if band in ("High", "Very high") else "black")
    a1.set_xlim(0.5, 5.5); a1.set_ylim(0.5, 5.5); a1.set_xticks(range(1, 6)); a1.set_yticks(range(1, 6))
    a1.set_xticklabels(["0%", "<10%", "10-30%", "30-60%", ">60%"]); a1.set_yticklabels(["<1%", "1-5%", "5-20%", "20-50%", ">50%"])
    a1.set_xlabel("Consequence: share of miles near HCAs\n(gas: or class 3-4)"); a1.set_ylabel("Chance of an integrity incident\nin 2025 (model)")
    a1.set_title(f"{int(ct.values.sum()):,} systems on a 5x5 risk matrix")
    for s in a1.spines.values(): s.set_visible(False)
    bands = ["Low", "Medium", "High", "Very high"]
    a2.barh(range(4), g_.per_1000mi, color=[band_col[b] for b in bands], edgecolor="#1f3b73", lw=0.6)
    for i, b in enumerate(bands):
        a2.text(g_.per_1000mi[b] + 0.02, i, f"{g_.per_1000mi[b]:.2f}  ({int(g_.inc2025[b])} incidents, {int(g_['rows'][b])} systems)", va="center", fontsize=7)
    a2.set_yticks(range(4)); a2.set_yticklabels(bands); a2.set_xlim(0, 1.6)
    a2.set_xlabel("Actual 2025 integrity incidents\nper 1,000 miles")
    ratio = g_.per_1000mi["Very high"] / g_.per_1000mi[["Low", "Medium", "High"]].mean()
    a2.set_title(f"Very high band had ~{ratio:.1f}x the rate")
    fig.tight_layout(w_pad=2.5); letter(a1, "a", -0.35); letter(a2, "b", -0.25)
    fig.savefig(f"{F}/fig_risk_matrix.png"); plt.close(fig)


# ---------------------------------------------------------------- memo
def make_memo(out, S):
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Image as RLImage, Table, TableStyle, ListFlowable, ListItem, KeepTogether
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.units import inch
    from PIL import Image
    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Title"], fontSize=16, leading=20, alignment=0, spaceAfter=4)
    SUB = ParagraphStyle("SUB", parent=ss["Normal"], fontSize=9, textColor=colors.HexColor("#555555"), spaceAfter=10)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, leading=15, spaceBefore=10, spaceAfter=4,
                        textColor=colors.HexColor("#1f3b73"), keepWithNext=1)
    BD = ParagraphStyle("BD", parent=ss["Normal"], fontSize=10, leading=13.5, spaceAfter=5)
    BL = ParagraphStyle("BL", parent=BD, spaceAfter=2)
    CAP = ParagraphStyle("CAP", parent=ss["Normal"], fontSize=8, leading=10, textColor=colors.HexColor("#444444"), spaceAfter=8)
    SM = ParagraphStyle("SM", parent=BD, fontSize=8.5, leading=11)

    def bullets(items):
        return ListFlowable([ListItem(Paragraph(t, BL), leftIndent=12) for t in items], bulletType="bullet", start="•", leftIndent=12, bulletFontSize=8)

    def section(title, intro, fig_path, cap, w=6.5):
        im = Image.open(fig_path); h = w * im.size[1] / im.size[0]
        head = [Paragraph(title, H2)] + ([Paragraph(intro, BD)] if intro else [])
        return [KeepTogether(head + [RLImage(fig_path, width=w * inch, height=h * inch), Paragraph(cap, CAP)])]

    F = f"{out}/figures"; rates = S["rates"].set_index(["system", "cause", "decade"])
    rt = lambda s, c, d: rates.loc[(s, c, d), "rate_per_1000mi_yr"]
    ci = S["ci"].set_index("method"); res = S["res"].set_index("method"); meta = S["meta"]; g_ = S["g_"]; f24 = S["f24"]; sens = S["sens"].set_index("target")
    cap_m, cap_n, cap_h, cap_nh = [ci.capture[k] * 100 for k in ["p_model", "p_national", "p_hist", "p_nohist"]]
    gt_old, gt_90 = rt("GT", "All integrity", "PRE40"), rt("GT", "All integrity", "1990")
    hl_10, hl_00 = rt("HL", "All integrity", "2010"), rt("HL", "All integrity", "2000")
    vb = g_.loc["Very high"]; tot25 = meta["check2025"]["actual"]; mix = S["mix"]
    hl_st = mix.loc[("HL", "Stations, tanks, terminals")]; hl_lp = mix.loc[("HL", "Line pipe")]; gt_lp = mix.loc[("GT", "Line pipe")]
    hl_all = int(mix.loc["HL"].values.sum())
    te = S["te"]; ntest = len(te); itest = int(te.n_int_next.sum())
    others = g_.per_1000mi[["Low", "Medium", "High"]]
    st = []
    st += [Paragraph("Where will the next pipeline integrity failure happen?", H1),
           Paragraph("A risk screen for US onshore pipelines built from public PHMSA data &nbsp;·&nbsp; Chinweokem Richard Ahaneku &nbsp;·&nbsp; December 2026", SUB)]
    st += [Paragraph("Summary", H2), bullets([
        "I asked which onshore US pipeline systems are most likely to have an integrity failure next year: corrosion, a failed pipe or weld, or failed equipment. The only inputs are PHMSA's public annual reports and incident files.",
        f"Old gas pipe fails far more often. Pipe laid before 1940 has {gt_old:.2f} integrity incidents per 1,000 mile-years; 1990s pipe has {gt_90:.2f}. Liquid lines follow a bathtub curve: pipe laid in the 2010s fails about twice as often as 2000s pipe ({hl_10:.2f} vs {hl_00:.2f}).",
        f"Bare gas pipe corrodes externally about {S['rr']:.0f} times faster than coated pipe (95% interval {S['rr_lo']:.1f} to {S['rr_hi']:.0f}).",
        f"A gradient boosting model ranked {ntest:,} systems in the test years 2020 to 2023. Its top 10% held {cap_m:.0f}% of the next year's integrity incidents, against {cap_n:.1f}% when ranking by mileage alone. Most of that gain comes from each operator's incident history. Pipe condition data on its own adds {cap_nh - cap_n:.1f} points.",
        f"Applied to 2025, a year it never saw, the model predicted {meta['check2025']['pred']} incidents and {tot25} happened. The {int(vb['rows'])} systems in its 'very high' risk band had {int(vb.inc2025)} of them ({vb.inc2025 / tot25 * 100:.0f}%)."])]
    st += [Paragraph("Question and data", H2), Paragraph("Integrity engineers need to decide where the next inspection or repair dollar goes. Regulators ask the same question when they plan audits. This project tests how far public data can answer it.", BD), bullets([
        "<b>Unit:</b> one operator, in one state, for one system type (hazardous liquid or gas transmission), in one year. That is the finest level PHMSA publishes pipe characteristics at; segment and in-line inspection data are not public.",
        "<b>Features</b> (from annual reports): onshore miles, miles by decade installed, bare and unprotected miles, pipe diameter, miles that could affect high consequence areas (HCAs), gas class 3 and 4 miles, in-line inspection miles, inspection-found repairs (liquid), leaks in HCAs (gas), products carried, operator size, and past incidents.",
        "<b>Target:</b> integrity incidents in the following year, using PHMSA's own cause groups (corrosion, material failure of pipe or weld, equipment failure). Excavation damage, natural forces and operator error are left out, since pipe condition does not drive them.",
        f"<b>Coverage:</b> per-state coating data starts in 2014 for liquid lines and 2012 for gas, so the table runs from those years to 2024. It has {len(S['P']):,} rows up to 2023 with a known next-year outcome. Offshore, gathering and storage incidents are excluded; the exclusion log is in the tables."])]
    st += section("What fails, and where", None, f"{F}/fig_cause_and_coating.png",
                  "Figure 1. (a) Integrity incidents by failure mode and location, liquid 2014 to 2024 and gas transmission 2012 to 2024. (b) Gas transmission external corrosion on line pipe per 1,000 mile-years, by coating, with exact Poisson 95% intervals. Coating comes from the incident reports; exposure from annual report Part P.")
    st += [bullets([
        f"Stations, tanks and terminals account for most liquid incidents ({int(hl_st.sum()):,} of {hl_all:,}). About {hl_st['Equipment failure'] / hl_st.sum() * 100:.0f}% of those are equipment failures such as pumps, fittings and connections. Pipe age cannot explain them, which caps how much any pipe-based feature can predict.",
        f"On liquid line pipe, corrosion (external and internal) is the largest single cause at {(hl_lp['External corrosion'] + hl_lp['Internal corrosion']) / hl_lp.sum() * 100:.0f}%. On gas line pipe, failures of the pipe body or weld lead at {gt_lp['Pipe/weld material'] / gt_lp.sum() * 100:.0f}%, ahead of corrosion at {(gt_lp['External corrosion'] + gt_lp['Internal corrosion']) / gt_lp.sum() * 100:.0f}%.",
        f"Coating matters. Bare gas pipe had {S['cb'][0]:.3f} external corrosion incidents per 1,000 mile-years ({S['k_bare']} incidents); coated pipe had {S['cc'][0]:.3f} ({S['k_coat']} incidents). Bare pipe is a small share of the network (about {S['e_bare'] * 1000:,.0f} of {(S['e_bare'] + S['e_coat']) / 1000:.1f} million mile-years), so this is a strong effect on a small population."])]
    st += section("Pipe age: wear-out in gas, a bathtub curve in liquids", None, f"{F}/fig_failure_by_decade.png",
                  "Figure 2. Line-pipe integrity incidents per 1,000 mile-years by decade the pipe was installed, with exact Poisson 95% intervals. Incidents with unknown installation year are left out; 2020s pipe is omitted because exposure is too small.")
    st += [bullets([
        f"Gas transmission behaves like a classic wear-out curve. The integrity incident rate falls from {gt_old:.2f} for pre-1940 pipe to {gt_90:.2f} for 1990s pipe, more than ten times lower. Corrosion and pipe or weld failures both fall with age.",
        f"Liquid lines show early-life failures as well as wear-out. Corrosion falls steadily from {rt('HL', 'Corrosion', 'PRE40'):.2f} (pre-1940) to {rt('HL', 'Corrosion', '2000'):.2f} (2000s), then rises again to {rt('HL', 'Corrosion', '2010'):.2f} for 2010s pipe. One possible reason is the fast build-out of crude lines during the shale boom; the data cannot test this.",
        "Old pipe that survives today is a selected group: the worst of it has already been replaced. The true age effect is probably stronger than these rates show."])]
    tb = [["Ranking method", "Incidents in top 10%", "95% interval", "Predicted / actual"]]
    names = {"p_model": "Gradient boosting (all features)", "p_hist": "History only (size + past incidents)", "p_nohist": "Same model without incident history",
             "p_age": "Pipe-age rate", "p_national": "National rate per mile"}
    for mth, lbl in [("p_model", "Boosting, all features"), ("p_hist", "Size and incident history only"), ("p_nohist", "Boosting, no incident history"),
                     ("p_age", "Pipe-age rate"), ("p_national", "National rate per mile")]:
        r = ci.loc[mth]
        tb.append([lbl, f"{r.capture * 100:.1f}%", f"{r.lo * 100:.1f} to {r.hi * 100:.1f}%", f"{res.pred_over_actual[names[mth]]:.2f}"])
    t = Table(tb, colWidths=[2.3 * inch, 1.4 * inch, 1.4 * inch, 1.3 * inch])
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "Helvetica", 9), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black), ("LINEBELOW", (0, -1), (-1, -1), 0.4, colors.grey),
                           ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    st += [KeepTogether([Paragraph("Predicting next year's failures", H2),
                         Paragraph("I trained the model on years up to 2019 and tested it on 2020 to 2023, so every test prediction uses only information available at the time. It is a scikit-learn HistGradientBoostingRegressor with Poisson loss, predicting incidents per mile with mileage as the weight. The fair comparison is against simpler ways an integrity team could rank systems.", BD),
                         t, Paragraph(f"Table 1. Test years 2020 to 2023: {ntest:,} systems, {itest:,} next-year integrity incidents. Intervals come from 1,000 bootstrap resamples of operators.", CAP)])]
    im3 = Image.open(f"{F}/fig_model_vs_baselines.png")
    st += [KeepTogether([RLImage(f"{F}/fig_model_vs_baselines.png", width=6.5 * inch, height=6.5 * inch * im3.size[1] / im3.size[0]),
                         Paragraph("Figure 3. (a) Share of test-year incidents captured by the top 10% of systems under each ranking. (b) Predicted vs actual incidents by decile of model prediction (log axes); open markers are deciles with no incidents.", CAP)])]
    st += [bullets([
        f"The model beats ranking by mileage by {cap_m - cap_n:.1f} points (95% interval {np.percentile(S['d_mn'], 2.5) * 100:.1f} to {np.percentile(S['d_mn'], 97.5) * 100:.1f}). That gain is real, but a model given only size and past incidents does just as well ({cap_h:.1f}%).",
        f"Without any incident history, pipe condition data still beats the national rate by {cap_nh - cap_n:.1f} points (interval {np.percentile(S['d_nh'], 2.5) * 100:.1f} to {np.percentile(S['d_nh'], 97.5) * 100:.1f}). The main drivers are operator size, class 3 and 4 share, products carried, HCA exposure and pipe diameter.",
        "Pipe age and bare-pipe share matter a great deal pipe by pipe (Figures 1 and 2), but almost nothing at the operator and state level. Most systems have no bare pipe, and an operator's track record across all its states says more than its pipe vintage.",
        f"The model ranks well but over-predicts the count by about {(res.pred_over_actual[names['p_model']] - 1) * 100:.0f}%, because incidents fell after 2019. Results hold when the target is narrowed to corrosion and pipe or weld failures ({sens.model_top10['n_cm_next'] * 100:.0f}% vs {sens.national_top10['n_cm_next'] * 100:.0f}%) or to PHMSA 'significant' incidents ({sens.model_top10['n_sig_int_next'] * 100:.0f}% vs {sens.national_top10['n_sig_int_next'] * 100:.0f}%)."])]
    st += section("A risk-based inspection ranking for 2025",
                  f"For the forward ranking I refitted the model on all years to 2023 and scored each system's 2024 report. I scaled the forecasts by {S['calib']:.3f}, the actual-to-predicted ratio in the test years. Each system is then placed on a 5 by 5 matrix, as in API RP 580 practice.",
                  f"{F}/fig_risk_matrix.png",
                  "Figure 4. (a) Number of systems in each cell. Likelihood is the model's chance of at least one integrity incident in 2025; consequence is the share of miles that could affect HCAs (gas: the larger of HCA and class 3 and 4 share). Score = likelihood band times consequence band. (b) Actual 2025 incidents per 1,000 miles in each risk band; 2025 outcomes played no part in fitting.")
    st += [bullets([
        f"Out of time, the model is well calibrated: {meta['check2025']['pred']} incidents predicted for 2025, {tot25} reported. Its top 10% of systems caught {meta['check2025']['top10'] * 100:.0f}% of them, against {meta['check2025']['national_top10'] * 100:.0f}% for mileage alone.",
        f"The very high band ({int(vb['rows'])} systems) had {vb.per_1000mi:.2f} integrity incidents per 1,000 miles in 2025, against {others.min():.2f} to {others.max():.2f} in the other bands.",
        "Low and medium bands have similar rates per mile, because the bands also sort by consequence, not only by likelihood. That is intended: a likely failure in empty country can rank below a less likely one near a town.",
        "I tried to model the dollar cost of each incident from system features and it did not work (rank correlation 0.18, against 0.17 from system type alone). Cost depends mostly on where and how a failure happens. The ranking therefore uses HCA exposure for consequence, with expected loss as a secondary figure.",
        "Operators are shown as shuffled labels, and mileage is rounded in the public files. Because the reports are public, a determined reader could still match systems. The ranking reflects model output from aggregate data, not a judgment of any operator."])]
    st += [Paragraph("How this transfers to defence", H2), Paragraph("The data is from oil and gas, but the method is general integrity management. It maps onto defence asset problems in four ways.", BD), bullets([
        "<b>Exposure-normalised failure rates.</b> Dividing failures by miles in service, rather than counting them, is the same move as failures per flight hour or per operating hour in fleet reliability work.",
        "<b>Bathtub and wear-out curves.</b> Figure 2 is the reliability curve used for aircraft structures, naval hulls and military fuel infrastructure: early-life defects, a stable period, then age-driven decline.",
        "<b>Protection effects.</b> The bare vs coated result is the pipeline version of coating and cathodic protection decisions on ship hulls, ballast tanks and buried fuel lines at bases.",
        "<b>Risk matrices.</b> The 5 by 5 likelihood and consequence screen follows the same logic as the MIL-STD-882E risk assessment matrix used in defence system safety, and as API RP 580 in oil and gas.",
        "The lesson that history and operator practice outweigh asset age in aggregate data also carries over: fleet-level records often say more about maintenance culture than about the hardware."])]
    st += [Paragraph("Limits", H2), bullets([
        "Aggregate, not segment level. The model ranks operator and state systems, not individual pipe joints or digs.",
        "Self-reported data. Incidents and annual reports come from operators. The liquid reporting threshold (5 gallons) is much lower than for gas, so the two systems are not directly comparable.",
        "Equipment failures at stations make up most liquid incidents and are only loosely linked to pipe features.",
        "Survivor bias in pipe age: the oldest pipe still in service is the part that has lasted.",
        "Format changes. Gas leak and inspection fields changed in 2021, so only fields with a stable meaning are used.",
        "The model is a screening tool. It does not replace in-line inspection data, engineering assessment or an operator's own integrity management plan."])]
    st += [Paragraph("Data and code", H2), Paragraph("PHMSA Pipeline Incident Flagged Files; Hazardous Liquid and Gas Transmission &amp; Gathering annual report data, 2010 to 2025. Python (pandas, scikit-learn, scipy, matplotlib). The script pipeline_model.py rebuilds every number and figure in this memo from the downloaded files. Rates use exact Poisson intervals; model intervals use 1,000 bootstrap resamples of operators.", SM)]

    def footer(c, d):
        c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.HexColor("#777777"))
        c.drawString(inch, 0.6 * inch, "Pipeline integrity risk screen · PHMSA public data"); c.drawRightString(7.5 * inch, 0.6 * inch, f"Page {d.page}"); c.restoreState()
    doc = SimpleDocTemplate(f"{out}/Pipeline_Integrity_Memo.pdf", pagesize=letter, leftMargin=inch, rightMargin=inch, topMargin=0.8 * inch,
                            bottomMargin=0.9 * inch, title="Pipeline integrity risk screen", author="Chinweokem Richard Ahaneku")
    doc.build(st, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=".", help="folder holding the three PHMSA download folders")
    ap.add_argument("--out", default="outputs", help="output folder")
    a = ap.parse_args()
    main(a.data, a.out)
