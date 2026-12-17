"""Tests H1-H5 of docs/OSF_PREREGISTRATION.md.

H1  stacked event study, randomization inference over placebo dates in fully shortable periods
H2  monthly panel, stock FE + month-specific MISP slopes, two-way clustered (stock, month)
H3  2025 lift: five-year ban (non-members) vs 17-month ban (members)
H4  price delay D1, same panel as H2
H5  investor order imbalance in month m, same panel as H2(a)

    python3 research/analysis.py [--draws 1000]   # writes runs/paper_results.md
"""
import argparse
from datetime import date
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.short_bans import financial_stocks  # noqa: E402

DB = "data/krx_stock_data.db"
# name, announced, effective, direction (+1 ban, -1 lift), treated group
EVENTS = [("2011-08 ban, all stocks", "20110809", "20110810", 1, "nonfinancial"),
          ("2011-11 lift, non-financials", "20111108", "20111110", -1, "nonfinancial"),
          ("2013-11 lift, financials", "20131113", "20131114", -1, "financial"),
          ("2021-05 lift, index members", "20210203", "20210503", -1, "member"),
          ("2023-11 ban, index members", "20231105", "20231106", 1, "member")]
EVENT4 = ("2020-03 ban, all stocks", "20200313", "20200316", 1, "all")
EVENT7 = ("2025-03 lift, all stocks", "20240613", "20250331", -1, "nonmember")
PLACEBO = [("20131114", "20200313"), ("20250331", "20261204")]  # fully shortable; the whole window stays inside


def p_one_sided(t):
    return .5 * math.erfc(t / math.sqrt(2))  # P(Z > t)


def holm(ps):
    order, out, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


# ---------- regression machinery ----------

def ols(y, X, clusters, resid_X=None):
    """OLS with cluster-robust SEs; two cluster arrays give Cameron-Gelbach-Miller two-way SEs.
    2SLS: X holds first-stage fitted values, resid_X the actual regressors (for the residuals)."""
    keep = np.sqrt((X ** 2).mean(0)) > 1e-7  # drop columns the fixed effects absorbed
    X = X[:, keep]
    inv = np.linalg.inv(X.T @ X)
    b = inv @ X.T @ y
    score = X * (y - (X if resid_X is None else resid_X[:, keep]) @ b)[:, None]

    def v(groups):
        s = pd.DataFrame(score).groupby(groups).sum().to_numpy()
        return len(s) / (len(s) - 1) * inv @ s.T @ s @ inv
    V = sum(v(g) for g in clusters) - (v(np.arange(len(y))) if len(clusters) == 2 else 0)
    full_b, full_se = np.full(keep.size, np.nan), np.full(keep.size, np.nan)
    full_b[keep], full_se[keep] = b, np.sqrt(np.clip(np.diag(V), 0, None))
    return full_b, full_se


def absorb(M, stock, month, slope=None, w=None, tol=1e-9, iters=2000):
    """Residualise columns of M on stock FE and month FE (plus a month-specific slope on `slope`), weighted by w."""
    M = M.astype(float).copy()
    s_codes, m_codes = pd.factorize(stock)[0], pd.factorize(month)[0]
    w = np.ones(len(M)) if w is None else np.asarray(w, float)
    gsum = lambda X, g: pd.DataFrame(X * w[:, None]).groupby(g).transform("sum").to_numpy()  # noqa: E731
    ws, wm = gsum(np.ones((len(M), 1)), s_codes), gsum(np.ones((len(M), 1)), m_codes)
    if slope is not None:
        zc = slope - (gsum(slope[:, None], m_codes) / wm)[:, 0]
        zz = gsum((zc * zc)[:, None], m_codes)
    for _ in range(iters):
        before = M.copy()
        M -= gsum(M, s_codes) / ws
        M -= gsum(M, m_codes) / wm
        if slope is not None:
            M -= zc[:, None] * gsum(M * zc[:, None], m_codes) / np.where(zz > 0, zz, np.inf)
        if np.abs(M - before).max() < tol:
            break
    return M


# ---------- H2 / H4 monthly panel ----------

def panel(path="data/research_monthly.parquet"):
    m = pd.read_parquet(path).sort_values(["stock_code", "month"], ignore_index=True)
    ordinal = m.month.str[:4].astype(int) * 12 + m.month.str[4:].astype(int)
    nxt = m.groupby("stock_code")
    consecutive = nxt.month.shift(-1).pipe(lambda s: s.notna()) & (
        nxt.month.shift(-1).fillna("000001").str[:4].astype(int) * 12
        + nxt.month.shift(-1).fillna("000001").str[4:].astype(int) == ordinal + 1)
    m["ret_next"] = nxt.ret.shift(-1).where(consecutive)
    m["d1_next"] = nxt.d1.shift(-1).where(consecutive)
    m["logmcap"] = np.log(m.mcap)
    m["banned"] = (~m.shortable.astype(bool)).astype(float)
    m["member"] = m.member.astype(bool).astype(float)
    m["financial"] = m.financial.astype(bool).astype(float)
    return m


def panel_regression(m, rows, group, outcome="ret_next", misp="misp", with_misp=True, weight=None, extra=(),
                     treat="banned", instrument=None):
    """Coefficient on treat x MISP (treat alone if not with_misp). weight: WLS. extra: controls, each also x MISP.
    instrument: 2SLS, treat and treat x MISP instrumented by instrument and instrument x MISP."""
    need = [misp, outcome, "shortable", treat, *extra] + ([weight] if weight else []) + ([instrument] if instrument else [])
    s = m[rows & m[need].notna().all(axis=1)].copy()
    s["dec"] = s.groupby("month").logmcap.transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False))
    z = s[misp].to_numpy()
    if with_misp:
        cols = {"treat_x_misp": s[treat] * z, "treat": s[treat], "group_x_misp": s[group] * z, "group": s[group],
                "logmcap": s.logmcap, "logmcap_x_misp": s.logmcap * z}
        cols |= {f"dec{k}_x_misp": (s.dec == k) * z for k in range(1, 10)}
        cols |= {c: s[c] for c in extra} | {f"{c}_x_misp": s[c] * z for c in extra}
    else:
        cols = {"treat": s[treat], "group": s[group], "logmcap": s.logmcap}
    names = list(cols)
    inst = [s[instrument] * z, s[instrument]] if instrument else []
    w = s[weight].to_numpy(float) if weight else None
    M = absorb(np.column_stack([s[outcome].to_numpy()] + [np.asarray(c, float) for c in [*cols.values(), *inst]]),
               s.stock_code.to_numpy(), s.month.to_numpy(), z if with_misp else None, w)
    if w is not None:
        M *= np.sqrt(w / w.mean())[:, None]
    y, X = M[:, 0], M[:, 1:1 + len(names)]
    clusters = [s.stock_code.to_numpy(), s.month.to_numpy()]
    if instrument:  # first stage: the two treat columns on instruments plus every exogenous column
        Z = np.column_stack([M[:, 1 + len(names):], X[:, 2:]])
        Xh = X.copy()
        Xh[:, :2] = Z @ np.linalg.lstsq(Z, X[:, :2], rcond=None)[0]
        b, se = ols(y, Xh, clusters, resid_X=X)
    else:
        b, se = ols(y, X, clusters)
    key = names.index("treat_x_misp" if with_misp else "treat")
    partial = s.groupby("month").banned.agg(lambda x: 0 < x.mean() < 1)
    return {"coef": b[key], "se": se[key], "t": b[key] / se[key], "n": len(s),
            "stocks": s.stock_code.nunique(), "months": s.month.nunique(), "partial_months": int(partial.sum())}


# ---------- H1 / H3 events on daily data ----------

class Daily:
    def __init__(self, conn, monthly):
        d = pd.read_parquet("data/research_daily.parquet", columns=["stock_code", "date", "ret", "mkt", "value", "mcap"])
        self.days = np.sort(d.date.unique())
        self.codes = np.sort(d.stock_code.unique())
        wide = lambda col: d.pivot(index="date", columns="stock_code", values=col).reindex(  # noqa: E731
            index=self.days, columns=self.codes)
        R, value, self.mcap = wide("ret"), wide("value"), wide("mcap").to_numpy()
        self.listed = R.notna().to_numpy() | ~np.isnan(self.mcap)
        mkt = d.drop_duplicates("date").set_index("date").mkt.reindex(self.days)
        traded = (value > 0) & R.notna()
        r = R.where(traded)
        mk = pd.DataFrame(np.where(traded, mkt.to_numpy()[:, None], np.nan), index=self.days, columns=self.codes)
        roll = lambda x, w=21: x.rolling(w, min_periods=1).sum()  # noqa: E731
        n = traded.astype(float).rolling(21).sum()
        sy, sx, syy, sxx, sxy = roll(r), roll(mk), roll(r * r), roll(mk * mk), roll(r * mk)
        vyy, vxx, vxy = syy - sy ** 2 / n, sxx - sx ** 2 / n, sxy - sx * sy / n
        self.n = n.to_numpy()
        ok = self.n >= 15
        self.ind = {
            "rev": np.where(ok, np.expm1(np.log1p(r.clip(lower=-.9999)).rolling(21, min_periods=15).sum()), np.nan),
            "max_ret": np.where(ok, r.rolling(21, min_periods=15).max(), np.nan),
            "ivol": np.where(ok, np.sqrt(np.clip(vyy - vxy ** 2 / vxx, 0, None) / (n - 2)), np.nan),
            "mom": np.expm1(np.log1p(R.clip(lower=-.9999)).shift(21).rolling(231, min_periods=200).sum()).to_numpy(),
        }
        self.cum = np.log1p(R.clip(lower=-.9999).fillna(0)).cumsum().to_numpy()
        self.mcum = np.log1p(mkt.fillna(0)).cumsum().to_numpy()
        common = monthly.pivot(index="month", columns="stock_code", values="common").reindex(columns=self.codes)
        self.common = common.fillna(False).astype(bool)
        snaps = pd.read_sql("SELECT DISTINCT date, stock_code FROM index_members WHERE key IN ('1028','2203')", conn)
        self.snap_dates = np.sort(snaps.date.unique())
        self.snaps = snaps.groupby("date").stock_code.agg(set)
        self.financial = np.isin(self.codes, list(financial_stocks(conn)))

    def idx(self, day, before=False):
        """Index of the first session on/after `day`, or the last session before it."""
        i = np.searchsorted(self.days, day)
        return i - 1 if before else i

    def members(self, i):
        snap = self.snap_dates[np.searchsorted(self.snap_dates, self.days[i], side="right") - 1]
        return np.isin(self.codes, list(self.snaps[snap]))

    def misp(self, i):
        month = self.days[i][:6]
        common = self.common.loc[month].to_numpy() if month in self.common.index else np.zeros(len(self.codes), bool)
        live = common & (self.n[i] >= 10) & ~np.isnan(self.mcap[i]) & ~np.isnan(self.ind["rev"][i])
        live &= self.mcap[i] >= np.nanquantile(np.where(live, self.mcap[i], np.nan), .1)
        signs = {"mom": -1, "rev": 1, "max_ret": 1, "ivol": 1}
        ranks = pd.DataFrame({k: pd.Series(np.where(live, s * self.ind[k][i], np.nan)).rank(pct=True)
                              for k, s in signs.items()})
        avg = ranks.mean(axis=1).where(ranks.notna().sum(axis=1) >= 3)
        return avg.rank(pct=True).to_numpy(), live

    def car(self, e, h, adjust=False):
        out = np.exp(self.cum[e + h] - self.cum[e - 1]) - 1
        return out - (np.exp(self.mcum[e + h] - self.mcum[e - 1]) - 1) if adjust else out

    def group(self, kind, e):
        if kind in ("financial", "nonfinancial"):
            return self.financial if kind == "financial" else ~self.financial
        mem = self.members(e - 1)
        return mem if kind == "member" else ~mem if kind == "nonmember" else np.ones(len(self.codes), bool)

    def frame(self, mi, e, kind, h=20, adjust=False):
        z, live = self.misp(mi)
        keep = live & ~np.isnan(z) & self.listed[e - 1]
        return pd.DataFrame({"misp": z[keep], "car": self.car(e, h, adjust)[keep], "treated": self.group(kind, e)[keep],
                             "logmcap": np.log(self.mcap[mi][keep]), "stock": self.codes[keep]})


def placebo_pool(D, h, kind):
    """Placebo effective days whose window [0, +h] lies in a fully shortable period (membership known from 2014-06)."""
    first = "20140602" if kind in ("member", "nonmember") else "00000000"
    return np.concatenate([np.arange(D.idx(max(a, first)), D.idx(b) - h + 1) for a, b in PLACEBO])


def event_design(frames, dirs, vw=False):
    """Stack event frames; event-specific intercept, MISP, Treated and size terms; pooled Treated x MISP x Dir.
    vw: weight by market cap, normalised within each event so events count equally."""
    blocks = []
    for k, (f, d) in enumerate(zip(frames, dirs)):
        w = np.exp(f.logmcap.to_numpy()) if vw else np.ones(len(f))
        r = np.sqrt(w / w.mean())
        X = np.zeros((len(f), 6 * len(frames) + 1))
        X[:, 6 * k:6 * k + 6] = np.column_stack([np.ones(len(f)), f.misp, f.treated, f.logmcap,
                                                f.treated * f.logmcap, f.misp * f.logmcap])
        X[:, -1] = f.treated * f.misp * d
        blocks.append((X * r[:, None], f.car.to_numpy() * r, f.stock.to_numpy()))
    X = np.vstack([b[0] for b in blocks])
    y, stock = np.concatenate([b[1] for b in blocks]), np.concatenate([b[2] for b in blocks])
    return y, X, stock


def pooled_beta(frames, dirs, se=False, vw=False):
    y, X, stock = event_design(frames, dirs, vw)
    if not se:
        return np.linalg.lstsq(X, y, rcond=None)[0][-1]
    b, s = ols(y, X, [stock])
    return b[-1], s[-1]


def h1(D, draws, rng, h=20, adjust=False, announce_window=False, vw=False):
    spec = []
    for name, ann, eff, d, kind in EVENTS:
        mi, e = D.idx(ann, before=True), D.idx(eff)
        if announce_window:  # [announcement, effective - 1]
            spec.append((name, mi, D.idx(ann), d, kind, max(e - 1 - D.idx(ann), 0)))
        else:
            spec.append((name, mi, e, d, kind, h))
    frames = [D.frame(mi, e, kind, hh, adjust) for _, mi, e, _, kind, hh in spec]
    dirs = [s[3] for s in spec]
    beta, se = pooled_beta(frames, dirs, se=True, vw=vw)
    per_event = []
    for (name, mi, e, d, kind, hh), f in zip(spec, frames):
        b, s = pooled_beta([f], [d], se=True, vw=vw)
        per_event.append((name, b, s, len(f), int(f.treated.sum())))
    pools = [placebo_pool(D, hh, kind) for _, _, _, _, kind, hh in spec]
    placebo = []
    for _ in range(draws):
        fs = []
        for (name, mi, e, d, kind, hh), pool in zip(spec, pools):
            pe = rng.choice(pool)
            fs.append(D.frame(pe - (e - mi), pe, kind, hh, adjust))
        placebo.append(pooled_beta(fs, dirs, vw=vw))
    placebo = np.array(placebo)
    return {"beta": beta, "se": se, "p_ri": (1 + np.sum(placebo >= beta)) / (1 + draws),
            "p_cluster": p_one_sided(beta / se), "per_event": per_event, "placebo_sd": placebo.std()}


def near_cutoff(D, mi, f):
    """Stocks near the index cut-off on day mi: KOSPI rank 150-250, KOSDAQ 100-200 by market cap."""
    mkt = pd.read_sql("SELECT stock_code, market_type FROM daily_prices WHERE date = ?", sqlite3.connect(DB),
                      params=(D.days[mi],)).set_index("stock_code").market_type
    rank = pd.Series(D.mcap[mi], index=D.codes).dropna().groupby(mkt).rank(ascending=False)
    near, market = f.stock.map(lambda c: rank.get(c, np.nan)), f.stock.map(mkt)
    return (((market == "kospi") & near.between(150, 250)) | ((market == "kosdaq") & near.between(100, 200))).to_numpy()


def short_share(conn):
    return pd.read_sql("SELECT stock_code, substr(date, 1, 6) AS month, "
                       "100.0 * SUM(short_volume) / SUM(total_volume) AS short_share FROM short_volume GROUP BY 1, 2", conn)


def size_bm_adjusted(m):
    """Next-month return minus the mean of its 5x5 size and book-to-market portfolio (independent sorts), 2016-04 on."""
    s = m[m.in_sample & m.log_bm.notna() & m.ret_next.notna() & (m.month >= "201604")]
    q = lambda c: s.groupby("month")[c].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))  # noqa: E731
    return (s.ret_next - s.groupby([s.month, q("mcap"), q("log_bm")]).ret_next.transform("mean")).reindex(m.index)


def slope_event(D, ev, draws, rng, kind_coef, h=20):
    """Event 4 (MISP slope, all treated) or event 7 (NonMember x MISP), vs placebo dates."""
    name, ann, eff, d, kind = ev
    mi, e = D.idx(ann, before=True), D.idx(eff)

    def coef(f):
        if kind_coef == "slope":
            X = np.column_stack([np.ones(len(f)), f.misp, f.logmcap, f.misp * f.logmcap])
            col = 1
        else:
            X = np.column_stack([np.ones(len(f)), f.misp, f.treated, f.treated * f.misp, f.logmcap,
                                 f.misp * f.logmcap])
            col = 3
        return X, col

    f = D.frame(mi, e, kind, h)
    X, col = coef(f)
    b, se = ols(f.car.to_numpy(), X, [np.arange(len(f))])
    pool = placebo_pool(D, h, kind)
    pl = []
    for _ in range(draws):
        pe = rng.choice(pool)
        g = D.frame(max(pe - (e - mi), 300), pe, kind, h)
        Xg, c = coef(g)
        pl.append(np.linalg.lstsq(Xg, g.car.to_numpy(), rcond=None)[0][c])
    pl = np.array(pl)
    # Miller direction: a ban raises the overpriced (slope up), a lift lowers them (coefficient down)
    p = (1 + np.sum(pl >= b[col])) / (1 + draws) if d > 0 else (1 + np.sum(pl <= b[col])) / (1 + draws)
    out = {"coef": b[col], "se": se[col], "p_ri": p, "n": len(f), "placebo_mean": pl.mean(), "placebo_sd": pl.std()}
    if kind_coef == "interaction":
        f2 = f[near_cutoff(D, mi, f)]
        X2, _ = coef(f2)
        b2, se2 = ols(f2.car.to_numpy(), X2, [np.arange(len(f2))])
        out["near_cutoff"] = (b2[3], se2[3], len(f2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=1000)
    args = ap.parse_args()
    rng = np.random.default_rng(20261206)
    conn = sqlite3.connect(DB)
    m = panel()
    m["ret_w"] = m.ret_next.clip(*m.ret_next[m.in_sample].quantile([.001, .999]))
    m["short_share"] = m.merge(short_share(conn), on=["stock_code", "month"], how="left").short_share.to_numpy()
    m["ret_sbm"] = size_bm_adjusted(m)
    lines = ["# Results — Korea short-sale bans (H1-H5)", "",
             f"Run {date.today()}, research/analysis.py, {args.draws} placebo draws.", ""]

    # H2 / H4
    a_rows = m.in_sample & m.month.between("201405", "202610")
    b_rows = m.in_sample & m.month.between("201001", "202002")
    h2a = panel_regression(m, a_rows, "member")
    h2b = panel_regression(m, b_rows, "financial")
    rob = {
        "size cut 20th pct": panel_regression(m, a_rows & (m.mcap >= m.groupby("month").mcap.transform(
            lambda x: x[m.loc[x.index, "in_sample"]].quantile(.2))), "member"),
        "excluding financials": panel_regression(m, a_rows & (m.financial == 0), "member"),
        "KOSPI only": panel_regression(m, a_rows & (m.market == "kospi"), "member"),
        "KOSDAQ only": panel_regression(m, a_rows & (m.market == "kosdaq"), "member"),
        "fundamental MISP (2016-04 on)": panel_regression(m, a_rows & (m.month >= "201604"), "member",
                                                          misp="misp_fund"),
        "value-weighted": panel_regression(m, a_rows, "member", weight="mcap"),
        "winsorised returns (0.1%, 99.9%)": panel_regression(m, a_rows, "member", outcome="ret_w"),
        "log B/M control (2016-04 on)": panel_regression(m, a_rows & (m.month >= "201604"), "member",
                                                         extra=("log_bm",)),
        "size and B/M adjusted returns (2016-04 on)": panel_regression(m, a_rows, "member", outcome="ret_sbm"),
        "2SLS: short volume % x MISP, instrument Banned x MISP (> 0 predicted)": panel_regression(
            m, a_rows, "member", treat="short_share", instrument="banned"),
    }
    h4a = panel_regression(m, a_rows, "member", outcome="d1_next", with_misp=False)
    h4b = panel_regression(m, b_rows, "financial", outcome="d1_next", with_misp=False)
    h5 = {w: panel_regression(m, a_rows, "member", outcome=f"imb_{w}") for w in ("individual", "foreign", "institution")}

    # H1 / H3 / event 4
    D = Daily(conn, m)
    res1 = h1(D, args.draws, rng)
    h1_rob = {f"window [0,+{h}]": h1(D, 200, rng, h=h) for h in (10, 60)}
    h1_rob["market-adjusted [0,+20]"] = h1(D, 200, rng, adjust=True)
    h1_rob["announcement window"] = h1(D, 200, rng, announce_window=True)
    ev4 = slope_event(D, EVENT4, args.draws, rng, "slope")
    ev7 = slope_event(D, EVENT7, args.draws, rng, "interaction")
    h1_rob["value-weighted [0,+20]"] = h1(D, 200, rng, vw=True)  # after ev4/ev7 so their draws stay the same
    near = []
    for name, ann, eff, d, kind in EVENTS[3:]:
        mi, e = D.idx(ann, before=True), D.idx(eff)
        f = D.frame(mi, e, kind)
        f = f[near_cutoff(D, mi, f)]
        near.append((name, *pooled_beta([f], [d], se=True), len(f), int(f.treated.sum())))

    p_primary = holm(np.array([res1["p_ri"], p_one_sided(-h2a["t"])]))
    p_secondary = holm(np.array([p_one_sided(-h2b["t"]), ev7["p_ri"], p_one_sided(h4a["t"]), p_one_sided(h4b["t"]),
                                p_one_sided(h5["individual"]["t"])]))

    f = lambda x: f"{x:+.4f}"  # noqa: E731
    lines += ["## Primary (Holm-adjusted across the two)", "",
              "| Test | Estimate | SE | t | one-sided p | Holm p | N |", "|---|---|---|---|---|---|---|",
              f"| H1 pooled Treated×MISP×Dir, CAR[0,+20] | {f(res1['beta'])} | {res1['se']:.4f} | "
              f"{res1['beta'] / res1['se']:+.2f} | RI {res1['p_ri']:.3f} (cluster {res1['p_cluster']:.3f}) | "
              f"{p_primary[0]:.3f} | {sum(e[3] for e in res1['per_event']):,} |",
              f"| H2(a) Banned×MISP, members vs non-members | {f(h2a['coef'])} | {h2a['se']:.4f} | {h2a['t']:+.2f} | "
              f"{p_one_sided(-h2a['t']):.3f} | {p_primary[1]:.3f} | {h2a['n']:,} |", "",
              "Predictions: H1 > 0, H2 < 0. RI = randomization inference over placebo dates.", "",
              "## H1 by event (Dir × Treated×MISP; > 0 is the Miller direction)", "",
              "| Event | Estimate | SE | t | stocks | treated |", "|---|---|---|---|---|---|"]
    lines += [f"| {n} | {f(b)} | {s:.4f} | {b / s:+.2f} | {k:,} | {t:,} |" for n, b, s, k, t in res1["per_event"]]
    lines += ["", f"Signs in the predicted direction: {sum(b > 0 for _, b, *_ in res1['per_event'])} of 5.", "",
              "## Secondary (Holm-adjusted within family)", "",
              "| Test | Estimate | SE | t | one-sided p | Holm p | N |", "|---|---|---|---|---|---|---|",
              f"| H2(b) Banned×MISP, financials 2010-2020 | {f(h2b['coef'])} | {h2b['se']:.4f} | {h2b['t']:+.2f} | "
              f"{p_one_sided(-h2b['t']):.3f} | {p_secondary[0]:.3f} | {h2b['n']:,} |",
              f"| H3 NonMember×MISP, 2025 lift CAR[0,+20] | {f(ev7['coef'])} | {ev7['se']:.4f} | "
              f"{ev7['coef'] / ev7['se']:+.2f} | RI {ev7['p_ri']:.3f} | {p_secondary[1]:.3f} | {ev7['n']:,} |",
              f"| H4(a) Banned on delay D1, members | {f(h4a['coef'])} | {h4a['se']:.4f} | {h4a['t']:+.2f} | "
              f"{p_one_sided(h4a['t']):.3f} | {p_secondary[2]:.3f} | {h4a['n']:,} |",
              f"| H4(b) Banned on delay D1, financials | {f(h4b['coef'])} | {h4b['se']:.4f} | {h4b['t']:+.2f} | "
              f"{p_one_sided(h4b['t']):.3f} | {p_secondary[3]:.3f} | {h4b['n']:,} |",
              f"| H5 Banned×MISP on individual order imbalance | {f(h5['individual']['coef'])} | "
              f"{h5['individual']['se']:.4f} | {h5['individual']['t']:+.2f} | {p_one_sided(h5['individual']['t']):.3f} | "
              f"{p_secondary[4]:.3f} | {h5['individual']['n']:,} |", "",
              "Predictions: H2(b) < 0, H3 < 0, H4 > 0, H5 > 0.",
              "H5 exploratory, same regression: " + ", ".join(
                  f"{w} {f(h5[w]['coef'])} (t {h5[w]['t']:+.2f})" for w in ("foreign", "institution")) + ".",
              f"H3 near the index cut-off: {f(ev7['near_cutoff'][0])} (SE {ev7['near_cutoff'][1]:.4f}, "
              f"N {ev7['near_cutoff'][2]})", "",
              "## Event 4, 2020-03 ban of all stocks (MISP slope of CAR[0,+20] vs placebo dates)", "",
              f"Slope {f(ev4['coef'])} (SE {ev4['se']:.4f}); placebo mean {f(ev4['placebo_mean'])}, "
              f"sd {ev4['placebo_sd']:.4f}; RI p {ev4['p_ri']:.3f} (prediction: above placebo).", "",
              "## Robustness", "", "| H2(a) variant | Estimate | SE | t | N |", "|---|---|---|---|---|"]
    lines += [f"| {k} | {f(r['coef'])} | {r['se']:.4f} | {r['t']:+.2f} | {r['n']:,} |" for k, r in rob.items()]
    lines += ["", "| H1 variant (200 placebo draws) | Estimate | SE | RI p |", "|---|---|---|---|"]
    lines += [f"| {k} | {f(r['beta'])} | {r['se']:.4f} | {r['p_ri']:.3f} |" for k, r in h1_rob.items()]
    lines += ["", "| H1 event near the index cut-off (direction-adjusted) | Estimate | SE | t | stocks | treated |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {n} | {f(b)} | {s:.4f} | {b / s:+.2f} | {k:,} | {t:,} |" for n, b, s, k, t in near]
    lines += ["", f"H2(a): {h2a['months']} months, {h2a['partial_months']} with a partial ban, {h2a['stocks']:,} stocks. "
              f"H2(b): {h2b['months']} months, {h2b['partial_months']} with a partial ban, {h2b['stocks']:,} stocks."]
    out = "\n".join(lines) + "\n"
    Path("runs/paper_results.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
