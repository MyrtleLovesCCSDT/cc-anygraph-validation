import glob
import re
from pathlib import Path
import numpy as np
import pandas as pd
import pyccscore as cc

MODELS = (cc.icipa_nter_core, cc.icipa_core_vert, cc.score_bcipa, cc.score_potapov)
MEAN = np.array([63.231552532741, 59.64253262111119, 48.7461918422154, 7.407302447727749])
STD = np.array([14.722516544967641, 13.431640362604373, 21.41612282811263, 0.4312988662714164])
COEF = np.array([-0.41603613318822674, -0.3777576021206212, -0.1509547335339494, -0.8071389574613975])
INTERCEPT = -7.260991777273466
SHIFTS = list(range(-7, 8))
FLUSH = "-" * 50


def pad_seq(seq):
    s = str(seq).strip().upper()
    if len(s) in (21, 28, 35):
        return "-" + s
    if len(s) == 24:
        return "-----" + s
    raise ValueError(f"Unexpected length {len(s)}: {s}")


def check_seq(seq, expected_len):
    s = str(seq).strip().upper()
    if len(s) != int(expected_len):
        return False
    pad = pad_seq(s)
    for i, aa in enumerate(pad):
        if aa == "-":
            continue
        pos = "fgabcde"[i % 7]
        if (pos == "d" and aa != "L") or (pos == "a" and aa not in "IVN"):
            return False
        if (pos in "bc" and aa not in "AS") or (pos in "eg" and aa not in "EKQA"):
            return False
        if pos == "f" and aa not in "SEKW":
            return False

    a_core = "".join(aa for i, aa in enumerate(pad) if aa != "-" and "fgabcde"[i % 7] == "a")
    bc = [pad[i : i + 2] for i in range(len(pad) - 1) if pad[i] != "-" and "fgabcde"[i % 7] == "b"]
    chg = abs(s.count("K") - s.count("E"))
    max_c = 7 if len(s) == 35 else 6
    if a_core[0] == "N" or a_core[-1] == "N" or "N" not in a_core:
        return False
    if not all(x in ("AS", "SA") for x in bc) or any(bc[k] == bc[k + 1] for k in range(len(bc) - 1)):
        return False
    if s.count("W") != 1 or not (2 <= chg <= max_c):
        return False
    return True


def call_cc(fn, a, b, orient):
    for o in (cc.Orientation.PARALLEL, cc.Orientation.ANTIPARALLEL):
        try:
            fn(FLUSH, FLUSH, [0], False, o)
        except Exception:
            pass
    try:
        res = fn(a, b, SHIFTS, False, orient)
    except Exception:
        res = fn(a, b, [0], False, orient)
    return float(res[0]) if isinstance(res, (tuple, list)) else float(res)


def predict_pkd(seq1, seq2):
    p1, p2 = pad_seq(seq1), pad_seq(seq2)

    def raw(a, b):
        return np.array([
            -min(call_cc(fn, a, b, cc.Orientation.PARALLEL),
                 call_cc(fn, a, b, cc.Orientation.ANTIPARALLEL))
            for fn in MODELS
        ])

    feats = raw(p1, p2) if p1 == p2 else 0.5 * (raw(p1, p2) + raw(p2, p1))
    return -float(np.dot((feats - MEAN) / STD, COEF) + INTERCEPT)


def solve_eq(c_M, pKd, warm=None, tol=1e-11):
    c = np.asarray(c_M, dtype=float)
    Kd = 10.0 ** (-np.asarray(pKd, dtype=float))
    Kd = 0.5 * (Kd + Kd.T)

    n = len(c)
    act = c > 0.0
    x_full = np.zeros(n)
    if not np.any(act):
        return x_full, 0.0

    ca = c[act]
    Kda = Kd[np.ix_(act, act)]
    B = 1.0 / Kda
    np.fill_diagonal(B, 2.0 / np.diag(Kda))

    x0 = ca / (1.0 + B @ ca)
    if warm is not None:
        xw = warm[act]
        x0 = np.where((xw > 0.0) & (xw <= ca), xw, x0)

    u = np.log(x0)
    log_ca = np.log(ca)

    for _ in range(100):
        x = np.exp(u)
        Bx = B @ x
        grad = x + x * Bx - ca
        err = np.max(np.abs(grad) / ca)
        if err < tol:
            break
        phi = np.sum(x - ca * u) + 0.5 * (x @ Bx)
        H = np.diag(x + x * Bx) + (x[:, None] * B) * x[None, :]
        step = np.linalg.solve(H, -grad)
        slope = grad @ step

        alpha = 1.0
        while alpha > 1e-12:
            ut = u + alpha * step
            if np.all(ut <= log_ca + 0.5):
                xt = np.exp(ut)
                Bxt = B @ xt
                et = np.max(np.abs(xt + xt * Bxt - ca) / ca)
                pt = np.sum(xt - ca * ut) + 0.5 * (xt @ Bxt)
                if et < 0.8 * err or pt <= phi + 1e-4 * alpha * slope:
                    u = ut
                    break
            alpha *= 0.5
        else:
            break

    x_full[act] = np.exp(u)
    dim = np.outer(x_full, x_full) / Kd
    mass = x_full + dim.sum(axis=1) + np.diag(dim)
    res = float(np.max(np.abs(mass[act] - ca) / ca))
    if res > 1e-8:
        raise RuntimeError(f"Equilibrium did not converge: rel_res={res:.2e}")
    return x_full, res


gates, grids = [], []

for path in sorted(glob.glob("data/*.xlsx")):
    name = Path(path).stem
    xl = pd.ExcelFile(path)
    df_p = xl.parse("Peptides")
    df_m = xl.parse("Affinity_pKd")
    df_m = df_m.set_index(df_m.columns[0])

    names = list(df_p["Peptide"])
    seqs = list(df_p["Sequence"])
    seq_ok = len(set(seqs)) == len(seqs) and all(check_seq(s, l) for s, l in zip(seqs, df_p["Length_aa"]))
    assert list(df_m.index) == names and list(df_m.columns) == names

    mat_saved = df_m.to_numpy(dtype=float)
    n = len(names)
    mat_calc = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            mat_calc[i, j] = mat_calc[j, i] = predict_pkd(seqs[i], seqs[j])
    max_d_pkd = float(np.max(np.abs(mat_calc - mat_saved)))

    if "Truth_Table" in xl.sheet_names:
        df_t = xl.parse("Truth_Table")
        in_cols = {p: f"{p}_uM" for p in names if f"{p}_uM" in df_t.columns}
        out_col = [c for c in df_t.columns if c.startswith("Output_") and c.endswith("_Free_uM")][0]
        out_idx = names.index(out_col[len("Output_"):-len("_Free_uM")])
        for p, (_, r) in zip(names, df_p.iterrows()):
            if p not in in_cols:
                assert np.isclose(r["Conc_OFF_uM"], r["Conc_ON_uM"], atol=1e-9)
        c_fix = np.array([0.0 if p in in_cols else float(r["Conc_OFF_uM"]) for p, (_, r) in zip(names, df_p.iterrows())])

        max_res = d_saved = d_exact = 0.0
        fracs = []
        for _, row in df_t.iterrows():
            c_uM = c_fix.copy()
            for p, col in in_cols.items():
                c_uM[names.index(p)] = float(row[col])
            xs, r1 = solve_eq(c_uM * 1e-6, mat_saved)
            xe, r2 = solve_eq(c_uM * 1e-6, mat_calc)
            max_res = max(max_res, r1, r2)
            tab = float(row[out_col])
            d_saved = max(d_saved, abs(xs[out_idx] * 1e6 - tab))
            d_exact = max(d_exact, abs(xe[out_idx] * 1e6 - tab))
            fracs.append(xe[out_idx] * 1e6 / c_uM[out_idx])

        y = df_t["Target"].to_numpy(int)
        fr = np.array(fracs)
        u, v = float(np.min(fr[y == 1])), float(np.max(fr[y == 0]))
        gates.append({
            "gate": name, "seq_ok": seq_ok, "max_d_pKd": max_d_pkd,
            "max_res": max_res, "max_d_saved_uM": d_saved, "max_d_exact_uM": d_exact,
            "Delta": u - v, "Fold": u / max(v, 0.005),
        })

    elif "Decision_Grid" in xl.sheet_names:
        df_g = xl.parse("Decision_Grid")
        ix, iy = names.index("X"), names.index("Y")
        for p, (_, r) in zip(names, df_p.iterrows()):
            if p not in ("X", "Y"):
                assert np.isclose(r["Conc_Min_nM"], r["Conc_Max_nM"], atol=1e-9)
        c_fix = np.array([0.0 if p in ("X", "Y") else float(r["Conc_Min_nM"]) for p, (_, r) in zip(names, df_p.iterrows())])
        out_cols = [c for c in df_g.columns if c.startswith("Output_Free_") and c.endswith("_nM")]
        pred_col = [c for c in df_g.columns if c.startswith("Pred_Class")][0]
        p_idx = {c: names.index(c[len("Output_Free_"):-len("_nM")]) for c in out_cols}

        xv, yv = df_g["X_nM"].to_numpy(float), df_g["Y_nM"].to_numpy(float)
        out_s = {c: np.zeros(len(df_g)) for c in out_cols}
        out_e = {c: np.zeros(len(df_g)) for c in out_cols}
        max_res, ws, we = 0.0, None, None

        for k in range(len(df_g)):
            c_nM = c_fix.copy()
            c_nM[ix], c_nM[iy] = xv[k], yv[k]
            ws, r1 = solve_eq(c_nM * 1e-9, mat_saved, warm=ws)
            we, r2 = solve_eq(c_nM * 1e-9, mat_calc, warm=we)
            max_res = max(max_res, r1, r2)
            for c, pid in p_idx.items():
                out_s[c][k] = ws[pid] * 1e9
                out_e[c][k] = we[pid] * 1e9

        d_saved = max(float(np.max(np.abs(out_s[c] - df_g[c].to_numpy()))) for c in out_cols)
        d_exact = max(float(np.max(np.abs(out_e[c] - df_g[c].to_numpy()))) for c in out_cols)
        tab_pred = df_g[pred_col].to_numpy(int)
        tab_targ = df_g["Target_Class"].to_numpy(int)

        if "B>A" in pred_col:
            lo, hi = int(tab_pred.min()), int(tab_pred.max())
            ps = np.where(out_s["Output_Free_B_nM"] > out_s["Output_Free_A_nM"], hi, lo)
            pe = np.where(out_e["Output_Free_B_nM"] > out_e["Output_Free_A_nM"], hi, lo)
        else:
            m = re.search(r"A>([0-9.]+)nM", pred_col)
            tau = float(m.group(1)) if m else 0.25 * float(xv.max())
            ps = (out_s["Output_Free_A_nM"] > tau).astype(int)
            pe = (out_e["Output_Free_A_nM"] > tau).astype(int)

        grids.append({
            "task": name, "seq_ok": seq_ok, "max_d_pKd": max_d_pkd,
            "max_res": max_res, "max_d_saved_nM": d_saved, "max_d_exact_nM": d_exact,
            "flips_saved": int(np.sum(ps != tab_pred)),
            "flips_exact": int(np.sum(pe != tab_pred)),
            "acc_saved_%": float(np.mean(ps == tab_targ)) * 100.0,
            "acc_exact_%": float(np.mean(pe == tab_targ)) * 100.0,
        })

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 180)
print(pd.DataFrame(gates).to_string(index=False))
print()
print(pd.DataFrame(grids).to_string(index=False))

assert all(r["seq_ok"] for r in gates + grids)
assert all(r["max_d_pKd"] < 5e-4 for r in gates + grids)
assert all(r["max_res"] < 1e-9 for r in gates + grids)
