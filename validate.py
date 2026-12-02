import glob
import itertools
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

CORES = {
    21: {"INI", "VNV", "INV", "VNI"},
    24: {"INI", "VNV", "INV", "VNI"},
    28: {"IINI", "INII", "VVNV", "IVNV", "VNVV", "VINI", "INNI", "VNNV"},
    35: {"IINII", "INIII", "IIINI", "ININI", "VINIV", "VNINV"},
}
BC = {
    21: ["SA", "AS", "SA"],
    24: ["SA", "AS", "SA"],
    28: ["AS", "SA", "AS", "SA"],
    35: ["AS", "SA", "AS", "SA", "AS"],
}
ANCHORS = [
    ("EIAALEKENAALEWEIAALEQ", "KIAALKYKNAALKKKIAALKQ", 3.10e-6),
    ("EIAALEKENAALEWEIAALEQ", "LKQKIAALKYKNAALKKKIAALKQ", 6.40e-7),
    ("EIAALEKENAALEWEIAALEQ", "KIAALKQKIAALKYKNAALKKKIAALKQ", 3.87e-7),
    ("LEQEIAALEKENAALEWEIAALEQ", "KIAALKYKNAALKKKIAALKQ", 2.79e-7),
    ("LEQEIAALEKENAALEWEIAALEQ", "LKQKIAALKYKNAALKKKIAALKQ", 5.15e-9),
    ("LEQEIAALEKENAALEWEIAALEQ", "KIAALKQKIAALKYKNAALKKKIAALKQ", 4.74e-10),
    ("EIAALEQEIAALEKENAALEWEIAALEQ", "KIAALKYKNAALKKKIAALKQ", 7.47e-8),
    ("EIAALEQEIAALEKENAALEWEIAALEQ", "LKQKIAALKYKNAALKKKIAALKQ", 2.08e-10),
    ("EIAALEKEIAALEWEIAALEQ", "KIAALKYKIAALKKKIAALKQ", 6.64e-9),
    ("KIAALKQKIAALKYKNAALKKKIAALKQ", "KIAALKQKIAALKYKNAALKKKIAALKQ", 4.80e-5),
    ("EVSALEKEVSALEKENSALEWEVSALEK", "KVSALKEKVSALKEKNSALKWKVSALKE", 1.40e-6),
    ("EVSALEKEVSALEKENSALEWEVSALEK", "KIAALKEKIAALKEKNAALKWKIAALKE", 8.50e-8),
    ("EIAALEKEIAALEKENAALEWEIAALEK", "KVSALKEKVSALKEKNSALKWKVSALKE", 7.20e-8),
    ("EIAALEKEIAALEKENAALEWEIAALEK", "KIAALKEKIAALKEKNAALKWKIAALKE", 1.00e-10),
]
BANANA = (
    81.60262722518003,
    -61.35139230766126,
    -0.026983573718282847,
    0.4952714824652137,
    (60.90715850262229, 95.56248405294735),
)


def input_sort_key(p):
    m = re.search(r"\d+$", p)
    return (re.sub(r"\d+$", "", p), int(m.group()) if m else -1)


def pad_seq(seq):
    s = str(seq).strip().upper()
    if len(s) in (21, 28, 35):
        return "-" + s
    if len(s) == 24:
        return "-----" + s
    raise ValueError(f"Unexpected length {len(s)}: {s}")


def check_seq(seq, expected_len):
    s = str(seq).strip().upper()
    n = int(expected_len)
    if len(s) != n or n not in CORES:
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
    f_list = [aa for i, aa in enumerate(pad) if i > 0 and aa != "-" and "fgabcde"[i % 7] == "f"]
    w_idx = 1 if n == 21 else 2
    chg = abs(s.count("K") - s.count("E"))
    max_c = 7 if n == 35 else 6
    return a_core in CORES[n] and bc == BC[n] and s.count("W") == 1 and f_list[w_idx] == "W" and (2 <= chg <= max_c)


def call_cc(fn, a, b, orient):
    for o in (cc.Orientation.PARALLEL, cc.Orientation.ANTIPARALLEL):
        fn(FLUSH, FLUSH, [0], False, o)
    res = fn(a, b, SHIFTS, False, orient)
    return float(res[0]) if isinstance(res, (tuple, list)) else float(res)


def predict_pkd(seq1, seq2):
    p1, p2 = pad_seq(seq1), pad_seq(seq2)

    def raw(a, b):
        return np.array([
            -min(call_cc(fn, a, b, cc.Orientation.PARALLEL), call_cc(fn, a, b, cc.Orientation.ANTIPARALLEL))
            for fn in MODELS
        ])

    feats = raw(p1, p2) if p1 == p2 else 0.5 * (raw(p1, p2) + raw(p2, p1))
    return -float(np.dot((feats - MEAN) / STD, COEF) + INTERCEPT)


def solve_eq(c_M, pKd, warm=None, tol=1e-11):
    c = np.asarray(c_M, dtype=float)
    pKd = np.asarray(pKd, dtype=float)
    assert np.all(np.isfinite(c)) and np.all(c >= 0.0)
    assert np.all(np.isfinite(pKd))
    Kd = 10.0 ** (-pKd)
    Kd = 0.5 * (Kd + Kd.T)

    x_full = np.zeros(len(c))
    act = c > 0.0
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
    assert np.all(x_full >= 0.0) and np.all(x_full <= c * (1.0 + 1e-9) + 1e-18)
    dim = np.outer(x_full, x_full) / Kd
    mass = x_full + dim.sum(axis=1) + np.diag(dim)
    res = float(np.max(np.abs(mass[act] - ca) / ca))
    if res > 1e-8:
        raise RuntimeError(f"Equilibrium did not converge: rel_res={res:.2e}")
    return x_full, res


def gate_target(name, bits):
    op = name.split("_")[0]
    if op == "yes":
        return int(bits[0])
    if op == "not":
        return int(not bits[0])
    if op in ("or", "or3"):
        return int(any(bits))
    if op == "nor":
        return int(not any(bits))
    if op == "and":
        return int(all(bits))
    if op == "nand":
        return int(not all(bits))
    if op == "imply":
        return int((not bits[0]) or bits[1])
    if op == "nimply":
        return int(bits[0] and (not bits[1]))
    if op == "xor":
        return int(sum(bits) == 1)
    if op == "xnor":
        return int(sum(bits) != 1)
    raise ValueError(f"Unknown gate: {name}")


def grid_target(name, x, y, max_in):
    if name == "line":
        return (y > x).astype(int)
    if name == "circle":
        return (x ** 2 + (y - max_in) ** 2 > max_in ** 2).astype(int)
    if name == "quadratic":
        return (y > 4.0 * x * (1.0 - x / max_in)).astype(int)
    if name == "cubic":
        return (y > 0.5 * max_in * (1.0 + (2.0 * x / max_in - 1.0) ** 3)).astype(int)
    s = max_in / 200.0
    if name == "full_circle":
        return ((x - 100.0 * s) ** 2 + (y - 100.0 * s) ** 2 > (30.0 * s) ** 2).astype(int)
    if name == "angle":
        return ((y > 0.5 * x) & (y < 2.0 * x)).astype(int)
    if name == "bandpass":
        return ((y > 1.25 * x + 10.0 * s) & (y < 1.25 * x + 60.0 * s)).astype(int)
    if name == "banana":
        cx, cy, hx, ys, radii = BANANA
        dist = np.hypot(x / s - cx - hx * (y / s), ys * (y / s - cy))
        idx = np.searchsorted(radii, dist)
        return np.where((idx % 2) == 1, 1, -1).astype(int)
    raise ValueError(f"Unknown task: {name}")


exp_pkd = np.array([-np.log10(kd) for _, _, kd in ANCHORS])
pred_pkd = np.array([predict_pkd(s1, s2) for s1, s2, _ in ANCHORS])
cal_r = float(np.corrcoef(exp_pkd, pred_pkd)[0, 1])
cal_rmse = float(np.sqrt(np.mean((exp_pkd - pred_pkd) ** 2)))
assert cal_r > 0.90 and cal_rmse < 0.65

gates, grids = [], []

for path in sorted(glob.glob("data/*.xlsx")):
    name = Path(path).stem
    xl = pd.ExcelFile(path)
    assert len(xl.sheet_names) == 3 and xl.sheet_names[:2] == ["Peptides", "Affinity_pKd"]

    df_p = xl.parse("Peptides")
    df_m = xl.parse("Affinity_pKd").set_index("pKd")
    assert not df_p.isna().any().any() and not df_m.isna().any().any()

    names = [str(x).strip() for x in df_p["Peptide"]]
    seqs = [str(x).strip().upper() for x in df_p["Sequence"]]
    assert len(set(names)) == len(names) and len(set(seqs)) == len(seqs)
    assert all(check_seq(s, l) for s, l in zip(seqs, df_p["Length_aa"])), f"{name}: bad sequence"
    assert [str(x).strip() for x in df_m.index] == names and [str(x).strip() for x in df_m.columns] == names

    mat_saved = df_m.to_numpy(dtype=float)
    assert np.all(np.isfinite(mat_saved))
    assert np.allclose(mat_saved, mat_saved.T, atol=1e-12)
    n = len(names)
    mat_calc = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            mat_calc[i, j] = mat_calc[j, i] = predict_pkd(seqs[i], seqs[j])
    d_pkd = float(np.max(np.abs(mat_calc - mat_saved)))
    assert d_pkd < 1e-12, f"{name}: d_pKd={d_pkd:.2e}"

    if xl.sheet_names[2] == "Truth_Table":
        df_t = xl.parse("Truth_Table", dtype={"State": str})
        assert not df_t.isna().any().any()
        assert "State" in df_t.columns

        raw_in_cols = [c[:-3] for c in df_t.columns if c.endswith("_uM") and not c.startswith("Output_")]
        assert set(raw_in_cols) <= set(names), f"{name}: unknown input columns {raw_in_cols}"
        in_cols = sorted(raw_in_cols, key=input_sort_key)
        exp_n_in = 1 if name.startswith(("yes_", "not_")) else (3 if name.startswith("or3_") else 2)
        assert len(in_cols) == exp_n_in and raw_in_cols == in_cols, f"{name}: bad input cols {raw_in_cols}"

        out_cols = [c for c in df_t.columns if c.startswith("Output_") and c.endswith("_Free_uM")]
        assert len(out_cols) == 1
        out_col = out_cols[0]
        out_name = out_col[len("Output_"):-len("_Free_uM")]
        assert out_name.startswith("S")
        out_idx = names.index(out_name)
        frac_col = f"Output_{out_name}_Free_Frac"
        assert frac_col in df_t.columns

        c_off_arr = df_p["Conc_OFF_uM"].to_numpy(float)
        c_on_arr = df_p["Conc_ON_uM"].to_numpy(float)
        assert np.all(np.isfinite(c_off_arr)) and np.all(c_off_arr >= 0.0)
        assert np.all(np.isfinite(c_on_arr)) and np.all(c_on_arr >= 0.0)
        c_off = dict(zip(names, c_off_arr))
        c_on = dict(zip(names, c_on_arr))
        for p in names:
            if p in in_cols:
                assert c_on[p] > c_off[p], f"{name}: input {p} ON <= OFF"
            else:
                assert np.isclose(c_off[p], c_on[p], atol=1e-9)
        assert c_off[out_name] > 0.0
        c_fix = np.array([0.0 if p in in_cols else c_off[p] for p in names])

        assert len(df_t) == 2 ** len(in_cols)
        seen_bits, seen_states, d_out, d_frac, fr_e, fr_t = set(), set(), 0.0, 0.0, [], []
        for _, row in df_t.iterrows():
            c_uM = c_fix.copy()
            bits = []
            for p in in_cols:
                v = float(row[f"{p}_uM"])
                if np.isclose(v, c_off[p], atol=1e-9):
                    bits.append(0)
                elif np.isclose(v, c_on[p], atol=1e-9):
                    bits.append(1)
                else:
                    raise AssertionError(f"{name}: {p}={v} mismatches Peptides")
                c_uM[names.index(p)] = v
            state_str = str(row["State"]).strip()
            assert state_str == "".join(str(b) for b in bits), f"{name}: State={state_str} != bits={bits}"
            seen_states.add(state_str)
            seen_bits.add(tuple(bits))
            assert int(row["Target"]) == gate_target(name, bits), f"{name}: wrong Target"

            xs, r1 = solve_eq(c_uM * 1e-6, mat_saved)
            xe, r2 = solve_eq(c_uM * 1e-6, mat_calc)
            assert max(r1, r2) < 1e-9
            tab = float(row[out_col])
            assert 0.0 <= tab <= c_uM[out_idx] + 1e-9
            d_out = max(d_out, abs(xs[out_idx] * 1e6 - tab), abs(xe[out_idx] * 1e6 - tab))
            fe, ft = xe[out_idx] * 1e6 / c_uM[out_idx], tab / c_uM[out_idx]
            d_frac = max(d_frac, abs(fe - float(row[frac_col])))
            fr_e.append(fe)
            fr_t.append(ft)

        assert seen_bits == set(itertools.product((0, 1), repeat=len(in_cols)))
        assert len(seen_states) == 2 ** len(in_cols)
        y = df_t["Target"].to_numpy(int)
        fr_e, fr_t = np.array(fr_e), np.array(fr_t)
        u, v = float(np.min(fr_e[y == 1])), float(np.max(fr_e[y == 0]))
        delta, delta_t = u - v, float(np.min(fr_t[y == 1]) - np.max(fr_t[y == 0]))
        assert d_out < 1e-6 and d_frac < 1e-6 and delta > 0 and abs(delta - delta_t) < 1e-6
        gates.append((name, d_pkd, d_out, delta, u / max(v, 0.005)))

    elif xl.sheet_names[2] == "Decision_Grid":
        df_g = xl.parse("Decision_Grid")
        assert not df_g.isna().any().any()
        ix, iy = names.index("X"), names.index("Y")
        c_min_arr = df_p["Conc_Min_nM"].to_numpy(float)
        c_max_arr = df_p["Conc_Max_nM"].to_numpy(float)
        assert np.all(np.isfinite(c_min_arr)) and np.all(c_min_arr >= 0.0)
        assert np.all(np.isfinite(c_max_arr)) and np.all(c_max_arr >= 0.0)
        for p, cmin, cmax in zip(names, c_min_arr, c_max_arr):
            if p not in ("X", "Y"):
                assert np.isclose(cmin, cmax, atol=1e-9)
        c_fix = np.array([0.0 if p in ("X", "Y") else float(cmin) for p, cmin in zip(names, c_min_arr)])
        min_x, min_y = float(c_min_arr[ix]), float(c_min_arr[iy])
        max_x, max_y = float(c_max_arr[ix]), float(c_max_arr[iy])
        assert np.isclose(min_x, 0.0, atol=1e-9) and np.isclose(min_y, 0.0, atol=1e-9)
        assert max_x > 0.0 and np.isclose(max_x, max_y, atol=1e-9)

        xv, yv = df_g["X_nM"].to_numpy(float), df_g["Y_nM"].to_numpy(float)
        exp_ax = (np.arange(160) + 0.5) * max_x / 160.0 if name == "banana" else np.linspace(0.0, max_x, 121)
        assert len(df_g) == len(exp_ax) ** 2
        gx, gy = np.meshgrid(exp_ax, exp_ax, indexing="ij")
        ord_idx = np.lexsort((np.round(yv, 9), np.round(xv, 9)))
        assert np.allclose(
            np.column_stack([xv[ord_idx], yv[ord_idx]]),
            np.column_stack([gx.ravel(), gy.ravel()]),
            atol=1e-7,
        ), f"{name}: incomplete or duplicate grid"

        tab_targ = df_g["Target_Class"].to_numpy(int)
        exp_targ = grid_target(name, xv, yv, max_x)
        on_b = (np.abs(yv - 4.0 * xv * (1.0 - xv / max_x)) < 1e-9) if name == "quadratic" else np.zeros(len(df_g), dtype=bool)
        mismatch = tab_targ != exp_targ
        assert np.all((~mismatch) | on_b) and int(np.sum(mismatch)) <= 4, f"{name}: Target_Class mismatch"

        out_cols = [c for c in df_g.columns if c.startswith("Output_Free_") and c.endswith("_nM")]
        pred_cols = [c for c in df_g.columns if c.startswith("Pred_Class")]
        assert len(pred_cols) == 1
        pred_col = pred_cols[0]
        p_idx = {c: names.index(c[len("Output_Free_"):-len("_nM")]) for c in out_cols}

        out_s = {c: np.zeros(len(df_g)) for c in out_cols}
        out_e = {c: np.zeros(len(df_g)) for c in out_cols}
        ws, we = None, None
        for k in range(len(df_g)):
            c_nM = c_fix.copy()
            c_nM[ix], c_nM[iy] = xv[k], yv[k]
            ws, r1 = solve_eq(c_nM * 1e-9, mat_saved, warm=ws)
            we, r2 = solve_eq(c_nM * 1e-9, mat_calc, warm=we)
            assert max(r1, r2) < 1e-9
            for c, pid in p_idx.items():
                out_s[c][k], out_e[c][k] = ws[pid] * 1e9, we[pid] * 1e9

        d_out = max(
            max(float(np.max(np.abs(out_s[c] - df_g[c].to_numpy()))),
                float(np.max(np.abs(out_e[c] - df_g[c].to_numpy()))))
            for c in out_cols
        )
        tab_pred = df_g[pred_col].to_numpy(int)
        if name == "banana":
            assert sorted(out_cols) == ["Output_Free_A_nM", "Output_Free_B_nM"]
            assert "B>A" in pred_col
            ps = np.where(out_s["Output_Free_B_nM"] > out_s["Output_Free_A_nM"], 1, -1)
            pe = np.where(out_e["Output_Free_B_nM"] > out_e["Output_Free_A_nM"], 1, -1)
        else:
            assert out_cols == ["Output_Free_A_nM"]
            m = re.search(r"A>([0-9.]+)nM", pred_col)
            assert m is not None
            tau = float(m.group(1))
            assert np.isclose(tau, 50.0 * (max_x / 200.0), atol=1e-9), f"{name}: tau={tau}"
            ps = (out_s["Output_Free_A_nM"] > tau).astype(int)
            pe = (out_e["Output_Free_A_nM"] > tau).astype(int)

        flips = max(int(np.sum(ps != tab_pred)), int(np.sum(pe != tab_pred)))
        assert d_out < 1e-6 and flips == 0, f"{name}: d_out={d_out:.2e}, flips={flips}"
        grids.append((name, d_pkd, d_out, flips, float(np.mean(pe == tab_targ)) * 100.0))
    else:
        raise ValueError(f"Unexpected sheet 3 in {path}: {xl.sheet_names}")

print(f"anchors (n={len(ANCHORS)}): r={cal_r:.3f}, rmse={cal_rmse:.3f}\n")
print(f"{'gate':<20s} {'d_pKd':>9s} {'d_out_uM':>10s} {'Delta':>8s} {'Fold':>7s}")
print("-" * 58)
for g, dp, do, dl, fl in gates:
    print(f"{g:<20s} {dp:>9.1e} {do:>10.1e} {dl:>8.3f} {fl:>7.1f}")

print(f"\n{'task':<20s} {'d_pKd':>9s} {'d_out_nM':>10s} {'flips':>7s} {'acc':>8s}")
print("-" * 58)
for t, dp, do, fl, ac in grids:
    print(f"{t:<20s} {dp:>9.1e} {do:>10.1e} {fl:>7d} {ac:>7.2f}%")

print(f"\nOK ({len(gates)} gates, {len(grids)} grids)")
