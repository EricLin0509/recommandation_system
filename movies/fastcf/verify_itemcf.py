import sys

sys.path.insert(0, "/home/EricLin/Code/大数据推荐系统/recommendation_system/movies/fastcf")

import numpy as np
import fastcf

TOL = 1e-6


def reference_similarity(rows, cols, n_users, n_items, top_k, min_sim):
    """Naive reference: cosine with IUF weighting, normalized by sqrt(deg_i*deg_j)."""
    rated = [set() for _ in range(n_users)]
    for u, i in zip(rows, cols):
        rated[u].add(i)

    users_of = [set() for _ in range(n_items)]
    for u in range(n_users):
        for i in rated[u]:
            users_of[i].add(u)

    weight = np.zeros(n_users, dtype=np.float64)
    for u in range(n_users):
        deg = len(rated[u])
        if deg > 0:
            weight[u] = 1.0 / np.log(1.0 + deg)

    co = {}
    for u in range(n_users):
        items = sorted(rated[u])
        for a in items:
            for b in items:
                if a == b:
                    continue
                co[(a, b)] = co.get((a, b), 0.0) + weight[u]

    deg = np.array([len(users_of[i]) for i in range(n_items)], dtype=np.float64)

    out = {}
    for a in range(n_items):
        nbrs = []
        for b in range(n_items):
            if b == a or deg[a] <= 0 or deg[b] <= 0:
                continue
            if (a, b) not in co:
                continue
            s = co[(a, b)] / np.sqrt(deg[a] * deg[b])
            if s >= min_sim:
                nbrs.append((float(s), b))
        nbrs.sort(key=lambda t: (-t[0], t[1]))
        if top_k > 0:
            nbrs = nbrs[:top_k]
        out[a] = nbrs
    return out


def reference_recommend(sim, items, values, n_items, top_n, offset):
    acc = np.zeros(n_items, dtype=np.float64)
    excluded = set(items)
    for i, r in zip(items, values):
        d = float(r) - offset
        if d == 0:
            continue
        for s, j in sim[i]:
            if j in excluded:
                continue
            acc[j] += s * d
    cand = [(float(acc[j]), j) for j in range(n_items) if acc[j] > 0]
    cand.sort(key=lambda t: (-t[0], t[1]))
    return [(j, s) for s, j in cand[:top_n]]


def same_pairs(got, exp, tol):
    """Compare (score, item) lists; a tie broken differently at the cut is accepted."""
    if len(got) != len(exp):
        return False
    for g, e in zip(got, exp):
        if abs(g[0] - e[0]) > tol:
            return False

    gd = {it: s for s, it in got}
    ed = {it: s for s, it in exp}
    if set(gd) == set(ed):
        return all(abs(gd[it] - ed[it]) <= tol for it in gd)
    if not got:
        return False

    cut_g = got[-1][0]
    cut_e = exp[-1][0]
    if abs(cut_g - cut_e) > tol:
        return False
    only_g = set(gd) - set(ed)
    only_e = set(ed) - set(gd)
    return all(abs(gd[it] - cut_g) <= tol for it in only_g) and all(
        abs(ed[it] - cut_e) <= tol for it in only_e
    )


def same_sim(got, exp):
    return same_pairs(got, exp, TOL)


def same_rec(got, exp):
    return same_pairs([(s, it) for it, s in got], [(s, it) for it, s in exp], 1e-5)


rng = np.random.default_rng(20261208)
fails = 0
trials = 0

for trial in range(200):
    n_users = int(rng.integers(2, 25))
    n_items = int(rng.integers(3, 20))
    density = rng.uniform(0.05, 0.5)
    rows, cols, vals = [], [], []
    for u in range(n_users):
        for i in range(n_items):
            if rng.random() < density:
                rows.append(u)
                cols.append(i)
                vals.append(float(rng.integers(1, 6)))

    if not rows:
        continue

    rows_a = np.array(rows, dtype=np.int32)
    cols_a = np.array(cols, dtype=np.int32)
    vals_a = np.array(vals, dtype=np.float32)

    top_k = int(rng.integers(0, 6))
    min_sim = float(rng.choice([0.0, 0.1, 0.3]))

    model = fastcf.ItemCF_Build(rows_a, cols_a, vals_a, n_users, n_items, top_k, min_sim)
    ref = reference_similarity(rows, cols, n_users, n_items, top_k, min_sim)

    rp, ci, dv = model["row_ptr"], model["col_idx"], model["data_list"]

    # row_ptr always holds n_items + 1 offsets. The explicit dimensions are
    # a FASTCF_DEBUG extra, so they are only asserted when present.
    assert len(rp) - 1 == n_items
    if fastcf.DEBUG:
        assert model["n_rows"] == n_items and model["n_cols"] == n_items
        assert model["n_nonzero"] == len(ci) == len(dv)

    sim_ref = {}
    for a in range(n_items):
        got = [(float(dv[p]), int(ci[p])) for p in range(int(rp[a]), int(rp[a + 1]))]
        sim_ref[a] = got
        trials += 1
        if not same_sim(got, ref[a]):
            fails += 1
            if fails <= 3:
                print(f"[SIM FAIL] trial={trial} item={a} top_k={top_k} min_sim={min_sim}")
                print("  got:", got[:6])
                print("  exp:", ref[a][:6])

    for _ in range(3):
        u = int(rng.integers(0, n_users))
        user_items = sorted(set(cols[i] for i in range(len(rows)) if rows[i] == u))
        if not user_items:
            continue
        user_vals = []
        for it in user_items:
            k = next(idx for idx in range(len(rows)) if rows[idx] == u and cols[idx] == it)
            user_vals.append(vals[k])

        top_n = int(rng.integers(1, 8))
        offset = float(rng.choice([3.0, 2.5, 3.5]))

        got = fastcf.ItemCF_Recommend(
            model["sim"],
            np.array(user_items, dtype=np.int32),
            np.array(user_vals, dtype=np.float32),
            top_n, offset,
        )
        exp = reference_recommend(sim_ref, user_items, user_vals, n_items, top_n, offset)
        trials += 1
        if not same_rec(got, exp):
            fails += 1
            if fails <= 6:
                print(f"[REC FAIL] trial={trial} user={u} top_n={top_n} offset={offset}")
                print("  rated:", list(zip(user_items, user_vals)))
                print("  got:", got)
                print("  exp:", exp)

print(f"trials={trials} fails={fails}")