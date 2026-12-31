import urllib.request, os, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

# ---------- 1. 下载 NDBC 44013 2024 ----------
url = ("https://www.ndbc.noaa.gov/view_text_file.php?"
       "filename=44013h2024.txt.gz&dir=data/historical/stdmet/")
filename = "44013h2024.txt"
if not os.path.exists(filename):
    urllib.request.urlretrieve(url, filename)

cols = ["YY","MM","DD","hh","mm","WDIR","WSPD","GST","WVHT","DPD","APD","MWD",
        "PRES","ATMP","WTMP","DEWP","VIS","TIDE"]
df = pd.read_csv(filename, sep=r'\s+', comment='#', header=None, names=cols)

# ---------- 2. 清洗 WVHT ----------
df["WVHT"] = pd.to_numeric(df["WVHT"], errors="coerce")
df.loc[df["WVHT"] == 99.0, "WVHT"] = np.nan
df.loc[df["WVHT"] < 0, "WVHT"] = np.nan
df["datetime"] = pd.to_datetime(dict(
    year=df["YY"], month=df["MM"], day=df["DD"],
    hour=df["hh"], minute=df["mm"]
))
df = df.set_index("datetime").sort_index()
hourly = df["WVHT"].resample("1h").mean()

# ---------- 3. 时间划分 + 训练集三分位 ----------
n = len(hourly)
split = int(n * 0.7)
train_series = hourly.iloc[:split]
test_series  = hourly.iloc[split:]
train_valid = train_series.dropna()
q1, q2 = np.quantile(train_valid, [1/3, 2/3])

def to_state(s):
    out = pd.Series(np.nan, index=s.index)
    out[s <= q1] = 0
    out[(s > q1) & (s <= q2)] = 1
    out[s > q2] = 2
    return out

train_state = to_state(train_series)
test_state  = to_state(test_series)

s_train = train_state.to_numpy(dtype=float)
s_test  = test_state.to_numpy(dtype=float)
Lmax = 6
idxs_test = [t for t in range(Lmax, len(s_test))
             if not np.isnan(s_test[t-Lmax:t+1]).any()]
ys_test = np.array([int(s_test[t]) for t in idxs_test])

# ---------- 4. 边缘模型 ----------
tv = s_train[~np.isnan(s_train)].astype(int)
edge_p = np.bincount(tv, minlength=3) / len(tv)
edge_ce = -np.mean(np.log2(np.clip(edge_p[ys_test], 1e-12, 1)))
edge_acc = np.mean(np.argmax(edge_p) == ys_test)

# ---------- 5. 查表历史模型 ----------
def table_model(train_seq, test_seq, idxs, L, alpha=0.5):
    counts, totals = {}, {}
    for t in range(L, len(train_seq)):
        w = train_seq[t-L:t]
        if np.isnan(w).any() or np.isnan(train_seq[t]):
            continue
        key = tuple(w.astype(int))
        y = int(train_seq[t])
        counts.setdefault(key, np.zeros(3))[y] += 1
        totals[key] = totals.get(key, 0) + 1
    tv = train_seq[~np.isnan(train_seq)].astype(int)
    edge = np.bincount(tv, minlength=3) / len(tv)
    ce, corr, n = 0.0, 0, 0
    for t in idxs:
        key = tuple(test_seq[t-L:t].astype(int))
        y = int(test_seq[t])
        p = ((counts[key] + alpha) / (totals[key] + 3 * alpha)
             if key in counts else edge)
        p = np.clip(p, 1e-12, 1)
        ce -= np.log2(p[y])
        corr += int(np.argmax(p) == y)
        n += 1
    return ce / n, corr / n

ce1, acc1 = table_model(s_train, s_test, idxs_test, 1)
ce3, acc3 = table_model(s_train, s_test, idxs_test, 3)
ce6, acc6 = table_model(s_train, s_test, idxs_test, 6)

# ---------- 6. 24步逻辑回归 ----------
L24 = 24
def build_onehot(seq, idxs, L):
    X, y = [], []
    for t in idxs:
        w = seq[t-L:t]
        oh = np.zeros(3 * L)
        for k, v in enumerate(w):
            if not np.isnan(v):
                oh[3*k + int(v)] = 1
        X.append(oh)
        y.append(int(seq[t]))
    return np.array(X), np.array(y)

idxs_train_24 = [t for t in range(L24, len(s_train))
                 if not np.isnan(s_train[t-L24:t+1]).any()]
idxs_test_24 = [t for t in idxs_test
                if t >= L24 and not np.isnan(s_test[t-L24:t+1]).any()]
Xtr, ytr = build_onehot(s_train, idxs_train_24, L24)
Xte, yte = build_onehot(s_test, idxs_test_24, L24)
clf = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
prob = clf.predict_proba(Xte)
ce24 = -np.mean(np.log2(np.clip(prob[np.arange(len(yte)), yte], 1e-15, 1)))
acc24 = clf.score(Xte, yte)

# ---------- 7. 时间打乱对照 ----------
rng = np.random.RandomState(42)
s_train_shuf = rng.permutation(s_train[~np.isnan(s_train)])
tv_s = s_train_shuf.astype(int)
edge_shuf = np.bincount(tv_s, minlength=3) / len(tv_s)
ce_edge_shuf = -np.mean(np.log2(np.clip(edge_shuf[ys_test], 1e-12, 1)))
ce1_s, acc1_s = table_model(s_train_shuf, s_test, idxs_test, 1)
ce3_s, acc3_s = table_model(s_train_shuf, s_test, idxs_test, 3)
ce6_s, acc6_s = table_model(s_train_shuf, s_test, idxs_test, 6)

# ---------- 8. AEP ----------
def nll_sequence(train_seq, test_seq, idxs, L=1, alpha=0.5):
    counts, totals = {}, {}
    for t in range(L, len(train_seq)):
        w = train_seq[t-L:t]
        if np.isnan(w).any() or np.isnan(train_seq[t]):
            continue
        key = tuple(w.astype(int))
        y = int(train_seq[t])
        counts.setdefault(key, np.zeros(3))[y] += 1
        totals[key] = totals.get(key, 0) + 1
    tv = train_seq[~np.isnan(train_seq)].astype(int)
    edge = np.bincount(tv, minlength=3) / len(tv)
    nll = []
    for t in idxs:
        key = tuple(test_seq[t-L:t].astype(int))
        y = int(test_seq[t])
        p = ((counts[key] + alpha) / (totals[key] + 3 * alpha)
             if key in counts else edge)
        p = np.clip(p, 1e-12, 1)
        nll.append(-np.log2(p[y]))
    return np.array(nll)

nll_test = nll_sequence(s_train, s_test, idxs_test, 1)
cum_avg = np.cumsum(nll_test) / np.arange(1, len(nll_test) + 1)

# ---------- 9. 打印结果 ----------
print("测试时刻数:", len(idxs_test))
print("训练边缘分布:", edge_p)
print("边缘模型 CE/Acc:", edge_ce, edge_acc)
print("Markov-1 CE/Acc:", ce1, acc1)
print("历史3 CE/Acc:", ce3, acc3)
print("历史6 CE/Acc:", ce6, acc6)
print("历史24 LR CE/Acc:", ce24, acc24)
print("打乱后 CE:", ce_edge_shuf, ce1_s, ce3_s, ce6_s)
print("AEP 最终:", cum_avg[-1], "前100:", cum_avg[:100].mean(), "后100:", cum_avg[-100:].mean())
