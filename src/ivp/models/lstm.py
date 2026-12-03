"""A small recurrent network pooled across stocks: it reads, for each of a stock's last `lookback` kept days, the
stock's share vector and the average share vector of all stocks that day, and joins its last hidden state with the
day's calendar inputs, the stock's relative volume and absolute return of the previous day and a learned embedding
of the stock; a softmax returns the day's shares. Trained on the slicing loss (the multinomial log score). The
same information as the tree and linear models, arranged as sequences."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from ivp import features as FE
from ivp.features import CAL

VOLUME = ["rel_logvol1", "abs_ret1"]


def day_columns(full: bool = True) -> list[str]:
    """Names of the day inputs in X_day (before the stock index in its last column)."""
    return CAL + (VOLUME if full else [])


def make_sequences(panel: pd.DataFrame, cal: pd.DataFrame, lookback: int = 20, n_bins: int | None = None,
                   full: bool = True):
    """Arrays for every stock-day with `lookback` earlier kept days, ordered by date then symbol:
    X_seq [N, lookback, 2K] the stock's earlier share vectors and, beside each, the cross-stock average share vector
    of the same day (missing bins as 0); X_day [N, len(day_columns()) + 1] the day's calendar inputs, the relative
    log volume and the absolute return (in per cent) of the previous kept day, and the stock's index; y [N, K] the
    day's shares (missing bins as 0); keys (symbol, date, stock). With `full=False`: own shares and calendar only
    (the first version of the network). With `n_bins`, every day keeps only its first `n_bins` bins, rescaled to sum
    to one (the profile of a shorter session)."""
    w = panel.set_index(["symbol", "date", "bin"])["share"].unstack("bin").sort_index()
    if n_bins is not None:
        w = w[list(range(n_bins))]
        w = w.div(w.sum(axis=1), axis=0)
    k = w.shape[1]
    stocks = sorted(w.index.get_level_values("symbol").unique())
    flags = FE.calendar_inputs(cal).astype(float)
    market = w.groupby(level="date").mean()
    extra = FE.day_inputs(panel) * np.array([1.0, 100.0]) if full else None
    seqs, days, ys, keys = [], [], [], []
    for j, s in enumerate(stocks):
        g = w.loc[s]
        a = np.nan_to_num(g.to_numpy(dtype=np.float32))
        if len(a) <= lookback:
            continue
        x = np.c_[a, np.nan_to_num(market.reindex(g.index).to_numpy(dtype=np.float32))] if full else a
        win = np.lib.stride_tricks.sliding_window_view(x, (lookback, x.shape[1]))[:-1, 0]
        dates = g.index[lookback:]
        seqs.append(win)
        ys.append(a[lookback:])
        f = flags.reindex(dates).fillna(0.0).to_numpy(dtype=np.float32)
        if full:
            e = extra.loc[s].reindex(dates)[VOLUME].fillna(0.0).to_numpy(dtype=np.float32)
            f = np.c_[f, e]
        days.append(np.c_[f, np.full(len(dates), j, dtype=np.float32)])
        keys.append(pd.DataFrame({"symbol": s, "date": dates, "stock": j}))
    keys = pd.concat(keys, ignore_index=True)
    order = np.lexsort((keys["stock"].to_numpy(), keys["date"].to_numpy()))
    keys = keys.iloc[order].reset_index(drop=True)
    return (np.concatenate(seqs)[order], np.concatenate(days)[order], np.concatenate(ys)[order], keys)


class ProfileLSTM(nn.Module):
    def __init__(self, n_in: int, n_bins: int, n_flags: int, n_stocks: int, hidden: int = 64, emb: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        self.n_bins = n_bins
        self.emb = nn.Embedding(n_stocks, emb)
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden + n_flags + emb, n_bins)

    def forward(self, seq: torch.Tensor, flags: torch.Tensor, stock: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(seq * self.n_bins)  # shares scaled to about one
        z = torch.cat([h[-1], flags, self.emb(stock)], dim=1)
        return torch.log_softmax(self.out(self.drop(z)), dim=1)


def _device(device: str | None) -> torch.device:
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def _tensors(X_seq, X_day, dev):
    return (torch.as_tensor(X_seq, device=dev), torch.as_tensor(X_day[:, :-1], device=dev),
            torch.as_tensor(X_day[:, -1], device=dev).long())


def fit_lstm(X_seq: np.ndarray, X_day: np.ndarray, y: np.ndarray, n_stocks: int, seed: int, epochs: int = 50,
             device: str | None = None, patience: int = 5, batch: int = 512, lr: float = 1e-3, hidden: int = 64,
             dropout: float = 0.1, return_history: bool = False):
    """Adam on the slicing loss; the last 10% of rows (the latest dates) stop training early; the best weights on
    them are kept."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    dev = _device(device)
    n = len(y)
    cut = int(n * 0.9)
    model = ProfileLSTM(X_seq.shape[2], y.shape[1], X_day.shape[1] - 1, n_stocks, hidden=hidden,
                        dropout=dropout).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    seq, flg, stk = _tensors(X_seq, X_day, dev)
    target = torch.as_tensor(y, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, wait, hist = np.inf, None, 0, []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(cut, generator=gen).to(dev)
        total = 0.0
        for i in range(0, cut, batch):
            b = perm[i:i + batch]
            loss = -(target[b] * model(seq[b], flg[b], stk[b])).sum(dim=1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(b)
        hist.append(total / cut)
        model.eval()
        with torch.no_grad():
            v = -(target[cut:] * model(seq[cut:], flg[cut:], stk[cut:])).sum(dim=1).mean().item() if cut < n else 0.0
        if v < best - 1e-7:
            best, best_state, wait = v, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return (model, hist) if return_history else model


def predict_lstm(model: ProfileLSTM, X_seq: np.ndarray, X_day: np.ndarray, device: str | None = None,
                 batch: int = 8192) -> np.ndarray:
    dev = _device(device)
    model = model.to(dev).eval()
    seq, flg, stk = _tensors(X_seq, X_day, dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(seq), batch):
            out.append(torch.exp(model(seq[i:i + batch], flg[i:i + batch], stk[i:i + batch])).cpu().numpy())
    return np.concatenate(out)
