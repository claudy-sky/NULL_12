"""nb05_train_lstm_exo.ipynb — LSTM-exo + optional LSTM-exo-16.

Runtime: T4 GPU.
"""
from nbutil import md, code, write_nb, GPU_HEADER


def build(out_path: str):
    cells = []

    cells.append(md("""
    # nb05 — LSTM-exo: capacity sweep + multi-seed train

    **Runtime**: T4 GPU.

    Architecture: `nn.LSTM(batch_first=True, num_layers=1)` + linear head.
    Input at step t: `[y(t-L:t-1), x_exog(t-L:t-1)]`, lookback L=28 days.
    Test forecast is autoregressive over 229 days (1-step ahead, fed back).
    Sweep hidden ∈ {32, 64, 128}, depth=1; pick top-1, then 3 seeds.

    `cudnn.benchmark=True` autotunes the fused cuDNN LSTM kernel for this
    input shape after a 1–2 step warmup.

    Optional: LSTM-exo-16 using the 16 normalized keyword columns instead of
    `composite_index`; runs if wall-clock permits.
    """))

    cells.append(code(GPU_HEADER))

    cells.append(code("""
tensors_dir = os.path.join(DRIVE_ROOT, 'tensors')
for sub in ['predictions', 'models', 'training_logs', 'plots']:
    os.makedirs(os.path.join(DRIVE_ROOT, sub), exist_ok=True)
train = torch.load(os.path.join(tensors_dir, 'train.pt'))
val   = torch.load(os.path.join(tensors_dir, 'val.pt'))
test  = torch.load(os.path.join(tensors_dir, 'test.pt'))
norm  = torch.load(os.path.join(tensors_dir, 'norm_stats.pt'))
ts    = torch.load(os.path.join(tensors_dir, 'ts_full.pt'))

y_full = ts['y'].to(DEVICE).contiguous()
x_full = ts['x_exog'].to(DEVICE).contiguous()
x_kw_full = ts['x_kw'].to(DEVICE).contiguous()   # (T_all, 16)
T_tr = int(ts['train_end'].item()); T_va = int(ts['val_end'].item()) - T_tr
T_te = int(ts['n'].item()) - T_tr - T_va
T_all = T_tr + T_va + T_te

mean_tr = float(norm['mean']); std_tr = float(norm['std'])
all_dates = train['dates'] + val['dates'] + test['dates']
print('T_tr=%d  T_va=%d  T_te=%d' % (T_tr, T_va, T_te))
print('y_full:', y_full.shape, 'x_full:', x_full.shape, 'x_kw:', x_kw_full.shape)
"""))

    cells.append(code("""
LOOKBACK = 28

def y_to_std(y):
    return (y - mean_tr) / std_tr
def y_from_std(z):
    return z * std_tr + mean_tr

# x_exog stats from train only — z-score for LSTM stability
x_mean_tr = x_full[:T_tr].mean().item()
x_std_tr  = x_full[:T_tr].std().item() + 1e-8
def x_to_std(x):
    return (x - x_mean_tr) / x_std_tr
# keyword cols: standardize each col on train
x_kw_mean = x_kw_full[:T_tr].mean(dim=0)
x_kw_std  = x_kw_full[:T_tr].std (dim=0) + 1e-8

print(f'x_exog train mean={x_mean_tr:.3f}  std={x_std_tr:.3f}')

def build_windows(start, end, exog_2d):
    \"\"\"Causal windows: input rows i+L (so y(i:i+L) predicts y(i+L)).
    For training windows we require i+L within [start, end).
    Returns (X, Y) on DEVICE in scaled space.\"\"\"
    # exog_2d: (T_all, D) tensor on DEVICE (already standardized)
    y_std_full = y_to_std(y_full)
    X_list, Y_list = [], []
    # we need positions p where (p - LOOKBACK) >= 0 and p in [start, end)
    p_min = max(start, LOOKBACK)
    for p in range(p_min, end):
        y_win = y_std_full[p - LOOKBACK : p]                  # (L,)
        x_win = exog_2d   [p - LOOKBACK : p]                  # (L, D)
        feat  = torch.cat([y_win.unsqueeze(-1), x_win], dim=-1)  # (L, 1+D)
        X_list.append(feat)
        Y_list.append(y_std_full[p])
    X = torch.stack(X_list, dim=0)        # (N, L, 1+D)
    Y = torch.stack(Y_list, dim=0)        # (N,)
    return X, Y
"""))

    cells.append(code("""
class LSTMExo(torch.nn.Module):
    def __init__(self, input_size, hidden, num_layers=1):
        super().__init__()
        self.lstm = torch.nn.LSTM(input_size=input_size, hidden_size=hidden,
                                  num_layers=num_layers, batch_first=True)
        self.head = torch.nn.Linear(hidden, 1)
    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(h[:, -1, :]).squeeze(-1)


def composite_loss(y_hat_unscaled, y_true_unscaled, mean_tr, std_tr):
    y_clip = torch.clamp(y_hat_unscaled, min=0.0)
    ystd   = (y_true_unscaled - mean_tr) / std_tr
    yhstd  = (y_hat_unscaled  - mean_tr) / std_tr
    L_mse  = torch.mean((yhstd - ystd) ** 2)
    L_msle = torch.mean((torch.log1p(y_clip) - torch.log1p(y_true_unscaled)) ** 2)
    return 0.5 * L_mse + 0.5 * L_msle


def rmsle(y_hat, y_true):
    y_hat = torch.clamp(y_hat, min=0.0)
    return torch.sqrt(torch.mean((torch.log1p(y_hat) - torch.log1p(y_true)) ** 2)).item()
"""))

    cells.append(code("""
import time

def train_lstm(exog_2d_full, hidden, seed, num_layers=1,
               max_epochs=500, patience=30, log_every=20, verbose=True):
    \"\"\"
    exog_2d_full : (T_all, D) standardized tensor on DEVICE (D=1 or 16).
    Returns dict with metrics + full-trajectory predictions
    (in-sample for train+val by forward pass over windows; autoregressive over test).
    \"\"\"
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    X_tr, Y_tr = build_windows(0,    T_tr,        exog_2d_full)
    X_va, Y_va = build_windows(T_tr, T_tr + T_va, exog_2d_full)

    print(f'  X_tr {tuple(X_tr.shape)}  X_va {tuple(X_va.shape)}')

    model = LSTMExo(input_size=X_tr.shape[-1], hidden=hidden, num_layers=num_layers).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    BATCH = 64    # mini-batch within the train windows
    n_tr  = X_tr.shape[0]

    history = []
    best_val = float('inf'); best_state = None; bad = 0
    t_start = time.time()

    for epoch in range(max_epochs):
        ep_start = time.time()
        # shuffled mini-batches
        perm = torch.randperm(n_tr, device=DEVICE)
        epoch_loss = 0.0
        model.train()
        for i in range(0, n_tr, BATCH):
            idx = perm[i:i+BATCH]
            xb  = X_tr[idx]
            yb_std = Y_tr[idx]
            yb_true = y_from_std(yb_std)        # unscaled
            opt.zero_grad()
            yhat_std = model(xb)                 # scaled prediction
            yhat = y_from_std(yhat_std)
            loss = composite_loss(yhat, yb_true, mean_tr, std_tr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            epoch_loss += float(loss.item()) * xb.shape[0]
        epoch_loss /= n_tr

        model.eval()
        with torch.no_grad():
            yhat_tr_std = model(X_tr); yhat_tr = y_from_std(yhat_tr_std)
            yhat_va_std = model(X_va); yhat_va = y_from_std(yhat_va_std)
            ytr_true = y_from_std(Y_tr); yva_true = y_from_std(Y_va)
            val_loss = composite_loss(yhat_va, yva_true, mean_tr, std_tr).item()
            tr_rmsle = rmsle(yhat_tr, ytr_true)
            va_rmsle = rmsle(yhat_va, yva_true)

        history.append({
            'epoch': epoch, 'train_loss': epoch_loss, 'val_loss': val_loss,
            'train_rmsle': tr_rmsle, 'val_rmsle': va_rmsle,
            'sec': time.time() - ep_start,
        })
        if val_loss < best_val - 1e-6:
            best_val   = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                if verbose: print(f'  early stop @ {epoch}, best_val={best_val:.4f}')
                break

        if verbose and (epoch % log_every == 0 or epoch == max_epochs - 1):
            print(f'  ep {epoch:4d}  tr_rmsle={tr_rmsle:.4f}  val_rmsle={va_rmsle:.4f}  loss={epoch_loss:.4f}')

    wall = time.time() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)

    # full-traj prediction:
    #   positions 0 .. LOOKBACK-1 : echo y_full (no prediction window)
    #   positions LOOKBACK .. T_tr + T_va - 1 : one-step in-sample
    #   positions T_tr + T_va .. T_all - 1   : autoregressive rollout
    model.eval()
    y_hat_full = np.zeros(T_all, dtype=np.float32)
    y_hat_full[:LOOKBACK] = y_full[:LOOKBACK].cpu().numpy()

    with torch.no_grad():
        # in-sample (train + val)
        X_in, _ = build_windows(0, T_tr + T_va, exog_2d_full)
        yhat_std = model(X_in)
        yhat = y_from_std(yhat_std).cpu().numpy()
        y_hat_full[LOOKBACK : T_tr + T_va] = yhat

        # autoregressive over test
        y_std_full = y_to_std(y_full).clone()           # we'll overwrite test positions
        for p in range(T_tr + T_va, T_all):
            y_win = y_std_full[p - LOOKBACK : p]
            x_win = exog_2d_full[p - LOOKBACK : p]
            feat  = torch.cat([y_win.unsqueeze(-1), x_win], dim=-1).unsqueeze(0)
            zhat  = model(feat)                          # (1,)
            yhat_p = y_from_std(zhat).clamp(min=0.0)
            y_hat_full[p]      = float(yhat_p.item())
            y_std_full[p]      = (yhat_p - mean_tr) / std_tr   # feed back

    return {
        'model': model,
        'history': history,
        'best_val_loss':  best_val,
        'best_val_rmsle': min(h['val_rmsle'] for h in history),
        'y_hat_full': y_hat_full,
        'wall_sec': wall,
        'state_dict_cpu': best_state,
    }
"""))

    cells.append(md("""
    ## Step 1 — capacity sweep, LSTM-exo (composite_index)
    """))

    cells.append(code("""
import pandas as pd

# z-scored composite_index column on DEVICE
exog_composite = x_to_std(x_full).unsqueeze(-1)   # (T_all, 1)
print('exog_composite shape :', exog_composite.shape)

hidden_grid = [32, 64, 128]
sweep_results = []
sweep_start = time.time()
for hd in hidden_grid:
    print(f'\\n=== sweep LSTM-exo hidden={hd} seed=42 ===')
    r = train_lstm(exog_composite, hidden=hd, seed=42,
                   max_epochs=500, patience=30, log_every=50, verbose=True)
    sweep_results.append({
        'model':         'LSTM-exo',
        'hidden':        hd,
        'seed':          42,
        'best_val_loss': r['best_val_loss'],
        'best_val_rmsle':r['best_val_rmsle'],
        'wall_sec':      r['wall_sec'],
        'n_epochs':      len(r['history']),
    })
    print(f'  -> val_rmsle={r["best_val_rmsle"]:.4f}  wall={r["wall_sec"]:.1f}s')

sweep_total = time.time() - sweep_start
sweep_df = pd.DataFrame(sweep_results).sort_values('best_val_loss').reset_index(drop=True)
print('\\n', sweep_df.to_string(index=False))
sweep_df.to_csv(os.path.join(DRIVE_ROOT, 'capacity_sweep_lstm_exo.csv'), index=False)
top1_hidden = int(sweep_df.iloc[0]['hidden'])
print('top-1 hidden :', top1_hidden)
"""))

    cells.append(md("""
    ## Step 2 — retrain top-1 with seeds {42, 137, 2025}
    """))

    cells.append(code("""
SEEDS = [42, 137, 2025]
final_runs = []
for seed in SEEDS:
    print(f'\\n=== final LSTM-exo hidden={top1_hidden} seed={seed} ===')
    r = train_lstm(exog_composite, hidden=top1_hidden, seed=seed,
                   max_epochs=500, patience=30, log_every=100, verbose=True)
    y_true_all = y_full.cpu().numpy()
    split_arr  = (['train'] * T_tr) + (['val'] * T_va) + (['test'] * T_te)
    pred_df = pd.DataFrame({
        'date': all_dates, 'split': split_arr,
        'y_true': y_true_all, 'y_hat': r['y_hat_full'],
    })
    pred_df.to_csv(os.path.join(DRIVE_ROOT, 'predictions',
                                f'LSTM-exo_seed{seed}.csv'), index=False)
    torch.save({
        'state_dict': r['state_dict_cpu'],
        'config': {'model': 'LSTM-exo', 'hidden': top1_hidden, 'seed': seed,
                   'lookback': LOOKBACK, 'input_size': 2},
    }, os.path.join(DRIVE_ROOT, 'models', f'LSTM-exo_seed{seed}.pt'))
    pd.DataFrame(r['history']).to_csv(
        os.path.join(DRIVE_ROOT, 'training_logs', f'LSTM-exo_seed{seed}.csv'), index=False)

    y_hat_te = r['y_hat_full'][-T_te:]
    y_te_np  = y_true_all[-T_te:]
    test_rmsle = float(np.sqrt(np.mean(
        (np.log1p(np.clip(y_hat_te, 0, None)) - np.log1p(y_te_np)) ** 2)))
    final_runs.append({
        'model': 'LSTM-exo', 'hidden': top1_hidden, 'seed': seed,
        'best_val_loss': r['best_val_loss'],
        'best_val_rmsle': r['best_val_rmsle'],
        'test_rmsle': test_rmsle,
        'wall_sec': r['wall_sec'],
        'n_epochs': len(r['history']),
    })
    print(f'  -> val_rmsle={r["best_val_rmsle"]:.4f}  test_rmsle={test_rmsle:.4f}'
          f'  wall={r["wall_sec"]:.1f}s')

final_df = pd.DataFrame(final_runs)
print('\\n', final_df.to_string(index=False))
final_df.to_csv(os.path.join(DRIVE_ROOT, 'lstm_exo_final_runs.csv'), index=False)

m = float(final_df['test_rmsle'].mean()); s = float(final_df['test_rmsle'].std())
ratio = s / m if m > 0 else float('inf')
seed_variance_high = ratio > 0.30
print(f'\\nseed RMSLE mean={m:.4f}  std={s:.4f}  std/mean={ratio:.2%}')

extra_runs = []
if seed_variance_high:
    EXTRA = [501, 9000]
    for seed in EXTRA:
        print(f'\\n=== extra LSTM-exo hidden={top1_hidden} seed={seed} ===')
        r = train_lstm(exog_composite, hidden=top1_hidden, seed=seed,
                       max_epochs=500, patience=30, log_every=100, verbose=True)
        y_true_all = y_full.cpu().numpy()
        split_arr  = (['train'] * T_tr) + (['val'] * T_va) + (['test'] * T_te)
        pd.DataFrame({'date': all_dates, 'split': split_arr,
                      'y_true': y_true_all, 'y_hat': r['y_hat_full']}
                    ).to_csv(os.path.join(DRIVE_ROOT, 'predictions',
                                          f'LSTM-exo_seed{seed}.csv'), index=False)
        y_hat_te = r['y_hat_full'][-T_te:]; y_te_np = y_true_all[-T_te:]
        test_rmsle = float(np.sqrt(np.mean(
            (np.log1p(np.clip(y_hat_te, 0, None)) - np.log1p(y_te_np)) ** 2)))
        extra_runs.append({'model':'LSTM-exo','hidden':top1_hidden,'seed':seed,
                           'best_val_loss':r['best_val_loss'],
                           'best_val_rmsle':r['best_val_rmsle'],
                           'test_rmsle':test_rmsle,
                           'wall_sec':r['wall_sec'],'n_epochs':len(r['history'])})
    pd.DataFrame(extra_runs).to_csv(
        os.path.join(DRIVE_ROOT, 'lstm_exo_extra_runs.csv'), index=False)
"""))

    cells.append(md("""
    ## Optional — LSTM-exo-16 (16 normalized keyword columns)

    Run if wall-clock permits. Skipped automatically if the sweep + final
    training above already used more than ~2400 seconds.
    """))

    cells.append(code("""
LSTM_EXO_16_TIME_BUDGET = 2400.0
elapsed = sum(r['wall_sec'] for r in final_runs) + sweep_total
print(f'LSTM-exo wall-clock so far : {elapsed:.1f}s '
      f'(budget {LSTM_EXO_16_TIME_BUDGET:.0f}s for LSTM-exo-16)')
run_lstm_exo_16 = elapsed < LSTM_EXO_16_TIME_BUDGET
print('run LSTM-exo-16 :', run_lstm_exo_16)
"""))

    cells.append(code("""
final_runs_16 = []
sweep_results_16 = []
if run_lstm_exo_16:
    # z-score the 16 keyword cols on DEVICE
    exog_kw = (x_kw_full - x_kw_mean) / x_kw_std    # (T_all, 16)
    print('exog_kw shape :', exog_kw.shape)

    # mini-sweep: hidden ∈ {32, 64}; pick best, then 3 seeds
    for hd in [32, 64]:
        print(f'\\n=== sweep LSTM-exo-16 hidden={hd} seed=42 ===')
        r = train_lstm(exog_kw, hidden=hd, seed=42,
                       max_epochs=500, patience=30, log_every=100, verbose=True)
        sweep_results_16.append({
            'model':'LSTM-exo-16','hidden':hd,'seed':42,
            'best_val_loss':r['best_val_loss'],
            'best_val_rmsle':r['best_val_rmsle'],
            'wall_sec':r['wall_sec'],'n_epochs':len(r['history']),
        })
        print(f'  -> val_rmsle={r["best_val_rmsle"]:.4f}  wall={r["wall_sec"]:.1f}s')
    sw16_df = pd.DataFrame(sweep_results_16).sort_values('best_val_loss').reset_index(drop=True)
    top1_hidden_16 = int(sw16_df.iloc[0]['hidden'])
    sw16_df.to_csv(os.path.join(DRIVE_ROOT, 'capacity_sweep_lstm_exo_16.csv'), index=False)

    for seed in SEEDS:
        print(f'\\n=== final LSTM-exo-16 hidden={top1_hidden_16} seed={seed} ===')
        r = train_lstm(exog_kw, hidden=top1_hidden_16, seed=seed,
                       max_epochs=500, patience=30, log_every=100, verbose=True)
        y_true_all = y_full.cpu().numpy()
        split_arr  = (['train'] * T_tr) + (['val'] * T_va) + (['test'] * T_te)
        pd.DataFrame({'date': all_dates, 'split': split_arr,
                      'y_true': y_true_all, 'y_hat': r['y_hat_full']}
                    ).to_csv(os.path.join(DRIVE_ROOT, 'predictions',
                                          f'LSTM-exo-16_seed{seed}.csv'), index=False)
        torch.save({
            'state_dict': r['state_dict_cpu'],
            'config': {'model':'LSTM-exo-16','hidden':top1_hidden_16,'seed':seed,
                       'lookback':LOOKBACK,'input_size':17},
        }, os.path.join(DRIVE_ROOT, 'models', f'LSTM-exo-16_seed{seed}.pt'))
        pd.DataFrame(r['history']).to_csv(
            os.path.join(DRIVE_ROOT, 'training_logs', f'LSTM-exo-16_seed{seed}.csv'), index=False)
        y_hat_te = r['y_hat_full'][-T_te:]; y_te_np = y_true_all[-T_te:]
        test_rmsle = float(np.sqrt(np.mean(
            (np.log1p(np.clip(y_hat_te, 0, None)) - np.log1p(y_te_np)) ** 2)))
        final_runs_16.append({'model':'LSTM-exo-16','hidden':top1_hidden_16,'seed':seed,
                              'best_val_loss':r['best_val_loss'],
                              'best_val_rmsle':r['best_val_rmsle'],
                              'test_rmsle':test_rmsle,
                              'wall_sec':r['wall_sec'],'n_epochs':len(r['history'])})
        print(f'  -> val_rmsle={r["best_val_rmsle"]:.4f}  test_rmsle={test_rmsle:.4f}'
              f'  wall={r["wall_sec"]:.1f}s')
    pd.DataFrame(final_runs_16).to_csv(
        os.path.join(DRIVE_ROOT, 'lstm_exo_16_final_runs.csv'), index=False)
else:
    print('skipped LSTM-exo-16 (wall-clock budget exceeded)')
"""))

    cells.append(code("""
meta = {
    'notebook':         'nb05_train_lstm_exo',
    'timestamp':        datetime.datetime.now().isoformat(),
    'gpu':              torch.cuda.get_device_name(0),
    'torch':            torch.__version__,
    'lookback':         LOOKBACK,
    'sweep_grid':       hidden_grid,
    'top1_hidden':      top1_hidden,
    'seeds':            SEEDS,
    'lstm_exo_16_ran':  bool(run_lstm_exo_16),
    'sweep_total_sec':  sweep_total,
    'capacity_sweep':   'default',
}
with open(os.path.join(DRIVE_ROOT, 'nb05_meta.json'), 'w') as f:
    json.dump(meta, f, indent=2)
print(json.dumps(meta, indent=2))
print('\\nnb05 done.')
"""))

    write_nb(out_path, cells)


if __name__ == '__main__':
    import sys
    build(sys.argv[1])
