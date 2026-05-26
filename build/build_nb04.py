"""nb04_train_arimax.ipynb — SARIMAX with auto_arima + composite_index exog.

Runtime: CPU.
"""
from nbutil import md, code, write_nb, CPU_HEADER


def build(out_path: str):
    cells = []

    cells.append(md("""
    # nb04 — ARIMAX (SARIMAX + composite_index exog)

    **Runtime**: CPU. SARIMAX is deterministic given (order, exog, data); no
    seed loop. Three identical copies are emitted (`seed42`, `seed137`,
    `seed2025`) for pipeline uniformity in nb06.

    Procedure:

    1. Test exog lag ∈ {0, 7, 14}: at each lag, run `auto_arima` on the train
       window only and pick the lag that minimizes train AIC.
    2. Refit the chosen (order, lag) on train+val (so the model sees the most
       recent data before forecasting).
    3. Forecast the 229-day test span with `forecast(steps=T_test, exog=...)`.
    """))

    cells.append(code(CPU_HEADER))

    cells.append(code("""
# install pmdarima if missing
try:
    import pmdarima
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'pmdarima'])
    import pmdarima
print('pmdarima :', pmdarima.__version__)
import statsmodels
print('statsmodels :', statsmodels.__version__)
"""))

    cells.append(code("""
import pandas as pd
from pmdarima import auto_arima
from statsmodels.tsa.statespace.sarimax import SARIMAX

tensors_dir = os.path.join(DRIVE_ROOT, 'tensors')
for sub in ['predictions', 'models']:
    os.makedirs(os.path.join(DRIVE_ROOT, sub), exist_ok=True)
train = torch.load(os.path.join(tensors_dir, 'train.pt'))
val   = torch.load(os.path.join(tensors_dir, 'val.pt'))
test  = torch.load(os.path.join(tensors_dir, 'test.pt'))

# stay in CPU/numpy land — no GPU calls in this notebook
y_tr = train['y'].numpy();   x_tr = train['x_exog'].numpy()
y_va = val  ['y'].numpy();   x_va = val  ['x_exog'].numpy()
y_te = test ['y'].numpy();   x_te = test ['x_exog'].numpy()

T_tr, T_va, T_te = len(y_tr), len(y_va), len(y_te)
all_dates = train['dates'] + val['dates'] + test['dates']
print('shapes:', T_tr, T_va, T_te)
"""))

    cells.append(code("""
def make_lagged(x, lag):
    \"\"\"Shift x forward by lag days (i.e. exog at day t = x[t - lag]).\"\"\"
    if lag == 0:
        return x.copy()
    out = np.empty_like(x)
    out[:lag] = x[0]    # pad with first value
    out[lag:] = x[:-lag]
    return out

# concatenate exog across the whole timeline once
x_full = np.concatenate([x_tr, x_va, x_te])
y_full = np.concatenate([y_tr, y_va, y_te])
print('full exog/y shapes :', x_full.shape, y_full.shape)
"""))

    cells.append(code("""
import time
lag_grid = [0, 7, 14]
lag_results = []
for lag in lag_grid:
    print(f'\\n=== auto_arima train-only, lag={lag} ===')
    x_full_lag = make_lagged(x_full, lag)
    x_tr_lag   = x_full_lag[:T_tr]
    t0 = time.time()
    m = auto_arima(
        y_tr,
        exogenous=x_tr_lag.reshape(-1, 1),
        seasonal=False,
        max_p=5, max_d=2, max_q=5,
        stepwise=True,
        suppress_warnings=True,
        error_action='ignore',
        trace=False,
    )
    wall = time.time() - t0
    print(f'  lag={lag}  order={m.order}  AIC={m.aic():.2f}  wall={wall:.1f}s')
    lag_results.append({
        'lag': lag, 'order': m.order, 'aic': float(m.aic()),
        'wall_sec': wall,
    })

lag_df = pd.DataFrame(lag_results).sort_values('aic').reset_index(drop=True)
print('\\n', lag_df.to_string(index=False))
best = lag_df.iloc[0]
best_lag   = int(best['lag'])
best_order = best['order']
print(f'\\nselected lag={best_lag}  order={best_order}')
"""))

    cells.append(code("""
# refit on train+val with chosen lag/order; forecast test
x_full_lag = make_lagged(x_full, best_lag)
x_trva_lag = x_full_lag[:T_tr + T_va]
x_te_lag   = x_full_lag[T_tr + T_va:]
y_trva     = np.concatenate([y_tr, y_va])

print(f'refit SARIMAX{best_order} on train+val (n={len(y_trva)}) ...')
fit = SARIMAX(y_trva,
              exog=x_trva_lag.reshape(-1, 1),
              order=best_order,
              enforce_stationarity=False,
              enforce_invertibility=False).fit(disp=False)
print(fit.summary().tables[0])

# in-sample fitted for train+val (so the predictions CSV has fitted values)
fitted_trva = np.asarray(fit.fittedvalues)
forecast    = np.asarray(fit.forecast(steps=T_te,
                                       exog=x_te_lag.reshape(-1, 1)))

y_hat_full = np.concatenate([fitted_trva, forecast])
assert y_hat_full.shape[0] == T_tr + T_va + T_te
"""))

    cells.append(code("""
split_arr = (['train'] * T_tr) + (['val'] * T_va) + (['test'] * T_te)
pred_df = pd.DataFrame({
    'date':   all_dates,
    'split':  split_arr,
    'y_true': y_full,
    'y_hat':  y_hat_full,
})

# emit three identical files keyed by seed for downstream uniformity
SEEDS = [42, 137, 2025]
for s in SEEDS:
    p = os.path.join(DRIVE_ROOT, 'predictions', f'ARIMAX_seed{s}.csv')
    pred_df.to_csv(p, index=False)
print('wrote ARIMAX_seed{42,137,2025}.csv')

# also a single canonical CSV
pred_df.to_csv(os.path.join(DRIVE_ROOT, 'predictions', 'ARIMAX.csv'), index=False)

# quick test-span RMSLE
y_hat_te = forecast
test_rmsle = float(np.sqrt(np.mean(
    (np.log1p(np.clip(y_hat_te, 0, None)) - np.log1p(y_te)) ** 2)))
print(f'test RMSLE = {test_rmsle:.4f}')
"""))

    cells.append(code("""
# persist the fitted model + chosen config
import pickle
model_path = os.path.join(DRIVE_ROOT, 'models', 'ARIMAX.pkl')
with open(model_path, 'wb') as f:
    pickle.dump({
        'fit':       fit,
        'order':     tuple(best_order),
        'lag':       best_lag,
        'aic_table': lag_df.to_dict('records'),
    }, f)
print('wrote', model_path)
"""))

    cells.append(code("""
meta = {
    'notebook':            'nb04_train_arimax',
    'timestamp':           datetime.datetime.now().isoformat(),
    'arimax_deterministic': True,
    'lag_grid':            lag_grid,
    'lag_aic':             lag_df.to_dict('records'),
    'selected_lag':        best_lag,
    'selected_order':      list(best_order),
    'test_rmsle':          test_rmsle,
    'statsmodels':         statsmodels.__version__,
    'pmdarima':            pmdarima.__version__,
    'numpy':               np.__version__,
    'pandas':              pd.__version__,
}
with open(os.path.join(DRIVE_ROOT, 'nb04_meta.json'), 'w') as f:
    json.dump(meta, f, indent=2)
print(json.dumps(meta, indent=2))
print('\\nnb04 done.')
"""))

    write_nb(out_path, cells)


if __name__ == '__main__':
    import sys
    build(sys.argv[1])
