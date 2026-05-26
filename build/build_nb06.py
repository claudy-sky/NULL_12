"""nb06_evaluate_and_compare.ipynb — metrics panel, aggregation, plots.

Runtime: CPU.
"""
from nbutil import md, code, write_nb, CPU_HEADER


def build(out_path: str):
    cells = []

    cells.append(md("""
    # nb06 — evaluate and compare

    **Runtime**: CPU.

    Loads every `predictions/<model>_seed{42,137,2025}.csv` written by
    nb02–nb05 and computes the 5-metric panel on the **test split**:

    - RMSLE
    - R²
    - ME (mean error, predicted − true)
    - Peak Timing Error (days)
    - Peak Magnitude Error (%)

    Aggregates over seeds (mean ± std) and merges with the classical Phase 2.1
    compartmental predictions if `tensors/classical_predictions.csv` exists.
    Produces four diagnostic plots and a single `metadata.json` covering the
    whole Phase 3.1 run.
    """))

    cells.append(code(CPU_HEADER))

    cells.append(code("""
import pandas as pd, glob
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

PRED_DIR = os.path.join(DRIVE_ROOT, 'predictions')
PLOT_DIR = os.path.join(DRIVE_ROOT, 'plots')
LOG_DIR  = os.path.join(DRIVE_ROOT, 'training_logs')
os.makedirs(PLOT_DIR, exist_ok=True)

tensors_dir = os.path.join(DRIVE_ROOT, 'tensors')
test = torch.load(os.path.join(tensors_dir, 'test.pt'))
val  = torch.load(os.path.join(tensors_dir, 'val.pt'))
train= torch.load(os.path.join(tensors_dir, 'train.pt'))
with open(os.path.join(tensors_dir, 'splits.json')) as f:
    splits = json.load(f)
print('splits:', splits)

y_te = test['y'].numpy()
dates_te = test['dates']
T_te = len(y_te)
print('T_te =', T_te)
"""))

    cells.append(code("""
def metrics_panel(y_hat_test, y_true_test):
    yh = np.asarray(y_hat_test, dtype=np.float64)
    yt = np.asarray(y_true_test, dtype=np.float64)
    yh = np.where(np.isnan(yh), 0.0, yh)
    yh = np.clip(yh, 0.0, None)
    rmsle = float(np.sqrt(np.mean((np.log1p(yh) - np.log1p(yt)) ** 2)))
    r2    = float(r2_score(yt, yh))
    me    = float(np.mean(yh - yt))
    # peak metrics: locate the test-span peak in y_true vs y_hat
    pk_true = int(np.argmax(yt))
    pk_hat  = int(np.argmax(yh))
    timing_err = float(pk_hat - pk_true)                              # days
    mag_true   = float(yt[pk_true]); mag_hat = float(yh[pk_hat])
    mag_err_pct = float(100.0 * (mag_hat - mag_true) / max(mag_true, 1e-9))
    return {
        'rmsle':           rmsle,
        'r2':              r2,
        'me':              me,
        'peak_timing_err': timing_err,
        'peak_mag_err_pct': mag_err_pct,
    }
"""))

    cells.append(code("""
files = sorted(glob.glob(os.path.join(PRED_DIR, '*_seed*.csv')))
print(f'found {len(files)} prediction files')
for f in files: print(' ', os.path.basename(f))

rows = []
for f in files:
    base = os.path.basename(f).replace('.csv', '')
    # expected pattern: <model>_seed<seed>  (model may contain '_' for
    # the canonical alias 'DD-N-ODE' etc., but in our naming model+seed is
    # always last-token "_seed42")
    if '_seed' not in base: continue
    model_part, seed_part = base.rsplit('_seed', 1)
    seed = int(seed_part)
    # skip the per-config_tag intermediate files (e.g. DD-N-ODE_w32d2_seedX)
    # keep only canonical ones: split on '_' once after model name
    if '_w' in model_part or '_h' in model_part:
        # config-tagged file: keep it for the capacity sweep view but mark as such
        canonical = False
    else:
        canonical = True
    df = pd.read_csv(f)
    df_test = df[df['split'] == 'test'].reset_index(drop=True)
    if df_test.empty:
        print(f'  WARN: {base} has no test rows; skipping')
        continue
    mp = metrics_panel(df_test['y_hat'].values, df_test['y_true'].values)
    rows.append({'model': model_part, 'seed': seed, 'canonical': canonical, **mp})

metrics_df = pd.DataFrame(rows)
print('\\n', metrics_df.to_string(index=False))
metrics_df.to_csv(os.path.join(DRIVE_ROOT, 'final_metrics.csv'), index=False)
print('\\nwrote final_metrics.csv')
"""))

    cells.append(code("""
# classical Phase 2.1 predictions, if present
cls_path = os.path.join(tensors_dir, 'classical_predictions.csv')
classical_present = os.path.exists(cls_path)
classical_rows = []
if classical_present:
    cls = pd.read_csv(cls_path); cls['date'] = pd.to_datetime(cls['date'])
    # align to test span by date
    test_dates_dt = pd.to_datetime(dates_te)
    cls_test = cls[cls['date'].isin(test_dates_dt)].sort_values('date').reset_index(drop=True)
    # sanity
    if len(cls_test) != T_te:
        print(f'WARN: classical_predictions rows in test span = {len(cls_test)} '
              f'(expected {T_te}); proceeding with whatever overlap exists')
    expected_models = ['sir', 'seird', 'seirs', 'sirws']
    for col in expected_models:
        if col not in cls_test.columns:
            print(f'  skip {col}: not in classical_predictions columns')
            continue
        yh = cls_test[col].values
        # if cls_test < T_te, interpolate naively (or pad with last value)
        if len(yh) < T_te:
            pad = np.full(T_te - len(yh), yh[-1] if len(yh) else 0.0)
            yh = np.concatenate([yh, pad])
        mp = metrics_panel(yh, y_te)
        classical_rows.append({'model': col.upper(), 'seed': -1, 'canonical': True, **mp})
        print(f'  classical {col.upper():6s}  RMSLE={mp["rmsle"]:.4f}  R2={mp["r2"]:.4f}')

if classical_rows:
    metrics_df = pd.concat([metrics_df, pd.DataFrame(classical_rows)], ignore_index=True)
    metrics_df.to_csv(os.path.join(DRIVE_ROOT, 'final_metrics.csv'), index=False)
    print('appended classical rows to final_metrics.csv')
"""))

    cells.append(code("""
canonical_df = metrics_df[metrics_df['canonical']].copy()
metric_cols = ['rmsle', 'r2', 'me', 'peak_timing_err', 'peak_mag_err_pct']

agg = (canonical_df.groupby('model')[metric_cols]
                   .agg(['mean', 'std'])
                   .reset_index())
# flatten multi-index columns
agg.columns = ['model'] + [f'{m}_{s}' for m in metric_cols for s in ('mean', 'std')]

# preferred row order if present
ORDER = ['SIR', 'SEIRD', 'SEIRS', 'SIRWS', 'DD-N-ODE', 'DD-N-SIRWS', 'ARIMAX', 'LSTM-exo', 'LSTM-exo-16']
order_idx = {m: i for i, m in enumerate(ORDER)}
agg['_o'] = agg['model'].map(lambda m: order_idx.get(m, len(ORDER)))
agg = agg.sort_values(['_o', 'model']).drop(columns=['_o']).reset_index(drop=True)

print(agg.to_string(index=False))
agg.to_csv(os.path.join(DRIVE_ROOT, 'final_metrics_aggregated.csv'), index=False)
print('\\nwrote final_metrics_aggregated.csv')

# also a tidy text version
with open(os.path.join(DRIVE_ROOT, 'final_metrics_aggregated.txt'), 'w') as f:
    f.write(agg.to_string(index=False))
"""))

    cells.append(md("""
    ## Diagnostic plots
    """))

    cells.append(code("""
# (1) loss_curves.png — train/val loss for canonical neural models, one panel per (model, seed)
import re
log_files = sorted(glob.glob(os.path.join(LOG_DIR, '*.csv')))
# group by model: take canonical training logs (those that came from the
# canonical config_tag will have files like DD-N-ODE_w32d2_seed42.csv; we'll
# pick one log per model and aggregate seeds in one panel)
def model_name_from_log(p):
    base = os.path.basename(p).replace('.csv','')
    # base like "DD-N-ODE_w32d2_seed42" or "LSTM-exo_seed42"
    parts = base.split('_')
    return parts[0]

by_model = {}
for f in log_files:
    m = model_name_from_log(f)
    by_model.setdefault(m, []).append(f)

models_with_logs = sorted(by_model.keys())
n_models = len(models_with_logs)
if n_models:
    fig, axes = plt.subplots(1, n_models, figsize=(4.0 * n_models, 3.5), squeeze=False)
    for ax, m in zip(axes[0], models_with_logs):
        for fp in by_model[m]:
            seed = re.search(r'seed(\\d+)', os.path.basename(fp))
            label = f'seed {seed.group(1)}' if seed else os.path.basename(fp)
            d = pd.read_csv(fp)
            ax.plot(d['epoch'], d['train_loss'], lw=1, alpha=0.5)
            ax.plot(d['epoch'], d['val_loss'],   lw=1.2, label=label)
        ax.set_title(m); ax.set_xlabel('epoch'); ax.set_ylabel('composite loss')
        ax.set_yscale('log'); ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'loss_curves.png'), dpi=120)
    plt.show()
    print('saved loss_curves.png')
else:
    print('no training logs found')
"""))

    cells.append(code("""
# (2) predictions_overlay.png — test span: y_true plus one curve per model (seed=42)
canonical_models = sorted(set(canonical_df['model']))
plt.figure(figsize=(10, 5))
plt.plot(pd.to_datetime(dates_te), y_te, 'k-', lw=1.5, label='observed')
for m in canonical_models:
    p = os.path.join(PRED_DIR, f'{m}_seed42.csv')
    if not os.path.exists(p):
        continue
    d = pd.read_csv(p)
    d_te = d[d['split'] == 'test'].reset_index(drop=True)
    plt.plot(pd.to_datetime(d_te['date']), d_te['y_hat'], lw=1.0, label=m)
plt.xlabel('date'); plt.ylabel('smoothed cases'); plt.legend(fontsize=8, ncol=2)
plt.title('test-span forecasts, seed=42')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, 'predictions_overlay.png'), dpi=120)
plt.show()
print('saved predictions_overlay.png')
"""))

    cells.append(code("""
# (3) peak_zoom.png — ±30 days around true test-peak
pk_true = int(np.argmax(y_te))
lo = max(0, pk_true - 30); hi = min(T_te, pk_true + 31)
xt = pd.to_datetime(dates_te)
plt.figure(figsize=(10, 5))
plt.plot(xt[lo:hi], y_te[lo:hi], 'k-', lw=1.7, label='observed')
for m in canonical_models:
    p = os.path.join(PRED_DIR, f'{m}_seed42.csv')
    if not os.path.exists(p):
        continue
    d = pd.read_csv(p); d_te = d[d['split']=='test'].reset_index(drop=True)
    plt.plot(xt[lo:hi], d_te['y_hat'].values[lo:hi], lw=1.2, label=m)
plt.axvline(xt[pk_true], color='gray', linestyle='--', alpha=0.5)
plt.xlabel('date'); plt.ylabel('smoothed cases'); plt.legend(fontsize=8, ncol=2)
plt.title(f'peak zoom (test peak @ {dates_te[pk_true]})')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, 'peak_zoom.png'), dpi=120)
plt.show()
print('saved peak_zoom.png')
"""))

    cells.append(code("""
# (4) metrics_bar.png — RMSLE mean ± std across seeds, per canonical model
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 4))
mods = agg['model'].tolist()
means = agg['rmsle_mean'].values
stds  = agg['rmsle_std' ].fillna(0).values
xs = np.arange(len(mods))
ax.bar(xs, means, yerr=stds, capsize=4, color='#3a6ea5', alpha=0.85)
ax.set_xticks(xs); ax.set_xticklabels(mods, rotation=30, ha='right')
ax.set_ylabel('test RMSLE  (mean ± std across seeds)')
ax.set_title('Phase 3.1 — test-set RMSLE per model')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, 'metrics_bar.png'), dpi=120)
plt.show()
print('saved metrics_bar.png')
"""))

    cells.append(md("""
    ## Compose the global `metadata.json`
    """))

    cells.append(code("""
def load_json(p):
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)

env_nb00       = load_json(os.path.join(DRIVE_ROOT, 'env_nb00.json'))
gate_result    = load_json(os.path.join(DRIVE_ROOT, 'determinism_gate_result.json'))
nb01_meta      = load_json(os.path.join(tensors_dir, 'nb01_meta.json'))
nb02_meta      = load_json(os.path.join(DRIVE_ROOT, 'nb02_meta.json'))
nb03_meta      = load_json(os.path.join(DRIVE_ROOT, 'nb03_meta.json'))
nb04_meta      = load_json(os.path.join(DRIVE_ROOT, 'nb04_meta.json'))
nb05_meta      = load_json(os.path.join(DRIVE_ROOT, 'nb05_meta.json'))
classical_stat = load_json(os.path.join(tensors_dir, 'classical_status.json'))

# per-model seed_variance_high
per_model_variance = {}
for m in canonical_df['model'].unique():
    sub = canonical_df[canonical_df['model'] == m]
    if len(sub) < 2:
        per_model_variance[m] = {'n_seeds': int(len(sub)), 'std_over_mean': None,
                                 'high': False}
        continue
    mn = float(sub['rmsle'].mean()); sd = float(sub['rmsle'].std())
    ratio = sd / mn if mn > 0 else float('inf')
    per_model_variance[m] = {
        'n_seeds': int(len(sub)),
        'mean_rmsle': mn,
        'std_rmsle':  sd,
        'std_over_mean': ratio,
        'high': bool(ratio > 0.30),
    }

global_meta = {
    'phase':                  '3.1',
    'timestamp':              datetime.datetime.now().isoformat(),
    'seeds':                  [42, 137, 2025],
    'composite_loss_weights': {'L_mse': 0.5, 'L_msle': 0.5},
    'ode_solver':             {'method': 'rk4',
                                'dd_n_ode_step_size': 0.05,
                                'dd_n_sirws_default_step_size': 0.01,
                                'dd_n_sirws_fallback_step_size': 0.005,
                                'backprop': 'direct (non-adjoint)'},
    'precision':              'fp32',
    'capacity_sweep':         {
        'nb02': nb02_meta.get('capacity_sweep') if nb02_meta else None,
        'nb03': nb03_meta.get('capacity_sweep') if nb03_meta else None,
        'nb05': nb05_meta.get('capacity_sweep') if nb05_meta else None,
    },
    'determinism_gate':       gate_result,
    'env_nb00':               env_nb00,
    'nb01_meta':              nb01_meta,
    'nb02_meta':              nb02_meta,
    'nb03_meta':              nb03_meta,
    'nb04_meta':              nb04_meta,
    'nb05_meta':              nb05_meta,
    'classical_predictions':  (classical_stat or {}).get('classical_predictions'),
    'per_model_seed_variance': per_model_variance,
    'gpu_per_notebook':       {
        'nb00': (env_nb00 or {}).get('gpu'),
        'nb02': (nb02_meta or {}).get('gpu'),
        'nb03': (nb03_meta or {}).get('gpu'),
        'nb05': (nb05_meta or {}).get('gpu'),
    },
    'wall_clock_seconds_per_notebook': {
        'nb02_sweep_total':  (nb02_meta or {}).get('sweep_total_sec'),
        'nb03_sweep_total':  (nb03_meta or {}).get('sweep_total_sec'),
        'nb05_sweep_total':  (nb05_meta or {}).get('sweep_total_sec'),
    },
    'fp32_stiffness_failures': {
        'sweep': (nb03_meta or {}).get('fp32_stiffness_failures_sweep'),
        'final': (nb03_meta or {}).get('fp32_stiffness_failures_final'),
    },
    'step_size_fallback_configs_dd_n_sirws':
        (nb03_meta or {}).get('step_size_fallback_configs'),
    'torch_compile': {
        'nb02': (nb02_meta or {}).get('torch_compile'),
        'nb03': (nb03_meta or {}).get('torch_compile'),
    },
    'arimax_deterministic':   (nb04_meta or {}).get('arimax_deterministic', True),
    'lstm_exo_16_ran':        (nb05_meta or {}).get('lstm_exo_16_ran'),
}
with open(os.path.join(DRIVE_ROOT, 'metadata.json'), 'w') as f:
    json.dump(global_meta, f, indent=2)
print(json.dumps(global_meta, indent=2))
print('\\nwrote metadata.json')
print('\\nnb06 done.')
"""))

    write_nb(out_path, cells)


if __name__ == '__main__':
    import sys
    build(sys.argv[1])
