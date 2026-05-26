"""nb01_load_phase21.ipynb — Phase 2.1 data ingest, FP32 tensor emission.

Runtime: CPU.
"""
from nbutil import md, code, write_nb, CPU_HEADER


def build(out_path: str):
    cells = []

    cells.append(md("""
    # nb01 — load Phase 2.1, write FP32 tensors

    **Runtime**: CPU.

    Inputs (Phase 2.1 outputs in Drive):

    - `creative-research/Phase2.1/jhu_california_processed.csv`     — date, smoothed_cases, split
    - `creative-research/Phase2.1/trends_california_composite.csv`  — date, composite_index, split
    - `creative-research/Phase2.1/trends_california_normalized.csv` — date, 16 keyword columns, split
    - `creative-research/Phase2.1/compartmental_predictions.csv`    — OPTIONAL: date, sir, seird, seirs, sirws

    Outputs to `creative-research/Phase3.1/tensors/`:

    - `ts_full.pt`       — full series (y, x_exog, t_days, x_kw, split_idx)
    - `train.pt` / `val.pt` / `test.pt`
    - `norm_stats.pt`    — train mean/std of y, plus exog stats
    - `splits.json`      — date ranges and integer split boundaries

    Schema sanity:
    - 1143 rows total = 823 train + 91 val + 229 test (chronological 72:8:20)
    - all CSVs share the same daily index 2020-01-22 … 2023-03-09
    - splits agree across files
    """))

    cells.append(code(CPU_HEADER))

    cells.append(code("""
import pandas as pd

PHASE21 = '/content/drive/MyDrive/creative-research/Phase2.1'
P3      = '/content/drive/MyDrive/creative-research/Phase3.1'
os.makedirs(os.path.join(P3, 'tensors'), exist_ok=True)

paths = {
    'cases':      os.path.join(PHASE21, 'jhu_california_processed.csv'),
    'composite':  os.path.join(PHASE21, 'trends_california_composite.csv'),
    'normalized': os.path.join(PHASE21, 'trends_california_normalized.csv'),
    'classical':  os.path.join(PHASE21, 'compartmental_predictions.csv'),
}
for k, p in paths.items():
    print(f'{k:11s} : {"OK " if os.path.exists(p) else "MISSING"} {p}')
"""))

    cells.append(code("""
cases     = pd.read_csv(paths['cases']);     cases['date']     = pd.to_datetime(cases['date'])
composite = pd.read_csv(paths['composite']); composite['date'] = pd.to_datetime(composite['date'])
norm_df   = pd.read_csv(paths['normalized']); norm_df['date']  = pd.to_datetime(norm_df['date'])

print('cases    :', cases.shape, list(cases.columns))
print('composite:', composite.shape, list(composite.columns))
print('keywords :', norm_df.shape, list(norm_df.columns)[:5], '...')

# expect chronological alignment
assert cases['date'].is_monotonic_increasing
assert composite['date'].is_monotonic_increasing
assert norm_df  ['date'].is_monotonic_increasing
assert (cases['date'].values == composite['date'].values).all(), 'date misalign cases vs composite'
assert (cases['date'].values == norm_df['date'].values).all(),   'date misalign cases vs keywords'

print('date range :', cases['date'].iloc[0].date(), '->', cases['date'].iloc[-1].date())
print('n_rows     :', len(cases))
"""))

    cells.append(code("""
# split labels must agree across files
assert (cases['split'].values == composite['split'].values).all(), 'split misalign cases vs composite'
assert (cases['split'].values == norm_df['split'].values).all(),   'split misalign cases vs keywords'

split_counts = cases['split'].value_counts().to_dict()
print('split counts :', split_counts)
EXPECTED = {'train': 823, 'val': 91, 'test': 229}
for k, v in EXPECTED.items():
    got = split_counts.get(k, 0)
    if got != v:
        print(f'WARN: split {k} has {got}, expected {v} (continuing anyway)')

# integer boundary indices
n = len(cases)
train_end = (cases['split'] == 'train').sum()
val_end   = train_end + (cases['split'] == 'val').sum()
print('train_end :', train_end, ' val_end :', val_end, ' n :', n)
assert val_end + (cases['split'] == 'test').sum() == n
"""))

    cells.append(code("""
# build the full series tensors (FP32)
y_full      = torch.tensor(cases['smoothed_cases'].values,    dtype=torch.float32)
x_full      = torch.tensor(composite['composite_index'].values, dtype=torch.float32)
t_days_full = torch.arange(n, dtype=torch.float32)             # 0 .. n-1 relative to first date

# 16 normalized keyword columns (drop date + split)
kw_cols = [c for c in norm_df.columns if c not in ('date', 'split')]
print('keyword cols (', len(kw_cols), ') :', kw_cols)
x_kw_full = torch.tensor(norm_df[kw_cols].values, dtype=torch.float32)
print('shapes :', y_full.shape, x_full.shape, x_kw_full.shape)

# NaN guard
for name, t in [('y', y_full), ('x_exog', x_full), ('x_kw', x_kw_full)]:
    if torch.isnan(t).any():
        n_nan = torch.isnan(t).sum().item()
        print(f'WARN: {name} has {n_nan} NaNs; forward-filling')
        # forward then backward fill
        arr = t.numpy().copy()
        if arr.ndim == 1:
            mask = np.isnan(arr)
            if mask.any():
                idx = np.where(~mask)[0]
                arr = np.interp(np.arange(len(arr)), idx, arr[idx])
        else:
            for j in range(arr.shape[1]):
                col = arr[:, j]; mask = np.isnan(col)
                if mask.any():
                    idx = np.where(~mask)[0]
                    arr[:, j] = np.interp(np.arange(len(col)), idx, col[idx])
        if   name == 'y':       y_full      = torch.tensor(arr, dtype=torch.float32)
        elif name == 'x_exog':  x_full      = torch.tensor(arr, dtype=torch.float32)
        elif name == 'x_kw':    x_kw_full   = torch.tensor(arr, dtype=torch.float32)

# negative-case guard (smoothed cases must be >=0)
y_full = torch.clamp(y_full, min=0.0)
"""))

    cells.append(code("""
# normalization stats computed on TRAIN only
y_tr_np = y_full[:train_end].numpy()
mean_tr = float(np.mean(y_tr_np))
std_tr  = float(np.std (y_tr_np))
x_tr_np = x_full[:train_end].numpy()
xmean   = float(np.mean(x_tr_np))
xstd    = float(np.std (x_tr_np))

print(f'y train  mean={mean_tr:.4f}  std={std_tr:.4f}')
print(f'x train  mean={xmean:.4f}  std={xstd:.4f}')
print(f'y range  min={float(y_full.min()):.2f}  max={float(y_full.max()):.2f}')

norm_stats = {
    'mean':       torch.tensor(mean_tr, dtype=torch.float32),
    'std':        torch.tensor(std_tr,  dtype=torch.float32),
    'x_exog_mean': torch.tensor(xmean,  dtype=torch.float32),
    'x_exog_std':  torch.tensor(xstd,   dtype=torch.float32),
}
torch.save(norm_stats, os.path.join(P3, 'tensors', 'norm_stats.pt'))
print('norm_stats.pt written')
"""))

    cells.append(code("""
ts_full = {
    'y':         y_full,
    'x_exog':    x_full,
    'x_kw':      x_kw_full,
    't_days':    t_days_full,
    'train_end': torch.tensor(train_end, dtype=torch.long),
    'val_end':   torch.tensor(val_end,   dtype=torch.long),
    'n':         torch.tensor(n,         dtype=torch.long),
    'dates':     [str(d.date()) for d in cases['date']],
    'keyword_cols': kw_cols,
}
torch.save(ts_full, os.path.join(P3, 'tensors', 'ts_full.pt'))

def slice_split(start, end, label):
    s = {
        'y':      y_full   [start:end].contiguous(),
        'x_exog': x_full   [start:end].contiguous(),
        'x_kw':   x_kw_full[start:end].contiguous(),
        't_days': t_days_full[start:end].contiguous(),
        'dates':  [str(d.date()) for d in cases['date'].iloc[start:end]],
        'split':  label,
        'start_idx': int(start),
        'end_idx':   int(end),
    }
    return s

train_d = slice_split(0,         train_end, 'train')
val_d   = slice_split(train_end, val_end,   'val')
test_d  = slice_split(val_end,   n,         'test')

torch.save(train_d, os.path.join(P3, 'tensors', 'train.pt'))
torch.save(val_d,   os.path.join(P3, 'tensors', 'val.pt'))
torch.save(test_d,  os.path.join(P3, 'tensors', 'test.pt'))
print('train.pt / val.pt / test.pt written')
print('shapes:',
      'train', train_d['y'].shape,
      'val',   val_d  ['y'].shape,
      'test',  test_d ['y'].shape)
"""))

    cells.append(code("""
splits_meta = {
    'train': {'start': train_d['dates'][0], 'end': train_d['dates'][-1],
              'start_idx': 0, 'end_idx': int(train_end), 'n': int(train_end)},
    'val':   {'start': val_d  ['dates'][0], 'end': val_d  ['dates'][-1],
              'start_idx': int(train_end), 'end_idx': int(val_end), 'n': int(val_end - train_end)},
    'test':  {'start': test_d ['dates'][0], 'end': test_d ['dates'][-1],
              'start_idx': int(val_end), 'end_idx': int(n), 'n': int(n - val_end)},
}
with open(os.path.join(P3, 'tensors', 'splits.json'), 'w') as f:
    json.dump(splits_meta, f, indent=2)
print(json.dumps(splits_meta, indent=2))
"""))

    cells.append(code("""
# carry the optional Phase 2.1 compartmental predictions through nb06
classical_present = os.path.exists(paths['classical'])
if classical_present:
    cls = pd.read_csv(paths['classical']); cls['date'] = pd.to_datetime(cls['date'])
    print('classical preds :', cls.shape, list(cls.columns))
    # save a copy under Phase3.1 so downstream notebooks don't have to look in Phase2.1
    cls.to_csv(os.path.join(P3, 'tensors', 'classical_predictions.csv'), index=False)
    print('classical_predictions.csv copied into Phase3.1/tensors/')
else:
    print('classical predictions ABSENT; final table will omit those rows.')

with open(os.path.join(P3, 'tensors', 'classical_status.json'), 'w') as f:
    json.dump({'classical_predictions': 'present' if classical_present else 'absent'}, f, indent=2)
"""))

    cells.append(code("""
# nb01 metadata
nb01_meta = {
    'timestamp':       datetime.datetime.now().isoformat(),
    'torch':           torch.__version__,
    'numpy':           np.__version__,
    'pandas':          pd.__version__,
    'n_rows':          int(n),
    'split_counts':    split_counts,
    'norm_stats':      {'mean': mean_tr, 'std': std_tr,
                        'x_exog_mean': xmean, 'x_exog_std': xstd},
    'classical_predictions': 'present' if classical_present else 'absent',
}
with open(os.path.join(P3, 'tensors', 'nb01_meta.json'), 'w') as f:
    json.dump(nb01_meta, f, indent=2)
print(json.dumps(nb01_meta, indent=2))
print('\\nnb01 done.')
"""))

    write_nb(out_path, cells)


if __name__ == '__main__':
    import sys
    build(sys.argv[1])
