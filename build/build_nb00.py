"""nb00_env_check.ipynb — env check + determinism gate.

Runtime: T4 GPU (required for the gate). nb01 must be run first so train/val
tensors exist on Drive.
"""
from nbutil import md, code, write_nb, GPU_HEADER


def build(out_path: str):
    cells = []

    cells.append(md("""
    # nb00 — env check + determinism gate

    **Runtime**: T4 GPU (required for the gate).
    **Prereq**: run `nb01_load_phase21.ipynb` first so the tensors exist on Drive.

    Two responsibilities:

    1. Verify versions, GPU model, mount Drive, create the Phase3.1 folder tree.
    2. Run the determinism gate — train a tiny DD-N-ODE twice on the same T4
       (kernel restart between runs) and check that the val RMSLE matches to
       within 1e-3. Per the Phase 3.1 spec, FP32 + cudnn.benchmark cannot
       guarantee bit-equivalence, so 1e-3 is the realistic ceiling.

    The gate spans two notebook runs. On the first run it trains and saves
    `determinism_run1.json` and asks you to restart the kernel. On the second
    run it trains again, compares, writes `determinism_gate_result.json`, and
    removes the run1 marker.
    """))

    cells.append(code(GPU_HEADER))

    cells.append(code("""
# create the Phase3.1 folder tree (idempotent)
for sub in ['', 'tensors', 'predictions', 'models', 'training_logs', 'plots']:
    os.makedirs(os.path.join(DRIVE_ROOT, sub), exist_ok=True)
print('drive root :', DRIVE_ROOT)
print(os.listdir(DRIVE_ROOT))
"""))

    cells.append(code("""
# library versions for metadata.json
import importlib, platform
pkgs = ['torch', 'torchdiffeq', 'numpy', 'pandas', 'scipy', 'sklearn',
        'statsmodels', 'pmdarima', 'matplotlib']
versions = {'python': platform.python_version()}
for p in pkgs:
    try:
        m = importlib.import_module(p)
        versions[p] = getattr(m, '__version__', 'unknown')
    except Exception as e:
        versions[p] = f'MISSING: {e}'
print(json.dumps(versions, indent=2))

env_info = {
    'gpu': torch.cuda.get_device_name(0),
    'cuda': torch.version.cuda,
    'cudnn': torch.backends.cudnn.version(),
    'timestamp': datetime.datetime.now().isoformat(),
    'versions': versions,
}
with open(os.path.join(DRIVE_ROOT, 'env_nb00.json'), 'w') as f:
    json.dump(env_info, f, indent=2)
print('env_nb00.json written')
"""))

    cells.append(code("""
# install torchdiffeq if missing
try:
    import torchdiffeq
    print('torchdiffeq ok :', torchdiffeq.__version__ if hasattr(torchdiffeq, '__version__') else 'present')
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'torchdiffeq'])
    import torchdiffeq
    print('torchdiffeq installed')
"""))

    cells.append(md("""
    ## Load tensors

    Requires `nb01_load_phase21.ipynb` to have run. If `tensors/train.pt` is
    missing the next cell raises with a clear message.
    """))

    cells.append(code("""
tensors_dir = os.path.join(DRIVE_ROOT, 'tensors')
required = ['train.pt', 'val.pt', 'test.pt', 'ts_full.pt', 'norm_stats.pt']
missing = [f for f in required if not os.path.exists(os.path.join(tensors_dir, f))]
assert not missing, f'Missing tensors in {tensors_dir}: {missing}. Run nb01 first.'

train = torch.load(os.path.join(tensors_dir, 'train.pt'))
val   = torch.load(os.path.join(tensors_dir, 'val.pt'))
norm  = torch.load(os.path.join(tensors_dir, 'norm_stats.pt'))
print({k: (v.shape if torch.is_tensor(v) else v) for k, v in train.items()})
print({k: (v.shape if torch.is_tensor(v) else v) for k, v in val.items()})
print('norm:', norm)
"""))

    cells.append(md("""
    ## Determinism gate — tiny DD-N-ODE definition

    width=32, depth=2, seed=42, 100 epochs. rk4, step_size=0.05 in normalized
    time. FP32. Same model the full DD-N-ODE pipeline uses, just with the
    smallest capacity in the sweep.
    """))

    cells.append(code("""
from torchdiffeq import odeint

class GridInterp1D:
    \"\"\"GPU-side linear interp on a uniform grid (no scipy round-trip).\"\"\"
    def __init__(self, t_grid, x_grid):
        self.x = x_grid
        self.t0 = float(t_grid[0].item())
        self.dt = float((t_grid[1] - t_grid[0]).item())
        self.n = x_grid.shape[0]

    def __call__(self, t_query):
        u = (t_query - self.t0) / self.dt
        u = u.clamp(0.0, self.n - 1 - 1e-6)
        i0 = u.floor().long()
        i1 = i0 + 1
        w = u - i0.float()
        return self.x[i0] * (1 - w) + self.x[i1] * w


class FTheta(torch.nn.Module):
    def __init__(self, width=32, depth=2):
        super().__init__()
        layers = []
        in_dim = 3                                  # (h, x_exog, t)
        for _ in range(depth):
            layers += [torch.nn.Linear(in_dim, width), torch.nn.GELU()]
            in_dim = width
        layers += [torch.nn.Linear(in_dim, 1)]
        self.net = torch.nn.Sequential(*layers)
        for m in self.net.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                torch.nn.init.zeros_(m.bias)

    def forward(self, inp):
        return self.net(inp).squeeze(-1)


class NeuralODE(torch.nn.Module):
    def __init__(self, f_theta, interp):
        super().__init__()
        self.f = f_theta
        self.interp = interp

    def forward(self, t, h):
        x = self.interp(t)
        # h is (1,) tensor in single-trajectory mode
        inp = torch.stack([h.squeeze(0), x, t.expand_as(h.squeeze(0))], dim=-1).unsqueeze(0)
        return self.f(inp)
"""))

    cells.append(code("""
def train_gate(seed: int = 42, epochs: int = 100):
    # reset RNG state for this training run
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    y_tr = train['y'].to(DEVICE).contiguous()           # (823,)
    x_tr = train['x_exog'].to(DEVICE).contiguous()
    y_va = val['y'].to(DEVICE).contiguous()
    x_va = val['x_exog'].to(DEVICE).contiguous()

    T_train = y_tr.shape[0]
    T_val   = y_va.shape[0]

    # normalize t to [0, 1] over train span; val extends past 1
    t_full = torch.arange(T_train + T_val, dtype=torch.float32, device=DEVICE) / (T_train - 1)
    x_full = torch.cat([x_tr, x_va], dim=0)
    interp = GridInterp1D(t_full, x_full)

    # composite-loss train stats
    mean_tr = float(norm['mean']); std_tr = float(norm['std'])

    f_theta = FTheta(width=32, depth=2).to(DEVICE)
    model   = NeuralODE(f_theta, interp).to(DEVICE)

    h0 = torch.log(1.0 + torch.clamp(y_tr[0:1], min=0.0)).to(DEVICE)
    t_train = t_full[:T_train]
    t_eval  = t_full[:T_train + T_val]

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    def loss_fn(y_hat, y_true):
        y_hat_clip = torch.clamp(y_hat, min=0.0)
        ystd  = (y_true - mean_tr) / std_tr
        yhstd = (y_hat   - mean_tr) / std_tr
        L_mse  = torch.mean((yhstd - ystd) ** 2)
        L_msle = torch.mean((torch.log1p(y_hat_clip) - torch.log1p(y_true)) ** 2)
        return 0.5 * L_mse + 0.5 * L_msle

    import time
    epoch_times = []
    for epoch in range(epochs):
        t_start = time.time()
        opt.zero_grad()
        h_traj = odeint(model, h0, t_train, method='rk4',
                        options={'step_size': 0.05}).squeeze(-1)
        y_hat = torch.expm1(h_traj.clamp(max=30.0))
        loss = loss_fn(y_hat, y_tr)
        loss.backward()
        opt.step()
        epoch_times.append(time.time() - t_start)

    # val forecast (no test - this is the gate)
    with torch.no_grad():
        h_full = odeint(model, h0, t_eval, method='rk4',
                        options={'step_size': 0.05}).squeeze(-1)
        y_hat_full = torch.expm1(h_full.clamp(max=30.0))
        y_hat_val  = y_hat_full[T_train:]
        val_rmsle  = torch.sqrt(torch.mean(
            (torch.log1p(y_hat_val.clamp(min=0.0)) - torch.log1p(y_va)) ** 2)).item()

    return {
        'val_rmsle': float(val_rmsle),
        'mean_epoch_sec': float(np.mean(epoch_times)),
        'max_epoch_sec':  float(np.max(epoch_times)),
        'epochs': epochs,
    }
"""))

    cells.append(code("""
# the gate spans two notebook runs
run1_path   = os.path.join(DRIVE_ROOT, 'determinism_run1.json')
result_path = os.path.join(DRIVE_ROOT, 'determinism_gate_result.json')

stats = train_gate(seed=42, epochs=100)
print('this run:', stats)

# wall-clock sanity (acceptance criterion: per-epoch < 2 s on T4 for width=32)
if stats['mean_epoch_sec'] >= 2.0:
    print(f"WARNING: mean epoch {stats['mean_epoch_sec']:.2f}s >= 2s. "
          "Suspect CPU-bound interpolation or off-GPU tensors.")

if not os.path.exists(run1_path):
    record = {**stats,
              'gpu': torch.cuda.get_device_name(0),
              'timestamp': datetime.datetime.now().isoformat()}
    with open(run1_path, 'w') as f:
        json.dump(record, f, indent=2)
    print('\\n[GATE] Run 1 recorded. '
          'Restart the kernel (Runtime -> Disconnect and delete runtime) '
          'and run this notebook again from the top for run 2.')
else:
    with open(run1_path) as f:
        run1 = json.load(f)
    diff   = abs(stats['val_rmsle'] - run1['val_rmsle'])
    passed = diff < 1e-3
    result = {
        'tolerance':         1e-3,
        'abs_diff':          diff,
        'passed':            bool(passed),
        'run1_val_rmsle':    run1['val_rmsle'],
        'run2_val_rmsle':    stats['val_rmsle'],
        'run1_gpu':          run1.get('gpu'),
        'run2_gpu':          torch.cuda.get_device_name(0),
        'run1_timestamp':    run1.get('timestamp'),
        'run2_timestamp':    datetime.datetime.now().isoformat(),
        'mean_epoch_sec':    stats['mean_epoch_sec'],
        'max_epoch_sec':     stats['max_epoch_sec'],
    }
    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2)
    os.remove(run1_path)
    print(json.dumps(result, indent=2))
    assert passed, (
        f'Determinism gate FAILED: |diff|={diff:.4e} > 1e-3. '
        'Likely causes: GPU model changed silently (check run1_gpu vs run2_gpu), '
        'or a tensor still lives on CPU and gets reshuffled.'
    )
    print('\\n[GATE] PASSED.')
"""))

    cells.append(md("""
    ## What this notebook produced

    - `env_nb00.json`            — GPU model, CUDA/cuDNN/torch versions
    - `determinism_run1.json`    — first-run val RMSLE (removed after run 2)
    - `determinism_gate_result.json` — comparison + pass/fail, kept

    Downstream notebooks read `determinism_gate_result.json` to populate
    `metadata.json` in `nb06`.
    """))

    write_nb(out_path, cells)


if __name__ == '__main__':
    import sys
    build(sys.argv[1])
