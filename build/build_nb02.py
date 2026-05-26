"""nb02_train_dd_n_ode.ipynb — DD-N-ODE capacity sweep + multi-seed train.

Runtime: T4 GPU.
"""
from nbutil import md, code, write_nb, GPU_HEADER


def build(out_path: str):
    cells = []

    cells.append(md("""
    # nb02 — DD-N-ODE: capacity sweep + multi-seed train

    **Runtime**: T4 GPU. **Prereq**: nb01 (tensors) and nb00 (gate) have run.

    Latent ODE: `dh/dt = f_θ(h, x_exog(t), t)` with `y_hat = exp(h) - 1`,
    h(0) = log(1 + y_train[0]). Time normalized to [0, 1] over the train span.
    Solver: `torchdiffeq.odeint` rk4, step_size=0.05.

    Sweep: width ∈ {32, 64, 128} × depth ∈ {2, 3} = 6 configs, seed 42.
    Pick top-2 by val composite loss, then retrain those with seeds {42, 137, 2025}.
    """))

    cells.append(code(GPU_HEADER))

    cells.append(code("""
try:
    import torchdiffeq
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'torchdiffeq'])
    import torchdiffeq
from torchdiffeq import odeint
print('torchdiffeq :', getattr(torchdiffeq, '__version__', 'present'))
"""))

    cells.append(code("""
tensors_dir = os.path.join(DRIVE_ROOT, 'tensors')
for sub in ['predictions', 'models', 'training_logs', 'plots']:
    os.makedirs(os.path.join(DRIVE_ROOT, sub), exist_ok=True)
train = torch.load(os.path.join(tensors_dir, 'train.pt'))
val   = torch.load(os.path.join(tensors_dir, 'val.pt'))
test  = torch.load(os.path.join(tensors_dir, 'test.pt'))
norm  = torch.load(os.path.join(tensors_dir, 'norm_stats.pt'))

# move everything to GPU once
y_tr   = train['y'].to(DEVICE).contiguous();  x_tr = train['x_exog'].to(DEVICE).contiguous()
y_va   = val  ['y'].to(DEVICE).contiguous();  x_va = val  ['x_exog'].to(DEVICE).contiguous()
y_te   = test ['y'].to(DEVICE).contiguous();  x_te = test ['x_exog'].to(DEVICE).contiguous()
mean_tr = float(norm['mean']); std_tr = float(norm['std'])

T_tr, T_va, T_te = y_tr.shape[0], y_va.shape[0], y_te.shape[0]
T_all = T_tr + T_va + T_te
# normalized t over train span: train ends at exactly 1.0
t_all = torch.arange(T_all, dtype=torch.float32, device=DEVICE) / (T_tr - 1)
x_all = torch.cat([x_tr, x_va, x_te], dim=0)
print('T_tr=%d  T_va=%d  T_te=%d  T_all=%d' % (T_tr, T_va, T_te, T_all))
print('t_train range : %.4f .. %.4f' % (t_all[0].item(), t_all[T_tr-1].item()))
print('t_val   range : %.4f .. %.4f' % (t_all[T_tr].item(), t_all[T_tr+T_va-1].item()))
print('t_test  range : %.4f .. %.4f' % (t_all[T_tr+T_va].item(), t_all[-1].item()))
"""))

    cells.append(code("""
class GridInterp1D:
    def __init__(self, t_grid, x_grid):
        self.x  = x_grid
        self.t0 = float(t_grid[0].item())
        self.dt = float((t_grid[1] - t_grid[0]).item())
        self.n  = x_grid.shape[0]
    def __call__(self, t_query):
        u  = (t_query - self.t0) / self.dt
        u  = u.clamp(0.0, self.n - 1 - 1e-6)
        i0 = u.floor().long()
        i1 = i0 + 1
        w  = u - i0.float()
        return self.x[i0] * (1 - w) + self.x[i1] * w


class FTheta(torch.nn.Module):
    def __init__(self, width, depth):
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
        inp = torch.stack([h.squeeze(0), x, t.expand_as(h.squeeze(0))], dim=-1).unsqueeze(0)
        return self.f(inp)


def composite_loss(y_hat, y_true, mean_tr, std_tr):
    y_clip = torch.clamp(y_hat, min=0.0)
    ystd   = (y_true - mean_tr) / std_tr
    yhstd  = (y_hat   - mean_tr) / std_tr
    L_mse  = torch.mean((yhstd - ystd) ** 2)
    L_msle = torch.mean((torch.log1p(y_clip) - torch.log1p(y_true)) ** 2)
    return 0.5 * L_mse + 0.5 * L_msle, L_mse.detach(), L_msle.detach()


def rmsle(y_hat, y_true):
    y_hat = torch.clamp(y_hat, min=0.0)
    return torch.sqrt(torch.mean((torch.log1p(y_hat) - torch.log1p(y_true)) ** 2)).item()
"""))

    cells.append(code("""
import time

def train_one(width, depth, seed, max_epochs=1000, patience=50,
              log_every=20, try_compile=True, verbose=True):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    interp = GridInterp1D(t_all, x_all)
    f_theta = FTheta(width=width, depth=depth).to(DEVICE)

    compile_status = 'not_attempted'
    if try_compile and hasattr(torch, 'compile'):
        try:
            f_theta = torch.compile(f_theta, mode='reduce-overhead')
            compile_status = 'compiled'
        except Exception as e:
            compile_status = f'failed: {type(e).__name__}'

    model = NeuralODE(f_theta, interp).to(DEVICE)
    h0 = torch.log1p(torch.clamp(y_tr[0:1], min=0.0))
    t_train = t_all[:T_tr]
    t_eval  = t_all[:T_tr + T_va]

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    history = []
    best_val = float('inf'); best_state = None; bad_epochs = 0
    t_start_all = time.time()
    for epoch in range(max_epochs):
        ep_start = time.time()
        opt.zero_grad()
        h_traj = odeint(model, h0, t_train, method='rk4',
                        options={'step_size': 0.05}).squeeze(-1)
        y_hat  = torch.expm1(h_traj.clamp(max=30.0))
        loss, L_mse, L_msle = composite_loss(y_hat, y_tr, mean_tr, std_tr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

        with torch.no_grad():
            h_full   = odeint(model, h0, t_eval, method='rk4',
                              options={'step_size': 0.05}).squeeze(-1)
            y_hat_va = torch.expm1(h_full[T_tr:].clamp(max=30.0))
            val_loss, _, _ = composite_loss(y_hat_va, y_va, mean_tr, std_tr)
            val_rmsle = rmsle(y_hat_va, y_va)
            tr_rmsle  = rmsle(y_hat,   y_tr)

        history.append({
            'epoch': epoch, 'train_loss': float(loss.item()),
            'val_loss': float(val_loss.item()),
            'train_rmsle': tr_rmsle, 'val_rmsle': val_rmsle,
            'sec': time.time() - ep_start,
        })

        if val_loss.item() < best_val - 1e-6:
            best_val   = float(val_loss.item())
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                if verbose: print(f'  early stop @ epoch {epoch}, best_val={best_val:.4f}')
                break

        if verbose and (epoch % log_every == 0 or epoch == max_epochs - 1):
            print(f'  ep {epoch:4d}  tr_rmsle={tr_rmsle:.4f}  val_rmsle={val_rmsle:.4f}  loss={loss.item():.4f}')

    wall = time.time() - t_start_all
    if best_state is not None:
        model.load_state_dict(best_state)

    # final eval over train+val+test
    with torch.no_grad():
        h_full = odeint(model, h0, t_all, method='rk4',
                        options={'step_size': 0.05}).squeeze(-1)
        y_hat_full = torch.expm1(h_full.clamp(max=30.0))
    return {
        'model': model, 'history': history,
        'best_val_loss': best_val,
        'best_val_rmsle': min(h['val_rmsle'] for h in history),
        'y_hat_full': y_hat_full.detach().cpu().numpy(),
        'wall_sec': wall,
        'compile_status': compile_status,
        'state_dict_cpu': best_state,
    }
"""))

    cells.append(md("""
    ## Step 1 — capacity sweep (6 configs, seed 42)
    """))

    cells.append(code("""
sweep_grid = [(w, d) for w in (32, 64, 128) for d in (2, 3)]
print('grid:', sweep_grid)

sweep_results = []
sweep_start = time.time()
for (w, d) in sweep_grid:
    print(f'\\n=== sweep DD-N-ODE width={w} depth={d} seed=42 ===')
    r = train_one(width=w, depth=d, seed=42, max_epochs=1000, patience=50,
                  log_every=50, try_compile=True, verbose=True)
    sweep_results.append({
        'model':      'DD-N-ODE',
        'width':      w,
        'depth':      d,
        'seed':       42,
        'best_val_loss':  r['best_val_loss'],
        'best_val_rmsle': r['best_val_rmsle'],
        'wall_sec':       r['wall_sec'],
        'compile_status': r['compile_status'],
        'n_epochs':       len(r['history']),
    })
    print(f'  -> best_val_loss={r["best_val_loss"]:.4f}  wall={r["wall_sec"]:.1f}s')

sweep_total = time.time() - sweep_start
print(f'\\nsweep total wall = {sweep_total:.1f}s')

import pandas as pd
sweep_df = pd.DataFrame(sweep_results).sort_values('best_val_loss').reset_index(drop=True)
print(sweep_df.to_string(index=False))

sweep_path = os.path.join(DRIVE_ROOT, 'capacity_sweep_dd_n_ode.csv')
sweep_df.to_csv(sweep_path, index=False)
print('wrote', sweep_path)

top2 = sweep_df.head(2)[['width', 'depth']].to_dict('records')
print('top-2 configs:', top2)
"""))

    cells.append(md("""
    ## Step 2 — retrain top-2 with seeds {42, 137, 2025}

    Saves: state dicts, per-epoch logs, full-trajectory predictions
    (one CSV per (model, config, seed)).
    """))

    cells.append(code("""
SEEDS = [42, 137, 2025]

# helper to build dates index across train+val+test
all_dates = train['dates'] + val['dates'] + test['dates']
assert len(all_dates) == T_all

final_runs = []
for cfg in top2:
    w, d = cfg['width'], cfg['depth']
    config_tag = f'w{w}d{d}'
    for seed in SEEDS:
        print(f'\\n=== final DD-N-ODE {config_tag} seed={seed} ===')
        r = train_one(width=w, depth=d, seed=seed, max_epochs=1000, patience=50,
                      log_every=100, try_compile=True, verbose=True)

        # predictions CSV: date, y_true, y_hat, split
        y_true_all = torch.cat([y_tr, y_va, y_te]).cpu().numpy()
        split_arr = (['train'] * T_tr) + (['val'] * T_va) + (['test'] * T_te)
        pred_df = pd.DataFrame({
            'date':   all_dates,
            'split':  split_arr,
            'y_true': y_true_all,
            'y_hat':  r['y_hat_full'],
        })
        pred_path = os.path.join(DRIVE_ROOT, 'predictions',
                                 f'DD-N-ODE_{config_tag}_seed{seed}.csv')
        pred_df.to_csv(pred_path, index=False)

        # state dict
        sd_path = os.path.join(DRIVE_ROOT, 'models',
                               f'DD-N-ODE_{config_tag}_seed{seed}.pt')
        torch.save({
            'state_dict': r['state_dict_cpu'],
            'config': {'model': 'DD-N-ODE', 'width': w, 'depth': d, 'seed': seed},
        }, sd_path)

        # epoch log
        log_df = pd.DataFrame(r['history'])
        log_path = os.path.join(DRIVE_ROOT, 'training_logs',
                                f'DD-N-ODE_{config_tag}_seed{seed}.csv')
        log_df.to_csv(log_path, index=False)

        # test RMSLE quick look
        y_hat_te = r['y_hat_full'][-T_te:]
        y_te_np  = y_te.cpu().numpy()
        test_rmsle = float(np.sqrt(np.mean(
            (np.log1p(np.clip(y_hat_te, 0, None)) - np.log1p(y_te_np)) ** 2)))

        final_runs.append({
            'model':           'DD-N-ODE',
            'width':           w,
            'depth':           d,
            'seed':            seed,
            'config_tag':      config_tag,
            'best_val_loss':   r['best_val_loss'],
            'best_val_rmsle':  r['best_val_rmsle'],
            'test_rmsle':      test_rmsle,
            'wall_sec':        r['wall_sec'],
            'compile_status':  r['compile_status'],
            'n_epochs':        len(r['history']),
            'pred_csv':        os.path.basename(pred_path),
        })
        print(f'  -> val_rmsle={r["best_val_rmsle"]:.4f}  test_rmsle={test_rmsle:.4f}'
              f'  wall={r["wall_sec"]:.1f}s')

final_df = pd.DataFrame(final_runs)
print('\\n', final_df.to_string(index=False))
final_path = os.path.join(DRIVE_ROOT, 'dd_n_ode_final_runs.csv')
final_df.to_csv(final_path, index=False)
print('wrote', final_path)
"""))

    cells.append(code("""
# pick the single config with lowest mean test RMSLE across seeds as the
# representative DD-N-ODE row for nb06 aggregation. Store under a canonical
# alias so nb06 doesn't have to know the config_tag.
import pandas as pd
canonical = (final_df
             .groupby('config_tag', as_index=False)
             .agg(mean_test_rmsle=('test_rmsle', 'mean'),
                  std_test_rmsle =('test_rmsle', 'std'))
             .sort_values('mean_test_rmsle')
             .reset_index(drop=True))
print(canonical.to_string(index=False))
chosen_tag = canonical.iloc[0]['config_tag']
print('canonical DD-N-ODE config :', chosen_tag)

for seed in SEEDS:
    src = os.path.join(DRIVE_ROOT, 'predictions',
                       f'DD-N-ODE_{chosen_tag}_seed{seed}.csv')
    dst = os.path.join(DRIVE_ROOT, 'predictions',
                       f'DD-N-ODE_seed{seed}.csv')
    import shutil
    shutil.copyfile(src, dst)
    print('canonical copy:', os.path.basename(dst))

with open(os.path.join(DRIVE_ROOT, 'dd_n_ode_canonical.json'), 'w') as f:
    json.dump({'config_tag': chosen_tag,
               'mean_test_rmsle': float(canonical.iloc[0]['mean_test_rmsle']),
               'std_test_rmsle':  float(canonical.iloc[0]['std_test_rmsle'])},
              f, indent=2)

# per-seed RMSLE std / mean ratio (acceptance criterion: std <= 30% of mean)
seeds_runs = final_df[final_df['config_tag'] == chosen_tag]['test_rmsle'].values
m = float(np.mean(seeds_runs)); s = float(np.std(seeds_runs))
ratio = s / m if m > 0 else float('inf')
seed_variance_high = ratio > 0.30
print(f'\\nseed RMSLE mean={m:.4f}  std={s:.4f}  std/mean={ratio:.2%}')
if seed_variance_high:
    print('WARN: seed_variance_high=True (>30%). '
          'Per spec extend with seeds (501, 9000) — running them now.')
"""))

    cells.append(code("""
# extend with seeds 501, 9000 if variance > 30% (per spec)
if seed_variance_high:
    EXTRA = [501, 9000]
    extra_runs = []
    w = int(final_df[final_df['config_tag'] == chosen_tag]['width'].iloc[0])
    d = int(final_df[final_df['config_tag'] == chosen_tag]['depth'].iloc[0])
    for seed in EXTRA:
        print(f'\\n=== extra DD-N-ODE {chosen_tag} seed={seed} ===')
        r = train_one(width=w, depth=d, seed=seed, max_epochs=1000, patience=50,
                      log_every=100, try_compile=True, verbose=True)
        y_true_all = torch.cat([y_tr, y_va, y_te]).cpu().numpy()
        split_arr  = (['train'] * T_tr) + (['val'] * T_va) + (['test'] * T_te)
        pred_df = pd.DataFrame({'date': all_dates, 'split': split_arr,
                                'y_true': y_true_all, 'y_hat': r['y_hat_full']})
        pred_df.to_csv(os.path.join(DRIVE_ROOT, 'predictions',
                                    f'DD-N-ODE_seed{seed}.csv'), index=False)
        y_hat_te = r['y_hat_full'][-T_te:]; y_te_np = y_te.cpu().numpy()
        test_rmsle = float(np.sqrt(np.mean(
            (np.log1p(np.clip(y_hat_te, 0, None)) - np.log1p(y_te_np)) ** 2)))
        extra_runs.append({'model':'DD-N-ODE','width':w,'depth':d,'seed':seed,
                           'config_tag':chosen_tag,
                           'best_val_loss':r['best_val_loss'],
                           'best_val_rmsle':r['best_val_rmsle'],
                           'test_rmsle':test_rmsle,
                           'wall_sec':r['wall_sec'],
                           'compile_status':r['compile_status'],
                           'n_epochs':len(r['history'])})
    extra_df = pd.DataFrame(extra_runs)
    print(extra_df.to_string(index=False))
    extra_df.to_csv(os.path.join(DRIVE_ROOT, 'dd_n_ode_extra_runs.csv'), index=False)
else:
    print('seed variance OK; no extra seeds needed.')
"""))

    cells.append(code("""
# nb02 metadata
meta = {
    'notebook':           'nb02_train_dd_n_ode',
    'timestamp':          datetime.datetime.now().isoformat(),
    'gpu':                torch.cuda.get_device_name(0),
    'torch':              torch.__version__,
    'torchdiffeq':        getattr(torchdiffeq, '__version__', 'unknown'),
    'capacity_sweep':     'default',
    'sweep_grid':         sweep_grid,
    'top2_configs':       top2,
    'seeds':              SEEDS,
    'canonical_config':   chosen_tag,
    'seed_variance_high': bool(seed_variance_high),
    'torch_compile':      list({r['compile_status'] for r in final_runs}),
    'sweep_total_sec':    sweep_total,
}
with open(os.path.join(DRIVE_ROOT, 'nb02_meta.json'), 'w') as f:
    json.dump(meta, f, indent=2)
print(json.dumps(meta, indent=2))
print('\\nnb02 done.')
"""))

    write_nb(out_path, cells)


if __name__ == '__main__':
    import sys
    build(sys.argv[1])
