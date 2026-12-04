"""Hugging Face package of the CropCode inference models with samples (user, 2026-12-04: "update the release repo and add
some samples via huggingface for only inference models").

Writes OUT (default /work/mech-ai/alloydas/embodiedmae_outputs/cropcode_hf), an anonymous, self-contained model repository:
  models/<name>/{model.safetensors, config.json}   six inference models (below); weights only, config cleaned like the
                                                   code release (tools/make_release PATHS / FORBIDDEN)
  cropcode_model/                                  the model code, copied from the code release
  inference.py                                     tools/hf_release/inference.py (loads a model, runs a sample)
  samples/<species>/<kind>_<id>/                   per species one isolated plant, one simulated crop row, one field stop:
      inputs.npz        the tensors the model reads, written by the training loaders (+ truth when known)
      raw/              the original files of the item (images, clouds, parameter file, tables)
      preview.png       input photo, depth, predicted cloud and predicted procedural model
      reference/<model>__<source>/   pred_cloud.ply, recipe.json, summary.json from inference.py (CPU)
  samples/reference_results.csv, README.md (model card), requirements.txt, SHA256SUMS
Every model is loaded and every sample run THROUGH THE PACKAGED inference.py and code, so the package is tested as shipped.
  sbatch --wait ... --wrap "python tools/make_hf_release.py"
"""
import sys, pathlib, json, shutil, hashlib, csv, io
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / 'tools'), str(R / 'eval'), str(R / 'figures')]
import numpy as np, torch
from PIL import Image
from safetensors.torch import save_file
import make_weights_release as WR                     # clean() and the release rules (PATHS / FORBIDDEN)

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else '/work/mech-ai/alloydas/embodiedmae_outputs/cropcode_hf')
RELEASE = pathlib.Path('/work/mech-ai-scratch/alloy/cropcode')
MODELS = {  # name: (run, checkpoint, species, what, applies to)
    'sorghum-generalist': ('4m_distill_15k_all_d2', 'best_model.pth', 'sorghum',
                           'Single plant: any one stream (photo, depth or point cloud) in, the plant cloud and its procedural parameters out (Stage 2, distilled generalist)', 'plant'),
    'sorghum-row': ('sorghum_row_ft', 'checkpoints/checkpoint_epoch_100.pth', 'sorghum',
                    'Crop rows: the centre plant reconstructed from a view of the whole row, neighbours included (Stage 3, row fine-tune)', 'row field'),
    'sorghum-field': ('sorghum_real_ft_f1000_count2', 'best_model.pth', 'sorghum',
                      'Field rows of real plants: the row model fine-tuned on field data; also writes the leaf count', 'field'),
    'maize-generalist': ('maize_distill_e1_d2', 'best_model.pth', 'maize',
                         'Single plant: any one stream (photo, depth or point cloud) in, the plant cloud and its procedural parameters out (Stage 2, distilled generalist)', 'plant'),
    'maize-row': ('maize_row_ft_e1', 'checkpoints/checkpoint_epoch_100.pth', 'maize',
                  'Crop rows: the centre plant reconstructed from a view of the whole row, neighbours included (Stage 3, row fine-tune)', 'row field'),
    'maize-field': ('maize_real_ft_f1000', 'best_model.pth', 'maize',
                    'Field rows of real plants: the row model fine-tuned on field data', 'field'),
}
SAMPLES = {'sorghum': dict(plant='Sorghum_10756', row=('Sorghum_10756', 90), field=('p1d2V_329956', 280, 10)),
           'maize': dict(plant='plant_0320', row=('plant_0320', 90), field=('0204', 936, 6))}
PLANT_ROOT = {'sorghum': pathlib.Path('/work/mech-ai-scratch/alloy/shorgum_data/new_data_50K/Sorghum_15K'),
              'maize': pathlib.Path('/work/mech-ai-scratch/alloy/Maize_1')}
ROW_ROOT = {'sorghum': pathlib.Path('/work/mech-ai/alloydas/sorghum_row'), 'maize': pathlib.Path('/work/mech-ai/alloydas/maize_row')}
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def copy_raw(src, dst):
    """copy one original file; PNG text chunks are dropped (re-saved, pixels unchanged); text files are scanned"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == '.png':
        im = Image.open(src)
        if getattr(im, 'text', None):
            im.load(); im.save(dst); return
    shutil.copyfile(src, dst)
    if src.suffix.lower() in ('.json', '.yml', '.yaml', '.xml', '.csv', '.txt'):
        assert not WR.MR.FORBIDDEN.search(dst.read_text(errors='ignore')), dst
    if src.suffix.lower() in ('.ply', '.pcd'):
        head = dst.read_bytes()[:4096].split(b'end_header')[0].split(b'\nDATA')[0].decode(errors='ignore')
        assert not WR.MR.FORBIDDEN.search(head), dst


def ply_xyz(path):
    from row_dataset import read_ply_xyz
    return read_ply_xyz(path)


def truth_of(sp, params, valid):
    import _plantviz as V
    rec = V.decode_recipe(sp, params.numpy(), valid.numpy())
    return float(rec['height']), int(rec['n'])


def plant_sample(sp, cfg, d):
    pid = SAMPLES[sp]['plant']
    if sp == 'sorghum':
        from sorghum_dataset_4m import SorghumDataset4M
        ds = SorghumDataset4M(str(PLANT_ROOT[sp]), split='test', num_points=8196, rgb_file=cfg.get('rgb_file', 'rgb_nobg.png'),
                              rgb_gain=cfg.get('rgb_brighten_gain'))
        files = ['rgb_nobg.png', 'depth.png', f'{pid}_nc_cam.ply', f'{pid}_spline.yml']; cloud = f'{pid}_nc_cam.ply'
    else:
        from maize_dataset_4m import MaizeDataset4M
        ds = MaizeDataset4M(str(PLANT_ROOT[sp]), split='test', num_points=8192, rgb_file='rgba.png', param_schema='v2')
        files = ['rgba.png', 'depth.png', 'pointcloud_cam.ply', f"maize_{pid.split('_')[1]}_spline.xml", 'camera_pose.json']; cloud = 'pointcloud_cam.ply'
    i = next(k for k, f in enumerate(ds.samples) if pathlib.Path(f).name == f'{pid}_00')
    folder = pathlib.Path(ds.samples[i]); np.random.seed(0); torch.manual_seed(0)
    rgb, dep, pc, par, valid, _ = ds[i]
    raw = ply_xyz(folder / cloud); scale = float(np.linalg.norm(raw - raw.mean(0), axis=1).max())   # the loader's unit-sphere scale
    H, n = truth_of(sp, par, valid)
    for f in files: copy_raw(folder / f, d / 'raw' / f)
    return dict(rgb=rgb, depth=dep, pc=pc, gt_pc=pc, scale=scale, height_m=H, leaves=n), f'{pid}, view 00 (test split)'


def row_sample(sp, cfg, d):
    from row_dataset import RowDataset
    pid, yaw = SAMPLES[sp]['row']
    ds = RowDataset(ROW_ROOT[sp], 'test', species=sp, mode='row', thetas=[yaw], plants=[pid], num_points=cfg.get('num_points'),
                    gt_points=cfg.get('gt_points'), rgb_gain=cfg.get('rgb_brighten_gain') if sp == 'sorghum' else None, deterministic=True)
    np.random.seed(0); torch.manual_seed(0)
    rgb, dep, pc, par, valid, _, _, gpc, info = ds[0]
    folder = pathlib.Path(ds.items[0][3]); H, n = truth_of(sp, par, valid)
    for f in ('rgba.png', 'depth.png', 'pointcloud_cam.ply', 'gt_rgba.png', 'gt_depth.png', 'gt_pointcloud_cam.ply', 'camera_pose.json'):
        if (folder / f).exists(): copy_raw(folder / f, d / 'raw' / f)
    for f in ('row.json',):
        if (folder.parents[1] / f).exists(): copy_raw(folder.parents[1] / f, d / 'raw' / f)
    rp = pathlib.Path(ds.recipe_path(pid, folder)); copy_raw(rp, d / 'raw' / rp.name)
    return dict(rgb=rgb, depth=dep, pc=pc, gt_pc=gpc, scale=float(info['scale']), height_m=H, leaves=n), \
        f'{pid}, simulated row seen at yaw {yaw} deg, two neighbours (test split)'


def field_sample(sp, cfg, d):
    from real_rows import RealRowDataset, ROWS_ROOT
    pl, row, stop = SAMPLES[sp]['field']
    ds = RealRowDataset(species=sp, source='field1000', plants=[pl], rgb_gain=cfg.get('rgb_brighten_gain') if sp == 'sorghum' else None)
    j = next(j for j, it in enumerate(ds.items) if int(it[2]) == row and int(it[3]) == stop)
    np.random.seed(0); torch.manual_seed(0)
    rgb, dep, pc, par, valid, gpc, info = ds[j]; name = ds.items[j][4]['name']; base = ROWS_ROOT['field1000'] / sp
    for sub, ext in (('png', '.png'), ('pcd', '.pcd'), ('csv', '.csv')):
        copy_raw(base / sub / f'{name}{ext}', d / 'raw' / f'{name}{ext}')
    return dict(rgb=rgb, depth=dep, pc=pc, gt_pc=gpc, scale=float(info['scale']), height_m=float(info['height']), leaves=int(info['leaves'])), \
        f'field row {row}, camera stop {stop}, middle plant {pl} (held-out test plant)'


def preview(sp, z, P, par, cfg, path, title):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    import _procfig as PF, _proc3d as P3
    img = np.clip(z['rgb'].transpose(1, 2, 0) * STD + MEAN, 0, 1); dep = np.where(z['depth'][0] > 0, z['depth'][0], np.nan)
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.6), dpi=130)
    ax[0].imshow(img); ax[0].set_title('input photo', fontsize=9)
    ax[1].imshow(dep, cmap='viridis_r'); ax[1].set_facecolor('black'); ax[1].set_title('input depth', fontsize=9)
    try:
        rec = PF.decode_pred(sp, par, cfg); ax[2].imshow(PF.tile([(rec, P3.TEXTURE, 1.0)], sp, px=600))
        ax[2].set_title(f"predicted procedural model ({rec['n']} leaves)", fontsize=9)
    except Exception as e:                               # the preview is a convenience, never a build failure
        ax[2].text(0.5, 0.5, f'no render: {type(e).__name__}', ha='center')
    for a in ax: a.set_xticks([]); a.set_yticks([])
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(path); plt.close(fig)


if __name__ == '__main__':
    if OUT.exists(): shutil.rmtree(OUT)
    (OUT / 'models').mkdir(parents=True)
    # code: the model files of the code release, and the inference script
    (OUT / 'cropcode_model').mkdir()
    for f in ('embodied_mae.py', 'embodied_mae_4m.py', 'embodied_mae_4m_maize.py', 'pc_sinkhorn.py'):
        shutil.copyfile(RELEASE / f, OUT / 'cropcode_model' / f)
    shutil.copyfile(R / 'tools/hf_release/inference.py', OUT / 'inference.py')
    shutil.copyfile(R / 'tools/hf_release/LICENSE', OUT / 'LICENSE')                  # Apache-2.0, canonical text
    (OUT / 'requirements.txt').write_text('torch>=2.1\nnumpy\nsafetensors\n')
    (OUT / '.gitattributes').write_text(''.join(f'*.{e} filter=lfs diff=lfs merge=lfs -text\n' for e in
        ('safetensors', 'npz', 'ply', 'pcd', 'png', 'bin', 'pt', 'pth')))   # the hub rejects binary files outside LFS/xet (.pcd is not in its defaults)
    # models
    cfgs = {}
    for name, (run, ck, sp, what, _) in MODELS.items():
        st = torch.load(R / 'outputs' / run / ck, map_location='cpu', weights_only=False)
        sd = {k[7:] if k.startswith('module.') else k: v.contiguous() for k, v in st['model_state_dict'].items()}
        (OUT / 'models' / name).mkdir()
        save_file(sd, str(OUT / 'models' / name / 'model.safetensors'), metadata={'epoch': str(st.get('epoch', -1))})
        dropped = []; cfg = WR.clean(json.loads((R / 'outputs' / run / 'config.json').read_text()), dropped)
        cfg['species'] = sp; cfg['epoch'] = int(st.get('epoch', -1))
        (OUT / 'models' / name / 'config.json').write_text(json.dumps(cfg, indent=1)); cfgs[name] = cfg
        print('model', name, '<-', run, ck, 'epoch', st.get('epoch'), flush=True)
    # the packaged code, as shipped
    sys.path.insert(0, str(OUT)); sys.path.insert(1, str(OUT / 'cropcode_model'))
    for m in [k for k in list(sys.modules) if k in ('embodied_mae', 'embodied_mae_4m', 'embodied_mae_4m_maize', 'pc_sinkhorn')]: del sys.modules[m]
    import inference as INF
    built = {n: INF.build(n, 'cpu') for n in MODELS}
    for m in ('embodied_mae', 'embodied_mae_4m', 'embodied_mae_4m_maize', 'pc_sinkhorn'):   # the repo's own copies for the loaders and figures
        assert str(OUT) in sys.modules[m].__file__, m
    print('all six models load strictly through the packaged inference.py', flush=True)
    # samples
    rows, cards = [], []
    for sp in ('sorghum', 'maize'):
        for kind, fn in (('plant', plant_sample), ('row', row_sample), ('field', field_sample)):
            use = [n for n, v in MODELS.items() if v[2] == sp and kind in v[4].split()]
            ref = use[-1]; cfg = cfgs[ref]
            key = SAMPLES[sp][kind]; sid = key if isinstance(key, str) else (f'{key[0]}_yaw{key[1]:02d}' if kind == 'row' else f'{key[0]}_row{key[1]:04d}_stop{key[2]:02d}')
            d = OUT / 'samples' / sp / (sid if sid.startswith(kind + '_') else f'{kind}_{sid}'); d.mkdir(parents=True)
            z, desc = fn(sp, cfg, d)
            z = {k: (v.numpy() if torch.is_tensor(v) else np.asarray(v)).astype(np.float32 if k not in ('leaves',) else np.int64) for k, v in z.items()}
            np.savez_compressed(d / 'inputs.npz', **z)
            Image.fromarray((np.clip(z['rgb'].transpose(1, 2, 0) * STD + MEAN, 0, 1) * 255).astype(np.uint8)).save(d / 'input_rgb.png')
            for n in use:
                for src in ('all', 'rgb', 'depth', 'pc'):
                    m, c = built[n]
                    r = INF.run(n, d, src, d / 'reference' / f'{n}__{src}', 'cpu', 0, model=m, cfg=c)
                    r.update(species=sp, kind=kind); rows.append(r); print(json.dumps(r), flush=True)
            m, c = built[ref]; src = 'rgb' if kind == 'plant' else 'all'
            t = lambda k: torch.from_numpy(z[k]).float()[None]
            P, par = INF.predict(m, src, t('rgb'), t('depth'), t('pc'), float(c.get('mask_ratio', 0.8)), 0)
            preview(sp, z, P, par, c, d / 'preview.png', f'{sp} {kind}: {desc}; {ref}, input {src}')
            cards.append((sp, kind, d.relative_to(OUT), desc, ', '.join(use)))
    keys = ['species', 'kind', 'sample', 'model', 'source', 'chamfer_1e-4_m2', 'pred_height_m', 'true_height_m', 'pred_leaves', 'true_leaves']
    with open(OUT / 'samples' / 'reference_results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    # model card
    mt = '\n'.join(f"| `{n}` | {v[2]} | {v[3]} | {cfgs[n]['epoch']} |" for n, v in MODELS.items())
    st = '\n'.join(f'| {sp} | {kind} | `{p}` | {desc} | {use} |' for sp, kind, p, desc, use in cards)
    rt = '\n'.join(f"| {r['species']} | {r['kind']} | `{r['model']}` | {r['source']} | {r.get('chamfer_1e-4_m2', '')} | "
                   f"{r['pred_height_m']:.2f} / {r.get('true_height_m', float('nan')):.2f} | {r['pred_leaves']} / {r.get('true_leaves', '')} |"
                   for r in rows if r['source'] == 'all' or r['kind'] == 'plant')
    (OUT / 'README.md').write_text((R / 'tools/hf_release/MODEL_CARD.md').read_text()
                                   .replace('{{MODELS}}', mt).replace('{{SAMPLES}}', st).replace('{{RESULTS}}', rt))
    # anonymity and integrity
    for f in OUT.rglob('*'):
        if f.is_file() and f.suffix in ('.py', '.md', '.json', '.txt', '.csv', '.yml', '.xml'):
            assert not WR.MR.FORBIDDEN.search(f.read_text(errors='ignore')), f
    sums = []
    for f in sorted(OUT.rglob('*')):
        if f.is_file() and '__pycache__' not in f.parts:
            h = hashlib.sha256(); h.update(f.read_bytes()); sums.append(f'{h.hexdigest()}  {f.relative_to(OUT)}')
    for p in OUT.rglob('__pycache__'): shutil.rmtree(p)
    (OUT / 'SHA256SUMS').write_text('\n'.join(sums) + '\n')
    print('wrote', OUT, f"{sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) / 1e9:.2f} GB", flush=True)
