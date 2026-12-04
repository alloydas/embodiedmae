"""Anonymous model weights for the CropCode release (user, 2026-12-04: "For the cropcode github repo we have to share some
weights anonymously so make a folder and share it with me").

Writes OUT/outputs/<run>/{config.json, <checkpoint>} for the models behind the paper's results, in the layout the
release's commands read (README: `outputs/<run>/`, `checkpoints/checkpoint_epoch_N.pth` or `best_model.pth`):
  - weights only: {'model_state_dict', 'epoch'} (no optimizer, scheduler, training history or embedded config)
  - config.json: the run's own config with cluster paths rewritten as the release does (tools/make_release.PATHS) and
    every key or value that still names the cluster, a person or an account dropped (make_release.FORBIDDEN)
  - README.md and SHA256SUMS; each model is loaded with the release's own eval/eval_row.build_model as a check
  python tools/make_weights_release.py [OUT]
"""
import sys, pathlib, json, hashlib, shutil
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / 'tools')]
import torch, ast, re, types


def _release_rules():
    """PATHS and FORBIDDEN from tools/make_release.py WITHOUT running it (importing it builds the release and wipes its
    output folder): only those two top-level assignments are evaluated"""
    tree = ast.parse((R / 'tools/make_release.py').read_text()); ns = {'re': re}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', '') in ('PATHS', 'FORBIDDEN') for t in node.targets):
            exec(compile(ast.Module([node], []), 'make_release.py', 'exec'), ns)
    return types.SimpleNamespace(PATHS=ns['PATHS'], FORBIDDEN=ns['FORBIDDEN'])


MR = _release_rules()

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else '/work/mech-ai/alloydas/embodiedmae_outputs/cropcode_weights')
RELEASE = pathlib.Path('/work/mech-ai-scratch/alloy/cropcode')
MODELS = [  # run, checkpoint, species, what it is in the paper
    ('4m_pretrain_15k_d2_sink', 'checkpoints/checkpoint_epoch_1000.pth', 'sorghum', 'Stage 1: masked pretraining on all four streams (the pretrained / headline model)'),
    ('4m_distill_15k_all_d2', 'best_model.pth', 'sorghum', 'Stage 2: the distilled generalist (any single stream in)'),
    ('sorghum_row_ft', 'checkpoints/checkpoint_epoch_100.pth', 'sorghum', 'Stage 3: row-occlusion fine-tuning on simulated rows'),
    ('sorghum_row_iso', 'checkpoints/checkpoint_epoch_100.pth', 'sorghum', 'Isolated control (same schedule as Stage 3, isolated plants)'),
    ('sorghum_real_ft', 'best_model.pth', 'sorghum', 'Row fine-tuned model further trained on rows of real plants (Table 3)'),
    ('maize_4m_pretrain_15k_d2', 'checkpoints/checkpoint_epoch_1000.pth', 'maize', 'Stage 1: masked pretraining on all four streams (the pretrained / headline model)'),
    ('maize_distill_e1_d2', 'best_model.pth', 'maize', 'Stage 2: the distilled generalist (any single stream in)'),
    ('maize_row_ft_e1', 'checkpoints/checkpoint_epoch_100.pth', 'maize', 'Stage 3: row-occlusion fine-tuning on simulated rows'),
    ('maize_row_iso_e1', 'checkpoints/checkpoint_epoch_100.pth', 'maize', 'Isolated control (same schedule as Stage 3, isolated plants)'),
    ('maize_real_ft', 'best_model.pth', 'maize', 'Row fine-tuned model further trained on rows of real plants (Table 3)'),
    # the field rows (supplement, Tables S21 / S22, Figs. S4 / S5 / S10 / S11); added 2026-12-04 (user: 'add the field fine-tune weights also')
    ('maize_real_ft_f1000', 'best_model.pth', 'maize', 'Row fine-tuned model further trained on the field rows (Table S21, Figs. S4 / S10)'),
    ('sorghum_real_ft_f1000', 'best_model.pth', 'sorghum', 'Row fine-tuned model further trained on the field rows (Table S21)'),
    ('sorghum_real_ft_f1000_count', 'best_model.pth', 'sorghum', 'The same with leaf-slot training: writes a leaf count (Table S21)'),
    ('sorghum_real_ft_f1000_count2', 'best_model.pth', 'sorghum', 'The same with leaf-slot training and single-stream batches (Tables S21 / S22, Figs. S5 / S11)'),
]


def clean(obj, dropped, key=''):
    """rewrite cluster paths; drop what still names the cluster, a person or an account"""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if MR.FORBIDDEN.search(str(k)) or k.startswith('wandb'): dropped.append(f'{key}.{k}'.strip('.')); continue
            v2 = clean(v, dropped, f'{key}.{k}')
            if v2 is not _DROP: out[k] = v2
        return out
    if isinstance(obj, list):
        return [x for x in (clean(v, dropped, key) for v in obj) if x is not _DROP]
    if isinstance(obj, str):
        s = obj
        for a, b in MR.PATHS: s = s.replace(a, b)
        if MR.FORBIDDEN.search(s): dropped.append(f'{key}={obj[:60]}'); return _DROP
        return s
    return obj


_DROP = object()

if __name__ == '__main__':
    if OUT.exists(): shutil.rmtree(OUT)
    sums, rows = [], []
    for run, ck, sp, what in MODELS:
        src = R / 'outputs' / run
        st = torch.load(src / ck, map_location='cpu', weights_only=False)
        sd = {k[7:] if k.startswith('module.') else k: v.contiguous() for k, v in st.get('model_state_dict', st).items()}
        d = OUT / 'outputs' / run; (d / ck).parent.mkdir(parents=True, exist_ok=True)
        torch.save({'model_state_dict': sd, 'epoch': int(st.get('epoch', -1))}, d / ck)
        dropped = []; cfg = clean(json.loads((src / 'config.json').read_text()), dropped)
        txt = json.dumps(cfg, indent=1); assert not MR.FORBIDDEN.search(txt), run
        (d / 'config.json').write_text(txt)
        n = sum(t.numel() for t in sd.values()); size = (d / ck).stat().st_size
        rows.append((sp, run, ck, int(st.get('epoch', -1)), n, size, what))
        print(run, ck, 'epoch', st.get('epoch'), f'{n / 1e6:.1f} M params', f'{size / 1e6:.0f} MB', 'dropped config keys:', dropped, flush=True)
    # check: every model loads with the release's own loader, strictly
    sys.path.insert(0, str(RELEASE)); sys.path.insert(1, str(RELEASE / 'eval'))
    for m in [k for k in list(sys.modules) if k in ('eval_row', 'embodied_mae', 'embodied_mae_4m', 'embodied_mae_4m_maize')]: del sys.modules[m]
    import eval_row as ER
    for sp, run, ck, *_ in rows:
        model, cfg, ep = ER.build_model(OUT / 'outputs' / run, ck, 'cpu', sp)
        print('loads with the release code:', run, 'epoch', ep, flush=True)
    for f in sorted(OUT.rglob('*')):
        if f.is_file():
            h = hashlib.sha256()
            with open(f, 'rb') as fh:
                for b in iter(lambda: fh.read(1 << 22), b''): h.update(b)
            sums.append(f'{h.hexdigest()}  {f.relative_to(OUT)}')
    (OUT / 'SHA256SUMS').write_text('\n'.join(sums) + '\n')
    tbl = '\n'.join(f'| {sp} | `outputs/{run}/{ck}` | {ep} | {what} | {size / 1e6:.0f} MB |' for sp, run, ck, ep, n, size, what in rows)
    (OUT / 'README.md').write_text(f"""---
license: apache-2.0
library_name: pytorch
tags:
- plant-phenotyping
- point-cloud
- 3d-reconstruction
- multimodal
- masked-autoencoder
- agriculture
---

# CropCode checkpoints

Weights of the models behind the paper's results, one folder per run, in the layout the training and evaluation
code reads (<https://anonymous.4open.science/r/CropCode>). From the root of the code repository:

    hf download anonymoussubmission257/CropCode-checkpoints --include "outputs/*" --local-dir .

and every command in the code README that names `outputs/<run>/...` runs as written. For inference only, with
samples and a standalone script, see <https://huggingface.co/anonymoussubmission257/CropCode>.

Each run folder holds the run's `config.json` (every constructor setting the loaders
read) and the checkpoint, which contains only the model weights (`model_state_dict`, fp32) and the epoch.
All models are ViT-Base (114 M parameters).

| species | checkpoint | epoch | what it is | size |
|---|---|---|---|---|
{tbl}

Example (sorghum, row fine-tuned model on the simulated test rows):

    python eval/eval_row.py --species sorghum --run sorghum_row_ft --ckpt checkpoints/checkpoint_epoch_100.pth --split test

Integrity: `sha256sum -c SHA256SUMS`.

## License

Apache License 2.0; see `LICENSE`.
""")
    shutil.copyfile(R / 'tools/hf_release/LICENSE', OUT / 'LICENSE')
    (OUT / '.gitattributes').write_text(''.join(f'*.{e} filter=lfs diff=lfs merge=lfs -text\n' for e in ('pth', 'pt', 'safetensors', 'bin')))
    txt = '\n'.join(p.read_text() for p in (OUT / 'README.md', OUT / 'SHA256SUMS'))
    assert not MR.FORBIDDEN.search(txt)
    print('wrote', OUT, f'{sum(r[5] for r in rows) / 1e9:.2f} GB', flush=True)
