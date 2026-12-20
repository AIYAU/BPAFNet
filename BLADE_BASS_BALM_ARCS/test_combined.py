"""Compare the four modes with the original and previous standalone networks.

Both sides use the SAME test-only CPU encoder. Production Mamba/CUDA code is
never modified. Run: python test_combined.py
"""
import ast
import gc
import importlib
import io
import sys
import types
import zipfile
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(2)


def original(name):
    with zipfile.ZipFile(ROOT / 'original_baseline.zip') as archive:
        raw = archive.read('TGRS-2026-DBEDML/' + name)
    return raw.decode('gb18030' if name in ('AttnClassifier.py', 'dataset.py', 'draw.py') else 'utf8')


def module_from_text(name, text):
    module = types.ModuleType(name)
    exec(compile(text, name, 'exec'), module.__dict__)
    return module


def same(a, b):
    if torch.is_tensor(a):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            same(x, y)
    else:
        assert a == b


def stub_dependencies():
    class TestEncoder(nn.Module):
        def __init__(self, params):
            super().__init__()
            self.conv = nn.Conv2d(3, params.emd_dim, 1)

        def forward(self, x):
            spatial = F.adaptive_avg_pool2d(self.conv(x), (5, 5))
            return spatial.mean((2, 3)), spatial

    backbone = types.ModuleType('BACKBONE')
    backbone.XYScanNet = TestEncoder
    sys.modules['BACKBONE'] = backbone
    vision = types.ModuleType('torchvision')
    vision.models = types.ModuleType('torchvision.models')
    sys.modules['torchvision'] = vision
    sys.modules['torchvision.models'] = vision.models
    metrics = types.ModuleType('torchmetrics'); metrics.Accuracy = object
    sys.modules['torchmetrics'] = metrics
    thop = types.ModuleType('thop'); thop.profile = None
    sys.modules['thop'] = thop


def inputs(shots=1, query_count=6):
    torch.manual_seed(890)
    sizes = (3 * shots, query_count, 3 * shots, query_count, 8)
    images = tuple(torch.randn(1, n, 3, 9, 9) for n in sizes)
    support = torch.arange(3).repeat_interleave(shots).unsqueeze(0)
    labels = (support, (torch.arange(query_count) % 3).unsqueeze(0),
              support.clone(), torch.full((1, query_count), 3),
              torch.zeros(1, 8, dtype=torch.long))
    return images, labels


def params(bpu=False, meta=False):
    return SimpleNamespace(emd_dim=64, fea_dim=5, fusion_weight=.40,
        ahead_combine=True, learnable_margin=False, energy_method='sum',
        weighted_combine=False, m_in=-1., m_out=1., use_bayesian_proto=bpu,
        use_meta_fusion=meta, proto_mc_samples=4, proto_hidden_dim=128,
        proto_logvar_min=-6., proto_logvar_max=2., proto_prior_std=.1,
        proto_mc_seed=2026, proto_inference='mean', lambda_bpu=1e-4,
        meta_hidden_dim=16)


def syntax_checks():
    with zipfile.ZipFile(ROOT / 'original_baseline.zip') as archive:
        for name in ('BACKBONE.py', 'Energy_Loss.py', 'DomainAlignment.py', 'util.py', 'config.json'):
            same((ROOT / name).read_bytes(), archive.read('TGRS-2026-DBEDML/' + name))
        for name in ('dataset.py', 'draw.py'):
            same((ROOT / name).read_bytes(), b'# -*- coding: gb18030 -*-\n' +
                 archive.read('TGRS-2026-DBEDML/' + name))
    old_main = ast.parse(original('main.py'))
    new_main = ast.parse((ROOT / 'main.py').read_text())
    functions = lambda tree: {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    old, new = functions(old_main), functions(new_main)
    for name in ('test', 'dataload', 'main', 'weights_init'):
        same(ast.dump(old[name]), ast.dump(new[name]))
    same(ast.dump(old_main.body[-1]), ast.dump(new_main.body[-1]))

    class NormalizeCheckpoint(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id == 'torch' and node.func.attr == 'save':
                    node.args[1] = ast.Constant('CHECKPOINT_PATH')
            return node

    same(ast.dump(NormalizeCheckpoint().visit(old['train'])),
         ast.dump(NormalizeCheckpoint().visit(new['train'])))
    def methods(text):
        tree = ast.parse(text)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FeatureNet')
        return {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    old_m = methods(original('NetworkPre.py'))
    bpu_m = methods((ROOT / 'reference_networks/BPU_NetworkPre.py').read_text())
    meta_m = methods((ROOT / 'reference_networks/Meta_NetworkPre.py').read_text())
    new_m = methods((ROOT / 'NetworkPre.py').read_text())
    for name in ('_calc_spa_protos', '_gen_pred'):
        same(ast.dump(old_m[name]), ast.dump(new_m[name]))
    for name in ('_calc_emb_protos', '_embedding_energy', '_record_bpu_stats'):
        same(ast.dump(bpu_m[name]), ast.dump(new_m[name]))
    same(ast.dump(meta_m['_fusion_weight']), ast.dump(new_m['_fusion_weight']))
    same(ast.dump(functions(ast.parse(original('NetworkPre.py')))['fake_unit_compare']),
         ast.dump(functions(ast.parse((ROOT / 'NetworkPre.py').read_text()))['fake_unit_compare']))
    print('PASS original data/backbone/energy/DA/FWB/seeds/protocol; standalone BPU helpers and meta gate integration preserved')


def regression(label, ReferenceNet, NewNet, p):
    torch.manual_seed(1330)
    old = ReferenceNet(3, 64, 5, p)
    old_rng = torch.get_rng_state().clone()
    torch.manual_seed(1330)
    new = NewNet(3, 64, 5, p)
    same(old_rng, torch.get_rng_state())
    same(list(old.state_dict()), list(new.state_dict()))
    for name, value in old.state_dict().items():
        same(value, new.state_dict()[name])
    # Compare meta mode beyond the initial constant .40 gate.
    if p.use_meta_fusion:
        with torch.no_grad():
            old.meta_fusion.gate[-1].weight.fill_(.075)
            old.meta_fusion.gate[-1].bias.fill_(.15)
        new.load_state_dict(old.state_dict(), strict=True)
    x, y = inputs()
    old.train(); new.train()
    torch.manual_seed(245); result_old = old(x, y)
    torch.manual_seed(245); result_new = new(x, y)
    same(result_old, result_new)
    for result in (result_old, result_new):
        _, ((cls, unit), da) = result
        (cls + unit + da).backward()
    new_params = dict(new.named_parameters())
    for name, parameter in old.named_parameters():
        other = new_params[name]
        if parameter.grad is None:
            assert other.grad is None, name
        else:
            same(parameter.grad, other.grad)
    old.eval(); new.eval()
    with torch.no_grad():
        for shots in (1, 5):
            x, y = inputs(shots)
            same(old(x, y, is_test=True), new(x, y, is_test=True))
            if p.use_bayesian_proto:
                old.classifier.proto_inference = new.classifier.proto_inference = 'mc'
                same(old(x, y, is_test=True), new(x, y, is_test=True))
                old.classifier.proto_inference = new.classifier.proto_inference = 'mean'
    new.load_state_dict(old.state_dict(), strict=True)
    del old, new, result_old, result_new, new_params
    gc.collect()
    print('PASS ' + label + ': exact standalone/original initialization, RNG, probabilities, losses, gradients, 1/5-shot mean/MC evaluation, strict state loading')


def combined_checks(BpuNet, NewNet):
    p = params(True, True)
    torch.manual_seed(1330)
    reference = BpuNet(3, 64, 5, p)
    old_rng = torch.get_rng_state().clone()
    torch.manual_seed(1330)
    model = NewNet(3, 64, 5, p)
    same(old_rng, torch.get_rng_state())
    for name, value in reference.state_dict().items():
        same(value, model.state_dict()[name])
    x, y = inputs()
    reference.train(); model.train()
    torch.manual_seed(245); old_result = reference(x, y)
    torch.manual_seed(245); result = model(x, y)
    for a, b in zip(old_result[0], result[0]):
        torch.testing.assert_close(a, b)
    for a, b in zip((*old_result[1][0], old_result[1][1]), (*result[1][0], result[1][1])):
        torch.testing.assert_close(a, b)
    del reference, old_result, result, a, b
    gc.collect()

    # Check the combined formula: adaptive original weights + unchanged BPU KL,
    # and sampled energy is averaged once, rather than counted M times.
    records = {'emb': [], 'spa': [], 'energy': []}
    for name, key in (('_calc_emb_protos', 'emb'), ('_calc_spa_protos', 'spa')):
        method = getattr(model, name)
        def wrapper(*args, _method=method, _key=key):
            result = _method(*args)
            records[_key].append(result)
            return result
        setattr(model, name, wrapper)
    handle = model.energy_loss.register_forward_hook(lambda module, args, output: records['energy'].append(output))
    x, y = inputs(); model.train()
    _, ((cls, unit), da) = model(x, y)
    w = model.meta_stats['fw_weight']
    e, ea = records['emb']; f, fa = records['spa']
    assert len(records['energy']) == 2 * p.proto_mc_samples
    main_energy = torch.stack(records['energy'][:p.proto_mc_samples]).mean()
    reverse_energy = torch.stack(records['energy'][p.proto_mc_samples:]).mean()
    expected_cls = ((1-w)*(e[3]+ea[3]) + w*main_energy + w*(f[3]+fa[3]) +
                    p.lambda_bpu*model.bpu_regularizer)
    expected_unit = (1-w)*(e[4]+ea[4]) + w*reverse_energy + w*(f[4]+fa[4])
    same(cls, expected_cls); same(unit, expected_unit)
    (cls + unit + da).backward()
    assert model.meta_fusion.gate[-1].weight.grad.abs().sum() > 0
    assert any(v.grad is not None and v.grad.abs().sum() > 0
               for v in model.classifier.bayesian_proto_e.parameters())
    assert all(not value.requires_grad for value in model.meta_stats.values())
    assert all(not value.requires_grad for value in model.bpu_stats.values())
    handle.remove()
    for name in ('_calc_emb_protos', '_calc_spa_protos'):
        delattr(model, name)
    del records, cls, unit, da, expected_cls, expected_unit, e, ea, f, fa, main_energy, reverse_energy
    gc.collect()

    optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
    weights = []
    for step in range(4):
        model.train(); x, y = inputs(1 if step % 2 == 0 else 5)
        prediction, ((cls, unit), da) = model(x, y)
        assert all(torch.isfinite(t).all() for t in (*prediction, cls, unit, da))
        optimizer.zero_grad()
        (cls + unit + (da if step % 2 == 0 else 0)).backward()
        assert all(v.grad is None or torch.isfinite(v.grad).all() for v in model.parameters())
        assert any(v.grad is not None and v.grad.abs().sum() > 0
                   for v in model.classifier.bayesian_proto_e.parameters())
        if step > 0:
            assert model.meta_fusion.gate[0].weight.grad.abs().sum() > 0
        optimizer.step()
        weights.append(model.meta_stats['fw_weight'].item())
        model.eval(); x, y = inputs(5, query_count=step+1)
        for inference in ('mean', 'mc'):
            model.classifier.proto_inference = inference
            prediction = model(x, y, is_test=True)
            assert torch.isfinite(prediction).all()
            torch.testing.assert_close(prediction.sum(-1), torch.ones_like(prediction.sum(-1)))
            altered = tuple(torch.zeros_like(label) for label in y)
            same(prediction, model(x, altered, is_test=True))
            torch.manual_seed(1000+step); torch.randn(19)
            same(prediction, model(x, y, is_test=True))
        model.classifier.proto_inference = 'mean'
    assert max(weights) != min(weights), weights

    # Explicitly verify MC prediction uses the learned weight, not fixed .40.
    with torch.no_grad():
        model.meta_fusion.gate[-1].weight.zero_()
        model.meta_fusion.gate[-1].bias.fill_(1.0)
    mc = {'q_logits': torch.randn(4, 1, 3, 4), 'o_logits': torch.randn(4, 1, 3, 4)}
    spa = (torch.randn(3, 4), torch.randn(3, 4))
    emb = (mc['q_logits'].mean(0), mc['o_logits'].mean(0))
    w = model._fusion_weight(emb, spa)
    assert abs(w.item() - .4) > .1
    actual = model._bayesian_pred(mc, spa, w)
    expected = tuple(F.softmax(((1-w)*mc[key] + w*score.unsqueeze(0)).detach(), -1).mean(0)
                     for key, score in zip(('q_logits', 'o_logits'), spa))
    same(actual, expected)
    state = io.BytesIO(); torch.save(model.state_dict(), state); state.seek(0)
    model.load_state_dict(torch.load(state, weights_only=True), strict=True)
    assert 'classifier.eval_eps' not in model.state_dict()
    del model, optimizer, state, prediction, expected, actual
    gc.collect()
    print('PASS combined: .40 initialization, preserved BPU/energy averaging, KL counted once, both heads learn, 1/5-shot train-eval-train, label-free/repeatable mean+MC predictions using adaptive weight, checkpoint roundtrip')


def cli_checks():
    sys.modules['draw'] = types.ModuleType('draw')
    import main
    old_main = module_from_text('OriginalMain', original('main.py'))
    old_argv = sys.argv
    cases = (
        ([], True, True, 'combined'),
        (['--baseline'], False, False, 'baseline'),
        (['--bpu_only'], True, False, 'bpu_only'),
        (['--meta_only'], False, True, 'meta_only'),
        (['--no_meta_fusion'], True, False, 'bpu_only'),
        (['--no_bpu'], False, True, 'meta_only'),
        (['--no_bpu', '--no_meta_fusion'], False, False, 'baseline'),
    )
    try:
        for argv, bpu, meta, mode in cases:
            sys.argv = ['main.py', *argv]
            args = main.parse_args()
            assert (args.use_bayesian_proto, args.use_meta_fusion, args.run_mode) == (bpu, meta, mode)
            assert main.experiment_mode(args) == mode
            assert args.episodes == 1000 and args.proto_inference == 'mean'
            assert args.proto_mc_samples == 4 and args.lambda_bpu == 1e-4 and args.meta_hidden_dim == 16
        for argv in (['main.py'], ['main.py', '--dataset', 'Robinia'],
                     ['main.py', '--dataset', 'Yancheng', '--n_shots', '5']):
            sys.argv = argv
            original_args, combined_args = vars(old_main.parse_args()), vars(main.parse_args())
            for name, value in original_args.items():
                same(value, combined_args[name])
        sys.argv = ['main.py', '--proto_inference', 'mc']
        assert main.parse_args().proto_inference == 'mc'
    finally:
        sys.argv = old_argv
    print('PASS CLI: four ablations plus independent switches; original defaults, 10 seeds/1000 episodes, mean inference preserved')


if __name__ == '__main__':
    syntax_checks()
    stub_dependencies()
    new_classifier = importlib.import_module('AttnClassifier')
    old_classifier = module_from_text('OriginalClassifier', original('AttnClassifier.py'))
    sys.modules['AttnClassifier'] = old_classifier
    original_network = module_from_text('OriginalNetwork', original('NetworkPre.py'))
    meta_network = module_from_text('StandaloneMeta', (ROOT / 'reference_networks/Meta_NetworkPre.py').read_text())
    sys.modules['AttnClassifier'] = new_classifier
    bpu_network = module_from_text('StandaloneBPU', (ROOT / 'reference_networks/BPU_NetworkPre.py').read_text())
    new_network = importlib.import_module('NetworkPre')
    regression('baseline', original_network.FeatureNet, new_network.FeatureNet, params())
    regression('BPU only', bpu_network.FeatureNet, new_network.FeatureNet, params(True, False))
    regression('meta only', meta_network.FeatureNet, new_network.FeatureNet, params(False, True))
    combined_checks(bpu_network.FeatureNet, new_network.FeatureNet)
    cli_checks()
    print('ALL CHECKS PASSED (CPU with test-only encoder; no actual data/CUDA training or OA claim)')
