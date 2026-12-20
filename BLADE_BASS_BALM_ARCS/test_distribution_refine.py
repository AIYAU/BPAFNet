"""CPU checks; production CUDA/Mamba encoder is replaced only inside this test."""
import argparse
import json
import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from DistributionPrototype import (DistributionPrototypeRefiner, add_distribution_args,
                                   resolve_distribution_args)
from test_combined import stub_dependencies, inputs, params, same
ROOT = Path(__file__).resolve().parent
torch.set_num_threads(2)


def unit_checks():
    torch.manual_seed(9)
    s = torch.eye(4)[:3].view(1, 3, 1, 4).requires_grad_()
    p = s.mean(2)
    x = torch.tensor([[[1., .2, 0., 0.], [1., .1, 0., 0.], [1., .15, 0., 0.],
                       [0., 1., .1, 0.], [0., 1., .2, 0.], [0., 1., .15, 0.]]], requires_grad=True)
    teacher = torch.tensor([[[10., 0., 0., -5.]] * 3 + [[0., 10., 0., -5.]] * 3])
    ref = DistributionPrototypeRefiner(SimpleNamespace()).eval()
    out = ref(s, p, x, teacher)
    assert (out - p).abs().sum() > 0
    same(out[:, 2], p[:, 2])  # unsupported class is exactly unchanged
    assert ((out - p).norm(dim=-1) <= .05 * p.norm(dim=-1) + 1e-7).all()
    stats = ref.last_stats
    out.square().sum().backward()
    assert x.grad.abs().sum() > 0 and torch.isfinite(s.grad).all()
    unknown = teacher.clone(); unknown[..., -1] = 30.
    same(ref(s, p, x, unknown), p)
    uncertain = torch.zeros_like(teacher)
    same(ref(s, p, x, uncertain), p)
    same(ref(s, p, x[:, :0], teacher[:, :0]), p)
    perm = torch.randperm(x.shape[1])
    torch.testing.assert_close(ref(s, p, x[:, perm], teacher[:, perm]), out)
    # Multiple episodes in a batch remain independent.
    batch_out = ref(s.expand(2,-1,5,-1), p.expand(2,-1,-1), x.expand(2,-1,-1), teacher.expand(2,-1,-1))
    assert torch.isfinite(batch_out).all()
    ref.train(); same(ref(s, p, x, teacher), p)
    ref.progress = ref.warmup
    assert (ref(s,p,x,teacher) - p).abs().sum() > 0
    assert all(not t.requires_grad for t in stats.values())
    print('PASS Gaussian refinement: one/five shot, empty/rejected/unknown context, missing class, permutation, bounded shift, gradients, warmup')


def cli_checks():
    for path in sorted(ROOT.glob('main-*.py')):
        tree = ast.parse(path.read_text())
        funcs = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ('parse_args','experiment_mode')]
        ns = dict(argparse=argparse, np=np, os=__import__('os'), __file__=str(path),
                  add_distribution_args=add_distribution_args, resolve_distribution_args=resolve_distribution_args)
        exec(compile(ast.Module(body=funcs, type_ignores=[]), str(path), 'exec'), ns)
        cfg = json.loads((ROOT/'ablation_config.json').read_text())
        suffix = '_dpr' if cfg['DPR'] else ''
        for switches, expected in [([], cfg['default_experiment_mode']),
                                   (['--no_distribution_refine'], cfg['default_experiment_mode'].removesuffix('_dpr')),
                                   (['--baseline'], 'baseline'+suffix),
                                   (['--bpu_only'], 'bpu_only'+suffix),
                                   (['--meta_only'], 'meta_only'+suffix),
                                   (['--baseline','--use_distribution_refine'], 'baseline_dpr')]:
            sys.argv = [str(path)] + switches
            args = ns['parse_args']()
            assert args.run_mode == expected, (path, args.run_mode)
            assert args.episodes == 1000
            assert args.test_lsample_num_per_class == 20
            if not switches:
                assert args.use_bayesian_proto == cfg['BPU']
                assert args.use_meta_fusion == cfg['MetaFusion']
                assert args.use_distribution_refine == cfg['DPR']
        print('PASS CLI', path.name)


def integration_checks():
    stub_dependencies()
    import AttnClassifier
    from NetworkPre import FeatureNet
    spec = importlib.util.spec_from_file_location('original_attn', ROOT/'tests/original_AttnClassifier.py')
    original = importlib.util.module_from_spec(spec); spec.loader.exec_module(original)
    for shots in (1,5):
        for bpu in (False, True):
            par = params(bpu, True)
            torch.manual_seed(30); old = original.Classifier(3,64,par).eval()
            torch.manual_seed(30); new = AttnClassifier.Classifier(3,64,par).eval()
            new.load_state_dict(old.state_dict(), strict=True)
            s = torch.randn(1,3,shots,64); q = torch.randn(1,6,64); o = torch.randn(1,4,64)
            with torch.no_grad():
                same(old((s,q,o),'emd'), new((s,q,o),'emd'))
            del old, new
            par.use_distribution_refine = True
            par.dpr_warmup = 0
            # Test loose gates separately to exercise nonzero updates end to end.
            par.dpr_confidence = 0.; par.dpr_margin = 0.; par.dpr_max_unknown = 1.; par.dpr_min_mass = .001
            net = FeatureNet(3,64,5,par)
            x,y=inputs(shots)
            net.train(); pred, loss = net(x,y)
            total = sum(loss[0])+loss[1]
            assert torch.isfinite(total)
            total.backward()
            assert all(torch.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None)
            net.eval()
            with torch.no_grad():
                for mode in ('mean','mc'):
                    net.classifier.proto_inference = mode
                    a=net(x,y,is_test=True)
                    changed=tuple(torch.full_like(t,2) for t in y)
                    same(a,net(x,changed,is_test=True))
                    same(a,net(x,y,is_test=True))
                    torch.testing.assert_close(a.sum(-1),torch.ones_like(a[...,0]))
            print('PASS integration:', shots, 'shot, BPU=', bpu, 'disabled bitwise equality, full loss/backward, label-free repeatable mean/MC')

if __name__ == '__main__':
    unit_checks(); cli_checks(); integration_checks()
    print('ALL CHECKS PASSED (CPU synthetic inputs/test encoder; no real-data accuracy measured)')
