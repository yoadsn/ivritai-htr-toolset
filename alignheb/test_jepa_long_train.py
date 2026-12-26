import numpy as np
import torch
from torch import nn

from alignheb import jepa_long_train as long


class Windows:
    def _batch(self, n, rng):
        return rng.random((n, 1, long.v3.HEIGHT, long.v3.WIDTH), dtype=np.float32), []


class Synthetic:
    def batch(self, n, rng):
        return rng.random((n, 1, long.v3.HEIGHT, long.v3.WIDTH), dtype=np.float32)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(272))

    def predict(self, x, hidden):
        return self.weight.expand(x.shape[0], hidden.shape[1], -1) * x.mean((1, 2, 3))[:, None, None]


def test_paired_resume_and_pixel_targets(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setattr(long.v3, 'build_model', Tiny)
    monkeypatch.setattr(long.v3, 'sample_masks',
                        lambda images, rng: rng.integers(0, long.v3.TOKENS, (len(images), 3)))

    def objective(model, teacher, x, hidden, mode, rng, weight):
        value = model.predict(x, hidden).square().mean()
        return value, value, value.new_zeros(())

    monkeypatch.setattr(long, 'objective', objective)
    def run(arm, steps, directory):
        return long.train(Windows(), arm, steps=steps, device='cpu', synthetic=Synthetic(),
                          output=tmp_path / directory, summary_dir=tmp_path / directory)

    for arm in ('jepa', 'pixel'):
        run(arm, 2, arm + '-full')
        run(arm, 1, arm + '-resume')
        run(arm, 2, arm + '-resume')
        full = torch.load(tmp_path / (arm + '-full') / f'{arm}-731-2.pt', weights_only=False)
        resumed = torch.load(tmp_path / (arm + '-resume') / f'{arm}-731-2.pt', weights_only=False)
        assert full['digest'] == resumed['digest']
        for key in full['model']:
            assert torch.equal(full['model'][key], resumed['model'][key])
        if arm == 'pixel':
            for key in full['head']:
                assert torch.equal(full['head'][key], resumed['head'][key])
    jepa = torch.load(tmp_path / 'jepa-full' / 'jepa-731-2.pt', weights_only=False)
    pixel = torch.load(tmp_path / 'pixel-full' / 'pixel-731-2.pt', weights_only=False)
    assert jepa['digest'] == pixel['digest']
    x = torch.arange(long.v3.HEIGHT * long.v3.WIDTH).reshape(1, 1, long.v3.HEIGHT, long.v3.WIDTH).float()
    hidden = torch.tensor([[long.v3.COLS + 1]])
    actual = long._pixel_targets(x, hidden).reshape(28, 28)
    assert torch.equal(actual, x[0, 0, 20:48, 24:52])
