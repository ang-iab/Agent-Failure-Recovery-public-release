"""Small residual feature branches and auxiliary supervision on unchanged backbones."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from agent_error.history_neural import ForwardGRU, trajectory_indices
from agent_error.evidence.models import EvidenceModel

TRANSITIONS = ['onset', 'continuing', 'exit', 'stable_nonincorrect']

def transition_targets(examples: list[dict]) -> torch.Tensor:
    """Training supervision only. No previous label is a forward-model argument."""
    result = torch.full((len(examples),), -100, dtype=torch.long)
    for indices in trajectory_indices(examples):
        previous = False
        for i in indices:
            current = examples[i]['label'] == -1
            result[i] = 1 if previous and current else 0 if current else 2 if previous else 3
            previous = current
    return result

def balanced_weights(targets: torch.Tensor, categories: int) -> tuple[torch.Tensor, torch.Tensor]:
    valid = targets[targets != -100]
    counts = torch.bincount(valid, minlength=categories)
    present = counts > 0
    weights = torch.zeros(categories, dtype=torch.float32, device=targets.device)
    weights[present] = len(valid) / (present.sum() * counts[present])
    return weights, counts

def objective_loss(logits, labels, transitions, class_weights, *, aux_logits=None,
                   transition_weights=None, auxiliary_weight=0., boundary_beta=0.):
    """Normalize each objective by valid target weights; padding never contributes."""
    valid = labels != -100
    assert valid.any() and torch.all(transitions[valid] >= 0)
    y = labels[valid]
    w = class_weights[y]
    boundary = (transitions[valid] == 0) | (transitions[valid] == 2)
    w = w * (1 + boundary_beta * boundary)
    primary = (F.cross_entropy(logits[valid], y, reduction='none') * w).sum() / w.sum()
    auxiliary = logits.new_zeros(())
    aux_den = logits.new_zeros(())
    if auxiliary_weight:
        assert aux_logits is not None and transition_weights is not None
        target = transitions[valid]; aw = transition_weights[target]; aux_den = aw.sum()
        assert aux_den > 0
        auxiliary = (F.cross_entropy(aux_logits[valid], target, reduction='none') * aw).sum() / aux_den
    return primary + auxiliary_weight * auxiliary, {'primary': primary, 'auxiliary': auxiliary,
                                                    'primary_weight': w.sum(), 'auxiliary_weight': aux_den}

class ExtendedDetector(nn.Module):
    """No target, prior-label, or episode-boundary arguments in the computation graph.

    Pre-hooks expose existing causal classifier inputs without changing the original
    backbone. Wg's additional branch sees its gate-weighted historical summary;
    it cannot bypass the existing gate with an ungated history representation.
    """
    def __init__(self, config: dict, input_dim: int = 2307):
        super().__init__(); self.config = config; self._captured = {}
        hidden = config['hidden']; self.family = config['family']
        if self.family == 'E3':
            self.base = ForwardGRU(input_dim, hidden, config['dropout'])
            self.base.head.register_forward_pre_hook(self._capture('state'))
            state_dim = input_dim + hidden
        else:
            assert self.family == 'Wg'
            self.base = EvidenceModel('Wg', hidden, config['dropout'])
            self.base.current_head.register_forward_pre_hook(self._capture('current'))
            self.base.correction.register_forward_pre_hook(self._capture('history'))
            state_dim = 3 * hidden + 3
        self.state_dim = state_dim
        # Preserve the base initialization and dropout RNG stream for zero-weight controls.
        with torch.random.fork_rng(devices=[]):
            if config.get('features'):
                self.feature_projection = nn.Sequential(nn.Linear(32, 16), nn.ReLU())
                self.feature_correction = nn.Sequential(nn.Linear(state_dim + 16, 32), nn.ReLU(), nn.Linear(32, 3))
            if config.get('objective') == 'T1':
                self.transition_head = nn.Linear(state_dim, 4)

    def _capture(self, name):
        def hook(module, args): self._captured[name] = args[0]
        return hook

    def forward(self, *inputs, features=None):
        self._captured.clear()
        if self.family == 'E3':
            logits = self.base(*inputs); state = self._captured['state']; aux = {}
        else:
            logits, aux = self.base(*inputs)
            history = self._captured['history'][..., -self.config['hidden']:]
            state = torch.cat([self._captured['current'], aux['gate'][..., None] * history], -1)
        if self.config.get('features'):
            assert features is not None and features.shape[:-1] == state.shape[:-1]
            logits = logits + self.feature_correction(torch.cat([state, self.feature_projection(features)], -1))
        transitions = self.transition_head(state) if hasattr(self, 'transition_head') else None
        return logits, transitions, aux
