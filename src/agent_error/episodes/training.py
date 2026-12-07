"""Fitting-group-only normalization, whole-trajectory batches, and inner selection."""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from agent_error.history_neural import seed_everything, trajectory_indices
from agent_error.io import write_json, sha256
from .common import ART, OUT
from .models import ExtendedDetector, balanced_weights, transition_targets, objective_loss

def load_features(examples, kind):
    if kind is None: return None
    assert kind in ['relations', 'nonrelational']
    with np.load(ART/'relations/features.npz') as saved:
        assert saved['example_ids'].tolist() == [e['example_id'] for e in examples]
        return saved[kind].copy()

def fit_scaler(values, indices):
    """Indices must be fitting groups; callers save their identities in training metadata."""
    return StandardScaler().fit(values[indices])

class Inputs:
    def __init__(self, examples, u, ids, config, device, memory, scaler, features=None, feature_scaler=None):
        self.ids = np.asarray(ids); self.config = config; self.device = device; self.memory = memory
        self.is_gru = config['family'] == 'E3'
        if self.is_gru:
            self.u = torch.tensor(scaler.transform(u[ids]).astype(np.float32), device=device)
            self.groups = trajectory_indices([examples[i] for i in ids])
        else: self.groups = [[i] for i in range(len(ids))]
        self.features = None if features is None else torch.tensor(feature_scaler.transform(features[ids]).astype(np.float32), device=device)

    def batches(self, order):
        size = self.config['batch_trajectories'] if self.is_gru else self.config.get('batch_size', 64)
        for j in range(0, len(order), size):
            groups = [self.groups[i] for i in order[j:j+size]]
            if not self.is_gru:
                local = np.array([g[0] for g in groups]); mapping = torch.tensor(local, device=self.device)
                feat = None if self.features is None else self.features[mapping]
                yield self.memory.batch(self.ids[local]), feat, mapping
                continue
            lengths = torch.tensor([len(g) for g in groups], dtype=torch.long)
            x = self.u.new_zeros((len(groups), int(lengths.max()), self.u.shape[1]))
            mapping = torch.full(x.shape[:2], -1, dtype=torch.long, device=self.device)
            feat = None if self.features is None else self.features.new_zeros((*x.shape[:2], self.features.shape[1]))
            for row, indices in enumerate(groups):
                x[row, :len(indices)] = self.u[indices]; mapping[row, :len(indices)] = torch.tensor(indices, device=self.device)
                if feat is not None: feat[row, :len(indices)] = self.features[indices]
            yield [x, lengths], feat, mapping

def predict(model, data):
    model.eval(); result = np.zeros((len(data.ids), 3), np.float32); gate = np.zeros(len(data.ids), np.float32); seen = []
    with torch.inference_mode():
        for inputs, feat, mapping in data.batches(np.arange(len(data.groups))):
            z, _, aux = model(*inputs, features=feat); valid = mapping >= 0
            ids = mapping[valid].cpu().numpy(); result[ids] = z[valid].softmax(-1).cpu().numpy(); seen.extend(ids.tolist())
            if 'gate' in aux: gate[ids] = aux['gate'][valid].cpu().numpy()
    assert sorted(seen) == list(range(len(data.ids)))
    return result, gate if not data.is_gru else None

def train_extended(examples, u, fit, selection, cfg, path, checkpoint, memory, device):
    assert not set(fit) & set(selection)
    assert not {examples[i]['leakage_group_id'] for i in fit} & {examples[i]['leakage_group_id'] for i in selection}
    seed_everything(cfg['seed'])
    scaler = fit_scaler(u, fit) if cfg['family'] == 'E3' else None
    features = load_features(examples, cfg.get('features'))
    feature_scaler = fit_scaler(features, fit) if features is not None else None
    train = Inputs(examples, u, fit, cfg, device, memory, scaler, features, feature_scaler)
    dev = Inputs(examples, u, selection, cfg, device, memory, scaler, features, feature_scaler)
    labels = torch.tensor([examples[i]['label']+1 for i in fit], device=device)
    target = transition_targets([examples[i] for i in fit]).to(device)
    weights, counts = balanced_weights(labels, 3); tw, tc = balanced_weights(target, 4)
    assert torch.all(counts > 0)
    model = ExtendedDetector(cfg, u.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg.get('weight_decay', 1e-4))
    rng = np.random.default_rng(cfg['seed']); curves = []; best = -1.; stale = 0; gradients = {}
    started = time.perf_counter()
    for epoch in range(1, cfg['max_epochs']+1):
        model.train(); numerator = denominator = aux_num = aux_den = 0.; steps = 0
        for inputs, feat, mapping in train.batches(rng.permutation(len(train.groups))):
            valid = mapping >= 0; y = torch.full(mapping.shape, -100, device=device); t = y.clone()
            y[valid] = labels[mapping[valid]]; t[valid] = target[mapping[valid]]
            optimizer.zero_grad(set_to_none=True); z, tz, _ = model(*inputs, features=feat)
            loss, pieces = objective_loss(z, y, t, weights, aux_logits=tz, transition_weights=tw,
                auxiliary_weight=cfg.get('auxiliary_weight', 0.), boundary_beta=cfg.get('boundary_beta', 0.))
            assert torch.isfinite(loss); loss.backward()
            if not gradients: gradients = {n:float(p.grad.norm()) for n,p in model.named_parameters() if p.grad is not None}
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get('gradient_clip', 1.)); optimizer.step()
            w = float(pieces['primary_weight']); aw = float(pieces['auxiliary_weight'])
            numerator += float(pieces['primary'].detach())*w; denominator += w
            aux_num += float(pieces['auxiliary'].detach())*aw; aux_den += aw; steps += int(valid.sum())
        assert steps == len(fit)
        p,_ = predict(model, dev)
        score = float(f1_score([examples[i]['label'] for i in selection], p.argmax(1)-1, labels=[-1,0,1], average='macro', zero_division=0))
        curves.append({'epoch':epoch,'training_weighted_loss':numerator/denominator,
            'training_auxiliary_loss':aux_num/aux_den if aux_den else 0.,'selection_macro_f1':score,
            'valid_training_steps':steps,'elapsed_seconds':time.perf_counter()-started})
        if score > best + 1e-12:
            best = score; best_epoch = epoch; stale = 0; state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else: stale += 1
        if stale >= cfg['patience']: break
    elapsed = time.perf_counter()-started
    feature_hash = sha256(ART/'relations/features.npz') if features is not None else None
    torch.save({'state':state,'config':cfg,'input_dim':u.shape[1],'scaler':scaler,'feature_scaler':feature_scaler,
                'feature_hash':feature_hash}, checkpoint)
    info = {'config':cfg,'device':device,'best_epoch':best_epoch,'epochs':len(curves),'selection_macro_f1':best,
        'trainable_parameters':sum(p.numel() for p in model.parameters()),'encoder_trainable_parameters':0,
        'class_counts':counts.cpu().tolist(),'class_weights':weights.cpu().tolist(),
        'transition_counts':tc.cpu().tolist(),'transition_weights':tw.cpu().tolist(),
        'transition_absent_classes':(tc==0).nonzero().flatten().cpu().tolist(),
        'training_seconds':elapsed,'first_batch_gradient_norms':gradients,'fit_steps':len(fit),
        'fit_example_ids':[examples[i]['example_id'] for i in fit],'selection_example_ids':[examples[i]['example_id'] for i in selection],
        'scaler_fit_steps':len(fit) if scaler else None,'feature_scaler_fit_steps':len(fit) if feature_scaler else None,
        'feature_hash':feature_hash,'checkpoint':str(checkpoint),
        'loss_normalization':'sum valid weighted losses / sum valid weights, separately for each objective',
        'inference_score':'primary three-class probability of -1; auxiliary logits are discarded',
        'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0}
    pd.DataFrame(curves).to_csv(path/'learning_curve.csv', index=False); write_json(path/'training.json', info)
    return info

def predict_extended(checkpoint, examples, u, ids, memory, device):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False); cfg = saved['config']
    features = load_features(examples, cfg.get('features'))
    if features is not None: assert saved['feature_hash'] == sha256(ART/'relations/features.npz')
    model = ExtendedDetector(cfg, saved['input_dim']).to(device); model.load_state_dict(saved['state'])
    data = Inputs(examples, u, ids, cfg, device, memory, saved['scaler'], features, saved['feature_scaler'])
    return predict(model, data)
