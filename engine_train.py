import json
import math
import random
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.nn.functional import normalize as unit
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix

import utils
from utils import adjust_learning_config, SmoothedValue, MetricLogger
import torch_clustering


@contextmanager
def preserve_random_state():
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def train_one_epoch(
    model: torch.nn.Module,
    data_loader_train: Iterable,
    data_loader_test: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    state_logger=None,
    args=None,
):
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)

    print_freq = 50

    if args.print_this_epoch:
        data_loader = enumerate(metric_logger.log_every(data_loader_train, print_freq, header))
    else:
        data_loader = enumerate(data_loader_train)

    model.train(True)
    optimizer.zero_grad()

    for data_iter_step, (ids, samples, mask, *_) in data_loader:
        smooth_epoch = epoch + (data_iter_step + 1) / len(data_loader_train)
        lr = adjust_learning_config(optimizer, smooth_epoch, args)
        mmt = args.momentum

        for i in range(args.n_views):
            samples[i] = samples[i].to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        with torch.autocast('cuda', enabled=False):
            loss = model(samples, mask, mmt, epoch < args.start_rectify_epoch,
                         idx=ids, epoch=epoch, singular_thresh=args.singular_thresh)

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if args.print_this_epoch:
            metric_logger.update(lr=lr)
            metric_logger.update(loss=loss_value)

            debug_state = model.get_debug_state() if hasattr(model, 'get_debug_state') else {}
            if debug_state:
                debug_state = {k: v for k, v in debug_state.items() if v is not None}
                if debug_state:
                    metric_logger.update(**debug_state)

    if args.print_this_epoch:
        print("Averaged stats:", metric_logger)
        with preserve_random_state():
            eval_result = evaluate(model, data_loader_test, device, epoch, args)
    else:
        eval_result = None

    return eval_result


@dataclass
class Observations:
    ids: torch.Tensor
    mask: torch.Tensor
    x: list
    direct: torch.Tensor


@torch.no_grad()
def collect(model, loader, device):
    """Keep the published within-batch feature order and explicitly check row identity."""
    rows, labels, masks, features = [], [], [], []
    xs = [[], []]
    for index, sample, mask, label1, label2, _, _ in loader:
        sample = [x.to(device) for x in sample]
        mask = mask.to(device)
        feat, primary, secondary = model.extract_directional_feature(sample, mask, 0)
        if not torch.equal(primary | secondary, torch.ones_like(primary)) or (primary & secondary).any():
            raise RuntimeError("Each sample must have exactly one anchor")
        take = torch.cat([primary.nonzero().flatten(), secondary.nonzero().flatten()])
        rows.append(index[take.cpu()])
        labels.append(label1[take.cpu()])  # View 1 is never shuffled, including for view-2-only rows.
        masks.append(mask[take])
        for v in (0, 1):
            xs[v].append(sample[v][take].masked_fill(~mask[take, v:v+1], 0))
        features.append(feat)
    ids = torch.cat(rows)
    n = len(loader.dataset)
    if not torch.equal(torch.sort(ids).values, torch.arange(n)):
        raise RuntimeError('Evaluation index mismatch, duplicate or omitted row')
    all_obs = Observations(ids, torch.cat(masks), [torch.cat(v) for v in xs], torch.cat(features))
    return all_obs, torch.cat(labels)


def neighbors(x, k=16):
    """Symmetric, locally scaled Euclidean kNN graph over the visible rows only."""
    n = len(x)
    if n < 2:
        return None
    k = min(k, n-1)
    length = (x*x).sum(1)
    vals, indices = [], []
    for lo in range(0, n, 1536):
        f = x[lo:lo+1536]
        block = (length[lo:lo+len(f), None] + length[None, :] - 2*(f@x.T)).clamp_min_(0.)
        j = torch.arange(len(f), device=x.device)
        block[j, lo+j] = float("inf")
        d, ix = block.topk(k, largest=False)
        vals.append(d)
        indices.append(ix)
    dist, jj = torch.cat(vals), torch.cat(indices)
    # Local radius is the distance to the middle neighbor (upper middle for even k).
    sigma = dist[:, k//2].clamp_min(1.e-6).sqrt()
    values = torch.exp(-dist/(sigma[:, None]*sigma[jj]).clamp_min(1.e-8))
    ii = torch.arange(n, device=x.device)[:, None].expand_as(jj)
    graph = torch.sparse_coo_tensor(torch.stack([ii.flatten(), jj.flatten()]), values.flatten(), (n, n))
    graph = graph.coalesce()
    return (graph + graph.T).coalesce()


def smooth(x, features):
    """Four lazy random-walk steps on a single view, with no learned parameters."""
    graph = neighbors(x)
    if graph is None:
        return features
    degree = torch.sparse.mm(graph, features.new_ones(len(features), 1))
    if (degree <= 0).any():
        raise RuntimeError("Empty graph row")
    z = features
    for _ in range(4):
        z = 0.3 * z + 0.7 * (torch.sparse.mm(graph, z) / degree)
    return unit(z)


@torch.no_grad()
def encode(model, obs, method):
    """No class labels, clean correspondence IDs, or target scores enter this function."""
    if method not in ('walk', 'direct'):
        raise ValueError(method)
    mask = obs.mask
    n = len(mask)
    rate = int((~mask.all(dim=1)).sum()) / n
    if method == 'direct' or rate == 0:
        return obs.direct, 'direct'

    # Every directional feature stores its blocks in view-1, view-2 order.
    # Complete rows may be neighbors in each graph, but enter clustering once.
    primary = mask[:, :1]
    h0 = unit(obs.direct) * primary
    h1 = torch.zeros_like(h0)
    h1[mask[:, 1]] = unit(model.observed_feature(obs.x[1][mask[:, 1]], 1))
    propagated = []
    for v, h in enumerate((h0, h1)):
        have = mask[:, v]
        rep = torch.zeros_like(h)
        rep[have] = smooth(obs.x[v][have], h[have])
        propagated.append(rep)
    smoothed = torch.where(primary, propagated[0], propagated[1])
    # This concatenation is equivalent to mixing two cosine kernels.
    features = torch.cat([((1 - rate)**0.5)*unit(obs.direct),
                          (rate**0.5)*unit(smoothed)], dim=1)
    if len(features) != n or not torch.isfinite(features).all() or (features.norm(dim=1) == 0).any():
        raise RuntimeError("Expected a finite nonzero feature for every row")
    return features, 'walk'


def score_and_save(obs, labels, clusters, args, epoch, used):
    n = len(obs.ids)
    if len(labels) != n or len(clusters) != n or n != args.n_sample:
        raise RuntimeError("Full-population check failed")
    y, pred = labels.cpu().numpy(), clusters.cpu().numpy()
    nmi, ari, f, acc = utils.evaluate(y, pred)
    cm = contingency_matrix(y,pred)
    independent = [cm[linear_sum_assignment(-cm)].sum()/n,
                   normalized_mutual_info_score(y,pred), adjusted_rand_score(y,pred)]
    if not np.allclose([acc, nmi, ari], independent, rtol=0, atol=1.e-10):
        raise RuntimeError("Metrics disagree")
    out = dict(acc=float(acc), nmi=float(nmi), ari=float(ari), f=float(f))
    if epoch + 1 == args.epochs:
        record = dict(dataset=args.dataset, IIR=args.missing_rate, seed=args.seed, epoch=epoch,
                      method=args.evaluation, protocol=args.protocol, resolved=used, n=n, total=args.n_sample, **out)
        target = Path(args.output_dir) / f'seed{args.seed}'
        np.savez_compressed(target.with_suffix('.npz'), id=obs.ids.cpu().numpy(), label=y, pred=pred,
                            mask=obs.mask.cpu().numpy())
        target.with_suffix('.json').write_text(json.dumps(record, indent=2))
        print(f"Full evaluation: {n}/{args.n_sample} unique examples, rule={used}")
    return out


@torch.no_grad()
def evaluate(model, data_loader_test, device, epoch, args=None):
    model.eval()
    data, labels = collect(model, data_loader_test, device)
    # No labels, reference scores or clean pairing permutations are inputs to encode().
    features, used = encode(model, data, args.evaluation)
    if (len(features) != args.n_sample or not torch.isfinite(features).all()
            or (features.norm(dim=1) == 0).any()):
        raise ValueError('Features must cover each row and have non-zero finite norm')
    clusters = run_k_means_pytorch(torch.nn.functional.normalize(features, dim=-1), args)
    result = score_and_save(data, labels, clusters, args, epoch, used)
    return {'view1_to_view2': result, 'realign_label_name': 'label1'}


def run_k_means_pytorch(feature, args, random_state=0, return_centroids=False, verbose=False):
    kwargs = {
        'metric': 'cosine',
        'distributed': False,
        'random_state': random_state,
        'n_clusters': args.n_classes,
        'verbose': verbose
    }

    clustering_model = torch_clustering.PyTorchKMeans(init='k-means++', max_iter=300, tol=1e-4, **kwargs)
    pseudo_labels = clustering_model.fit_predict(feature)
    if return_centroids:
        centroids = clustering_model.cluster_centers_
        return pseudo_labels, centroids
    else:
        return pseudo_labels
