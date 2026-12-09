"""Masked Double DQN. No hidden mine information is used."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from env import MINES, SIZE, HIDDEN, HIT


class PublicNumberAttention(nn.Module):
    """Small, rotation/reflection-invariant attention from actions to public clues."""
    def __init__(self):
        super().__init__()
        width = 8
        self.clues = nn.Embedding(11, width, padding_idx=0)
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.distance_bias = nn.Parameter(torch.zeros(2))
        self.output = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, board, actions):
        batch, height, width = board.shape
        cells = height * width
        flat = board.flatten(1)
        visible = (flat >= 0) & (flat < HIT)
        tokens = self.clues(flat.long() + 1) * visible.unsqueeze(-1)
        grid = tokens.transpose(1, 2).reshape(batch, -1, height, width)
        pooled = F.avg_pool2d(grid, 3, stride=1, padding=1).flatten(2).transpose(1, 2)
        near = pooled.gather(1, actions.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
        queries, keys = self.query(near), self.key(tokens)
        scores = queries.matmul(keys.transpose(1, 2)) / queries.shape[-1] ** 0.5

        locations = torch.arange(cells, device=board.device)
        row_delta = (actions.div(width, rounding_mode='floor').unsqueeze(-1) - locations // width).abs()
        col_delta = ((actions % width).unsqueeze(-1) - locations % width).abs()
        short, long = torch.minimum(row_delta, col_delta), torch.maximum(row_delta, col_delta)
        scores = scores + (self.distance_bias[0] * short + self.distance_bias[1] * long) / max(height, width)
        clue_mask = visible.unsqueeze(1)
        weights = scores.masked_fill(~clue_mask, torch.finfo(scores.dtype).min).softmax(dim=-1) * clue_mask
        return self.output(weights.matmul(self.value(tokens))).squeeze(-1)


class QNet(nn.Module):
    def __init__(self, contextual=False):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(11,32,3,padding=1), nn.ReLU(),
            nn.Conv2d(32,32,3,padding=1), nn.ReLU(),
            nn.Conv2d(32,32,3,padding=1), nn.ReLU(),
            nn.Conv2d(32,32,3,padding=1), nn.ReLU(),
            nn.Conv2d(32,32,3,padding=1), nn.ReLU(),
            nn.Conv2d(32,1,1),
        )
        self.contextual = contextual
        self.long_range = None
        self.early_spatial = None
        self.public_attention = None
        self.q_correction = None
        if contextual:
            self.context = nn.Sequential(nn.Linear(34, 32), nn.ReLU(), nn.Linear(32, 32))
            self.context_head = nn.Conv2d(32, 1, 1, bias=False)
            nn.init.zeros_(self.context_head.weight)

    def enable_long_range(self):
        channels = self.net[-1].in_channels
        self.long_range = nn.Sequential(
            nn.Conv2d(channels, 16, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=4, dilation=4), nn.ReLU(),
            nn.Conv2d(16, 1, 1, bias=False),
        )
        nn.init.zeros_(self.long_range[-1].weight)

    def enable_early_spatial(self, kernel):
        inputs, outputs = self.net[0].in_channels, self.net[0].out_channels
        self.early_spatial = nn.Sequential(
            nn.Conv2d(inputs, 8, kernel, padding=kernel // 2), nn.ReLU(),
            nn.Conv2d(8, outputs, 1, bias=False),
        )
        nn.init.zeros_(self.early_spatial[-1].weight)

    def enable_public_attention(self):
        self.public_attention = PublicNumberAttention()

    def enable_q_correction(self):
        self.q_correction = nn.Sequential(
            nn.Conv2d(self.net[-1].in_channels, 16, 1), nn.ReLU(),
            nn.Conv2d(16, 1, 1, bias=False),
        )
        nn.init.zeros_(self.q_correction[-1].weight)

    def adjust_public_candidates(self, board, scores):
        hidden = board.flatten(1) == HIDDEN
        candidates = scores.masked_fill(~hidden, -torch.inf).topk(min(8, scores.shape[1])).indices
        correction = self.public_attention(board, candidates) * hidden.gather(1, candidates)
        return scores.scatter(1, candidates, scores.gather(1, candidates) + correction)

    def q_map(self, board, mine_count=MINES, *, with_features=False):
        # Codes -1,0,...,8,9 (terminal hit) -> eleven one-hot channels.
        x = F.one_hot(board.long()+1, num_classes=11).permute(0,3,1,2).float()
        if (not self.contextual and not with_features and self.long_range is None and
                self.early_spatial is None and self.q_correction is None):
            return self.net(x).squeeze(1)
        layers = list(self.net)[:-1]
        if self.early_spatial is not None:
            x = layers[0](x) + self.early_spatial(x)
            layers = layers[1:]
        for layer in layers:
            x = layer(x)
        q = self.net[-1](x)
        if self.long_range is not None:
            q = q + self.long_range(x)
        if self.q_correction is not None:
            q = q + self.q_correction(x)
        if self.contextual:
            cells = board.shape[-2] * board.shape[-1]
            density = x.new_full((board.shape[0], 1), mine_count / cells)
            revealed = (board >= 0).float().mean(dim=(1, 2)).unsqueeze(1)
            context = self.context(torch.cat((x.mean(dim=(2, 3)), density, revealed), dim=1))
            q = q + self.context_head(x * context[:, :, None, None])
        board_q = q.squeeze(1)
        return (board_q, x) if with_features else board_q

    def forward(self, board, mine_count=MINES):
        return self.q_map(board, mine_count).flatten(1)

    def restore(self, weights):
        if self.contextual and 'context_head.weight' not in weights:
            self.net.load_state_dict({key.removeprefix('net.'): value for key, value in weights.items()})
        else:
            self.load_state_dict(weights)


class WinProbabilityHead(nn.Module):
    """Predict final episode success from frozen value features for a move."""
    def __init__(self, channels=32):
        super().__init__()
        self.local = nn.Linear(channels, 16, bias=False)
        self.context = nn.Linear(channels + 2, 16)
        self.output = nn.Linear(16, 1)

    @staticmethod
    def context_input(features, board, mine_count):
        revealed = (board >= 0).float().mean(dim=(1, 2)).unsqueeze(1)
        density = revealed.new_full(revealed.shape, mine_count / board[0].numel())
        return torch.cat((features.mean(dim=(2, 3)), revealed, density), dim=1)

    def forward(self, local, context):
        return self.output(F.relu(self.local(local) + self.context(context))).squeeze(-1)

    def probability_map(self, features, board, mine_count):
        local = features.flatten(2).transpose(1, 2)
        return self(local, self.context_input(features, board, mine_count).unsqueeze(1)).sigmoid()


class QEnsemble(nn.Module):
    def __init__(self, members, reflected=False, dihedral=False, *, win_head=None, win_weight=0., win_late_start=None,
                 symmetry_penalty=None, win_rerank=None, late_safety=None, late_safety_config=None):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.reflected = reflected
        self.dihedral = dihedral
        self.win_head = win_head
        self.win_weight = win_weight
        self.win_late_start = win_late_start
        self.symmetry_penalty = symmetry_penalty
        self.win_rerank = win_rerank
        self.late_safety = late_safety
        self.late_safety_config = late_safety_config

    @staticmethod
    def progress_gate(flat_board, mine_count, start):
        opened = flat_board.ge(0).sum(1, keepdim=True) / (flat_board.shape[-1] - mine_count)
        return ((opened - start) / (1. - start)).clamp(0., 1.)

    def forward(self, board, mine_count=MINES):
        if self.dihedral:
            return self.dihedral_scores(board, mine_count)
        if not self.reflected:
            return torch.stack([member(board, mine_count) for member in self.members]).mean(0)
        directions = range(4)
        inputs = torch.cat([spatial_view(board, direction) for direction in directions])
        scores = []
        for member in self.members:
            maps = member.q_map(inputs, mine_count).chunk(len(directions))
            scores.extend(spatial_view(q, direction, inverse=True)
                          for q, direction in zip(maps, directions, strict=True))
        return torch.stack(scores).mean(0).flatten(1)

    def dihedral_scores(self, board, mine_count):
        batch, height, width = board.shape
        forward, inverse = dihedral_indices(height, width, board.device)
        groups = ((0, 8, height, width),) if height == width else ((0, 4, height, width), (4, 8, width, height))
        scores = []
        probabilities = []
        flat = board.flatten(1)
        late_risks = []
        late = None
        if self.late_safety is not None:
            open_fraction = flat.ge(0).sum(1) / (height * width - mine_count)
            reached = open_fraction >= self.late_safety_config['start']
            if reached.any():
                late = reached
        for start, stop, rows, cols in groups:
            directions = stop - start
            source = forward[start:stop, None, :].expand(-1, batch, -1)
            viewed = flat.unsqueeze(0).expand(directions, -1, -1).gather(2, source).reshape(-1, rows, cols)
            destination = inverse[start:stop, None, :].expand(-1, batch, -1)
            for member in self.members:
                if late is not None:
                    q, logits, _ = member.value_and_risk(viewed, mine_count)
                    maps = q - member.scale * logits.sigmoid()
                    late_boards = viewed.reshape(directions, batch, rows, cols)[:, late].reshape(-1, rows, cols)
                    adjustment = self.late_safety(late_boards).reshape(directions, -1, rows * cols)
                    late_logits = logits.reshape(directions, batch, -1)[:, late]
                    late_risks.append((late_logits + adjustment).sigmoid().gather(2, destination[:, late]))
                elif self.win_head is None:
                    maps = member.q_map(viewed, mine_count)
                else:
                    maps, features = member.q_map(viewed, mine_count, with_value_features=True)
                    win = self.win_head.probability_map(features, viewed, mine_count).reshape(directions, batch, -1)
                    probabilities.append(win.gather(2, destination))
                scores.append(maps.reshape(directions, batch, -1).gather(2, destination))
        aligned = scores[0] if len(scores) == 1 else torch.cat(scores)
        average = aligned.mean(0)
        if self.symmetry_penalty:
            gate = self.progress_gate(flat, mine_count, self.symmetry_penalty['late_start'])
            average = average - self.symmetry_penalty['weight'] * gate * aligned.std(0, unbiased=False)
        if late is not None:
            average[late] = self.adjust_late_safety(flat[late], average[late], torch.cat(late_risks).mean(0))
        if self.win_head is not None:
            probability = (probabilities[0] if len(probabilities) == 1 else torch.cat(probabilities)).mean(0)
            hidden = flat == HIDDEN
            limit = self.win_rerank['candidates'] if self.win_rerank else 8
            top = average.masked_fill(~hidden, -torch.inf).topk(min(limit, flat.shape[1])).indices
            active = hidden.gather(1, top)
            predicted = probability.gather(1, top)
            selected = average.gather(1, top)
            if self.win_rerank:
                best = selected[:, :1]
                lowest = torch.where(active, selected, best).amin(1, keepdim=True)
                prior = (selected - lowest) / (best - lowest).clamp_min(1e-6)
                preference = (predicted + self.win_rerank['q_prior'] * prior).masked_fill(~active, -torch.inf)
                order = preference.argsort(dim=1, descending=True, stable=True)
                reassigned = selected.scatter(1, order, selected)
                fraction = flat.ge(0).sum(1, keepdim=True) / (flat.shape[1] - mine_count)
                activate = fraction >= self.win_rerank['start']
                if margin := self.win_rerank.get('change_margin'):
                    gain = preference.gather(1, order[:, :1]) - preference[:, :1]
                    activate = activate & (gain >= margin)
                return average.scatter(1, top, torch.where(activate, reassigned, selected))
            offset = (predicted * active).sum(1, keepdim=True) / active.sum(1, keepdim=True).clamp_min(1)
            correction = self.win_weight * (predicted - offset) * active
            if self.win_late_start is not None:
                correction = correction * self.progress_gate(flat, mine_count, self.win_late_start)
            return average.scatter(1, top, selected + correction)
        if len(self.members) == 1:
            member = self.members[0]
            value = member.value_net if isinstance(member, OutcomeRiskQ) else member
            if getattr(value, 'public_attention', None) is not None:
                return value.adjust_public_candidates(board, average)
        return average

    def adjust_late_safety(self, flat, average, risk):
        config = self.late_safety_config
        hidden = flat == HIDDEN
        top = average.masked_fill(~hidden, -torch.inf).topk(min(config['candidates'], flat.shape[1])).indices
        active = hidden.gather(1, top)
        selected = average.gather(1, top)
        best = selected[:, :1]
        low = torch.where(active, selected, best).amin(1, keepdim=True)
        prior = (selected - low) / (best - low).clamp_min(1e-6)
        preference = (config['q_prior'] * prior - risk.gather(1, top)).masked_fill(~active, -torch.inf)
        order = preference.argsort(dim=1, descending=True, stable=True)
        gain = preference.gather(1, order[:, :1]) - preference[:, :1]
        reassigned = selected.scatter(1, order, selected)
        return average.scatter(1, top, torch.where(gain >= config['margin'], reassigned, selected))


def make_risk_residual(channels, width):
    residual = nn.Sequential(nn.Linear(channels, width), nn.SiLU(), nn.Linear(width, 1, bias=False))
    nn.init.zeros_(residual[-1].weight)
    return residual


class PublicRiskMap(nn.Module):
    """Learn an additive risk correction from public clues and board progress."""
    def __init__(self, channels=12):
        super().__init__()
        self.embedding = nn.Embedding(11, 8)
        self.stem = nn.Conv2d(9, channels, 3, padding=1)
        self.blocks = nn.ModuleList(nn.Conv2d(channels, channels, 3, padding=d, dilation=d) for d in (1, 2, 1))
        self.output = nn.Conv2d(channels, 1, 1, bias=False)
        nn.init.zeros_(self.output.weight)

    def encode(self, board):
        visible = board.ge(0).float().mean(dim=(1, 2), keepdim=True)
        progress = visible.expand_as(board).unsqueeze(1)
        clues = self.embedding(board.long() + 1).movedim(-1, 1)
        features = F.silu(self.stem(torch.cat((clues, progress), dim=1)))
        for layer in self.blocks:
            features = features + F.silu(layer(features))
        return features

    def forward(self, board):
        return self.output(self.encode(board)).squeeze(1)


class OutcomeRiskQ(nn.Module):
    """Rank actions with a risk estimate learned from the agent's own past outcomes."""
    def __init__(self, value_net, safety_head, scale, feature_net=None, risk_residual=None, public_risk=None):
        super().__init__()
        self.value_net = value_net
        self.safety_head = safety_head
        self.scale = scale
        self.feature_net = feature_net
        self.risk_residual = risk_residual
        self.public_risk = public_risk

    def learned_risk(self, board, features):
        logits = self.safety_head(features).squeeze(1)
        if self.risk_residual is not None:
            logits = logits + self.risk_residual(features.movedim(1, -1)).squeeze(-1)
        if self.public_risk is not None:
            logits = logits + self.public_risk(board)
        return logits

    def value_and_risk(self, board, mine_count, *, with_value_features=False):
        value_features = None
        if self.feature_net is None:
            q, features = self.value_net.q_map(board, mine_count, with_features=True)
            value_features = features
        else:
            _, features = self.feature_net.q_map(board, mine_count, with_features=True)
            if with_value_features:
                q, value_features = self.value_net.q_map(board, mine_count, with_features=True)
            else:
                q = self.value_net.q_map(board, mine_count)
        return q, self.learned_risk(board, features), value_features

    def q_map(self, board, mine_count=MINES, *, with_value_features=False):
        q, logits, value_features = self.value_and_risk(board, mine_count, with_value_features=with_value_features)
        scores = q - self.scale * logits.sigmoid()
        return (scores, value_features) if with_value_features else scores

    def forward(self, board, mine_count=MINES):
        return self.q_map(board, mine_count).flatten(1)


@torch.no_grad()
def choose_action(board, rng, net=None, epsilon=0.0, mine_count=MINES, *, exploration_top_k=None):
    valid = np.flatnonzero(board.ravel() == HIDDEN)
    if not len(valid):
        raise ValueError('No available action')
    if net is None:
        return int(rng.choice(valid))
    exploring = rng.random() < epsilon
    if exploring and (exploration_top_k is None or len(valid) <= exploration_top_k):
        return int(rng.choice(valid))
    q = net(torch.from_numpy(board).unsqueeze(0), mine_count)[0]
    q = q.masked_fill(torch.from_numpy(board.ravel() != HIDDEN), -torch.inf)
    if exploring:
        return int(rng.choice(q.topk(exploration_top_k).indices.numpy()))
    return int(q.argmax().item())


class Replay:
    def __init__(self, capacity, shape=(SIZE, SIZE)):
        self.capacity = capacity
        self.s = np.empty((capacity, *shape), dtype=np.int8)
        self.ns = np.empty_like(self.s)
        self.a = np.empty(capacity,dtype=np.int64)
        self.r = np.empty(capacity,dtype=np.float32)
        self.d = np.empty(capacity,dtype=bool)
        self.pos = self.size = 0

    def add(self,s,a,r,ns,d):
        i = self.pos
        self.s[i],self.a[i],self.r[i],self.ns[i],self.d[i] = s,a,r,ns,d
        self.pos = (i+1)%self.capacity
        self.size = min(self.size+1,self.capacity)

    def sample(self,batch,rng):
        i = rng.choice(self.size,batch,replace=False)
        return tuple(torch.from_numpy(x[i]) for x in (self.s,self.a,self.r,self.ns,self.d))

    def sample_nstep(self, batch, rng, horizon, gamma):
        starts = rng.choice(self.size, batch, replace=False)
        ends = starts.copy()
        returns = self.r[starts].copy()
        discount = np.full(batch, gamma, dtype=np.float32)
        live = np.arange(batch)
        newest = (self.pos - 1) % self.capacity
        for _ in range(horizon - 1):
            live = live[~self.d[ends[live]] & (ends[live] != newest)]
            if not live.size:
                break
            following = (ends[live] + 1) % self.capacity
            contiguous = (self.ns[ends[live]] == self.s[following]).all(axis=(1, 2))
            live, following = live[contiguous], following[contiguous]
            ends[live] = following
            returns[live] += discount[live] * self.r[following]
            discount[live] *= gamma
        return tuple(torch.from_numpy(x) for x in
                     (self.s[starts], self.a[starts], returns, self.ns[ends], self.d[ends], discount))

    def snapshot(self):
        arrays = (self.s, self.a, self.r, self.ns, self.d)
        return {'pos': self.pos, 'size': self.size,
                'arrays': [torch.from_numpy(array[:self.size].copy()) for array in arrays]}

    def restore(self, snapshot):
        self.pos, self.size = snapshot['pos'], snapshot['size']
        for dest, source in zip((self.s, self.a, self.r, self.ns, self.d), snapshot['arrays'], strict=True):
            dest[:self.size] = source.numpy()

    def relabel(self, settings):
        states = self.s[:self.size]
        following = self.ns[:self.size]
        hit = (following == 9).any(axis=(1, 2))
        first = (states == HIDDEN).all(axis=(1, 2))
        newly = ((following != HIDDEN) & (states == HIDDEN)).sum(axis=(1, 2))
        safe = newly * settings.get('safe_scale', 1.)
        safe = safe * np.where(first, settings.get('first_reward_scale', 1.), 1.)
        win = (self.d[:self.size] & ~hit) * settings.get('win_bonus', 100.)
        self.r[:self.size] = np.where(hit, settings.get('mine_penalty', -20.), safe + win)


def spatial_view(grid, transform, *, inverse=False):
    if transform & 4 and not inverse:
        grid = grid.transpose(-2, -1)
    dims = tuple(dimension for bit, dimension in ((1, -2), (2, -1)) if transform & bit)
    if dims:
        grid = grid.flip(dims)
    return grid.transpose(-2, -1) if transform & 4 and inverse else grid


@lru_cache(maxsize=16)
def dihedral_indices(height, width, device):
    # Cache regular index tensors even when the first lookup is in inference mode.
    with torch.inference_mode(False):
        cells = torch.arange(height * width, device=device).reshape(height, width)
        indices = torch.stack([spatial_view(cells, direction).flatten() for direction in range(8)])
        return indices, indices.argsort(dim=1)


def spatial_batch(s, a, ns, transform):
    positions = torch.arange(s.shape[-2] * s.shape[-1]).reshape(s.shape[-2:])
    destination = spatial_view(positions, transform).flatten().argsort()
    return spatial_view(s, transform), destination[a], spatial_view(ns, transform)


def four_directions(s, a, ns, r, d):
    variants = [(s, a, ns)] + [spatial_batch(s, a, ns, direction) for direction in (1, 2, 3)]
    states, actions, following = (torch.cat(parts) for parts in zip(*variants, strict=True))
    return states, actions, following, r.repeat(4), d.repeat(4)


def optimize(net,target,optimizer,replay,batch,rng,gamma=.99,mine_count=MINES, transform=0, *,
             all_flips=False, n_steps=1, bootstrap_policies=None, prediction_policy=None,
             safety_head=None, safety_weight=0., conservative_weight=0.):
    if n_steps == 1:
        s, a, r, ns, d = replay.sample(batch, rng)
        discount = gamma
    else:
        s, a, r, ns, d, discount = replay.sample_nstep(batch, rng, n_steps, gamma)
    if all_flips:
        s, a, ns, r, d = four_directions(s, a, ns, r, d)
        if n_steps > 1:
            discount = discount.repeat(4)
    elif transform:
        s, a, ns = spatial_batch(s, a, ns, transform)
    predictor = net if prediction_policy is None else prediction_policy
    if safety_head is None:
        scores = predictor(s, mine_count)
        q = scores.gather(1,a[:,None]).squeeze(1)
    else:
        q_map, features = net.q_map(s, mine_count, with_features=True)
        scores = q_map.flatten(1) if prediction_policy is None else prediction_policy(s, mine_count)
        q = scores.gather(1, a[:, None]).squeeze(1)
        logits = safety_head(features).flatten(1).gather(1, a[:, None]).squeeze(1)
        # The chosen cell's public outcome is the only label, even for a multi-step return.
        hit = (ns.flatten(1).gather(1, a[:, None]).squeeze(1) == HIT).to(logits.dtype)
        safety_loss = F.binary_cross_entropy_with_logits(logits, hit, pos_weight=logits.new_tensor(4.))
    if prediction_policy is None and net.public_attention is not None:
        q = q + net.public_attention(s, a[:, None]).squeeze(1)
    with torch.no_grad():
        # Double DQN: online network selects, target network evaluates.
        valid = (ns.flatten(1) == HIDDEN) & (~d[:,None])
        live = valid.any(1)
        if bootstrap_policies is None and net.public_attention is not None:
            next_q = torch.zeros_like(r)
            if live.any():
                future = ns[live]
                scores = net.adjust_public_candidates(future, net(future, mine_count))
                best = scores.masked_fill(~valid[live], -torch.inf).argmax(1, keepdim=True)
                next_q[live] = (target(future, mine_count).gather(1, best) + target.public_attention(future, best)).squeeze(1)
        elif bootstrap_policies is None:
            best = net(ns, mine_count).masked_fill(~valid,-torch.inf).argmax(1)
            next_q = target(ns, mine_count).gather(1,best[:,None]).squeeze(1)
            next_q = torch.where(live,next_q,torch.zeros_like(next_q))
        else:
            online_policy, target_policy = bootstrap_policies
            next_q = torch.zeros_like(r)
            if live.any():
                future = ns[live]
                best = online_policy(future, mine_count).masked_fill(~valid[live], -torch.inf).argmax(1)
                next_q[live] = target_policy(future, mine_count).gather(1, best[:, None]).squeeze(1)
        y = r + discount * next_q
    loss = F.smooth_l1_loss(q,y)
    if safety_head is not None:
        loss = loss + safety_weight * safety_loss
    if conservative_weight:
        legal = s.flatten(1) == HIDDEN
        actions = scores.masked_fill(~legal, -torch.inf)
        logged = scores.gather(1, a[:, None]).squeeze(1)
        loss = loss + conservative_weight * (actions.logsumexp(1) - logged).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(),10.0)
    optimizer.step()
    return loss.item()


def network_from_weights(weights):
    net = QNet(contextual='context_head.weight' in weights)
    if 'long_range.0.weight' in weights:
        net.enable_long_range()
    if 'early_spatial.0.weight' in weights:
        net.enable_early_spatial(weights['early_spatial.0.weight'].shape[-1])
    if 'public_attention.clues.weight' in weights:
        net.enable_public_attention()
    if 'q_correction.0.weight' in weights:
        net.enable_q_correction()
    net.load_state_dict(weights)
    return net


def outcome_risk_network(value, spec):
    feature = network_from_weights(spec['feature_weights']).eval() if 'feature_weights' in spec else None
    safety = nn.Conv2d(value.net[-1].in_channels, 1, 1)
    safety.load_state_dict(spec['head'])
    residual = None
    if 'residual' in spec:
        residual = make_risk_residual(safety.in_channels, spec['residual']['0.weight'].shape[0])
        residual.load_state_dict(spec['residual'])
    public = None
    if 'public_map' in spec:
        public = PublicRiskMap(spec['public_map']['stem.weight'].shape[0])
        public.load_state_dict(spec['public_map'])
    return OutcomeRiskQ(value, safety, spec['scale'], feature, residual, public)


def load_model(path):
    checkpoint = torch.load(path,map_location='cpu',weights_only=True)
    if 'outcome_risk_policy' in checkpoint:
        value = network_from_weights(checkpoint['online'])
        spec = checkpoint.get('win_probability_policy')
        head = WinProbabilityHead() if spec is not None else None
        if head is not None:
            head.load_state_dict(spec['head'])
        risk = checkpoint['outcome_risk_policy']
        member = outcome_risk_network(value, risk)
        late_spec = checkpoint.get('late_safety_policy')
        late_safety = None
        if late_spec is not None:
            if head is not None:
                raise ValueError('The late safety policy needs an unmodified base ranking.')
            late_safety = PublicRiskMap(late_spec['weights']['stem.weight'].shape[0])
            late_safety.load_state_dict(late_spec['weights'])
        return QEnsemble([member], dihedral=True, win_head=head, win_weight=spec['weight'] if spec else 0.,
                         win_late_start=spec.get('late_start') if spec else None,
                         symmetry_penalty=risk.get('symmetry_penalty'),
                         win_rerank=spec.get('rerank') if spec else None,
                         late_safety=late_safety, late_safety_config=late_spec['config'] if late_spec else None).eval()
    if 'q_ensemble' in checkpoint:
        spec = checkpoint['q_ensemble']
        return QEnsemble([network_from_weights(weights) for weights in spec['members']], reflected=spec['reflected'],
                         dihedral=spec.get('dihedral', False)).eval()
    return network_from_weights(checkpoint['online']).eval()
