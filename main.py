import argparse
import csv
import os
from collections import deque
from pathlib import Path
from research_runtime import limit_native_threads, preview_lock, training_lock

limit_native_threads(1 if os.environ.get('MINESWEEPER_PREVIEW') == '1' else 2)
import numpy as np
import torch
from env import MinesweeperEnv, SIZE, MINES, STAGES
from model import QNet, Replay, choose_action, optimize, load_model

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT/'models'/'dqn.pt'


def save_checkpoint(path,net,target,optimizer,episode,steps):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    torch.save({'online':net.state_dict(),'target':target.state_dict(),
                'optimizer':optimizer.state_dict(),'episode':episode,'steps':steps},tmp)
    tmp.replace(path)


def train(args):
    torch.manual_seed(args.seed)
    env = MinesweeperEnv()
    net,target = QNet(),QNet()
    target.load_state_dict(net.state_dict())
    target.eval()
    optimizer = torch.optim.Adam(net.parameters(),lr=args.lr)
    replay = Replay(args.buffer)
    episode0 = steps = 0
    if args.resume:
        ck = torch.load(args.resume,map_location='cpu',weights_only=True)
        if 'episode' not in ck:
            raise SystemExit('Use run_research.bat to resume an automatic research checkpoint.')
        net.load_state_dict(ck['online']); target.load_state_dict(ck['target'])
        optimizer.load_state_dict(ck['optimizer'])
        episode0,steps = ck['episode'],ck['steps']
        for group in optimizer.param_groups:
            group['lr'] = args.lr
        print(f'Resuming episode={episode0}, steps={steps}; replay starts empty.',flush=True)
    path = Path(args.model)
    log = Path(args.log) if args.log else ROOT/'outputs'/f'{path.stem}_train.csv'
    log.parent.mkdir(parents=True,exist_ok=True)
    if not args.resume and (path.exists() or log.exists()):
        raise SystemExit('Model or log already exists. Use --resume or choose new --model and --log.')
    fields = ['episode','global_steps','epsilon','reward','won','opened','actions','loss']
    recent = deque(maxlen=100)
    last_complete = episode0
    print(f'Train: {SIZE}x{SIZE}, {MINES} mines, CPU, {args.episodes} additional episodes',flush=True)
    with log.open('a' if args.resume else 'w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        if f.tell()==0: writer.writeheader()
        try:
            for ep in range(episode0+1,episode0+args.episodes+1):
                # Independent deterministic board/episode seeds. Test uses different seeds.
                s = env.reset(seed=np.random.SeedSequence([args.seed,ep]))
                rng = np.random.default_rng(np.random.SeedSequence([args.seed,ep,1]))
                done=False; total=0.; losses=[]
                while not done:
                    eps = max(args.eps_end,1-(1-args.eps_end)*steps/args.decay_steps)
                    # Refill the replay when resuming rather than training on a tiny buffer.
                    a = choose_action(s,rng,net,eps if replay.size>=args.warmup else 1.0)
                    ns,r,done,info=env.step(a)
                    replay.add(s,a,r,ns,done)
                    s=ns; total+=r; steps+=1
                    if replay.size>=max(args.batch,args.warmup) and steps%args.train_every==0:
                        losses.append(optimize(net,target,optimizer,replay,args.batch,rng))
                    if steps%args.target_every==0:
                        target.load_state_dict(net.state_dict())
                last_complete=ep
                writer.writerow(dict(episode=ep,global_steps=steps,epsilon=f'{eps:.5f}',reward=total,
                    won=int(info['won']),opened=info['opened'],actions=info['steps'],
                    loss=f'{np.mean(losses):.6f}' if losses else ''))
                f.flush()
                recent.append((info['won'],info['opened'],total))
                if ep%100==0 or ep==episode0+args.episodes:
                    m=np.mean(recent,axis=0)
                    print(f'ep={ep} steps={steps} eps={eps:.3f} win={m[0]:.1%} opened={m[1]:.1f}/71 reward={m[2]:.1f}',flush=True)
                if ep%args.save_every==0:
                    save_checkpoint(path,net,target,optimizer,ep,steps)
        except KeyboardInterrupt:
            print('Interrupted: saving current weights (last completed episode counter).',flush=True)
    save_checkpoint(path,net,target,optimizer,last_complete,steps)
    print(f'Model: {path}\nLog: {log}',flush=True)


def evaluate(args):
    net=load_model(args.model) if args.policy=='dqn' else None
    height, width, mines = STAGES[args.stage]
    env=MinesweeperEnv(height=height, width=width, mines=mines); rows=[]
    for i in range(args.episodes):
        seed=args.seed+i
        s=env.reset(seed=seed)
        rng=np.random.default_rng(np.random.SeedSequence([seed,123]))
        done=False; total=0.; first=None; first_opened=0
        while not done:
            a=args.first_click if first is None and args.first_click is not None else choose_action(s,rng,net,mine_count=mines)
            if first is None: first=a
            s,r,done,info=env.step(a); total+=r
            if info['steps'] == 1:
                first_opened = info['opened']
        rows.append(dict(seed=seed,first_click=first,won=int(info['won']),opened=info['opened'],
                         actions=info['steps'],reward=total,first_opened=first_opened,
                         extra_opened=info['opened']-first_opened,opened_ratio=info['opened']/env.safe_cells))
    out=Path(args.output) if args.output else ROOT/'outputs'/f'eval_{args.policy}.csv'
    if args.storage_root:
        from research_files import Files
        root = Path(args.storage_root).resolve()
        if ROOT not in root.parents:
            raise ValueError('Evaluation storage must be inside this workspace.')
        root.mkdir(parents=True, exist_ok=True)
        Files(root, {'max_storage_bytes': 5_000_000_000, 'min_free_bytes': 10_000_000_000}).csv(
            out.resolve().relative_to(root), rows)
    else:
        out.parent.mkdir(parents=True,exist_ok=True)
        with out.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    wins=sum(r['won'] for r in rows)
    print(f'{args.policy}: wins={wins}/{len(rows)} ({wins/len(rows):.2%}), '
           f'opened={np.mean([r["opened"] for r in rows]):.2f}/{env.safe_cells}, '
          f'actions={np.mean([r["actions"] for r in rows]):.2f}\nCSV: {out}')


def positive(x):
    n=int(x)
    if n<1: raise argparse.ArgumentTypeError('Must be positive')
    return n


def main():
    p=argparse.ArgumentParser(); p.add_argument('--threads',type=positive,default=2)
    sub=p.add_subparsers(dest='cmd',required=True)
    t=sub.add_parser('train')
    for flag,default in [('episodes',3000),('buffer',50000),('batch',64),('warmup',2000),('decay-steps',30000),('train-every',4),('target-every',1000),('save-every',500)]:
        t.add_argument('--'+flag,type=positive,default=default)
    t.add_argument('--seed',type=int,default=42); t.add_argument('--lr',type=float,default=.0003)
    t.add_argument('--eps-end',type=float,default=.05); t.add_argument('--model',default=str(DEFAULT)); t.add_argument('--resume'); t.add_argument('--log')
    e=sub.add_parser('evaluate'); e.add_argument('--policy',choices=['random','dqn'],default='dqn'); e.add_argument('--model',default=str(DEFAULT)); e.add_argument('--episodes',type=positive,default=500); e.add_argument('--seed',type=int,default=1000000); e.add_argument('--output'); e.add_argument('--first-click',type=int)
    v=sub.add_parser('play'); v.add_argument('--policy',choices=['human','random','dqn','solver'],default='human'); v.add_argument('--model',default=str(DEFAULT)); v.add_argument('--seed',type=int,default=1000000); v.add_argument('--delay',type=positive,default=250)
    for command in (e, v):
        command.add_argument('--stage', type=int, choices=STAGES, default=1)
        command.add_argument('--center-first', action='store_true')
        command.add_argument('--managed-preview', action='store_true')
    e.add_argument('--storage-root')
    a=p.parse_args()
    if a.threads > 2: p.error('Use at most two CPU threads.')
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    if a.seed<0: p.error('seed must be non-negative')
    if a.cmd != 'train':
        height, width, _ = STAGES[a.stage]
        if a.center_first:
            a.first_click = (height // 2) * width + width // 2
        first = getattr(a, 'first_click', None)
        if first is not None and not 0 <= first < height * width:
            p.error('First click is outside the selected board.')
    if a.cmd=='train':
        if a.buffer<max(a.batch,a.warmup) or not 0<=a.eps_end<=1 or a.lr<=0: p.error('invalid training hyperparameters')
        with training_lock():
            train(a)
    else:
        from contextlib import nullcontext
        with preview_lock() if a.managed_preview else nullcontext():
            if a.cmd == 'evaluate':
                evaluate(a)
            else:
                from gui import play
                play(a)

if __name__=='__main__': main()
