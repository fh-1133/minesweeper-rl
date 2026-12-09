import sys
import numpy as np
import torch
from env import MinesweeperEnv, neighbors, SIZE, MINES, HIDDEN
from model import QNet, Replay, choose_action, optimize


def main():
    torch.set_num_threads(2)
    rng=np.random.default_rng(42)
    for seed in range(30):
        env=MinesweeperEnv(seed); a=seed%81
        s,r,done,info=env.step(a); row,col=divmod(a,9)
        assert env.mines.sum()==MINES and s[row,col]==0
        assert all(not env.mines[x,y] for x,y in neighbors(row,col))
        assert not np.any((s>=0)&env.mines)
        assert np.all(env.counts[s==0]==0)
        assert np.array_equal(env.action_mask(),(s.ravel()==HIDDEN)&(not done))
        other=MinesweeperEnv(seed); assert np.array_equal(other.step(a)[0],s)
        # Oracle is used only for testing environment win logic, not training.
        while not done:
            valid=np.flatnonzero((s.ravel()==HIDDEN)&(~env.mines.ravel()))
            s,r,done,info=env.step(int(valid[0]))
        assert env.won and env.opened==71 and not env.action_mask().any()
    env=MinesweeperEnv(1); s=env.reset(seed=1)
    s,r,d,_=env.step(40); assert not d
    a=int(np.flatnonzero(env.mines.ravel())[0]); _,r,d,_=env.step(a)
    assert r==-20 and d and not env.won
    net,target=QNet(),QNet(); target.load_state_dict(net.state_dict()); opt=torch.optim.Adam(net.parameters(),lr=.0003)
    assert net(torch.zeros((2,9,9),dtype=torch.int8)).shape==(2,81)
    replay=Replay(100)
    for seed in range(10):
        s=env.reset(seed=seed); done=False
        while not done:
            a=choose_action(s,rng,net,epsilon=.5); ns,r,done,_=env.step(a); replay.add(s,a,r,ns,done); s=ns
    loss=optimize(net,target,opt,replay,8,rng); assert np.isfinite(loss)
    print(f'Python {sys.version.split()[0]} | NumPy {np.__version__} | PyTorch {torch.__version__}')
    try:
        import tkinter
        print('Tkinter import OK (display not tested).')
    except ImportError:
        print('WARNING: Tkinter missing; training still works.')
    print(f'PASS: 9x9, 10 mines, mask, first-click protection, win/loss, CNN, optimizer | loss={loss:.4f}')

if __name__=='__main__': main()
