"""Tkinter visualizer (included with standard Windows Python)."""
import tkinter as tk
import numpy as np
from env import MinesweeperEnv, STAGES, HIDDEN, HIT
from model import choose_action, load_model

COLORS = {1:'#1556bd',2:'#18813d',3:'#c72d35',4:'#50349b',5:'#8a2525',6:'#00838a',7:'#222222',8:'#777777'}


def play(args):
    net=load_model(args.model) if args.policy=='dqn' else None
    if args.policy == 'solver':
        from minesweeper_analysis import infer, solver_action
    height, width, mines = STAGES[args.stage]
    root=tk.Tk(); root.title(f'Minesweeper {width}x{height} | {args.policy}'); root.resizable(False,False)
    env=MinesweeperEnv(height=height, width=width, mines=mines)
    seed=args.seed; rng=None; s=None; running=False; timer=None; flags=set()
    status=tk.StringVar(); info=tk.Label(root,textvariable=status,font=('Arial',12),pady=8); info.pack()
    grid=tk.Frame(root,padx=8,pady=8); grid.pack(); buttons=[]
    controls=tk.Frame(root,pady=8); controls.pack()

    def render():
        for i,b in enumerate(buttons):
            r,c=divmod(i,width); n=int(s[r,c]); hidden=n==HIDDEN
            text=''; bg='#dbe5ef'; fg='#222222'; relief='raised'
            if hidden:
                if i in flags: text='F'; fg='#b21b28'
                if env.done and env.mines[r,c]: text='*'; bg='#ffcece'; fg='#a00000'
            elif n==HIT: text='X'; bg='#f25b5b'; relief='sunken'
            else: text=str(n) if n else ''; bg='#f5f5f5'; fg=COLORS.get(n,'#222222'); relief='sunken'
            b.config(text=text,bg=bg,fg=fg,relief=relief,activebackground=bg)
        state='WIN' if env.won else 'MINE HIT' if env.done else 'Playing'
        status.set(f'{state} | Seed {seed} | Open {env.opened}/{env.safe_cells} | Moves {env.steps} | Mines {mines}')

    def cancel():
        nonlocal running,timer
        running=False
        if timer is not None: root.after_cancel(timer); timer=None
        auto.config(text='Auto')

    def action(i):
        nonlocal s
        if env.done or not env.action_mask()[i] or i in flags: return
        s,_,_,_=env.step(i); render()
        if env.done: cancel()

    def ai_step():
        if not env.done:
            first = getattr(args, 'first_click', None) if not env.started else None
            if first is not None:
                selected = first
            elif args.policy == 'solver':
                selected = solver_action(s, infer(s, mines), rng)
            else:
                selected = choose_action(s, rng, net, mine_count=mines)
            action(selected)

    def tick():
        nonlocal timer
        timer=None
        if running and not env.done:
            ai_step()
            if running and not env.done: timer=root.after(args.delay,tick)

    def toggle():
        nonlocal running
        if running: cancel()
        elif not env.done: running=True; auto.config(text='Pause'); tick()

    def reset(increment=False):
        nonlocal s,seed,rng
        cancel()
        if increment: seed+=1
        s=env.reset(seed=seed); rng=np.random.default_rng(np.random.SeedSequence([seed,123])); flags.clear(); render()

    def human_click(i):
        if args.policy=='human': action(i)

    def flag(i):
        if args.policy=='human' and not env.done and env.action_mask()[i]:
            if i in flags: flags.remove(i)
            else: flags.add(i)
            render()

    for i in range(height * width):
        b=tk.Button(grid,width=2 if width > 16 else 3,height=1,
                    font=('Arial',11 if height > 9 else 17,'bold'),command=lambda i=i:human_click(i))
        b.grid(row=i//width,column=i%width,ipadx=1 if width > 16 else 3,ipady=2 if height > 9 else 5)
        b.bind('<Button-3>',lambda event,i=i:flag(i)); buttons.append(b)
    tk.Button(controls,text='Reset same seed',command=reset).pack(side='left',padx=4)
    tk.Button(controls,text='New game',command=lambda:reset(True)).pack(side='left',padx=4)
    step=tk.Button(controls,text='AI step',command=lambda:(cancel(),ai_step())); step.pack(side='left',padx=4)
    auto=tk.Button(controls,text='Auto',command=toggle); auto.pack(side='left',padx=4)
    if args.policy=='human': step.config(state='disabled'); auto.config(state='disabled')
    reset(); root.mainloop()
