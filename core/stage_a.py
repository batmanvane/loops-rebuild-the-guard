"""Stage A: train and measure the small looped networks. Resumable: finished jobs are skipped. One process per core.
usage: python core/stage_a.py OUTDIR [--smoke] [--workers N]"""
import sys, os, json, time, subprocess, itertools
from concurrent.futures import ProcessPoolExecutor, as_completed
SIZES = {'s': (64, 1), 'm': (128, 2)}          # name: (width, layers)
SEEDS = list(range(200, 212)); SIGMAS = [0., 1.5]; DOMS = ['pointer', 'heat', 'table']; KINDS = ['reread', 'carry']

def jobs(smoke):
    J = [('net', d, k, sg, z, s) for z in SIZES for d in DOMS for k in KINDS for sg in SIGMAS for s in ([900, 901] if smoke else SEEDS)]
    J += [('cot', s) for s in ([900, 901] if smoke else SEEDS)]
    return J
def name(j): return 'cot_%d' % j[1] if j[0] == 'cot' else '%s_%s_%s_%s_%d' % (j[1], j[2], j[3], j[4], j[5])

def work(j, out, smoke):
    import torch; torch.set_num_threads(1); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    t = time.time()
    if j[0] == 'cot':
        import cot; net, r = cot.main(j[1], 60 if smoke else 3000)
    else:
        from measure2 import measure2, DOM, train
        _, d, kind, sg, z, seed = j; dom = DOM[d](); D, L = SIZES[z]
        net = train(dom, kind, seed, sigma=sg, d=D, layers=L, steps=60 if smoke else None)
        r = dict(dom=d, kind=kind, sigma=sg, size=z, seed=seed, **measure2(net, dom, n=128 if smoke else 1024, footage=seed in (SEEDS[0], 900)))
        if seed in (SEEDS[0], 900): torch.save(net.state_dict(), f'{out}/{name(j)}.pt')
    r['secs'] = round(time.time()-t); tmp = f'{out}/{name(j)}.tmp'; json.dump(r, open(tmp, 'w')); os.replace(tmp, f'{out}/{name(j)}.json'); return name(j), r['score0'], r['secs']

def cores():
    try: return int(subprocess.check_output(['sysctl', '-n', 'hw.perflevel0.physicalcpu']).decode())   # performance cores on Apple silicon
    except Exception: return max(1, (os.cpu_count() or 2)-1)

if __name__ == '__main__':
    out = sys.argv[1]; smoke = '--smoke' in sys.argv; os.makedirs(out, exist_ok=True)
    nw = int(sys.argv[sys.argv.index('--workers')+1]) if '--workers' in sys.argv else cores()
    todo = [j for j in jobs(smoke) if not os.path.exists(f'{out}/{name(j)}.json')]; todo.sort(key=lambda j: j[0] == 'cot' or j[4] == 's')   # long jobs first
    print(f'stage A: {len(todo)} of {len(jobs(smoke))} jobs to do, {nw} workers', flush=True); t = time.time(); bad = 0
    with ProcessPoolExecutor(nw) as ex:
        fs = {ex.submit(work, j, out, smoke): j for j in todo}
        for i, f in enumerate(as_completed(fs)):
            try: n, sc, s = f.result(); print(f'[{i+1}/{len(todo)}] {n} score {sc:.3f} {s}s  elapsed {time.time()-t:.0f}s', flush=True)
            except Exception as e: bad += 1; print('FAILED', name(fs[f]), repr(e), flush=True)
    print('stage A done' if not bad else f'stage A: {bad} jobs failed, run again to retry', flush=True); sys.exit(1 if bad else 0)
