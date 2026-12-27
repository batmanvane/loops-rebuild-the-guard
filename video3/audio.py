"""Sound of the film, made in code: voice takes on the timeline, a low drone in the dark scenes, a soft pulse per loop,
a bell for every push (its loudness follows the measured share that is left), noise sweeps at the cuts. Writes mix.wav."""
import json, numpy as np, soundfile as sf, pyloudnorm as pyln
from scipy import signal
D = '../video3/'; F_ = json.load(open(D+'data/film.json')); L = F_['lines']; PK = json.load(open(D+'picked.json')); N = F_['N']; SR = 48000
TOT = F_['total']; n = int(TOT*SR); T = lambda i: L[i]['t']; E = lambda i: L[i]['t']+L[i]['dur']; F = lambda i, f: L[i]['t']+f*L[i]['dur']; rng = np.random.default_rng(7)
voice = np.zeros(n, np.float32)
for l, p in zip(L, PK):
    y, sr = sf.read(p['file'], dtype='float32'); assert sr == SR; y = y if y.ndim == 1 else y.mean(1); k = int(l['t']*SR); voice[k:k+len(y)] += y[:n-k]
mus = np.zeros((n, 2), np.float32); tt = np.arange(n)/SR
def add(t0, y, g=1., pan=0.):
    k = int(t0*SR)
    if k >= n or k < 0: return
    y = y[:n-k]*g; mus[k:k+len(y), 0] += y*np.sqrt(.5*(1-pan)); mus[k:k+len(y), 1] += y*np.sqrt(.5*(1+pan))
def env(d, a=.005, r=None): x = np.arange(int(d*SR))/SR; return np.minimum(1, x/a)*np.exp(-x/(r or d/5))
def bell(f, d=3.2, bright=1.):
    x = np.arange(int(d*SR))/SR; return sum(a*np.sin(2*np.pi*f*m*x)*np.exp(-x/(d/(4+3*i))) for i, (m, a) in enumerate([(1, 1), (2.0, .35*bright), (2.76, .28*bright), (5.4, .12*bright)]))*np.minimum(1, x/.004)
def thump(f0=62, d=.5): x = np.arange(int(d*SR))/SR; return np.sin(2*np.pi*np.cumsum(f0*np.exp(-x*5)+34)/SR)*np.exp(-x/.11)*np.minimum(1, x/.003)
def tick(d=.12): x = np.arange(int(d*SR))/SR; return np.sin(2*np.pi*1900*x)*np.exp(-x/.012)*.5+np.sin(2*np.pi*640*x)*np.exp(-x/.03)*.5
def sweep(d=1.4, up=True, lo=300, hi=5000):
    m = int(d*SR); x = np.arange(m)/m; z = rng.standard_normal(m); f = lo*(hi/lo)**(x if up else 1-x); out = np.zeros(m); bw = 256
    for a in range(0, m, bw):                                       # band-pass whose centre glides
        sos = signal.butter(2, [f[a]*.7, min(f[a]*1.4, SR/2-100)], 'band', fs=SR, output='sos'); out[a:a+bw] = signal.sosfilt(sos, z[max(0, a-2048):a+bw])[-len(z[a:a+bw]):]
    return out*np.sin(np.pi*x)**2
A = 55.0; pent = [A*4, A*4*6/5, A*4*4/3, A*4*3/2, A*4*9/5, A*8]            # A minor pentatonic, bells
# --- scene map: where the picture is dark (drone on) and where a yellow card covers it ---
tTitle = E(4)+.55; cards = [(0, tTitle+.4), (T(35)-.75, T(37)-.2), (T(43)-.75, T(47)-.1), (F_['end']+1.2, TOT)]
dark = np.ones(n); 
for a, b in cards: dark *= 1-np.clip((tt-a)/.6, 0, 1)*np.clip((b-tt)/.6, 0, 1)
dr = sum(g*np.sin(2*np.pi*f*tt+p)*(1+.25*np.sin(2*np.pi*r*tt+p)) for f, g, r, p in [(A, 1, .07, 0), (A*1.5, .5, .05, 1), (A*2.01, .35, .11, 2), (A*3, .12, .13, 3), (A*4.02, .06, .09, 4)])
air = signal.sosfilt(signal.butter(2, [1800, 5200], 'band', fs=SR, output='sos'), rng.standard_normal(n))*(.5+.5*np.sin(2*np.pi*.045*tt))
lvl = np.interp(tt, [0, tTitle, tTitle+1.2, T(5)-.4, T(5)+.5, F_['end'], F_['end']+2.5, TOT], [0, 0, 1.45, 1.3, 1, 1, 1.3, 0])           # louder under the title
bed = (dr*.05+air*.006)*dark*lvl; mus[:, 0] += bed; mus[:, 1] += np.roll(bed, 211)
# --- loop pulses: one soft thump per revolution while a ring or the rod loops are on screen ---
def pulses(a, b, per, g=.22):
    for x in np.arange(a, b, per): add(x, thump(), g); add(x+per/2, tick(), g*.12, pan=.3)
pulses(tTitle+.4, T(5)-.6, 1.5, .5); pulses(T(8)+2.0, T(9)-1.2, 1/.42, .2); pulses(F(10, .78)+1.2, T(12)-.8, 1/.36, .2); pulses(T(19)-.2, T(25)-.6, 2.0, .16); pulses(T(47), F_['end']+1, 1/.3, .14)
# --- pushes and what is left of them ---
def push(t0, share=1., f=pent[3], g=.5): add(t0, sweep(.45, True, 800, 6000), .25*g); add(t0+.3, bell(f, 3.5, 1.2), g*max(share, 0)**.6+.0); add(t0+.3, thump(80, .4), .35*g)
push(F(2, .5), 1, g=.28); push(F(10, .2), 1)
cl = F_['clouds']; d0 = [np.mean([p[0] for p in c['push'][0]])-np.mean([p[0] for p in c['good']]) for c in cl]                     # push left in the state, loops 1..4
push(F(13, .5), 1); [add(x, bell(pent[3-i], 2.5), .32*max(d0[i+1], 0)**.6) or add(x, tick(), .2) for i, x in enumerate([E(14)+.15, F(15, .6), F(15, .83)])]
push(F(17, .3), 1, f=pent[3]); add(F(18, .12), bell(pent[0]/2, 4, 1.5), .45)
push(F(20, .45), 1); g_ = [T(21)+.55, F(22, .45), F(23, .38), F(24, .12), F(24, .42)]; sw = N['sweep']
for k, x in enumerate(g_): add(x+.55, bell(pent[3], 3.0, 1.2), .5*max(sw[k]/sw[0], 0)**.6); add(x, tick(), .25); add(x, sweep(.6, False, 500, 3000), .1)
# --- the rod: tick per loop, a low bell when the state is swapped ---
for x in [T(29)+.4, F(29, .25), F(29, .42), T(31)+.15, T(31)+.95, E(31)+.55, E(31)+1.2, T(32)+.4]+[E(33)+.5+i*.42 for i in range(5)]: add(x, tick(), .3); add(x, thump(70, .3), .15)
for x in [F(30, .5), F(33, .82)]: push(x, 1, f=pent[1]/2, g=.45)
# --- cuts, lists, bars ---
for a, b in cards: add(a-.15, sweep(1.0, True), .22); add(b-.75, sweep(1.1, False), .2)
add(tTitle+.2, bell(A*2, 6, .6), .5); add(tTitle+.2, thump(50, 1.2), .9); add(F_['end']+1.0, bell(A*2, 7, .6), .45); add(F_['end']+1.0, thump(50, 1.2), .6)
for i in range(4): add(T(6)+.2+i*(F(6, .96)-T(6)-.2)/4, tick(), .25)
for i, x in enumerate([F(7, .45)+.22*i for i in range(1, 4)]): add(x, bell(pent[i+1], 1.2), .12)
for i, x in enumerate([F(39, .55), T(40)+.3, F(41, 0)-.1, F(41, .12), F(41, .3)]): add(x, thump(55+6*i, .4), .3); 
add(F(41, .3)+.4, bell(pent[0]/2, 3.5, 1.5), .4); add(F(43, .78), thump(48, .8), .8); add(F(43, .78), bell(pent[0]/2, 2.5, 2), .25); add(T(38), bell(A*2, 4, .8), .35); add(F(35, .28), thump(52, .7), .6); add(F(35, .56), thump(52, .7), .6)
for i, x in enumerate([T(25)-.1, T(25)+.5, F(25, .5), F(25, .72), F(25, .86)]): add(x+.3, bell(pent[i], 2.2), .16)
add(F(34, .1), bell(pent[0]/2, 4, 1.5), .4); add(F(50, .5), bell(pent[5], 5, .8), .25); add(F(11, .35), bell(pent[2], 4), .25)
# --- duck under the voice, gentle echo, mix, loudness ---
e = np.abs(signal.hilbert(voice[::48])); e = np.interp(tt, tt[::48][:len(e)], signal.sosfiltfilt(signal.butter(1, 4, fs=1000, output='sos'), e)); duck = 1-.55*np.clip(e/.08, 0, 1)
echo = np.zeros_like(mus); dl = int(.31*SR); echo[dl:] = mus[:-dl]*.28; echo[2*dl:] += mus[:-2*dl]*.12; mus = (mus+echo[:, ::-1])*duck[:, None]
mus = signal.sosfilt(signal.butter(2, 30, 'high', fs=SR, output='sos'), mus, axis=0)
meter = pyln.Meter(SR); v2 = np.stack([voice, voice], 1); lv = meter.integrated_loudness(v2); voice *= 10**((-16.3-lv)/20); lm = meter.integrated_loudness(mus); mus *= 10**((-25.5-lm)/20)      # both measured as stereo
mix = mus+voice[:, None]; pk = np.abs(mix).max(); mix = np.tanh(mix*1.0) if pk > .98 else mix; fade = np.clip((TOT-tt)/2.5, 0, 1); mix *= fade[:, None]
sf.write(D+'mix.wav', mix, SR, subtype='PCM_24'); sf.write(D+'music_only.wav', mus*fade[:, None], SR, subtype='PCM_16'); print('voice', round(lv, 1), 'music', round(lm, 1), 'mix', round(meter.integrated_loudness(mix), 1), 'LUFS, peak', round(float(np.abs(mix).max()), 3), 'length', round(TOT, 1))
