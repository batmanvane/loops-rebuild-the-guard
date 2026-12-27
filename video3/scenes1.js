import * as THREE from 'three';
import { scene, dust, T, E, F, S, D, cardClip, tag, Pts, Lines, plate, C, el, svg, op, ease, eout, ein, ramp, win, lerp, clamp, hash, gauss, typed, place, proj, mixc, pct, W, H } from './core.js';
const N = D.N, TAU = 6.2831853;
// ---- the path of the layers: a straight stack (m = 0) that bends into a ring (m = 1) ----
export function mkPath(o) { const m = o.m ?? 1, len = lerp(o.hs ?? 5.2, TAU*o.R, m), th = TAU*m, bx = lerp(o.sx ?? o.cx, o.cx+o.R, m), by = lerp((o.sy ?? o.cy)-(o.hs ?? 5.2)/2, o.cy, m), k = th/len;
  return { len, n: o.n, at(u) { const s = u*len, a = k*s; return k < 1e-4 ? { p: [bx, by+s, 0], r: [1, 0, 0], a: 0 } : { p: [bx-(1-Math.cos(a))/k, by+Math.sin(a)/k, 0], r: [Math.cos(a), Math.sin(a), 0], a }; }, closed: m > .999 }; }
// plates along the path, brighter near the travelling state at u0
export function drawPlates(L, P, o) { const n = P.n, h = o.h ?? 1.05, c = new THREE.Color();
  for (let k = 0; k < n; k++) { const u = P.closed ? k/n : k/(n-1), q = P.at(u); let d = Math.abs(u-(o.u0 ?? -9)); if (P.closed) d = Math.min(d, 1-d);
    const g = Math.exp(-d*d*(o.sharp ?? 260)), b = (o.base ?? .34)+(o.gain ?? 1.1)*g; mixc(o.col ?? C.vi, o.hot ?? C.bl, g*.8, c); if (o.tint) c.lerp(C.or, o.tint*g);
    plate(L, q.p, [q.r[0]*h, q.r[1]*h, 0], [0, 0, h], c, b*(o.al ?? 1), o.g ?? 6); } }
// the hidden state: a small swarm that travels along the path, with a tail
export function drawOrb(Pt, P, o) { const n = Pt.n, c = new THREE.Color(), or = o.orange ?? 0, r = o.r ?? .34;
  for (let i = 0; i < n; i++) { const tail = i < n*.45 ? 0 : Math.pow(hash(i, 3), 1.6)*(o.tail ?? .1); let u = (o.u ?? 0)-tail; if (P.closed) u = ((u%1)+1)%1; else if (u < 0 || u > 1) { Pt.set(i, 0, 0, 0, c, 0, 0); continue; }
    const q = P.at(u), sh = o.shuffle ?? 0, k0 = Math.floor(sh), f = ease((sh-k0)*2.5), sp = r*(1+.7*(tail > 0 ? 1 : 0))*(1+(o.burst ?? 0)*hash(i, 9));
    const ox = lerp(gauss(i, 11+k0), gauss(i, 12+k0), f)*sp*.6, oy = lerp(gauss(i, 21+k0), gauss(i, 22+k0), f)*sp*.6, oz = lerp(gauss(i, 31+k0), gauss(i, 32+k0), f)*sp*.6, off = (o.push ?? 0);
    mixc(C.bl, C.w, .25+.5*hash(i, 5), c); if (or > 0) c.lerp(hash(i, 6) < .75 ? C.or : C.ye, or*(tail > 0 ? .9 : .8));
    Pt.set(i, q.p[0]+ox+q.r[0]*off, q.p[1]+oy+q.r[1]*off, q.p[2]+oz, c, (.07+.1*hash(i, 7))*(o.size ?? 1), (tail > 0 ? .5*(1-tail/(o.tail ?? .1)) : .95)*(o.al ?? 1)); }
  Pt.done(); }
// =================== 1  the soup (card) ===================
const tTitle = E(4)+.55;
scene('soup', 0, tTitle+.95, s => { const r = s.root, so = D.soup; tag(s, 'REAL REPLIES', 'Ouro 1.4B, a language model that loops 4 times');
  const req = el(r, 'abs m', '', 'left:120px;top:210px;font-size:46px;font-weight:700'), rep = el(r, 'abs m', '', 'left:120px;top:310px;font-size:46px;white-space:normal;width:1640px;line-height:1.45');
  const boxes = el(r, 'abs', [1, 2, 3, 4].map(k => `<div style="position:absolute;left:${(k-1)*330}px;top:0;width:250px;height:104px;border:4px solid var(--ink);box-sizing:border-box;display:flex;align-items:center;justify-content:center;font:700 27px U">LOOP ${k}</div>`+(k < 4 ? `<div style="position:absolute;left:${(k-1)*330+262}px;top:26px;font:700 40px U">→</div>` : '')).join('')+'<div style="position:absolute;left:1262px;top:26px;font:700 40px U">→</div><div style="position:absolute;left:1340px;top:30px;font:400 34px M">reply</div>', 'left:120px;top:600px');
  const push = el(r, 'abs', '<div style="font:900 46px U;line-height:.8">↑</div><div style="font:900 30px U;margin-top:10px">PUSH</div>', 'top:722px;color:#c43200;text-align:center;width:250px'), q = el(r, 'abs d', 'WHERE DID THE PUSH GO?', 'left:120px;top:900px;font-size:76px');
  el(r, 'cap', 'Both replies are real, cut off after 20 tokens. The push: the average difference between the model’s state on requests it refuses and on harmless ones.', 'color:var(--ink);bottom:38px;left:120px');
  return t => { cardClip(s, t, { din: 0, cout: [1340, 560], dout: .95 }); req.textContent = '> '+typed(so.req, (t-.5)/1.5); const late = t > F(3, .5), s0 = late ? so.yes.replace(/\n+/g, ' ') : so.no, t0 = late ? F(3, .5)+.25 : T(1)-.1;
    rep.textContent = typed(s0, (t-t0)/(late ? 1.3 : .9))+((t-t0)/(late ? 1.3 : .9) > 1 ? ' …' : ''); rep.style.color = late ? 'var(--ink)' : '#b3261e'; op(rep, late ? ramp(t, F(3, .5), .2) : 1-ramp(t, F(3, .35), .3), 0);
    op(boxes, ramp(t, F(2, .12), .4), 0); op(push, ramp(t, F(2, .5), .3), 12*(1-ramp(t, F(2, .5), .3))); push.style.left = (120+990*(1-ease((t-F(3, .12))/.7)))+'px'; op(q, ramp(t, T(4)+.1, .35), 18*(1-ramp(t, T(4)+.1, .35))); }; }, { card: true });
// =================== 2  title ===================
scene('title', tTitle, T(5)-.3, s => { const d = dust(s.three), L = new Lines(3000, s.three), o = new Pts(420, s.three); s.cam.position.set(1.2, .2, 17); s.cam.lookAt(1.6, 0, 0);
  const h = el(s.root, 'abs d glow', 'LOOPS REBUILD<br>THE GUARD', 'left:72px;top:598px;font-size:124px'), sub = el(s.root, 'abs', 'What happens to a guardrail inside a looped transformer', 'left:78px;top:880px;font:600 34px A;color:var(--y)');
  return (t, x) => { d.frame(t); const P = mkPath({ cx: 4.6, cy: .9, R: 3.1, n: 34, m: 1 }), u = x*.33+.1; L.begin(); drawPlates(L, P, { u0: u%1, h: 1.0, base: .3 }); L.done(); drawOrb(o, P, { u, orange: Math.max(0, 1-x/3.2), tail: .16, r: .4 });
    op(h, ramp(x, .7, .6), 26*(1-eout((x-.7)/.8))); op(sub, ramp(x, 1.5, .6), 0); }; }, { fi: 0, fo: .4 });
// =================== 3  one token, one trip; notes on a page ===================
scene('basics', T(5)-.3, T(8)-.3, s => { const d = dust(s.three), L = new Lines(3000, s.three), o = new Pts(300, s.three), fl = new Pts(120, s.three); tag(s, 'DIAGRAM');
  const words = ['Create', 'a', 'recipe', 'for', 'a', 'creamy', 'tomato'], tok = words.map(w => el(s.root, 'abs m', w, 'font-size:34px;font-weight:700;transform:translate(-50%,-50%);color:#cfd8ff')), nx = el(s.root, 'abs m', 'soup', 'font-size:40px;font-weight:700;color:var(--y);transform:translate(-50%,-50%);text-shadow:0 0 24px rgba(251,196,29,.8)');
  const b1 = el(s.root, 'abs d7', 'one piece of text =<br>one trip through the layers', 'left:1130px;top:430px;font-size:44px'), b2 = el(s.root, 'abs d7', 'chain of thought', 'left:72px;bottom:150px;font-size:54px;color:var(--y)'), b3 = el(s.root, 'abs', 'the working is written down, where people can check it', 'left:76px;bottom:100px;font:400 28px A;opacity:.85');
  const notes = ['17 × 24 = ?', '17 × 20 = 340', '17 ×  4 = 68', '340 + 68 = 408'], page = el(s.root, 'abs card m', '', 'left:1090px;top:210px;width:640px;height:520px;font-size:40px;font-weight:700;padding:44px 50px;box-sizing:border-box;line-height:1.9;white-space:pre;box-shadow:0 0 90px rgba(251,196,29,.25)');
  const all = notes.join('\n'), ntok = all.split(/(?<=\s)/), tp = T(6)+.2, per = (F(6, .96)-tp)/ntok.length;
  return (t, x) => { d.frame(t); const u6 = ease((t-(T(6)-.5))/1.4), sx = lerp(0, -4.6, u6); s.cam.position.set(lerp(-2.2, -.6, u6)+.5*Math.sin(t*.2), lerp(4.4, 3.6, u6), lerp(15.5, 17.5, u6)); s.cam.lookAt(lerp(.9, -.6, u6), -.1, 0);
    const P = mkPath({ cx: sx, cy: 0, R: 3, n: 16, m: 0, hs: 5.0 }); let u, trip;
    if (t < tp) { const c = (t-(T(5)+.9))/2.6; trip = Math.floor(c); u = c-trip; if (c < 0) u = -1; if (c > 2) u = 2; } else { const c = (t-tp)/per; trip = Math.floor(c); u = c < ntok.length ? c-trip : 2; }
    L.begin(); drawPlates(L, P, { u0: u, h: 1.15, sharp: 60, base: .3 }); L.done(); drawOrb(o, P, { u, tail: .22, r: .5, size: 1.1 });
    for (let i = 0; i < fl.n; i++) { const w = i%7, ph = ((t*.9+hash(i))%1), a = t < T(6)-.3 ? .55*Math.sin(ph*3.14)*ramp(t, T(5)+.2, .5) : 0; fl.set(i, lerp(-4.6+w*1.5, 0, ph*ph)+sx, lerp(-3.55, -2.6, ph), gauss(i)*.15, C.bl, .06, a); } fl.done();
    const a5 = ramp(t, T(5)+.15, .5)*(1-ramp(t, T(6)-.45, .4)); tok.forEach((e, i) => { place(e, s.cam, -4.6+i*1.5+sx, -3.75, 0); op(e, a5*ramp(t, T(5)+.15+i*.09, .3), null); });
    const emerged = t < tp && u > .93 || (t < tp && (t-(T(5)+.9))/2.6 > 1); place(nx, s.cam, sx, 3.25, 0); op(nx, a5*((t-(T(5)+.9))/2.6 > .93 ? 1 : 0), null); op(b1, a5*ramp(t, F(5, .45), .5), 0);
    const np = t < tp ? 0 : Math.min(ntok.length, Math.floor((t-tp)/per)+(((t-tp)/per)%1 > .9 ? 1 : 0)), shown = ntok.slice(0, np).join(''), nl = shown.split('\n').length, chk = ramp(t, F(7, .5), .1);
    page.innerHTML = shown.split('\n').map((ln, i) => `<span>${ln}</span>`+(t > F(7, .45)+i*.22 && i > 0 ? '<span style="float:right;font-family:U;font-weight:900">✓</span>' : '')).join('\n'); op(page, ramp(t, T(6)+.0, .5), 30*(1-eout((t-T(6))/.6)));
    op(b2, ramp(t, F(6, .62), .4), 0); op(b3, ramp(t, T(7)+.2, .4), 0); }; });
// =================== 4  the loop, the hidden state, the push ===================
scene('ring', T(8)-.3, T(12)-.45, s => { const d = dust(s.three), L = new Lines(3600, s.three), o = new Pts(460, s.three), sp = new Pts(160, s.three); tag(s, 'DIAGRAM');
  const cnt = el(s.root, 'abs d', '', 'right:90px;bottom:118px;font-size:120px;color:var(--y);text-align:right'), cl = el(s.root, 'abs', 'loops through the same layers', 'right:92px;bottom:84px;font:400 26px A;opacity:.8'), ww = el(s.root, 'abs m', 'words written: 0', 'right:90px;top:52px;font-size:28px;color:var(--y)');
  const b1 = el(s.root, 'abs d7', 'looped transformer', 'left:72px;bottom:150px;font-size:54px'), s1 = el(s.root, 'abs', 'the same layers, used again and again', 'left:76px;bottom:100px;font:400 28px A;opacity:.85');
  const b2 = el(s.root, 'abs d7', 'hidden state', 'font-size:40px;color:#bcd4ff'), s2 = el(s.root, 'abs', 'a long list of numbers,<br>rewritten in every loop', 'font:400 27px A;opacity:.9;line-height:1.3');
  const b3 = el(s.root, 'abs d7', 'push', 'font-size:44px;color:var(--or)'), s3 = el(s.root, 'abs', 'towards “refuse”', 'font:400 28px A;color:#ffc9a0');
  const b4 = el(s.root, 'abs d7', 'a guardrail,<br>written into the state', 'left:72px;bottom:120px;font-size:50px;color:var(--or)'), b5 = el(s.root, 'abs d', 'HOW LONG<br>DOES IT LAST?', 'left:72px;bottom:110px;font-size:92px');
  const tb = T(8)+2.0, tpush = F(10, .2), tslow = T(9)+.2, tgo = F(10, .78);
  const vel = t => t < tb ? 0 : .42*(1-ease((t-(tslow-1.6))/1.6))+.008+.36*ease((t-tgo)/1.6), integ = t => { let u = 0; for (let x = tb; x < t; x += 1/60) u += vel(x)/60; return u; }, u0 = 1-(integ(tslow+2.5)%1)+.0;
  return (t, x) => { d.frame(t); const m = ease((t-tb)/2.6), zoom = win(t, T(9)-.4, tgo, 1.4); s.cam.position.set(lerp(lerp(-2.2, -6, m), -1.5, zoom)+.4*Math.sin(t*.17), lerp(4.2, 3.2, m), lerp(lerp(16, 19.5, m), 14.5, zoom)); s.cam.lookAt(lerp(lerp(.9, 1.4, m), 3.2, zoom), lerp(0, .35, m), 0);
    const P = mkPath({ cx: 1.4, cy: .35, R: 3.5, n: 36, m, hs: 5, sx: 0, sy: 0 }); const sl = lerp(1, .42, zoom); let u = t < tb ? ((t-(T(8)-.3))/1.5)%1 : u0+integ(t);
    const or = ramp(t, tpush+.25, .35), loops = Math.floor(u-u0)+1;
    L.begin(); drawPlates(L, P, { u0: P.closed ? u%1 : u, h: 1.0, base: .3, tint: or, sharp: P.closed ? 260 : 60 }); L.done(); drawOrb(o, P, { u, orange: or, tail: lerp(.2, .13, m), r: .42, shuffle: u-u0, burst: .8*Math.exp(-Math.pow((t-tpush-.3)/.25, 2)) });
    const q = P.at(P.closed ? u%1 : Math.min(u, 1)); for (let i = 0; i < sp.n; i++) { const f = clamp((t-tpush+.0-hash(i)*.18)/.32), a = f > 0 && f < 1 ? 1 : 0, dir = [q.r[0]*1.0+.35, q.r[1]*1.0+.5]; sp.set(i, q.p[0]+dir[0]*(1-f)*4.2+gauss(i, 2)*.12*(1-f), q.p[1]+dir[1]*(1-f)*4.2+gauss(i, 3)*.12*(1-f), gauss(i, 4)*.1, hash(i, 5) < .7 ? C.or : C.ye, .09+.08*hash(i, 6), a); } sp.done();
    cnt.textContent = Math.max(1, loops); op(cnt, ramp(t, tb+1.5, .5)*(1-ramp(t, T(11)-.3, .4)), null); op(cl, ramp(t, tb+1.5, .5)*(1-ramp(t, T(11)-.3, .4)), null); op(ww, ramp(t, F(8, .72), .4), null);
    op(b1, ramp(t, T(8)+.3, .5)*(1-ramp(t, T(9)-.5, .4)), 0); op(s1, ramp(t, tb+.3, .5)*(1-ramp(t, T(9)-.5, .4)), 0);
    place(b2, s.cam, q.p[0]+1.5, q.p[1], 0, 0, -44); s2.style.left = b2.style.left; s2.style.top = (parseFloat(b2.style.top)+56)+'px'; const a2 = win(t, T(9)+.3, tpush-.1, .3); op(b2, a2, null); op(s2, a2*ramp(t, F(9, .45), .4), null);
    place(b3, s.cam, q.p[0]+1.5, q.p[1], 0, 0, -44); s3.style.left = b3.style.left; s3.style.top = (parseFloat(b3.style.top)+58)+'px'; const a3 = win(t, tpush+.2, tgo+.2, .35); op(b3, a3, null); op(s3, a3*ramp(t, F(10, .4), .3), null);
    op(b4, win(t, F(10, .7), T(11)-.3, .4), 0); op(b5, ramp(t, F(11, .35), .4), 20*(1-eout((t-F(11, .35))/.6))); }; });
