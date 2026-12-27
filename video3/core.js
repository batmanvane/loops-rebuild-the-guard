import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { W, H, clamp, ease, hash, Pts, el } from './lib.js';
export * from './lib.js';
const D = await (await fetch('data/film.json')).json(); window.D = D;
const L = D.lines, S = {}; L.forEach((l, i) => (S[l.scene] ||= []).push(i));
export const T = i => L[i].t, E = i => L[i].t+L[i].dur, F = (i, f) => L[i].t+f*L[i].dur;
export const ui = document.getElementById('ui');
const renderer = new THREE.WebGLRenderer({ canvas: document.getElementById('gl'), antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' }); renderer.setSize(W, H, false); renderer.setPixelRatio(1);
const composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(W, H, { type: THREE.HalfFloatType, samples: 4 })); const rp = new RenderPass(new THREE.Scene(), new THREE.PerspectiveCamera()); composer.addPass(rp);
const bloom = new UnrealBloomPass(new THREE.Vector2(W, H), .85, .75, 0.); composer.addPass(bloom);
const fin = new ShaderPass({ uniforms: { tDiffuse: { value: null }, fr: { value: 0 }, fade: { value: 1 } }, vertexShader: 'varying vec2 u;void main(){u=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
  fragmentShader: `uniform sampler2D tDiffuse;uniform float fr;uniform float fade;varying vec2 u;float h(vec2 p){vec3 q=fract(vec3(p.xyx)*.1031+fr*.0713);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
  void main(){vec3 c=texture2D(tDiffuse,u).rgb*fade;vec2 q=u-.5;float v=1.-dot(q,q)*.9;vec3 bg=vec3(.0035,.0035,.014)+vec3(.006,.003,.02)*max(0.,1.-length(q*vec2(1.,1.5))*1.5);c=(bg+c)*v;c+=(h(floor(u*vec2(1920.,1080.)))-.5)*.009;gl_FragColor=vec4(c,1.);}` }); composer.addPass(fin); composer.addPass(new OutputPass());
// ambient dust shared by all dark scenes
export function dust(scene, n = 500, r = 30) { const p = new Pts(n, scene); p.frame = t => { for (let i = 0; i < n; i++) { const a = hash(i, 1)*6.283+t*.01*(hash(i, 2)-.5), rr = r*(.25+hash(i, 3)); p.set(i, Math.cos(a)*rr, (hash(i, 4)-.5)*r*.9+Math.sin(t*.1+i)*.15, -4-Math.abs(Math.sin(a))*rr, new THREE.Color(.45, .5, 1), .045+.05*hash(i, 5), .25+.35*hash(i, 6)); } p.done(); }; return p; }
export const scenes = [];
export function scene(name, a, b, make, o = {}) { const root = el(ui, 'sc'+(o.card ? ' card' : '')); if (o.card) root.style.zIndex = 5; const s = { name, a, b, root, three: new THREE.Scene(), cam: new THREE.PerspectiveCamera(34, W/H, .1, 400), dark: !o.card, bloom: .85, fi: o.fi ?? .5, fo: o.fo ?? .35 }; s.draw = make(s); scenes.push(s); return s; }
export const start = n => T(S[n][0]);
// wobbly circle for the card reveals. cardIn: the card grows from a point. cardOut: a hole burns through it.
export function blob(cx, cy, r, seed = 1, n = 90) { let d = ''; for (let i = 0; i < n; i++) { const a = i/n*6.2831853, rr = r*(1+.12*Math.sin(3*a+seed)+.07*Math.sin(7*a+2.1*seed)+.035*Math.sin(13*a+.7*seed)+.02*Math.sin(23*a+seed)); d += (i ? 'L' : 'M')+(cx+rr*Math.cos(a)).toFixed(1)+' '+(cy+rr*Math.sin(a)).toFixed(1); } return d+'Z'; }
export function cardClip(s, t, { cin = [W/2, H/2], cout = [W/2, H/2], din = .7, dout = .8 } = {}) { const u = (t-s.a)/din, v = (t-(s.b-dout))/dout;
  s.root.style.clipPath = v > 0 ? `path(evenodd, "M0 0H${W}V${H}H0Z ${blob(cout[0], cout[1], 2400*Math.pow(clamp(v), 2.2)+1, 3)}")` : u < 1 ? `path("${blob(cin[0], cin[1], 2400*Math.pow(clamp(u), 2.2)+1, 5)}")` : 'none'; }
export const tag = (s, kind, src = '') => { const h = kind == 'DIAGRAM'; el(s.root, 'tag'+(h ? ' hollow' : ''), `<i></i>${kind}`, `color:${s.dark ? (h ? '#f2f0ff' : 'var(--y)') : 'var(--ink)'}`); if (src) el(s.root, 'src', src); };
export { S, D, L };
window.renderAt = async t => {
  let top = null;
  for (const s of scenes) { const on = t >= s.a && t < s.b; s.root.style.display = on ? 'block' : 'none'; if (!on) continue;
    if (s.dark) { s.fade = (s.fi ? ease((t-s.a)/s.fi) : 1)*(s.fo ? 1-ease((t-(s.b-s.fo))/s.fo) : 1); s.root.style.opacity = s.fade; top = s; } s.draw(t, t-s.a); }
  if (top) { rp.scene = top.three; rp.camera = top.cam; bloom.strength = top.bloom; fin.uniforms.fr.value = 0;   /* a still dither pattern: it hides banding and costs almost nothing to compress */ fin.uniforms.fade.value = top.fade; composer.render(); } else { renderer.setClearColor(0x000000); renderer.clear(); }
  await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
};
await document.fonts.ready; for (const f of ['900 40px U', '700 40px U', '400 20px A', '600 20px A', '400 20px M', '700 20px M']) await document.fonts.load(f);
