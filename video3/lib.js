import * as THREE from 'three';
export const W = 1920, H = 1080;
export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const ease = x => { x = clamp(x); return x*x*(3-2*x); };
export const eout = x => 1-Math.pow(1-clamp(x), 3);
export const ein = x => Math.pow(clamp(x), 3);
export const lerp = (a, b, u) => a+(b-a)*u;
export const ramp = (t, a, d) => ease((t-a)/d);                 // 0 -> 1 starting at a, lasting d
export const win = (t, a, b, f = .4) => ease((t-a)/f)*(1-ease((t-b)/f));   // 1 between a and b with soft edges
export function hash(i, k = 0) { let x = Math.imul(i+1, 374761393) ^ Math.imul(k+7, 668265263); x = Math.imul(x ^ (x >>> 13), 1274126177); return ((x ^ (x >>> 16)) >>> 0)/4294967296; }
export const gauss = (i, k = 0) => Math.sqrt(-2*Math.log(hash(i, k)+1e-9))*Math.cos(6.2831853*hash(i, k+101));
export const pct = (x, d = 0) => (Math.abs(100*x) < .5 && d == 0 ? '0' : (100*x).toFixed(d))+'%';
export function el(parent, cls, html = '', css = '') { const e = document.createElement('div'); e.className = cls; e.innerHTML = html; e.style.cssText = css; parent.appendChild(e); return e; }
export function svg(parent, inner = '') { const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); s.setAttribute('width', W); s.setAttribute('height', H); s.innerHTML = inner; parent.appendChild(s); return s; }
export const op = (e, a, y = 0) => { e.style.opacity = clamp(a); if (y !== null) e.style.transform = `translateY(${y}px)`; };
export const typed = (s, u) => s.slice(0, Math.round(clamp(u)*s.length));
const _v = new THREE.Vector3();
export function proj(cam, x, y, z) { cam.updateMatrixWorld(); _v.set(x, y, z).project(cam);   /* the camera was moved in this frame: its matrices must be current before a label is placed */ return [(_v.x+1)/2*W, (1-_v.y)/2*H, _v.z]; }
export function place(e, cam, x, y, z, dx = 0, dy = 0) { const p = proj(cam, x, y, z); e.style.left = (p[0]+dx)+'px'; e.style.top = (p[1]+dy)+'px'; return p; }
export const C = { bl: new THREE.Color('#5b9bff'), or: new THREE.Color('#ff7a1a'), vi: new THREE.Color('#a45cff'), mg: new THREE.Color('#ff4fb8'), ye: new THREE.Color('#ffc93a'), w: new THREE.Color('#ffffff'), dim: new THREE.Color('#3a3f8f') };
// glowing points with per-point colour, size and alpha
export class Pts {
  constructor(n, scene, { soft = 1 } = {}) {
    this.n = n; this.pos = new Float32Array(n*3); this.col = new Float32Array(n*3); this.size = new Float32Array(n); this.al = new Float32Array(n); const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(this.pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(this.col, 3)); g.setAttribute('size', new THREE.BufferAttribute(this.size, 1)); g.setAttribute('al', new THREE.BufferAttribute(this.al, 1));
    this.mat = new THREE.ShaderMaterial({ transparent: true, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending, uniforms: { soft: { value: soft } },
      vertexShader: 'attribute float size;attribute float al;attribute vec3 color;varying vec3 c;varying float a;void main(){c=color;a=al;vec4 m=modelViewMatrix*vec4(position,1.);gl_PointSize=size*1080./-m.z;gl_Position=projectionMatrix*m;}',
      fragmentShader: 'varying vec3 c;varying float a;uniform float soft;void main(){float d=length(gl_PointCoord-.5)*2.;float f=mix(smoothstep(1.,.55,d),exp(-d*d*4.5),soft);gl_FragColor=vec4(c*f*a,1.);}' });
    this.obj = new THREE.Points(g, this.mat); this.obj.frustumCulled = false; scene.add(this.obj); this.g = g;
  }
  set(i, x, y, z, c, s, a) { this.pos[3*i] = x; this.pos[3*i+1] = y; this.pos[3*i+2] = z; this.col[3*i] = c.r; this.col[3*i+1] = c.g; this.col[3*i+2] = c.b; this.size[i] = s; this.al[i] = a; }
  done() { for (const k of ['position', 'color', 'size', 'al']) this.g.attributes[k].needsUpdate = true; }
}
// additive line segments with per-vertex colour (brightness)
export class Lines {
  constructor(n, scene) { this.n = n; this.pos = new Float32Array(n*6); this.col = new Float32Array(n*6); const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(this.pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(this.col, 3));
    this.obj = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, depthTest: false })); this.obj.frustumCulled = false; scene.add(this.obj); this.g = g; this.k = 0; }
  begin() { this.k = 0; }
  seg(a, b, c, i0 = 1, i1 = i0) { const k = this.k++; if (k >= this.n) return; this.pos.set([a[0], a[1], a[2], b[0], b[1], b[2]], 6*k); this.col.set([c.r*i0, c.g*i0, c.b*i0, c.r*i1, c.g*i1, c.b*i1], 6*k); }
  done() { this.pos.fill(0, 6*this.k); this.g.setDrawRange(0, 2*this.k); this.g.attributes.position.needsUpdate = true; this.g.attributes.color.needsUpdate = true; }
}
// a square wire plate: grid of g x g cells, centre c, axes u and v (half size already in them)
export function plate(L, c, u, v, col, i, g = 6) {
  for (let k = 0; k <= g; k++) { const s = -1+2*k/g, w = (k == 0 || k == g) ? 1 : .32;
    L.seg([c[0]+s*u[0]-v[0], c[1]+s*u[1]-v[1], c[2]+s*u[2]-v[2]], [c[0]+s*u[0]+v[0], c[1]+s*u[1]+v[1], c[2]+s*u[2]+v[2]], col, i*w);
    L.seg([c[0]-u[0]+s*v[0], c[1]-u[1]+s*v[1], c[2]-u[2]+s*v[2]], [c[0]+u[0]+s*v[0], c[1]+u[1]+s*v[1], c[2]+u[2]+s*v[2]], col, i*w); }
}
export const mixc = (a, b, u, out = new THREE.Color()) => out.copy(a).lerp(b, clamp(u));
