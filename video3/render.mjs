// render.mjs still t1 t2 ...  -> stills/<t>.png      render.mjs film [from to] -> parts + mp4 (no sound)
import { chromium } from 'playwright'; import http from 'http'; import fs from 'fs'; import path from 'path'; import { spawn } from 'child_process';
const dir = path.dirname(new URL(import.meta.url).pathname), mime = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.woff2': 'font/woff2' };
const srv = http.createServer((q, r) => { const f = path.join(dir, decodeURIComponent(q.url.split('?')[0])); fs.readFile(f, (e, b) => { if (e) { r.writeHead(404); r.end(); } else { r.writeHead(200, { 'content-type': mime[path.extname(f)] || 'application/octet-stream', 'cache-control': 'no-store' }); r.end(b); } }); }).listen(0);
const port = srv.address().port, FPS = 30, mode = process.argv[2];
const browser = await chromium.launch({ args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', '--enable-unsafe-webgpu', '--disable-gpu-vsync', '--disable-frame-rate-limit'] });
async function open() { const p = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 }); p.on('pageerror', e => { console.error('PAGE ERROR', e.message); process.exitCode = 1; }); p.on('console', m => { if (m.type() == 'error') console.error('console:', m.text()); });
  await p.goto(`http://127.0.0.1:${port}/index.html`); await p.waitForFunction('window.ready', null, { timeout: 30000 }); return p; }
async function shot(p, c, t) { await p.evaluate(t => window.renderAt(t), t); return Buffer.from((await c.send('Page.captureScreenshot', { format: 'png', optimizeForSpeed: true })).data, 'base64'); }
if (mode == 'still') { fs.mkdirSync(dir+'/stills', { recursive: true }); const p = await open(), c = await p.context().newCDPSession(p);
  if (process.argv[3] == 'info') console.log(await p.evaluate(() => { const g = document.createElement('canvas').getContext('webgl2'), e = g.getExtension('WEBGL_debug_renderer_info'); return g.getParameter(e.UNMASKED_RENDERER_WEBGL)+' | total '+window.D.total; }));
  else { const t0 = Date.now(); for (const t of process.argv.slice(3)) fs.writeFileSync(`${dir}/stills/${t}.png`, await shot(p, c, +t)); console.log('stills', process.argv.length-3, (Date.now()-t0)+' ms'); } }
else { const total = await (await open()).evaluate(() => window.D.total); const a = +(process.argv[3] ?? 0), b = +(process.argv[4] ?? total), n0 = Math.round(a*FPS), n1 = Math.round(b*FPS), CH = 60, NW = +(process.env.WORKERS ?? 8);
  fs.mkdirSync(dir+'/parts', { recursive: true }); const chunks = []; for (let k = Math.floor(n0/CH); k*CH < n1; k++) chunks.push(k); let next = 0; const t0 = Date.now();
  await Promise.all([...Array(NW)].map(async () => { const p = await open(), c = await p.context().newCDPSession(p);
    while (next < chunks.length) { const k = chunks[next++], ff = spawn('ffmpeg', ['-y', '-v', 'error', '-f', 'image2pipe', '-c:v', 'png', '-r', FPS, '-i', '-', '-c:v', 'libx264', '-crf', '15', '-preset', 'medium', '-pix_fmt', 'yuv420p', '-threads', '2', `${dir}/parts/${String(k).padStart(4, '0')}.mp4`], { stdio: ['pipe', 'inherit', 'inherit'] });
      for (let f = k*CH; f < Math.min((k+1)*CH, Math.round(total*FPS)); f++) { const buf = await shot(p, c, f/FPS); if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once('drain', r)); }
      ff.stdin.end(); await new Promise(r => ff.on('close', r)); } }));
  console.log('rendered', chunks.length, 'chunks in', Math.round((Date.now()-t0)/1000), 's'); }
await browser.close(); srv.close();
