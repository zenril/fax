/* fax font space: runs the trained decoder in the browser.
 *
 * A 2D point goes through a small trunk on the CPU, which also gives every
 * glyph's spacing and the first glyph layer. The rest runs as WebGL2 fragment
 * passes over a stack of glyphs at once: two dense layers, then four
 * transposed convolutions, ending in one 96x112 signed-distance cell per
 * glyph. drawText lays cells out as crisp black type on white.
 *
 *   const fs = await FontSpace.load(canvas);
 *   fs.decode([x, y], glyphIds);  // ids index fs.chars; fs.SPACE is the space
 *   fs.drawText([{g, x, y, s}]);  // cell top-left in canvas px, s = px per cell px
 *   fs.readGlyphs(ids)            // -> {id: Float32Array(H*W)} in [-1, 1]
 */
(function () {
  'use strict';

  const CHUNK = 24;         // glyphs per GPU batch
  const RIDGE = 1.0;        // cell px added on flat ridges (see FS_DRAW); compile.js matches

  // ---------- weights
  function halfToFloat(h) {
    const out = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) {
      const x = h[i], s = x & 0x8000 ? -1 : 1, e = (x >> 10) & 31, m = x & 1023;
      out[i] = e === 0 ? s * m * 5.960464477539063e-8 : e === 31 ? (m ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + m / 1024);
    }
    return out;
  }
  function tensors(json, buf) {
    const T = {};
    for (const [k, t] of Object.entries(json.tensors)) {
      const n = t.shape.reduce((a, b) => a * b, 1);
      T[k] = t.dtype === 'int8' ? new Int8Array(buf, t.offset, n) : halfToFloat(new Uint16Array(buf, t.offset, n));
    }
    return T;
  }
  // dequantised dense layer: W[out][inp] row-major
  function dense(T, k) {
    const q = T[k + '.W'], sc = T[k + '.s'], out = sc.length, inp = q.length / out, W = new Float32Array(q.length);
    for (let o = 0; o < out; o++) for (let i = 0; i < inp; i++) W[o * inp + i] = q[o * inp + i] * sc[o];
    return { W, b: T[k + '.b'], out, inp };
  }
  function convT(T, k, cin) {
    const q = T[k + '.W'], sc = T[k + '.s'], cout = sc.length, W = new Float32Array(q.length);
    for (let ci = 0; ci < cin; ci++) for (let co = 0; co < cout; co++) for (let j = 0; j < 16; j++) {
      const n = (ci * cout + co) * 16 + j;
      W[n] = q[n] * sc[co];
    }
    return { W, b: T[k + '.b'], cin, cout };
  }
  const silu = x => x / (1 + Math.exp(-x));
  function mv(L, x, act, add) {
    const y = new Float32Array(L.out), W = L.W, n = L.inp;
    for (let o = 0; o < L.out; o++) {
      let s = L.b ? L.b[o] : 0;
      const r = o * n;
      for (let i = 0; i < n; i++) s += W[r + i] * x[i];
      y[o] = act ? silu(s) : s;
    }
    return y;
  }

  // ---------- shaders
  const VS = `#version 300 es
  in vec2 p; void main(){ gl_Position = vec4(p, 0., 1.); }`;

  const HEAD = `#version 300 es
  precision highp float; precision highp int; precision highp sampler2D;
  out vec4 o;
  uniform sampler2D uW; uniform int uTW;
  vec4 wf(int i){ return texelFetch(uW, ivec2(i % uTW, i / uTW), 0); }
  vec4 act(vec4 x, int a){ return a == 1 ? x / (1. + exp(-x)) : a == 2 ? tanh(x) : x; }
  `;

  // dense layer over a stack of glyphs (one per row). Output texel t holds four
  // outputs; mode 1 writes them in the conv layout (blocks of BW, rows of BH).
  const FS_DENSE = HEAD + `
  uniform sampler2D uIn, uB, uG;
  uniform int uIB, uMode, uBW, uBH, uAct, uUseG, uBTW;
  uniform int uGid[${CHUNK}];
  void main(){
    ivec2 p = ivec2(gl_FragCoord.xy);
    int t, g, y = 0;
    if (uMode == 0) { t = p.x; g = p.y; }
    else { g = p.y / uBH; y = p.y - g * uBH; int cb = p.x / uBW, x = p.x - cb * uBW; t = (cb * uBH + y) * uBW + x; }
    vec4 acc = texelFetch(uB, ivec2(t % uBTW, t / uBTW), 0);
    int base = t * uIB * 4;
    for (int ib = 0; ib < uIB; ib++) {
      vec4 v = texelFetch(uIn, ivec2(ib, g), 0);
      int b = base + ib * 4;
      acc += mat4(wf(b), wf(b + 1), wf(b + 2), wf(b + 3)) * v;
    }
    if (uUseG == 1) acc += texelFetch(uG, ivec2(p.x, uGid[g] * uBH + y), 0);
    o = act(acc, uAct);
  }`;

  // 4x4 stride-2 transposed conv; channel blocks tiled across, glyphs stacked down
  const FS_CONV = HEAD + `
  uniform sampler2D uIn, uB;
  uniform int uWin, uHin, uCIB, uAct;
  void main(){
    ivec2 p = ivec2(gl_FragCoord.xy);
    int Wout = uWin * 2, Hout = uHin * 2;
    int cob = p.x / Wout, ox = p.x - cob * Wout;
    int g = p.y / Hout, oy = p.y - g * Hout, row0 = g * uHin;
    vec4 acc = texelFetch(uB, ivec2(cob, 0), 0);
    int py = (oy + 1) & 1, px = (ox + 1) & 1;
    for (int a = 0; a < 2; a++) {
      int ky = py + 2 * a, iy = (oy + 1 - ky) / 2;
      if (iy < 0 || iy >= uHin) continue;
      for (int b = 0; b < 2; b++) {
        int kx = px + 2 * b, ix = (ox + 1 - kx) / 2;
        if (ix < 0 || ix >= uWin) continue;
        for (int c = 0; c < uCIB; c++) {
          vec4 v = texelFetch(uIn, ivec2(ix + uWin * c, row0 + iy), 0);
          int base = (((cob * uCIB + c) * 16 + ky * 4 + kx) * 4);
          acc += mat4(wf(base), wf(base + 1), wf(base + 2), wf(base + 3)) * v;
        }
      }
    }
    o = act(acc, uAct);
  }`;

  const VS_QUAD = `#version 300 es
  in vec2 p;
  uniform vec2 uRes; uniform vec4 uCell;   // x, y (top-left, px), s (px per cell px)
  uniform vec2 uCS;
  out vec2 vc;
  void main(){
    vc = p * uCS;
    vec2 q = uCell.xy + vc * uCell.z;
    gl_Position = vec4(q.x / uRes.x * 2. - 1., 1. - q.y / uRes.y * 2., 0., 1.);
  }`;

  const FS_DRAW = `#version 300 es
  precision highp float; precision highp int; precision highp sampler2D;
  uniform sampler2D uS;
  uniform vec4 uCell; uniform int uSlot; uniform float uClamp; uniform vec3 uInk;
  uniform vec2 uCS;
  in vec2 vc;
  out vec4 o;
  vec4 bs(float t){        // cubic B-spline weights: smooth, slightly rounding
    float t2 = t*t, t3 = t2*t, u = 1. - t;
    return vec4(u*u*u, 3.*t3 - 6.*t2 + 4., -3.*t3 + 3.*t2 + 3.*t + 1., t3) / 6.;
  }
  float tap(ivec2 q){
    ivec2 cs = ivec2(uCS);
    q = clamp(q, ivec2(0), cs - 1);
    return texelFetch(uS, ivec2(q.x, q.y + uSlot * cs.y), 0).r;
  }
  vec4 dbs(float t){       // their derivatives
    float t2 = t*t;
    return vec4(-(1.-t)*(1.-t), 3.*t2 - 4.*t, -3.*t2 + 2.*t + 1., t2) * 0.5;
  }
  void main(){
    vec2 f = vc - 0.5; vec2 i = floor(f); vec2 t = f - i;
    vec4 wx = bs(t.x), wy = bs(t.y), dx = dbs(t.x), dy = dbs(t.y);
    ivec2 b = ivec2(i) - 1;
    float s = 0., sx = 0., sy = 0.;
    for (int y = 0; y < 4; y++) {
      vec4 r = vec4(tap(b+ivec2(0,y)), tap(b+ivec2(1,y)), tap(b+ivec2(2,y)), tap(b+ivec2(3,y)));
      s += wy[y] * dot(wx, r); sx += wy[y] * dot(dx, r); sy += dy[y] * dot(wx, r);
    }
    // distance in cell px; lift ridges where the field is too flat to be an edge
    // (strokes thinner than the grid) so hairlines stay joined
    float d = s * uClamp, g = length(vec2(sx, sy)) * uClamp;
    d += ${RIDGE.toFixed(2)} * clamp(1. - g, 0., 1.);
    float a = clamp(d * uCell.z + 0.5, 0., 1.);   // signed distance in screen px
    if (a <= 0.) discard;
    o = vec4(uInk * a, a);
  }`;

  function program(gl, vs, fs) {
    const p = gl.createProgram();
    for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const sh = gl.createShader(t);
      gl.shaderSource(sh, s); gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      gl.attachShader(p, sh);
    }
    gl.bindAttribLocation(p, 0, 'p');
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) {
      const name = gl.getActiveUniform(p, i).name;
      u[name.replace(/\[0\]$/, '')] = gl.getUniformLocation(p, name);
    }
    return { p, u };
  }

  class FontSpace {
    static async load(canvas, base = '') {
      const [json, bin] = await Promise.all([
        fetch(base + 'model.json').then(r => { if (!r.ok) throw new Error('model.json ' + r.status); return r.json(); }),
        fetch(base + 'model.bin').then(r => { if (!r.ok) throw new Error('model.bin ' + r.status); return r.arrayBuffer(); }),
      ]);
      return new FontSpace(canvas, json, bin);
    }

    constructor(canvas, M, bin) {
      const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, preserveDrawingBuffer: true, premultipliedAlpha: false });
      if (!gl) throw new Error('WebGL2 is not available');
      if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('float render targets are not available');
      this.gl = gl; this.canvas = canvas; this.M = M;
      const T = tensors(M, bin);
      this.H = M.H; this.W = M.W; this.U = M.U; this.TOP = M.TOP; this.CLAMP = M.CLAMP;
      this.chars = M.chars; this.NS = M.chars.length; this.SPACE = this.NS;
      this.codes = M.codes; this.names = M.names; this.cats = M.cats; this.radius = M.radius;
      this.mmean = M.mmean; this.mstd = M.mstd;

      // CPU part
      this.fourier = M.fourier;
      this.fc1 = dense(T, 'fc1'); this.fc2 = dense(T, 'fc2'); this.fa = dense(T, 'fa');
      this.pe = T['fa.pe']; this.HA = this.fa.out;
      this.met = { W: T['met.W'], b: T['met.b'] };
      // GPU part
      const fb = dense(T, 'fb'), fc3 = dense(T, 'fc3');
      const C0 = M.C0, BH = M.BH, BW = M.BW;
      this.C0 = C0; this.BH = BH; this.BW = BW;
      const conv = [], cins = [C0];
      for (const k of ['c1', 'c2', 'c3', 'c4']) { const c = convT(T, k, cins[cins.length - 1]); conv.push(c); cins.push(c.cout); }

      this.pDense = program(gl, VS, FS_DENSE);
      this.pConv = program(gl, VS, FS_CONV);
      this.pDraw = program(gl, VS_QUAD, FS_DRAW);
      this.vaoTri = gl.createVertexArray(); gl.bindVertexArray(this.vaoTri);
      let vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vb);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      this.vaoQuad = gl.createVertexArray(); gl.bindVertexArray(this.vaoQuad);
      vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vb);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);

      // dense weights
      const IB = this.HA / 4;
      this.dFb = this.denseTex(fb, fb.out / 4, t => [0, 1, 2, 3].map(e => t * 4 + e));
      this.dFc3 = this.denseTex(fc3, C0 / 4 * BH * BW, t => {
        const x = t % BW, y = Math.floor(t / BW) % BH, cb = Math.floor(t / (BW * BH));
        return [0, 1, 2, 3].map(e => ((cb * 4 + e) * BH + y) * BW + x);
      });
      // per-glyph bias maps in the conv layout
      const gq = T['gmap.W'], gs = T['gmap.s'], CIB0 = C0 / 4, gw = BW * CIB0, gd = new Float32Array(gw * BH * this.NS * 4);
      for (let g = 0; g < this.NS; g++) for (let c = 0; c < C0; c++) for (let y = 0; y < BH; y++) for (let x = 0; x < BW; x++) {
        const row = g * C0 + c, v = gq[row * BH * BW + y * BW + x] * gs[row];
        gd[((g * BH + y) * gw + x + BW * (c >> 2)) * 4 + (c & 3)] = v;
      }
      this.gTex = this.texture(gw, BH * this.NS, gl.RGBA16F, gd);
      this.convW = conv.map(c => this.convTex(c));

      // activations (shared by every chunk) and one output per chunk
      this.shapes = [{ C: C0, H: BH, W: BW }];
      for (const c of conv) { const s = this.shapes[this.shapes.length - 1]; this.shapes.push({ C: c.cout, H: s.H * 2, W: s.W * 2 }); }
      this.aTex = this.texture(IB, CHUNK, gl.RGBA32F, null);
      this.aBuf = new Float32Array(IB * CHUNK * 4);
      this.hTex = this.target(IB, CHUNK);
      this.act = this.shapes.slice(0, -1).map(s => this.target(s.W * Math.ceil(s.C / 4), s.H * CHUNK));
      this.out = [];
      this.slot = new Map();                   // glyph id -> {k, i}
      this.metrics = new Float32Array((this.NS + 1) * 2);
      this.gid = new Int32Array(CHUNK);
    }

    texture(w, h, ifmt, data) {
      const gl = this.gl, t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, ifmt, w, h, 0, gl.RGBA, gl.FLOAT, data || null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return t;
    }
    target(w, h) {
      const gl = this.gl, t = this.texture(w, h, gl.RGBA32F, null), fb = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return { t, fb, w, h };
    }
    // weights packed so texel (t*IB + ib)*4 + j holds the 4 outputs of block t for input ib*4+j
    denseTex(L, nT, rows) {
      const IB = L.inp / 4, TW = 2048, n = nT * IB * 4, d = new Float32Array(Math.ceil(n / TW) * TW * 4);
      const BTW = 1024, bias = new Float32Array(Math.ceil(nT / BTW) * BTW * 4);
      for (let t = 0; t < nT; t++) {
        const r = rows(t);
        for (let e = 0; e < 4; e++) bias[t * 4 + e] = L.b[r[e]];
        for (let i = 0; i < L.inp; i++) {
          const texel = t * IB * 4 + i;        // (t*IB + ib)*4 + j with i = ib*4 + j
          for (let e = 0; e < 4; e++) d[texel * 4 + e] = L.W[r[e] * L.inp + i];
        }
      }
      const gl = this.gl;
      return { w: this.texture(TW, Math.ceil(n / TW), gl.RGBA16F, d), b: this.texture(BTW, Math.ceil(nT / BTW), gl.RGBA32F, bias), TW, BTW, IB };
    }
    convTex(c) {
      const CIB = Math.ceil(c.cin / 4), COB = Math.ceil(c.cout / 4), TW = 2048;
      const n = COB * CIB * 16 * 4, rows = Math.ceil(n / TW);
      const d = new Float32Array(TW * rows * 4);
      for (let cob = 0; cob < COB; cob++) for (let cib = 0; cib < CIB; cib++) for (let k = 0; k < 16; k++) for (let j = 0; j < 4; j++) {
        const texel = ((cob * CIB + cib) * 16 + k) * 4 + j, ci = cib * 4 + j;
        for (let e = 0; e < 4; e++) {
          const co = cob * 4 + e;
          d[texel * 4 + e] = ci < c.cin && co < c.cout ? c.W[(ci * c.cout + co) * 16 + k] : 0;
        }
      }
      const b = new Float32Array(COB * 4);
      for (let co = 0; co < c.cout; co++) b[co] = c.b[co];
      const gl = this.gl;
      return { w: this.texture(TW, rows, gl.RGBA16F, d), b: this.texture(COB, 1, gl.RGBA32F, b), CIB, TW };
    }

    glyphId(ch) { return ch === ' ' ? this.SPACE : this.chars.indexOf(ch); }

    /* Decode a 2D point: spacing for every glyph (this.metrics, in x-heights,
       [left, right] of the advance relative to the ink centre) and shapes for ids. */
    decode(z, ids) {
      let x = new Float32Array(2 + 2 * this.fourier[0].length);
      const B = this.fourier, nf = B[0].length;
      x[0] = z[0]; x[1] = z[1];
      for (let j = 0; j < nf; j++) {
        const p = z[0] * B[0][j] + z[1] * B[1][j];
        x[2 + j] = Math.sin(p); x[2 + nf + j] = Math.cos(p);
      }
      const hz = mv(this.fc2, mv(this.fc1, x, true), true);
      const base = mv(this.fa, hz, false);
      const HA = this.HA, pe = this.pe, mw = this.met.W, mb = this.met.b;
      const a = new Float32Array(HA);
      const glyphA = g => { for (let i = 0; i < HA; i++) a[i] = silu(base[i] + pe[g * HA + i]); return a; };
      for (let g = 0; g <= this.NS; g++) {
        glyphA(g);
        for (let e = 0; e < 2; e++) {
          let s = mb[e];
          for (let i = 0; i < HA; i++) s += mw[e * HA + i] * a[i];
          this.metrics[g * 2 + e] = s * this.mstd[g][e] + this.mmean[g][e];
        }
      }
      this.slot.clear();
      const list = [...new Set(ids)].filter(g => g >= 0 && g < this.NS);
      for (let k = 0; k * CHUNK < list.length; k++) {
        const part = list.slice(k * CHUNK, (k + 1) * CHUNK);
        part.forEach((g, i) => { glyphA(g); this.aBuf.set(a, i * HA); this.gid[i] = g; this.slot.set(g, { k, i }); });
        this.runChunk(k, part.length);
      }
      return this.metrics;
    }

    runChunk(k, n) {
      const gl = this.gl, IB = this.HA / 4;
      gl.bindTexture(gl.TEXTURE_2D, this.aTex);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, IB, n, gl.RGBA, gl.FLOAT, this.aBuf.subarray(0, IB * n * 4));
      gl.bindVertexArray(this.vaoTri);
      gl.disable(gl.BLEND);
      const bind = (unit, tex, loc) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(loc, unit); };

      // dense: fb then fc3 (+ glyph map) into the conv layout
      let P = this.pDense; gl.useProgram(P.p);
      gl.uniform1iv(P.u.uGid, this.gid);
      const dpass = (L, src, dst, mode) => {
        gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fb);
        gl.viewport(0, 0, dst.w, mode ? this.BH * n : n);
        bind(0, src, P.u.uIn); bind(1, L.w, P.u.uW); bind(2, L.b, P.u.uB); bind(3, this.gTex, P.u.uG);
        gl.uniform1i(P.u.uTW, L.TW); gl.uniform1i(P.u.uBTW, L.BTW); gl.uniform1i(P.u.uIB, L.IB);
        gl.uniform1i(P.u.uMode, mode); gl.uniform1i(P.u.uBW, this.BW); gl.uniform1i(P.u.uBH, this.BH);
        gl.uniform1i(P.u.uAct, 1); gl.uniform1i(P.u.uUseG, mode);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      };
      dpass(this.dFb, this.aTex, this.hTex, 0);
      dpass(this.dFc3, this.hTex.t, this.act[0], 1);

      if (!this.out[k]) { const s = this.shapes[this.shapes.length - 1]; this.out[k] = this.target(s.W, s.H * CHUNK); }
      P = this.pConv; gl.useProgram(P.p);
      for (let i = 0; i < this.convW.length; i++) {
        const src = this.act[i], dst = i + 1 < this.act.length ? this.act[i + 1] : this.out[k], wt = this.convW[i], s = this.shapes[i];
        gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fb);
        gl.viewport(0, 0, dst.w, s.H * 2 * n);
        bind(0, src.t, P.u.uIn); bind(1, wt.w, P.u.uW); bind(2, wt.b, P.u.uB);
        gl.uniform1i(P.u.uWin, s.W); gl.uniform1i(P.u.uHin, s.H); gl.uniform1i(P.u.uCIB, wt.CIB);
        gl.uniform1i(P.u.uTW, wt.TW); gl.uniform1i(P.u.uAct, i === this.convW.length - 1 ? 2 : 1);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }

    /* Draw decoded glyphs: items [{g, x, y, s}] with the cell's top-left in canvas px. */
    drawText(items, opts = {}) {
      const gl = this.gl, cv = this.canvas, P = this.pDraw;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, cv.width, cv.height);
      const paper = opts.paper || [1, 1, 1];
      gl.clearColor(paper[0], paper[1], paper[2], 1); gl.clear(gl.COLOR_BUFFER_BIT);
      gl.useProgram(P.p); gl.bindVertexArray(this.vaoQuad);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.uniform2f(P.u.uRes, cv.width, cv.height);
      gl.uniform2f(P.u.uCS, this.W, this.H);
      gl.uniform1f(P.u.uClamp, this.CLAMP);
      gl.uniform3fv(P.u.uInk, opts.ink || [0, 0, 0]);
      gl.activeTexture(gl.TEXTURE0); gl.uniform1i(P.u.uS, 0);
      let bound = -1;
      for (const it of items) {
        const sl = this.slot.get(it.g);
        if (!sl) continue;
        if (sl.k !== bound) { gl.bindTexture(gl.TEXTURE_2D, this.out[sl.k].t); bound = sl.k; }
        gl.uniform4f(P.u.uCell, it.x, it.y, it.s, 0);
        gl.uniform1i(P.u.uSlot, sl.i);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
      gl.disable(gl.BLEND);
    }

    /* Read decoded cells back: {g: Float32Array(H*W)}, top row first, in [-1, 1] (x CLAMP = px). */
    readGlyphs(ids) {
      const gl = this.gl, H = this.H, W = this.W, res = {}, cache = new Map();
      for (const g of ids) {
        const sl = this.slot.get(g);
        if (!sl) continue;
        if (!cache.has(sl.k)) {
          const buf = new Float32Array(W * H * CHUNK * 4);
          gl.bindFramebuffer(gl.FRAMEBUFFER, this.out[sl.k].fb);
          gl.readPixels(0, 0, W, H * CHUNK, gl.RGBA, gl.FLOAT, buf);
          cache.set(sl.k, buf);
        }
        const buf = cache.get(sl.k), a = new Float32Array(W * H);
        for (let i = 0; i < W * H; i++) a[i] = buf[(sl.i * W * H + i) * 4];
        res[g] = a;
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return res;
    }

    /* Nearest real fonts to a point: [{i, name, d}] sorted. */
    nearest(z, k = 2) {
      const best = [];
      for (let i = 0; i < this.codes.length; i++) {
        const d = Math.hypot(this.codes[i][0] - z[0], this.codes[i][1] - z[1]);
        if (best.length < k || d < best[best.length - 1].d) {
          best.push({ i, d, name: this.names[i] });
          best.sort((a, b) => a.d - b.d);
          if (best.length > k) best.pop();
        }
      }
      return best;
    }
  }

  FontSpace.RIDGE = RIDGE;
  window.FontSpace = FontSpace;
})();
