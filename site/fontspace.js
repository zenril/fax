/* fax font space: runs the trained decoder in the browser.
 *
 * A 2D point goes through three small dense layers on the CPU, then four
 * transposed convolutions run as WebGL2 fragment passes. The result is a
 * 64x96 signed-distance cell for each of f, a and x (RGB of one texture),
 * plus six numbers for their spacing. FontSpace.draw lays the three cells
 * out and renders them as one crisp black word on white.
 */
(function () {
  'use strict';
  const M = window.FAX_FONTSPACE;

  // ---------- weights
  function bytes(b64) {
    const s = atob(b64), u = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
    return u;
  }
  function f16(b64) {
    const u = bytes(b64), h = new Uint16Array(u.buffer), out = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) {
      const x = h[i], s = x & 0x8000 ? -1 : 1, e = (x >> 10) & 31, m = x & 1023;
      out[i] = e === 0 ? s * m * 5.960464477539063e-8 : e === 31 ? (m ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + m / 1024);
    }
    return out;
  }
  function i8(b64) { return new Int8Array(bytes(b64).buffer); }

  function dense(L) {
    const q = i8(L.W), sc = f16(L.s), W = new Float32Array(q.length);
    for (let o = 0; o < L.out; o++) for (let i = 0; i < L.inp; i++) W[o * L.inp + i] = q[o * L.inp + i] * sc[o];
    return { W, b: f16(L.b), out: L.out, inp: L.inp };
  }
  function convT(L) {
    const q = i8(L.W), sc = f16(L.s), W = new Float32Array(q.length);
    for (let ci = 0; ci < L.cin; ci++) for (let co = 0; co < L.cout; co++) for (let k = 0; k < 16; k++) {
      const j = (ci * L.cout + co) * 16 + k;
      W[j] = q[j] * sc[co];
    }
    return { W, b: f16(L.b), cin: L.cin, cout: L.cout };
  }
  const silu = x => x / (1 + Math.exp(-x));
  function mv(L, x, act) {
    const y = new Float32Array(L.out), W = L.W, n = L.inp;
    for (let o = 0; o < L.out; o++) {
      let s = L.b[o];
      const r = o * n;
      for (let i = 0; i < n; i++) s += W[r + i] * x[i];
      y[o] = act ? silu(s) : s;
    }
    return y;
  }

  // ---------- shaders
  const VS = `#version 300 es
  in vec2 p; void main(){ gl_Position = vec4(p, 0., 1.); }`;

  const FS_CONV = `#version 300 es
  precision highp float; precision highp int; precision highp sampler2D;
  uniform sampler2D uIn, uW, uB;
  uniform int uWin, uHin, uCIB, uAct, uTW;
  out vec4 o;
  vec4 wf(int i){ return texelFetch(uW, ivec2(i % uTW, i / uTW), 0); }
  void main(){
    ivec2 p = ivec2(gl_FragCoord.xy);
    int Wout = uWin * 2;
    int cob = p.x / Wout, ox = p.x - cob * Wout, oy = p.y;
    vec4 acc = texelFetch(uB, ivec2(cob, 0), 0);
    int py = (oy + 1) & 1, px = (ox + 1) & 1;
    for (int a = 0; a < 2; a++) {
      int ky = py + 2 * a, iy = (oy + 1 - ky) / 2;
      if (iy < 0 || iy >= uHin) continue;
      for (int b = 0; b < 2; b++) {
        int kx = px + 2 * b, ix = (ox + 1 - kx) / 2;
        if (ix < 0 || ix >= uWin) continue;
        for (int c = 0; c < uCIB; c++) {
          vec4 v = texelFetch(uIn, ivec2(ix + uWin * c, iy), 0);
          int base = (((cob * uCIB + c) * 16 + ky * 4 + kx) * 4);
          acc += mat4(wf(base), wf(base + 1), wf(base + 2), wf(base + 3)) * v;
        }
      }
    }
    o = uAct == 1 ? acc / (1. + exp(-acc)) : tanh(acc);
  }`;

  const FS_DRAW = `#version 300 es
  precision highp float; precision highp sampler2D;
  uniform sampler2D uS;
  uniform vec2 uRes;
  uniform vec4 uCell[3];     // x, y (top-left, px from top-left), s (screen px per cell px), unused
  uniform float uClamp;
  uniform vec3 uInk, uPaper;
  out vec4 o;
  const ivec2 CS = ivec2(${M.W}, ${M.H});
  vec4 cr(float t){        // cubic B-spline weights: smooth, slightly rounding
    float t2 = t*t, t3 = t2*t, u = 1. - t;
    return vec4(u*u*u, 3.*t3 - 6.*t2 + 4., -3.*t3 + 3.*t2 + 3.*t + 1., t3) / 6.;
  }
  float tap(ivec2 q, int ch){
    q = clamp(q, ivec2(0), CS - 1);
    vec4 v = texelFetch(uS, q, 0);
    return ch == 0 ? v.r : ch == 1 ? v.g : v.b;
  }
  float samp(vec2 c, int ch){
    vec2 f = c - 0.5; vec2 i = floor(f); vec2 t = f - i;
    vec4 wx = cr(t.x), wy = cr(t.y);
    ivec2 b = ivec2(i) - 1;
    float s = 0.;
    for (int y = 0; y < 4; y++) {
      float r = wx.x*tap(b+ivec2(0,y),ch) + wx.y*tap(b+ivec2(1,y),ch) + wx.z*tap(b+ivec2(2,y),ch) + wx.w*tap(b+ivec2(3,y),ch);
      s += wy[y] * r;
    }
    return s;
  }
  void main(){
    vec2 p = vec2(gl_FragCoord.x, uRes.y - gl_FragCoord.y);
    float d = -1e5;
    for (int i = 0; i < 3; i++) {
      vec4 C = uCell[i];
      vec2 c = (p - C.xy) / C.z;
      if (c.x < 0. || c.y < 0. || c.x > float(CS.x) || c.y > float(CS.y)) continue;
      d = max(d, samp(c, i) * uClamp * C.z);   // signed distance in screen px
    }
    float a = clamp(d + 0.5, 0., 1.);
    o = vec4(mix(uPaper, uInk, a), 1.);
  }`;

  function compile(gl, vs, fs) {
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
      const name = gl.getActiveUniform(p, i).name.replace(/\[0\]$/, '');
      u[name] = gl.getUniformLocation(p, gl.getActiveUniform(p, i).name);
    }
    return { p, u };
  }

  class FontSpace {
    constructor(canvas) {
      const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, preserveDrawingBuffer: true });
      if (!gl) throw new Error('WebGL2 is not available');
      if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('float render targets are not available');
      this.gl = gl; this.canvas = canvas;
      const L = M.layers;
      this.fc1 = dense(L.fc1); this.fc2 = dense(L.fc2); this.fc3 = dense(L.fc3); this.met = dense(L.met);
      this.fc2b = L.fc2b ? dense(L.fc2b) : null;
      this.fourier = M.fourier || null;      // 2 x NF frequencies applied to the point before fc1
      this.mmean = M.mmean; this.mstd = M.mstd;
      this.conv = ['c1', 'c2', 'c3', 'c4'].map(k => convT(L[k]));
      this.codes = M.codes; this.names = M.names; this.radius = M.radius;

      this.pConv = compile(gl, VS, FS_CONV);
      this.pDraw = compile(gl, VS, FS_DRAW);
      this.vao = gl.createVertexArray(); gl.bindVertexArray(this.vao);
      const vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vb);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

      // tensor shapes: start 256 x 6 x 4, doubling
      this.shapes = [{ C: this.fc3.out / 24, H: 6, W: 4 }];
      for (const c of this.conv) { const s = this.shapes[this.shapes.length - 1]; this.shapes.push({ C: c.cout, H: s.H * 2, W: s.W * 2 }); }
      this.tex = this.shapes.map((s, i) => this.tensorTex(s, i > 0));
      this.wtex = this.conv.map(c => this.weightTex(c));
      this.inBuf = new Float32Array(this.shapes[0].W * Math.ceil(this.shapes[0].C / 4) * this.shapes[0].H * 4);
      this.metrics = new Float32Array(6);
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
    tensorTex(s, target) {
      const gl = this.gl, w = s.W * Math.ceil(s.C / 4), h = s.H;
      const t = this.texture(w, h, gl.RGBA32F, null);
      let fb = null;
      if (target) {
        fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      }
      return { t, fb, w, h };
    }
    weightTex(c) {
      const CIB = Math.ceil(c.cin / 4), COB = Math.ceil(c.cout / 4), TW = 1024;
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
      return { w: this.texture(TW, rows, gl.RGBA32F, d), b: this.texture(COB, 1, gl.RGBA32F, b), CIB, TW };
    }

    /* Decode a 2D point into the SDF texture; returns metrics in x-heights. */
    decode(z) {
      const gl = this.gl;
      let x = z;
      if (this.fourier) {
        const B = this.fourier, nf = B[0].length;
        x = new Float32Array(2 + 2 * nf); x[0] = z[0]; x[1] = z[1];
        for (let j = 0; j < nf; j++) {
          const p = z[0] * B[0][j] + z[1] * B[1][j];
          x[2 + j] = Math.sin(p); x[2 + nf + j] = Math.cos(p);
        }
      }
      const h1 = mv(this.fc1, x, true);
      let h2 = mv(this.fc2, h1, true);
      if (this.fc2b) h2 = mv(this.fc2b, h2, true);
      const m = mv(this.met, h2, false);
      for (let i = 0; i < 6; i++) this.metrics[i] = m[i] * this.mstd[i] + this.mmean[i];
      const h3 = mv(this.fc3, h2, true);
      const s0 = this.shapes[0], buf = this.inBuf;
      for (let c = 0; c < s0.C; c++) for (let y = 0; y < s0.H; y++) for (let x = 0; x < s0.W; x++) {
        const cb = c >> 2, e = c & 3, tx = x + s0.W * cb;
        buf[(y * (s0.W * Math.ceil(s0.C / 4)) + tx) * 4 + e] = h3[(c * s0.H + y) * s0.W + x];
      }
      gl.bindTexture(gl.TEXTURE_2D, this.tex[0].t);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.tex[0].w, this.tex[0].h, gl.RGBA, gl.FLOAT, buf);

      const P = this.pConv;
      gl.useProgram(P.p); gl.bindVertexArray(this.vao);
      for (let i = 0; i < this.conv.length; i++) {
        const src = this.tex[i], dst = this.tex[i + 1], wt = this.wtex[i], s = this.shapes[i];
        gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fb);
        gl.viewport(0, 0, dst.w, dst.h);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, src.t); gl.uniform1i(P.u.uIn, 0);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, wt.w); gl.uniform1i(P.u.uW, 1);
        gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, wt.b); gl.uniform1i(P.u.uB, 2);
        gl.uniform1i(P.u.uWin, s.W); gl.uniform1i(P.u.uHin, s.H); gl.uniform1i(P.u.uCIB, wt.CIB);
        gl.uniform1i(P.u.uTW, wt.TW); gl.uniform1i(P.u.uAct, i === this.conv.length - 1 ? 2 : 1);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return this.metrics;
    }

    /* Lay out f, a, x with the decoded spacing and draw. ux = screen px per x-height. */
    draw(ux, opts = {}) {
      const gl = this.gl, cv = this.canvas, m = this.metrics;
      const W = cv.width, H = cv.height, s = ux / M.U;
      let pen = 0; const cx = [];
      for (let i = 0; i < 3; i++) { const c = pen - m[i * 2]; cx.push(c); pen = c + m[i * 2 + 1]; }
      const x0 = W / 2 - pen * ux / 2, base = H / 2 + (opts.baseline != null ? opts.baseline : 0.55) * ux;
      const cells = new Float32Array(12);
      for (let i = 0; i < 3; i++) {
        cells[i * 4] = x0 + cx[i] * ux - M.W / 2 * s;
        cells[i * 4 + 1] = base - M.TOP * ux;
        cells[i * 4 + 2] = s;
      }
      const P = this.pDraw;
      gl.useProgram(P.p); gl.bindVertexArray(this.vao);
      gl.viewport(0, 0, W, H);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.tex[this.tex.length - 1].t);
      gl.uniform1i(P.u.uS, 0);
      gl.uniform2f(P.u.uRes, W, H);
      gl.uniform4fv(P.u.uCell, cells);
      gl.uniform1f(P.u.uClamp, M.CLAMP);
      gl.uniform3fv(P.u.uInk, opts.ink || [0, 0, 0]);
      gl.uniform3fv(P.u.uPaper, opts.paper || [1, 1, 1]);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      return { width: pen * ux };
    }

    /* Nearest real fonts to a point: [{i, name, d}] sorted. */
    nearest(z, k = 2) {
      const best = [];
      for (let i = 0; i < this.codes.length; i++) {
        const dx = this.codes[i][0] - z[0], dy = this.codes[i][1] - z[1], d = Math.hypot(dx, dy);
        if (best.length < k || d < best[best.length - 1].d) {
          best.push({ i, d, name: this.names[i] });
          best.sort((a, b) => a.d - b.d);
          if (best.length > k) best.pop();
        }
      }
      return best;
    }
  }

  window.FontSpace = FontSpace;
})();
