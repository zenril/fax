/* fax font compiler: turns one point of the font space into an OpenType font.
 *
 * Every glyph's signed-distance cell is resampled with the same cubic
 * B-spline the screen uses, traced at the zero level with marching squares,
 * simplified, and fitted with cubic curves (corners stay sharp). Spacing comes
 * from the model too. opentype.js writes the .otf.
 *
 *   const buf = FaxCompile.build(fs, z, {family: 'Fax 0.12 -0.30'});
 */
(function () {
  'use strict';
  const XH = 500;           // font units per x-height
  const UPM = 1000;
  const UP = 3;             // contour sampling per cell px
  const EPS = 0.22;         // simplification tolerance, cell px
  const CORNER = 0.85;      // radians of turn that make a corner

  function bspline(t) {
    const t2 = t * t, t3 = t2 * t, u = 1 - t;
    return [u * u * u / 6, (3 * t3 - 6 * t2 + 4) / 6, (-3 * t3 + 3 * t2 + 3 * t + 1) / 6, t3 / 6];
  }

  function dbspline(t) {
    return [-(1 - t) * (1 - t) / 2, (3 * t * t - 4 * t) / 2, (-3 * t * t + 2 * t + 1) / 2, t * t / 2];
  }

  // resample the cell (H x W, top row first) at UP x density, as distance in cell px
  // with the same ridge lift as the screen shader; returns {v, gw, gh}
  function resample(sdf, W, H, clamp, ridge) {
    const gw = W * UP, gh = H * UP, v = new Float32Array(gw * gh);
    const tap = (x, y) => sdf[Math.min(H - 1, Math.max(0, y)) * W + Math.min(W - 1, Math.max(0, x))];
    const wx = [], dx = [], ix = [];
    for (let i = 0; i < gw; i++) {
      const f = (i + 0.5) / UP - 0.5, fl = Math.floor(f);
      wx.push(bspline(f - fl)); dx.push(dbspline(f - fl)); ix.push(fl - 1);
    }
    for (let j = 0; j < gh; j++) {
      const f = (j + 0.5) / UP - 0.5, fl = Math.floor(f), wy = bspline(f - fl), dy = dbspline(f - fl), by = fl - 1;
      for (let i = 0; i < gw; i++) {
        const w = wx[i], d = dx[i], bx = ix[i];
        let s = 0, sx = 0, sy = 0;
        for (let y = 0; y < 4; y++) {
          const r0 = tap(bx, by + y), r1 = tap(bx + 1, by + y), r2 = tap(bx + 2, by + y), r3 = tap(bx + 3, by + y);
          const a = w[0] * r0 + w[1] * r1 + w[2] * r2 + w[3] * r3;
          s += wy[y] * a; sy += dy[y] * a;
          sx += wy[y] * (d[0] * r0 + d[1] * r1 + d[2] * r2 + d[3] * r3);
        }
        const g = Math.hypot(sx, sy) * clamp;
        const val = s * clamp + ridge * Math.min(1, Math.max(0, 1 - g));
        // a negative frame so every contour closes inside the cell
        v[j * gw + i] = (i === 0 || j === 0 || i === gw - 1 || j === gh - 1) ? Math.min(val, -1e-3) : val;
      }
    }
    return { v, gw, gh };
  }

  // marching squares: closed polygons in cell px, positive (ink) side consistent
  function trace(g) {
    const { v, gw, gh } = g;
    const pts = new Map(), next = new Map();
    const val = (i, j) => v[j * gw + i];
    // edge ids: horizontal (i,j)-(i+1,j) = 2*(j*gw+i), vertical (i,j)-(i,j+1) = 2*(j*gw+i)+1
    const point = (id) => {
      if (pts.has(id)) return pts.get(id);
      const k = id >> 1, i = k % gw, j = (k - i) / gw;
      const a = val(i, j), b = id & 1 ? val(i, j + 1) : val(i + 1, j), t = a / (a - b);
      const p = id & 1 ? [i + 0.5, j + 0.5 + t] : [i + 0.5 + t, j + 0.5];
      p[0] /= UP; p[1] /= UP;
      pts.set(id, p);
      return p;
    };
    for (let j = 0; j < gh - 1; j++) for (let i = 0; i < gw - 1; i++) {
      const a = val(i, j) > 0, b = val(i + 1, j) > 0, c = val(i + 1, j + 1) > 0, d = val(i, j + 1) > 0;
      const n = a + b + c + d;
      if (n === 0 || n === 4) continue;
      const eT = 2 * (j * gw + i), eB = 2 * ((j + 1) * gw + i), eL = 2 * (j * gw + i) + 1, eR = 2 * (j * gw + i + 1) + 1;
      // walk the cell's corners clockwise (on screen): a(tl) b(tr) c(br) d(bl);
      // edges between them: T(a-b) R(b-c) B(c-d) L(d-a). A segment runs from the
      // edge where ink starts to the edge where it ends, so ink is always on one side.
      const corners = [a, b, c, d], edges = [eT, eR, eB, eL];
      const into = [], out = [];
      for (let k = 0; k < 4; k++) {
        const p = corners[k], q = corners[(k + 1) & 3];
        if (!p && q) into.push(k);
        if (p && !q) out.push(k);
      }
      if (into.length === 1) { next.set(edges[out[0]], edges[into[0]]); continue; }
      // saddle: decide with the centre value
      const centre = (val(i, j) + val(i + 1, j) + val(i + 1, j + 1) + val(i, j + 1)) / 4 > 0;
      for (const o of out) {
        // ink between out-edge o and the in-edge either just before it (connected
        // centre) or just after it (separate corners)
        const k = centre ? (o + 1) & 3 : (o + 3) & 3;
        next.set(edges[o], edges[into.includes(k) ? k : into[0]]);
      }
    }
    const polys = [], seen = new Set();
    for (const start of next.keys()) {
      if (seen.has(start)) continue;
      const poly = [];
      let e = start;
      while (!seen.has(e) && next.has(e)) { seen.add(e); poly.push(point(e)); e = next.get(e); }
      if (poly.length > 2) polys.push(poly);
    }
    return polys;
  }

  function area(p) {
    let s = 0;
    for (let i = 0, n = p.length; i < n; i++) { const a = p[i], b = p[(i + 1) % n]; s += a[0] * b[1] - b[0] * a[1]; }
    return s / 2;
  }
  function inside(pt, poly) {
    let c = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const a = poly[i], b = poly[j];
      if ((a[1] > pt[1]) !== (b[1] > pt[1]) && pt[0] < (b[0] - a[0]) * (pt[1] - a[1]) / (b[1] - a[1]) + a[0]) c = !c;
    }
    return c;
  }

  function rdp(p, a, b, eps, keep) {
    let best = -1, bi = -1;
    const [ax, ay] = p[a], [bx, by] = p[b], dx = bx - ax, dy = by - ay, L = Math.hypot(dx, dy) || 1e-9;
    for (let i = a + 1; i < b; i++) {
      const d = Math.abs((p[i][0] - ax) * dy - (p[i][1] - ay) * dx) / L;
      if (d > best) { best = d; bi = i; }
    }
    if (best > eps) { keep[bi] = 1; rdp(p, a, bi, eps, keep); rdp(p, bi, b, eps, keep); }
  }
  function simplify(poly) {
    const n = poly.length;
    let far = 0, fd = -1;
    for (let i = 1; i < n; i++) { const d = Math.hypot(poly[i][0] - poly[0][0], poly[i][1] - poly[0][1]); if (d > fd) { fd = d; far = i; } }
    const p = poly.concat([poly[0]]), keep = new Uint8Array(n + 1);
    keep[0] = keep[far] = keep[n] = 1;
    rdp(p, 0, far, EPS, keep); rdp(p, far, n, EPS, keep);
    const out = [];
    for (let i = 0; i < n; i++) if (keep[i]) out.push(poly[i]);
    return out;
  }

  // cubic segments through every point; tangents from neighbours, sharp at corners
  function fit(p) {
    const n = p.length, corner = [], tan = [];
    for (let i = 0; i < n; i++) {
      const a = p[(i + n - 1) % n], b = p[i], c = p[(i + 1) % n];
      const u = [b[0] - a[0], b[1] - a[1]], w = [c[0] - b[0], c[1] - b[1]];
      const lu = Math.hypot(u[0], u[1]) || 1e-9, lw = Math.hypot(w[0], w[1]) || 1e-9;
      const turn = Math.acos(Math.max(-1, Math.min(1, (u[0] * w[0] + u[1] * w[1]) / (lu * lw))));
      corner.push(turn > CORNER);
      const t = [u[0] / lu + w[0] / lw, u[1] / lu + w[1] / lw], lt = Math.hypot(t[0], t[1]) || 1e-9;
      tan.push([t[0] / lt, t[1] / lt]);
    }
    const segs = [];
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n, a = p[i], b = p[j], L = Math.hypot(b[0] - a[0], b[1] - a[1]), d = [(b[0] - a[0]) / (L || 1), (b[1] - a[1]) / (L || 1)];
      if (corner[i] && corner[j]) { segs.push({ line: true, to: b }); continue; }
      const ta = corner[i] ? d : tan[i], tb = corner[j] ? d : tan[j];
      segs.push({ c1: [a[0] + ta[0] * L / 3, a[1] + ta[1] * L / 3], c2: [b[0] - tb[0] * L / 3, b[1] - tb[1] * L / 3], to: b });
    }
    return segs;
  }

  /* Outline of one glyph in font units: [{start, segs}], or [] for blank. */
  function outline(sdf, fs, left) {
    const W = fs.W, H = fs.H, U = fs.U, TOP = fs.TOP;
    const X = x => Math.round(((x - W / 2) / U - left) * XH * 10) / 10;
    const Y = y => Math.round((TOP * U - y) / U * XH * 10) / 10;
    let polys = trace(resample(sdf, W, H, fs.CLAMP, FontSpace.RIDGE || 0)).filter(p => Math.abs(area(p)) > 0.6);
    polys = polys.map(p => simplify(p).map(q => [X(q[0]), Y(q[1])])).filter(p => p.length > 2);
    // nonzero winding: outer contours counter-clockwise (y up), holes clockwise
    return polys.map((p, i) => {
      let depth = 0;
      for (let k = 0; k < polys.length; k++) if (k !== i && Math.abs(area(polys[k])) > Math.abs(area(p)) && inside(p[0], polys[k])) depth++;
      const ccw = area(p) > 0;
      if (ccw !== (depth % 2 === 0)) p.reverse();
      return p;
    });
  }

  function build(fs, z, opts = {}) {
    const ids = [];
    for (let g = 0; g < fs.NS; g++) ids.push(g);
    const met = Float32Array.from(fs.decode(z, ids));
    const cells = fs.readGlyphs(ids);
    const glyphs = [new opentype.Glyph({ name: '.notdef', unicode: 0, advanceWidth: Math.round(XH * 1.2), path: new opentype.Path() })];
    const spaceAdv = Math.max(0.15, met[fs.SPACE * 2 + 1] - met[fs.SPACE * 2]);
    glyphs.push(new opentype.Glyph({ name: 'space', unicode: 32, advanceWidth: Math.round(spaceAdv * XH), path: new opentype.Path() }));
    let yMax = 0, yMin = 0;
    for (const g of ids) {
      const left = met[g * 2], right = met[g * 2 + 1];
      const path = new opentype.Path();
      for (const p of outline(cells[g], fs, left)) {
        for (const q of p) { yMax = Math.max(yMax, q[1]); yMin = Math.min(yMin, q[1]); }
        const segs = fit(p);
        path.moveTo(p[0][0], p[0][1]);
        for (const s of segs) {
          if (s.line) path.lineTo(s.to[0], s.to[1]);
          else path.curveTo(s.c1[0], s.c1[1], s.c2[0], s.c2[1], s.to[0], s.to[1]);
        }
        path.close();
      }
      const ch = fs.chars[g];
      glyphs.push(new opentype.Glyph({
        name: 'uni' + ch.charCodeAt(0).toString(16).toUpperCase().padStart(4, '0'),
        unicode: ch.charCodeAt(0), advanceWidth: Math.max(0, Math.round((right - left) * XH)), path,
      }));
    }
    const font = new opentype.Font({
      familyName: opts.family || 'Fax', styleName: 'Regular', unitsPerEm: UPM,
      ascender: Math.round(Math.max(yMax, XH * 1.5)), descender: Math.round(Math.min(yMin, -XH * 0.4)),
      designer: 'fax.org.nz font space', description: opts.description || 'A point in the fax font space',
      version: '1.0', glyphs,
    });
    return font.toArrayBuffer();
  }

  window.FaxCompile = { build, outline, XH };
})();
