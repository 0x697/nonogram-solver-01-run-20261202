// Nonogram solver: cavity belief propagation sharpens cell beliefs, then
// depth-first search branches on the most confident unknown cell (likely
// value first), with exact line solving propagated after each decision.
// Deterministic: fixed BP iterations, node-count budgets, no clock, no RNG.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
class LS {
  constructor(n, clue) {
    this.n = n; this.k = clue.length; this.clue = clue;
    const off = []; let s = 0;
    for (let b = 0; b < this.k; b++) { off.push(s); s += clue[b] + 1; }
    this.F = s; this.NS = s + 1;
    const sid = (b, o) => (b >= this.k ? this.F : off[b] + o);
    this.sid = sid;
    const B = new Int16Array(this.NS), O = new Int16Array(this.NS);
    for (let b = 0; b < this.k; b++) for (let o = 0; o <= clue[b]; o++) { B[off[b] + o] = b; O[off[b] + o] = o; }
    B[this.F] = this.k;
    this.tr = new Int16Array(this.NS * 2);
    for (let st = 0; st < this.NS; st++) {
      const b = B[st], o = O[st]; let a = -1, c = -1;
      if (st === this.F) a = this.F;
      else if (o === 0) { a = st; if (b < this.k) c = sid(b, 1); }
      else if (o < clue[b]) c = sid(b, o + 1);
      else a = sid(b + 1, 0);
      this.tr[st * 2] = a; this.tr[st * 2 + 1] = c;
    }
    this.acc = new Uint8Array(this.NS); this.acc[this.F] = 1;
    if (this.k > 0) this.acc[sid(this.k - 1, clue[this.k - 1])] = 1;
    this.f = new Float64Array((n + 1) * this.NS);
    this.b = new Float64Array((n + 1) * this.NS);
    this.fb = new Uint8Array((n + 1) * this.NS);
    this.bb = new Uint8Array((n + 1) * this.NS);
    this.out = new Float64Array(n);
    this.sout = new Int8Array(n);
  }
  cav(w) {
    const { n, NS, tr, f, b } = this;
    f.fill(0); f[this.sid(0, 0)] = 1;
    for (let p = 0; p < n; p++) {
      let s = 0;
      for (let st = 0; st < NS; st++) {
        const c = f[p * NS + st]; if (!c) continue;
        const t = st * 2, a = tr[t], d = tr[t + 1];
        if (a >= 0) f[(p + 1) * NS + a] += c * (1 - w[p]);
        if (d >= 0) f[(p + 1) * NS + d] += c * w[p];
      }
      for (let st = 0; st < NS; st++) s += f[(p + 1) * NS + st];
      if (s > 0) { const iv = 1 / s; for (let st = 0; st < NS; st++) f[(p + 1) * NS + st] *= iv; }
    }
    b.fill(0); b[n * NS + this.F] = 1;
    if (this.k > 0) b[n * NS + this.sid(this.k - 1, this.clue[this.k - 1])] = 1;
    for (let p = n - 1; p >= 0; p--) {
      let s = 0;
      for (let st = 0; st < NS; st++) {
        const t = st * 2; let v = 0;
        const a = tr[t], d = tr[t + 1];
        if (a >= 0) v += b[(p + 1) * NS + a] * (1 - w[p]);
        if (d >= 0) v += b[(p + 1) * NS + d] * w[p];
        b[p * NS + st] = v; s += v;
      }
      if (s > 0) { const iv = 1 / s; for (let st = 0; st < NS; st++) b[p * NS + st] *= iv; }
    }
    const out = this.out;
    for (let p = 0; p < n; p++) {
      let c1 = 0, c0 = 0;
      for (let st = 0; st < NS; st++) {
        const c = f[p * NS + st]; if (!c) continue;
        const t = st * 2, a = tr[t], d = tr[t + 1];
        if (a >= 0) c0 += c * b[(p + 1) * NS + a];
        if (d >= 0) c1 += c * b[(p + 1) * NS + d];
      }
      const t = c0 + c1, pr = t > 0 ? c1 / t : 0.5;
      const q = Math.min(0.9999, Math.max(0.0001, pr));
      out[p] = Math.log(q / (1 - q));
    }
    return out;
  }
  // Exact line solve: forced cells over all placements consistent with the
  // known cells, or null if none. Writes into this.sout.
  solve(line) {
    const { n, NS, tr, fb, bb } = this;
    fb.fill(0); bb.fill(0);
    fb[this.sid(0, 0)] = 1;
    for (let p = 0; p < n; p++) {
      const base = p * NS, nb = base + NS, kn = line[p];
      for (let st = 0; st < NS; st++) {
        if (!fb[base + st]) continue;
        const t = st * 2;
        if (kn !== 1) { const nx = tr[t]; if (nx >= 0) fb[nb + nx] = 1; }
        if (kn !== 0) { const nx = tr[t + 1]; if (nx >= 0) fb[nb + nx] = 1; }
      }
    }
    const ab = n * NS;
    for (let st = 0; st < NS; st++) if (this.acc[st]) bb[ab + st] = 1;
    for (let p = n - 1; p >= 0; p--) {
      const base = p * NS, nb = base + NS, kn = line[p];
      for (let st = 0; st < NS; st++) {
        let ok = 0;
        const t = st * 2;
        if (kn !== 1) { const nx = tr[t]; if (nx >= 0 && bb[nb + nx]) ok = 1; }
        if (!ok && kn !== 0) { const nx = tr[t + 1]; if (nx >= 0 && bb[nb + nx]) ok = 1; }
        bb[base + st] = ok;
      }
    }
    const out = this.sout;
    for (let p = 0; p < n; p++) {
      let c0 = false, c1 = false;
      const base = p * NS, nb = base + NS, kn = line[p];
      for (let st = 0; st < NS; st++) {
        if (!fb[base + st]) continue;
        const t = st * 2;
        if (kn !== 1) { const nx = tr[t]; if (nx >= 0 && bb[nb + nx]) c0 = true; }
        if (kn !== 0) { const nx = tr[t + 1]; if (nx >= 0 && bb[nb + nx]) c1 = true; }
        if (c0 && c1) break;
      }
      if (!c0 && !c1) return null;
      out[p] = c0 ? (c1 ? -1 : 0) : 1;
    }
    return out;
  }
}
function parse(text) {
  const L = text.split('\n').map((l) => l.trim()).filter((l) => l.length > 0);
  const [W, H] = L[0].split(/\s+/).map(Number);
  const cl = (l) => (l === '0' ? [] : l.split(/\s+/).map(Number));
  const rows = [], cols = [];
  for (let i = 0; i < H; i++) rows.push(cl(L[1 + i]));
  for (let j = 0; j < W; j++) cols.push(cl(L[1 + H + j]));
  return { W, H, rows, cols };
}
function solve(p) {
  const { W, H } = p;
  const RS = p.rows.map((c) => new LS(W, c));
  const CS = p.cols.map((c) => new LS(H, c));
  const rM = new Float64Array(W * H), cM = new Float64Array(W * H);
  const w = new Float64Array(Math.max(W, H));
  for (let it = 0; it < 60; it++) {
    let mc = 0;
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) w[c] = 1 / (1 + Math.exp(-cM[r * W + c]));
      const lg = RS[r].cav(w);
      for (let c = 0; c < W; c++) { const nl = 0.5 * rM[r * W + c] + 0.5 * lg[c]; mc = Math.max(mc, Math.abs(nl - rM[r * W + c])); rM[r * W + c] = nl; }
    }
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) w[r] = 1 / (1 + Math.exp(-rM[r * W + c]));
      const lg = CS[c].cav(w);
      for (let r = 0; r < H; r++) { const nl = 0.5 * cM[r * W + c] + 0.5 * lg[r]; mc = Math.max(mc, Math.abs(nl - cM[r * W + c])); cM[r * W + c] = nl; }
    }
    if (mc < 0.005) break;
  }
  const belief = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) belief[i] = rM[i] + cM[i];
  const order = [...Array(W * H).keys()].sort((a, b) => Math.abs(belief[b]) - Math.abs(belief[a]));
  const argmax = new Int8Array(W * H);
  for (let i = 0; i < W * H; i++) argmax[i] = belief[i] >= 0 ? 1 : 0;
  const line = new Int8Array(Math.max(W, H));
  let nodes = 0;
  const CAP = 80000;
  function prop(g, seeds, unk) {
    const inQ = new Uint8Array(W + H);
    const q = [];
    for (const li of seeds) if (!inQ[li]) { inQ[li] = 1; q.push(li); }
    let head = 0;
    while (head < q.length) {
      const li = q[head++]; inQ[li] = 0;
      let sv, len;
      if (li < H) { sv = RS[li]; len = W; for (let i = 0; i < len; i++) line[i] = g[li * W + i]; }
      else { const c = li - H; sv = CS[c]; len = H; for (let i = 0; i < len; i++) line[i] = g[i * W + c]; }
      const s = sv.solve(line.subarray(0, len));
      if (!s) return -1;
      for (let i = 0; i < len; i++) {
        if (s[i] === -1) continue;
        let idx, other;
        if (li < H) { idx = li * W + i; other = H + i; } else { idx = i * W + (li - H); other = i; }
        if (g[idx] === -1) { g[idx] = s[i]; unk--; if (!inQ[other]) { inQ[other] = 1; q.push(other); } }
      }
    }
    return unk;
  }
  function search(g, seeds, unk, pos) {
    if (nodes >= CAP) return null;
    nodes++;
    unk = prop(g, seeds, unk);
    if (unk < 0) return null;
    if (unk === 0) return g;
    let idx = -1, k = pos;
    for (; k < order.length; k++) if (g[order[k]] === -1) { idx = order[k]; break; }
    if (idx === -1) return null;
    const r = (idx / W) | 0, c = idx % W;
    const first = belief[idx] >= 0 ? 1 : 0;
    for (let t = 0; t < 2; t++) {
      const v = t === 0 ? first : 1 - first;
      const g2 = Int8Array.from(g); g2[idx] = v;
      const res = search(g2, [r, H + c], unk - 1, k);
      if (res) return res;
      if (nodes >= CAP) return null;
    }
    return null;
  }
  const all = [];
  for (let i = 0; i < W + H; i++) all.push(i);
  const g0 = new Int8Array(W * H).fill(-1);
  const res = search(g0, all, W * H, 0);
  return { grid: res || argmax, solved: !!res, nodes };
}
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = parse(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid, solved, nodes } = solve(p);
  const rows = [];
  for (let r = 0; r < p.H; r++) {
    let s = '';
    for (let c = 0; c < p.W; c++) s += grid[r * p.W + c] === 1 ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
  console.error(id, solved ? 'solved' : 'UNSOLVED', 'nodes=' + nodes);
}
