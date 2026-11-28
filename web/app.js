'use strict';

const ROWS = [
  ['q','w','e','r','t','y','u','i','o','p'],
  ['a','s','d','f','g','h','j','k','l',';'],
  ['z','x','c','v','b','n','m',',','.','/'],
];

const BOPO_LEGEND = {
  'q':'ㄆ','w':'ㄊ','e':'ㄍ','r':'ㄐ','t':'ㄔ','y':'ㄗ','u':'一','i':'ㄛ','o':'ㄟ','p':'ㄣ',
  'a':'ㄇ','s':'ㄋ','d':'ㄎ','f':'ㄑ','g':'ㄕ','h':'ㄘ','j':'ㄨ','k':'ㄜ','l':'ㄠ',';':'ㄤ',
  'z':'ㄈ','x':'ㄌ','c':'ㄏ','v':'ㄒ','b':'ㄖ','n':'ㄙ','m':'ㄩ',',':'ㄝ','.':'ㄡ','/':'ㄥ',
};

const SLIP_NEIGHBORS = {
  'q':'wa', 'w':'qesa', 'e':'wrsd', 'r':'etdf', 't':'ryfg', 'y':'tugh', 'u':'yihj', 'i':'uojk', 'o':'ipkl', 'p':'ol;',
  'a':'qwsz', 's':'qwedxz', 'd':'wersfcx', 'f':'ertdgcv', 'g':'rtyfhvb', 'h':'tyugjbn', 'j':'yuihknm', 'k':'uiojlm,', 'l':'iopk;,.',
  'z':'asx', 'x':'zsdc', 'c':'xdfv', 'v':'cfgb', 'b':'vghn', 'n':'bhjm', 'm':'njk,',
};

let wasm = null;
const enc = new TextEncoder();
const dec = new TextDecoder('utf-8');

function b4Name(v) {
  return v === 1 ? 'F' : v === 2 ? 'T' : v === 3 ? 'TOP' : 'BOT';
}

function phaseName(v) {
  return v === 2 ? 'SCAR' : v === 1 ? 'CRYS' : 'IMP';
}

function aspectName(v, hasProbe) {
  if (!hasProbe) return '--';
  return v === 1 ? 'EVT' : v === 2 ? 'STA' : v === 3 ? 'FNC' : 'ENT';
}

function writeInput(str) {
  const bytes = enc.encode(str);
  const cap = wasm.lex_wasm_input_cap() - 1;
  const n = Math.min(bytes.length, cap);
  const ptr = wasm.lex_wasm_input_ptr();
  const mem = new Uint8Array(wasm.memory.buffer, ptr, n + 1);
  mem.set(bytes.subarray(0, n), 0);
  mem[n] = 0;
  return n;
}

function readOutputJson() {
  const ptr = wasm.lex_wasm_output_ptr();
  const len = wasm.lex_wasm_output_len();
  const view = new Uint8Array(wasm.memory.buffer, ptr, len);
  return JSON.parse(dec.decode(view));
}

function wasmDecode(str, learn) {
  const n = writeInput(str);
  const t0 = performance.now();
  wasm.lex_wasm_decode_line_json(n, learn ? 1 : 0);
  const elapsedUs = (performance.now() - t0) * 1000.0;
  const obj = readOutputJson();
  obj.client_us = elapsedUs;
  return obj;
}

function wasmHeat(ctxStr) {
  const n = writeInput(ctxStr);
  wasm.lex_wasm_next_key_heat_json(n);
  return readOutputJson();
}

function wasmOptimizeLayout(iters) {
  const t0 = performance.now();
  wasm.lex_wasm_optimize_layout_json(iters);
  const elapsedMs = performance.now() - t0;
  const obj = readOutputJson();
  obj.elapsed_ms = elapsedMs;
  return obj;
}

function buildKeyboard() {
  const kb = document.getElementById('keyboard');
  kb.innerHTML = '';
  ROWS.forEach((row, rIdx) => {
    const rEl = document.createElement('div');
    rEl.className = `kb-row r${rIdx}`;
    row.forEach((ch) => {
      const kEl = document.createElement('div');
      kEl.className = 'key';
      kEl.dataset.ch = ch;
      kEl.innerHTML = `
        <div class="key-bar"></div>
        <div class="key-top">
          <span class="key-ch">${ch}</span>
          <span class="key-bopo">${BOPO_LEGEND[ch] || ''}</span>
        </div>
        <div class="key-prob">0.0%</div>
      `;
      kEl.addEventListener('click', () => {
        const inp = document.getElementById('raw-input');
        inp.value += ch;
        updateAll();
      });
      rEl.appendChild(kEl);
    });
    kb.appendChild(rEl);
  });

  const sp = document.createElement('div');
  sp.className = 'spacebar';
  sp.id = 'spacebar-key';
  sp.innerHTML = '<span>SPACE</span><span id="space-prob">0.0%</span>';
  sp.addEventListener('click', () => {
    const inp = document.getElementById('raw-input');
    inp.value += ' ';
    updateAll();
  });
  kb.appendChild(sp);
}

function renderHeat(heat) {
  const map = new Map();
  for (const k of heat.keys) map.set(k.ch, k);
  document.querySelectorAll('.key').forEach((el) => {
    const ch = el.dataset.ch;
    const info = map.get(ch);
    const pct = info ? info.p_bps / 100.0 : 0.0;
    const norm = Math.min(1.0, pct / 22.0);
    el.querySelector('.key-prob').textContent = `${pct.toFixed(1)}%`;
    el.style.background = `rgba(56, 189, 248, ${(0.04 + norm * 0.42).toFixed(3)})`;
    const bar = el.querySelector('.key-bar');
    if (pct >= 12.0) {
      bar.style.borderColor = 'rgba(52, 211, 153, 0.85)';
      el.style.boxShadow = '0 0 12px rgba(52, 211, 153, 0.28)';
    } else if (pct >= 5.0) {
      bar.style.borderColor = 'rgba(56, 189, 248, 0.55)';
      el.style.boxShadow = 'none';
    } else {
      bar.style.borderColor = 'transparent';
      el.style.boxShadow = 'none';
    }
  });
  const spPct = (heat.space_bps || 0) / 100.0;
  const spEl = document.getElementById('space-prob');
  if (spEl) spEl.textContent = `${spPct.toFixed(1)}%`;
}

function renderLattice(tokens) {
  const body = document.getElementById('lattice-body');
  body.innerHTML = '';
  for (const tok of tokens) {
    const cands = tok.cands || [];
    const rows = Math.max(1, Math.min(3, cands.length));
    for (let i = 0; i < rows; i++) {
      const c = cands[i];
      const tr = document.createElement('tr');
      const modeLabel = c.mode === 1 ? 'TW-BOPO' : c.mode === 2 ? 'RAW-OOV' : 'EN/CODE';
      const modeCls = c.mode === 1 ? 'zh' : c.mode === 2 ? 'oov' : 'en';
      tr.innerHTML = `
        <td>${i === 0 ? escapeHtml(tok.raw) : ''}</td>
        <td style="font-weight:${i === 0 ? '700' : '400'};color:${i === 0 ? 'var(--emerald)' : 'var(--text)'}">${escapeHtml(c.text)}</td>
        <td><span class="pill ${modeCls}">${modeLabel}</span></td>
        <td>${b4Name(c.b4)}</td>
        <td>${phaseName(c.phase)}</td>
        <td>${aspectName(c.induced_aspect, c.has_probe)}</td>
        <td>${(c.lm_x100 / 100).toFixed(2)}b</td>
        <td>${(c.ch_x100 / 100).toFixed(2)}b</td>
        <td>${(c.tot_x100 / 100).toFixed(2)}b</td>
      `;
      body.appendChild(tr);
    }
  }
}

function renderLayouts(res) {
  const host = document.getElementById('layout-results');
  const cards = [
    ['QWERTY', res.qwerty, null],
    ['Colemak-DH', res.colemak, null],
    ['C17 FLOW-Opt', res.opt, res.opt.keys],
  ];
  host.innerHTML = cards.map(([title, m, keys]) => {
    const rowsHtml = keys && keys.length === 30
      ? `<div style="margin-top:6px;color:var(--accent);letter-spacing:0.14em;">
           <div>${keys.slice(0,10)}</div>
           <div style="padding-left:10px;">${keys.slice(10,20)}</div>
           <div style="padding-left:20px;">${keys.slice(20,30)}</div>
         </div>`
      : '';
    return `
      <div class="layout-mini">
        <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
          <strong>${title}</strong>
          <span style="color:var(--emerald);">Effort ${(m.effort / 64.0).toFixed(3)}</span>
        </div>
        <div style="color:var(--muted);">
          SFB ${(m.sfb_bps / 100).toFixed(2)}% &middot;
          SFS ${(m.sfs_bps / 100).toFixed(2)}% &middot;
          Alt ${(m.alt_bps / 100).toFixed(2)}% &middot;
          InRoll ${(m.inroll_bps / 100).toFixed(2)}%
        </div>
        ${rowsHtml}
      </div>
    `;
  }).join('') + (res.elapsed_ms != null
    ? `<div style="font-size:0.75rem;color:var(--muted);font-family:var(--mono);">WASM Opt Runtime: ${res.elapsed_ms.toFixed(1)} ms</div>`
    : '');
}

function injectFingerSlip(text) {
  return text.split(' ').map((tok) => {
    if (tok.length < 3) return tok;
    const idx = Math.min(tok.length - 2, Math.max(1, Math.floor(tok.length / 2)));
    const ch = tok[idx].toLowerCase();
    const nbs = SLIP_NEIGHBORS[ch];
    if (!nbs) return tok;
    const sub = nbs[Math.floor(Math.random() * nbs.length)];
    return tok.slice(0, idx) + sub + tok.slice(idx + 1);
  }).join(' ');
}

function escapeHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function updateAll() {
  if (!wasm) return;
  const text = document.getElementById('raw-input').value;
  const learn = document.getElementById('chk-learn').checked;
  const res = wasmDecode(text, learn);
  document.getElementById('decoded-out').textContent = res.decoded || '(empty)';
  document.getElementById('st-lat').textContent = `${res.client_us.toFixed(0)} us`;
  document.getElementById('st-bpc').textContent = `${(res.bpc_x100 / 100).toFixed(2)} b/ch`;
  document.getElementById('st-sound').textContent = `${b4Name(res.sound_b4)} / H1=${res.h1_obs} / T=${res.topic_conflicts || 0}`;
  document.getElementById('st-scars').textContent = `${res.scars} / ${res.impulses}`;
  document.getElementById('st-jsd').textContent = `${((res.peak_jsd_x100 || res.jsd_x100) / 100).toFixed(2)}b / S=${res.phase_shifts}`;
  renderLattice(res.tokens || []);

  const tailCtx = text.slice(-8);
  const heat = wasmHeat(tailCtx);
  renderHeat(heat);
}

function renderDisambig() {
  if (!wasm || !wasm.lex_wasm_eval_disambig_json) return;
  wasm.lex_wasm_eval_disambig_json();
  const rep = readOutputJson();
  const sum = document.getElementById('disambig-summary');
  if (sum) {
    sum.textContent =
      `start_units=${rep.start_units_a}/${rep.start_units_b} | ` +
      `Engine A (Freq/PPM)=${rep.baseline_freq_ok}/${rep.total_cases} vs ` +
      `Engine B (SOUND x Time)=${rep.sound_sheaf_ok}/${rep.total_cases} | ` +
      `H1_caught=${rep.h1_obstructions_caught}, fiber_overlaps=${rep.fiber_overlaps_ok}`;
  }
  const body = document.getElementById('disambig-body');
  if (!body) return;
  body.innerHTML = '';
  for (const c of rep.cases || []) {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>${escapeHtml(c.prompt)}</td>
      <td>${escapeHtml(c.expected)}</td>
      <td style="color:${c.baseline_ok ? 'var(--emerald)' : 'var(--rose)'}">${escapeHtml(c.baseline_pred)}</td>
      <td style="color:${c.sound_ok ? 'var(--emerald)' : 'var(--rose)'}">${escapeHtml(c.sound_pred)}</td>
      <td>${c.h1_caught}</td>
      <td>${aspectName(c.good_aspect, 1)} / ${aspectName(c.bad_aspect, 1)}</td>
    `;
    body.appendChild(tr);
  }
}

async function boot() {
  buildKeyboard();
  const status = document.getElementById('wasm-status');
  try {
    let resp = await fetch('/lex_core.wasm');
    if (!resp.ok) resp = await fetch('build/lex_core.wasm');
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    wasm = instance.exports;
    const ok = wasm.lex_wasm_init();
    status.textContent = ok === 1 ? 'WASM Ready (lex_core.wasm v2.1)' : 'WASM Selftest Warn';
    if (ok === 1) status.classList.add('ok');
    updateAll();
    renderLayouts(wasmOptimizeLayout(6000));
    renderDisambig();
  } catch (err) {
    status.textContent = `WASM Error: ${err.message}`;
  }
}

document.getElementById('raw-input').addEventListener('input', updateAll);
document.getElementById('btn-clear').addEventListener('click', () => {
  document.getElementById('raw-input').value = '';
  updateAll();
});
document.getElementById('btn-slip').addEventListener('click', () => {
  const inp = document.getElementById('raw-input');
  inp.value = injectFingerSlip(inp.value);
  updateAll();
});
document.querySelectorAll('.preset').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.getElementById('raw-input').value = btn.dataset.val || '';
    updateAll();
  });
});
document.getElementById('btn-opt').addEventListener('click', () => {
  if (!wasm) return;
  renderLayouts(wasmOptimizeLayout(10000));
});
const btnDisambig = document.getElementById('btn-disambig');
if (btnDisambig) {
  btnDisambig.addEventListener('click', renderDisambig);
}

boot();
