import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const arenaHdr = fs.readFileSync(path.join(rootDir, 'include/lex_flow_arena.h'), 'utf8');
const hashMatch = arenaHdr.match(/#define\s+LEX_FLOW_ARENA_SCHEMA_HASH\s+UINT64_C\((0x[0-9a-fA-F]+)\)/);
assert.ok(hashMatch, 'LEX_FLOW_ARENA_SCHEMA_HASH missing in include/lex_flow_arena.h');
const expectedSchemaHash = BigInt(hashMatch[1]);

const wasmPath = path.join(rootDir, 'build/lex_core.wasm');
const wasmBytes = fs.readFileSync(wasmPath);

const { instance } = await WebAssembly.instantiate(wasmBytes, {});
const w = instance.exports;

const enc = new TextEncoder();
const dec = new TextDecoder('utf-8');

function callWithInput(str, fn) {
  const bytes = enc.encode(str);
  const cap = w.lex_wasm_input_cap() - 1;
  const n = Math.min(bytes.length, cap);
  const ptr = w.lex_wasm_input_ptr();
  const mem = new Uint8Array(w.memory.buffer, ptr, n + 1);
  mem.set(bytes.subarray(0, n), 0);
  mem[n] = 0;
  fn(n);
  const outPtr = w.lex_wasm_output_ptr();
  const outLen = w.lex_wasm_output_len();
  return JSON.parse(dec.decode(new Uint8Array(w.memory.buffer, outPtr, outLen)));
}

assert.equal(w.lex_wasm_init(), 1, 'C17 + SOUND + Time WASM internal selftest must pass');

const wasmSchemaHash =
  (BigInt(w.lex_wasm_schema_hash_hi() >>> 0) << 32n) | BigInt(w.lex_wasm_schema_hash_lo() >>> 0);
assert.equal(
  wasmSchemaHash,
  expectedSchemaHash,
  `WASM SCHEMA_HASH mismatch: got 0x${wasmSchemaHash.toString(16)}, expected 0x${expectedSchemaHash.toString(16)}`
);

const mixed = callWithInput('su3cl3 gti cmomit', (n) => w.lex_wasm_decode_line_json(n, 1));
assert.ok(mixed.decoded.includes('你好'), `expected 你好 in ${mixed.decoded}`);
assert.ok(mixed.decoded.includes('git'), `expected git in ${mixed.decoded}`);
assert.ok(mixed.decoded.includes('commit'), `expected commit in ${mixed.decoded}`);
assert.ok(mixed.bpc_x100 > 0 && mixed.bpc_x100 <= 1000, `bpc out of range: ${mixed.bpc_x100}`);
assert.equal(mixed.h1_obs, 0, 'SOUND H^1 obstructions must be 0 on coherent input');
assert.equal(mixed.topic_conflicts, 0, 'topic_conflicts must be 0 on coherent input');
assert.ok(mixed.scars > 0, `expected evolved Time scars > 0, got ${mixed.scars}`);

w.lex_wasm_eval_evolution_json();
const evo = JSON.parse(dec.decode(new Uint8Array(w.memory.buffer, w.lex_wasm_output_ptr(), w.lex_wasm_output_len())));
assert.equal(evo.start_units, 0, 'evolution must start blank');
assert.ok(evo.peak_jsd_x100 >= 30, `expected peak_jsd >= 0.30 bits, got ${evo.peak_jsd_x100 / 100}`);
assert.ok(evo.phase_shifts >= 1, `expected phase_shifts >= 1, got ${evo.phase_shifts}`);
assert.ok(evo.probed_units > 0 && evo.fibered_units > 0, 'expected emerged probes & topic_fibers');

w.lex_wasm_eval_disambig_json();
const dis = JSON.parse(dec.decode(new Uint8Array(w.memory.buffer, w.lex_wasm_output_ptr(), w.lex_wasm_output_len())));
assert.equal(dis.start_units_a, 0, 'disambig Engine A must start blank');
assert.equal(dis.start_units_b, 0, 'disambig Engine B must start blank');
assert.ok(
  dis.sound_sheaf_ok > dis.baseline_freq_ok,
  `expected Engine B (${dis.sound_sheaf_ok}) > Engine A (${dis.baseline_freq_ok})`
);
assert.ok(dis.h1_obstructions_caught > 0, 'expected caught H^1 obstructions > 0');
assert.ok(dis.fiber_overlaps_ok > 0, 'expected topic_fiber overlaps > 0');

const heat = callWithInput('commi', (n) => w.lex_wasm_next_key_heat_json(n));
assert.equal(heat.keys.length, 30, 'heatmap must expose all 30 keys');
const tKey = heat.keys.find((k) => k.ch === 't');
assert.ok(tKey && tKey.p_bps > 500, `expected strong prior on 't' after "commi", got ${JSON.stringify(tKey)}`);

w.lex_wasm_optimize_layout_json(5000);
const opt = JSON.parse(dec.decode(new Uint8Array(w.memory.buffer, w.lex_wasm_output_ptr(), w.lex_wasm_output_len())));
assert.equal(opt.opt.keys.length, 30, 'optimized layout must have 30 chars');
assert.ok(opt.opt.effort <= opt.qwerty.effort, 'SA optimized effort must beat/equal QWERTY');

console.log(
  `LEX_V2_1_WASM_VERIFY_PASS: schema=0x${wasmSchemaHash.toString(16).toUpperCase()}, ` +
  `decoded="${mixed.decoded}", scars=${mixed.scars}, h1_obs=${mixed.h1_obs}, topic_conflicts=${mixed.topic_conflicts}, ` +
  `evo_peak_jsd=${(evo.peak_jsd_x100 / 100).toFixed(2)}b, evo_shifts=${evo.phase_shifts}, ` +
  `disambig_A=${dis.baseline_freq_ok}/${dis.total_cases}, disambig_B=${dis.sound_sheaf_ok}/${dis.total_cases}, ` +
  `h1_caught=${dis.h1_obstructions_caught}, t_prob=${(tKey.p_bps / 100).toFixed(2)}%, ` +
  `qwerty_sfb=${(opt.qwerty.sfb_bps / 100).toFixed(2)}%, opt_sfb=${(opt.opt.sfb_bps / 100).toFixed(2)}%`
);
