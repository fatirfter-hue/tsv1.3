'use strict';
// Flat build 0x66e2ba12. Python verifies this identity before any native call.
const module = Process.getModuleByName('synthv-studio.mz');
const base = module.base;
const native = (offset, result, args) => new NativeFunction(base.add(offset), result, args);
const retained = [];

function info() {
  const pe = base.add(base.add(0x3c).readU32());
  return {timestamp: pe.add(8).readU32(), machine: pe.add(4).readU16(),
          imageSize: module.size, path: module.path, base: String(base)};
}
function verify() {
  const identity = info();
  if (identity.timestamp !== 0x66e2ba12 || identity.machine !== 0x8664 || Process.pointerSize !== 8)
    throw Error('Unsupported Flat build for direct comparison');
}
function values(vector) {
  const begin = vector.readPointer(), n = vector.add(8).readPointer().sub(begin).toInt32() / 8;
  if (!n) return [];
  if (n < 0 || n > 4096) throw Error('Invalid native frame count');
  const first = begin.readPointer(), vt = first.readPointer();
  const count = new NativeFunction(vt.add(32).readPointer(), 'int', ['pointer']);
  const get = new NativeFunction(vt.add(40).readPointer(), 'float', ['pointer', 'int']);
  const width = count(first), rows = [];
  if (width < 1 || width > 8192) throw Error('Invalid native frame width');
  for (let i = 0; i < n; i++) {
    const frame = begin.add(i * 8).readPointer(), row = [];
    for (let j = 0; j < width; j++) row.push(get(frame, j));
    rows.push(row);
  }
  return rows;
}
function vector(rows, factory) {
  if (!rows.length || rows.length > 4096) throw Error('Direct Flat comparison accepts 1–4096 frames per phrase');
  const out = Memory.alloc(32);
  native(0x21c120, 'void', ['pointer', 'pointer', 'int', 'int'])(out, factory, rows.length, rows[0].length);
  out.add(24).writeU8(1);
  const first = out.readPointer().readPointer();
  const set = new NativeFunction(first.readPointer().add(48).readPointer(), 'void', ['pointer', 'int', 'float']);
  for (let i = 0; i < rows.length; i++) for (let j = 0; j < rows[0].length; j++)
    set(out.readPointer().add(i * 8).readPointer(), j, rows[i][j]);
  return out;
}
function floats(data) {
  const dataPointer = Memory.alloc(data.length * 4), out = Memory.alloc(24);
  data.forEach((value, i) => dataPointer.add(i * 4).writeFloat(value));
  out.writePointer(dataPointer);
  out.add(8).writePointer(dataPointer.add(data.length * 4));
  out.add(16).writePointer(dataPointer.add(data.length * 4));
  retained.push(dataPointer, out);
  return out;
}
function ints(data) {
  const out = Memory.alloc(data.length * 4);
  data.forEach((value, i) => out.add(i * 4).writeS32(value));
  retained.push(out);
  return out;
}
function run(node, input, condition = null) {
  const out = Memory.alloc(32);
  if (condition) native(0x228400, 'void', ['pointer', 'pointer', 'pointer', 'pointer'])(node, out, input, condition);
  else new NativeFunction(node.readPointer().add(32).readPointer(), 'void', ['pointer', 'pointer', 'pointer'])(node, out, input);
  return out;
}
function clone(address, offset) {
  const holder = Memory.alloc(8);
  native(offset, 'pointer', ['pointer', 'pointer', 'pointer'])(ptr(address), holder, ptr(0));
  const object = holder.readPointer();
  retained.push(object);
  return object;
}
function inspect() {
  verify();
  const result = [];
  for (const [kind, offset, count] of [['acoustic', 0x9e5f50, 8], ['vocoder', 0xb9faf8, 13]]) {
    const needle = Memory.alloc(8); needle.writePointer(base.add(offset));
    const pattern = Array.from(new Uint8Array(needle.readByteArray(8)), b => b.toString(16).padStart(2, '0')).join(' ');
    for (const range of Process.enumerateRanges({protection: 'rw-', coalesce: true})) {
      if (range.size > 512 * 1024 * 1024) continue;
      try { for (const hit of Memory.scanSync(range.base, range.size, pattern)) {
        try {
          const first = hit.address.add(0x30).readPointer(), end = hit.address.add(0x38).readPointer();
          if (end.sub(first).toInt32() / 8 !== count) continue;
          const validObject = address => {
            const vtable = address.readPointer();
            return vtable.compare(base) >= 0 && vtable.compare(base.add(module.size)) < 0;
          };
          // Serialized tables and objects still under construction can contain
          // the same vtable/count pattern. Only inspect compiled instances.
          if (!validObject(hit.address.add(0x48).readPointer())) continue;
          let ready = true;
          if (kind === 'acoustic') {
            for (let offset = 0x50; offset <= 0x88; offset += 8)
              if (!validObject(hit.address.add(offset).readPointer())) ready = false;
            const context = hit.address.add(0x60).readPointer();
            for (const offset of [0x50, 0x58, 0x60, 0x68])
              if (!validObject(context.add(offset).readPointer())) ready = false;
          } else {
            const runtime = hit.address.add(0x50).readPointer().readPointer();
            if (!validObject(runtime.readPointer())) ready = false;
            for (const offset of [0x50, 0x58, 0x60])
              if (!validObject(runtime.add(offset).readPointer())) ready = false;
          }
          if (ready) result.push({kind, address: String(hit.address)});
        } catch (_) {}
      }} catch (_) {}
    }
  }
  return result;
}
function infer(address, payload) {
  verify();
  const body = clone(address, 0x3832a0), factory = body.add(0x48).readPointer();
  const context = body.add(0x60).readPointer(), condition = Memory.alloc(32), projected = Memory.alloc(32);
  native(0x3a6910, 'void', Array(10).fill('pointer'))(context, condition, projected,
    floats(payload.pitch).readPointer(), vector(payload.phones, factory), vector(payload.speakers, factory),
    vector(payload.styles, factory), ints(payload.counts), ints(payload.languages),
    floats(payload.counts.map(() => 1)).readPointer());
  const contextInput = values(context.add(0x1d0));
  const latent = Memory.alloc(32);
  native(0x38e230, 'void', Array(7).fill('pointer'))(body.add(0x68).readPointer(), latent, condition, projected,
    vector(payload.noise, factory), floats(payload.f0.map(() => .995)), floats(payload.f0.map(() => 1)));
  const spectrum = run(body.add(0x78).readPointer(), run(body.add(0x70).readPointer(), condition, latent));
  const auxiliary = run(body.add(0x88).readPointer(), run(body.add(0x80).readPointer(), condition, spectrum));
  const s = values(spectrum), a = values(auxiliary);
  const normalized = a.map((row, i) => row.slice(0, 2).concat(s[i], row.slice(2)));
  const decoded = Memory.alloc(32);
  native(0x321600, 'void', ['pointer', 'pointer', 'pointer', 'uint8'])(
    body.add(0x50).readPointer(), decoded, vector(normalized, factory), 0);
  const frames = values(decoded).map((row, i) => [row[0], payload.f0[i]].concat(row.slice(1)));
  return {frames, normalized, context_input: contextInput};
}
function render(address, frames) {
  verify();
  const model = clone(address, 0x1de990), runtime = model.add(0x50).readPointer().readPointer();
  const format = runtime.add(0x50).readPointer(), input = vector(frames, format.add(0x48).readPointer());
  const output = Memory.alloc(32), periodic = Memory.alloc(32), aperiodic = Memory.alloc(32);
  const functor = Memory.alloc(8), vtable = Memory.alloc(48), callback = Memory.alloc(64), callbacks = [];
  const keep = (fn, type, args) => { const value = new NativeCallback(fn, type, args); callbacks.push(value); return value; };
  vtable.writePointer(keep(() => functor, 'pointer', ['pointer', 'pointer']));
  vtable.add(8).writePointer(keep(() => functor, 'pointer', ['pointer', 'pointer']));
  vtable.add(16).writePointer(keep(() => {}, 'void', ['pointer', 'pointer', 'pointer', 'pointer']));
  vtable.add(24).writePointer(keep(() => ptr(0), 'pointer', ['pointer']));
  vtable.add(32).writePointer(keep(() => {}, 'void', ['pointer', 'uint']));
  functor.writePointer(vtable); callback.add(56).writePointer(functor);
  native(0x1e72c0, 'void', Array(7).fill('pointer'))(runtime, output, periodic, aperiodic, input, ptr(0), callback);
  return values(output).flat();
}
rpc.exports = {info, inspect, infer, render};
