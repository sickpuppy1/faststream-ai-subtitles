// Builds chrome/player/transcription/denoise/gtcrn-simd.wasm: the hot loops of the GTCRN
// denoiser as WebAssembly SIMD (128-bit, four floats at a time). The WebAssembly text below is
// written by hand; this script only expands two macros (counting loops and the sigmoid) and
// assembles the text with wabt, the WebAssembly Binary Toolkit as an npm package (Apache-2.0).
// wabt is not in package.json (it would rewrite the lock file for one small build step) and
// nothing of it is shipped; get it with:  npm install --no-save wabt@1.0.39
//
// Usage: node e2e/faint/build-gtcrn-wasm.mjs [--wat out.wat] [--check]
//   --wat    also write the expanded text, for reading;  --check  only compare with the committed binary.
//
// Data layout (shared with denoise/GtcrnWasm.mjs, which owns the memory and calls these):
//   row    = 36 floats (144 bytes): one zero, up to 33 values, zeros. The zeros are the
//            convolution padding, so a kernel can read one value left or right of any value
//            without a bounds check. No kernel ever writes a non-zero into them.
//   tensor = frames x rows; a frame's rows follow each other.
//   Frequency axes longer than 33 are stored split by phase (index mod 2 or mod 4), one row per
//   phase: a stride-2 convolution then reads consecutive values of each row, and a stride-2
//   transposed convolution writes one row per phase.
import fs from 'node:fs';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';

const RB = 144; // bytes per row
const FB = 16 * RB; // bytes per frame of a 16-channel, 33-bin tensor
// Fixed scratch addresses (first 64 KB of the memory; weights start after it).
const ZERO = 0; // 256 bytes that stay zero: the initial state of the recurrent layers
const GI = 256; // recurrent layer: input-side sums, up to 48 vectors
const GH = 1024; // recurrent layer: state-side sums, up to 48 vectors
const TZ = 1792; // temporal attention: 8 channel energies
const TH = 1920; // temporal attention: 16 state values
const XB = 4096; // frequency pass: four frames side by side, [bin][channel] vectors
const YB = XB + 33 * 256; // frequency pass: recurrent outputs, same layout
const VB = YB + 33 * 256; // values before layer norm
const HS = 32768; // time pass: hidden state, 16 rows

const get = (n) => `(local.get $${n})`;
const int = (v) => `(i32.const ${v})`;
const add = (...xs) => xs.reduce((a, b) => `(i32.add ${a} ${b})`);
const shl = (a, n) => `(i32.shl ${a} ${int(n)})`;
const vadd = (a, b) => `(f32x4.add ${a} ${b})`;
const vmul = (a, b) => `(f32x4.mul ${a} ${b})`;
const vload = (p) => `(v128.load align=4 ${p})`;
const vsplat = (p) => `(v128.load32_splat align=4 ${p})`;
const vstore = (p, v) => `(v128.store align=4 ${p} ${v})`;
const splat = (x) => `(v128.const f32x4 ${x} ${x} ${x} ${x})`;
const hsum = (n) => `(f32.add (f32.add (f32x4.extract_lane 0 ${get(n)}) (f32x4.extract_lane 1 ${get(n)}))
  (f32.add (f32x4.extract_lane 2 ${get(n)}) (f32x4.extract_lane 3 ${get(n)})))`;

let labels = 0;
/**
 * for (name = from; name < to; name += step) body
 * @param {string} name Local (i32).
 * @param {string} from Start expression.
 * @param {string} to End expression (exclusive, signed compare).
 * @param {string} step Increment expression.
 * @param {string} body Loop body.
 * @return {string}
 */
function loop(name, from, to, step, body) {
  const id = labels++;
  return `(local.set $${name} ${from})
    (block $done${id} (loop $next${id}
      (br_if $done${id} (i32.ge_s ${get(name)} ${to}))
      ${body}
      (local.set $${name} (i32.add ${get(name)} ${step}))
      (br $next${id})))`;
}

/**
 * dst = 1 / (1 + exp(-expr)) on four floats. exp is the Cephes single-precision routine
 * (split off a power of two, degree-5 polynomial for the rest; relative error about 1e-7).
 * Uses the v128 locals $ex, $en, $ep.
 * @param {string} dst Local that receives the result.
 * @param {string} expr v128 expression.
 * @return {string}
 */
function sigmoid(dst, expr) {
  return `
    (local.set $ex (f32x4.max (f32x4.min (f32x4.neg ${expr}) ${splat(87)}) ${splat(-87)}))
    (local.set $en (f32x4.nearest (f32x4.mul ${get('ex')} ${splat('1.44269504088896341')})))
    (local.set $ex (f32x4.sub (f32x4.sub ${get('ex')} (f32x4.mul ${get('en')} ${splat('0.693359375')}))
      (f32x4.mul ${get('en')} ${splat('-2.12194440e-4')})))
    (local.set $ep (f32x4.add (f32x4.mul ${splat('1.9875691500e-4')} ${get('ex')}) ${splat('1.3981999507e-3')}))
    (local.set $ep (f32x4.add (f32x4.mul ${get('ep')} ${get('ex')}) ${splat('8.3334519073e-3')}))
    (local.set $ep (f32x4.add (f32x4.mul ${get('ep')} ${get('ex')}) ${splat('4.1665795894e-2')}))
    (local.set $ep (f32x4.add (f32x4.mul ${get('ep')} ${get('ex')}) ${splat('1.6666665459e-1')}))
    (local.set $ep (f32x4.add (f32x4.mul ${get('ep')} ${get('ex')}) ${splat('5.0000001201e-1')}))
    (local.set $ep (f32x4.add (f32x4.add (f32x4.mul ${get('ep')} (f32x4.mul ${get('ex')} ${get('ex')})) ${get('ex')}) ${splat(1)}))
    (local.set $${dst} (f32x4.div ${splat(1)} (f32x4.add ${splat(1)} (f32x4.mul ${get('ep')}
      (i32x4.shl (i32x4.add (i32x4.trunc_sat_f32x4_s ${get('en')}) (v128.const i32x4 127 127 127 127)) (i32.const 23))))))`;
}
const SIGMOID_LOCALS = '(local $ex v128) (local $en v128) (local $ep v128)';

// ---- layer: every convolution of the network ----
// out[t][o][f] = prelu(b[o] + sum_i w[o][i] * in[t][inBase[o] + offs[i] + f]),  f < F
// Pointers address the first value of a row (not its leading zero). offs[i] picks a row and a
// shift of -1, 0 or +1 values (and, for the dilated convolution, an earlier frame). Twelve
// outputs are built at a time in three registers; when F is not a multiple of four the last
// register is moved back to end at F, recomputing a few values instead of spilling into the padding.
const layer = `(func (export "layer")
  (param $out i32) (param $outStep i32) (param $outFrame i32) (param $in i32) (param $inFrame i32) (param $inBase i32)
  (param $T i32) (param $Cout i32) (param $offs i32) (param $n i32) (param $w i32) (param $b i32) (param $a f32) (param $F i32)
  (local $t i32) (local $o i32) (local $f i32) (local $f0 i32) (local $f1 i32) (local $f2 i32) (local $fmax i32) (local $fend i32)
  (local $base i32) (local $orow i32) (local $wp i32) (local $wq i32) (local $op i32) (local $oend i32) (local $p i32)
  (local $bias v128) (local $acc0 v128) (local $acc1 v128) (local $acc2 v128) (local $wv v128) (local $av v128)
  (local.set $av (f32x4.splat ${get('a')}))
  (local.set $fend ${shl(get('F'), 2)})
  (local.set $fmax (i32.sub ${get('fend')} ${int(16)}))
  (local.set $oend ${add(get('offs'), shl(get('n'), 2))})
  ${loop('t', int(0), get('T'), int(1), `
    (local.set $wp ${get('w')})
    ${loop('o', int(0), get('Cout'), int(1), `
      (local.set $base ${add(get('in'), `(i32.load ${add(get('inBase'), shl(get('o'), 2))})`)})
      (local.set $orow ${add(get('out'), `(i32.mul ${get('o')} ${get('outStep')})`)})
      (local.set $bias ${vsplat(add(get('b'), shl(get('o'), 2)))})
      ${loop('f', int(0), get('fend'), int(48), `
        (local.set $f0 ${get('f')})
        (local.set $f1 ${add(get('f'), int(16))})
        (local.set $f2 ${add(get('f'), int(32))})
        (if (i32.gt_s ${get('f0')} ${get('fmax')}) (then (local.set $f0 ${get('fmax')})))
        (if (i32.gt_s ${get('f1')} ${get('fmax')}) (then (local.set $f1 ${get('fmax')})))
        (if (i32.gt_s ${get('f2')} ${get('fmax')}) (then (local.set $f2 ${get('fmax')})))
        (local.set $acc0 ${get('bias')}) (local.set $acc1 ${get('bias')}) (local.set $acc2 ${get('bias')})
        (local.set $op ${get('offs')})
        (local.set $wq ${get('wp')})
        (loop $term
          (local.set $p ${add(get('base'), `(i32.load ${get('op')})`)})
          (local.set $wv ${vsplat(get('wq'))})
          (local.set $acc0 ${vadd(get('acc0'), vmul(get('wv'), vload(add(get('p'), get('f0')))))})
          (local.set $acc1 ${vadd(get('acc1'), vmul(get('wv'), vload(add(get('p'), get('f1')))))})
          (local.set $acc2 ${vadd(get('acc2'), vmul(get('wv'), vload(add(get('p'), get('f2')))))})
          (local.set $wq ${add(get('wq'), int(4))})
          (br_if $term (i32.lt_u (local.tee $op ${add(get('op'), int(4))}) ${get('oend')})))
        ${['0', '1', '2'].map((k) => vstore(add(get('orow'), get('f' + k)),
      vadd(`(f32x4.max ${get('acc' + k)} ${splat(0)})`, vmul(get('av'), `(f32x4.min ${get('acc' + k)} ${splat(0)})`)))).join('\n')}`)}
      (local.set $wp ${add(get('wp'), shl(get('n'), 2))})`)}
    (local.set $in ${add(get('in'), get('inFrame'))})
    (local.set $out ${add(get('out'), get('outFrame'))})`)}
)`;

// ---- point: one output value per frame and channel (the two edge bins of the first convolution) ----
const point = `(func (export "point")
  (param $out i32) (param $outStep i32) (param $outFrame i32) (param $in i32) (param $inFrame i32)
  (param $T i32) (param $Cout i32) (param $offs i32) (param $n i32) (param $w i32) (param $b i32) (param $a f32)
  (local $t i32) (local $o i32) (local $wq i32) (local $op i32) (local $oend i32) (local $acc f32)
  (local.set $oend ${add(get('offs'), shl(get('n'), 2))})
  ${loop('t', int(0), get('T'), int(1), `
    (local.set $wq ${get('w')})
    ${loop('o', int(0), get('Cout'), int(1), `
      (local.set $acc (f32.load ${add(get('b'), shl(get('o'), 2))}))
      (local.set $op ${get('offs')})
      (loop $term
        (local.set $acc (f32.add ${get('acc')} (f32.mul (f32.load ${get('wq')}) (f32.load ${add(get('in'), `(i32.load ${get('op')})`)}))))
        (local.set $wq ${add(get('wq'), int(4))})
        (br_if $term (i32.lt_u (local.tee $op ${add(get('op'), int(4))}) ${get('oend')})))
      (if (f32.lt ${get('acc')} (f32.const 0)) (then (local.set $acc (f32.mul ${get('acc')} ${get('a')}))))
      (f32.store ${add(get('out'), `(i32.mul ${get('o')} ${get('outStep')})`)} ${get('acc')})`)}
    (local.set $in ${add(get('in'), get('inFrame'))})
    (local.set $out ${add(get('out'), get('outFrame'))})`)}
)`;

// ---- gru: one step of a gated recurrent unit on four independent sequences at once ----
// The four lanes of every vector are four sequences (four frames in the frequency pass, four
// bins in the time pass). x: 8 input vectors xs bytes apart; h: H state vectors hs bytes apart;
// the new state goes to op (may be the same place). Weights at w: wih [3H][8], whh [3H][H],
// bih [3H], bhh [3H], rows in PyTorch order (reset, update, new).
const xj = [0, 1, 2, 3, 4, 5, 6, 7];
const gru = `(func $gru (param $xp i32) (param $xs i32) (param $hp i32) (param $hs i32) (param $op i32) (param $os i32) (param $w i32) (param $H i32)
  (local $r i32) (local $k i32) (local $R i32) (local $q i32) (local $whh i32) (local $bih i32) (local $bhh i32) (local $p i32) (local $H16 i32)
  ${xj.map((j) => `(local $x${j} v128)`).join(' ')}
  (local $acc v128) (local $rg v128) (local $ug v128) (local $cg v128) ${SIGMOID_LOCALS}
  (local.set $R (i32.mul ${get('H')} ${int(3)}))
  (local.set $whh ${add(get('w'), shl(get('R'), 5))})
  (local.set $bih ${add(get('whh'), shl(`(i32.mul ${get('R')} ${get('H')})`, 2))})
  (local.set $bhh ${add(get('bih'), shl(get('R'), 2))})
  ${xj.map((j) => `(local.set $x${j} ${vload(add(get('xp'), `(i32.mul ${get('xs')} ${int(j)})`))})`).join('\n')}
  (local.set $q ${get('w')})
  ${loop('r', int(0), get('R'), int(1), `
    (local.set $acc ${vsplat(add(get('bih'), shl(get('r'), 2)))})
    ${xj.map((j) => `(local.set $acc ${vadd(get('acc'), vmul(vsplat(add(get('q'), int(4 * j))), get('x' + j)))})`).join('\n')}
    ${vstore(add(int(GI), shl(get('r'), 4)), get('acc'))}
    (local.set $q ${add(get('q'), int(32))})`)}
  (local.set $q ${get('whh')})
  ${loop('r', int(0), get('R'), int(1), `
    (local.set $acc ${vsplat(add(get('bhh'), shl(get('r'), 2)))})
    (local.set $p ${get('hp')})
    ${loop('k', int(0), get('H'), int(1), `
      (local.set $acc ${vadd(get('acc'), vmul(vsplat(get('q')), vload(get('p'))))})
      (local.set $q ${add(get('q'), int(4))})
      (local.set $p ${add(get('p'), get('hs'))})`)}
    ${vstore(add(int(GH), shl(get('r'), 4)), get('acc'))}`)}
  (local.set $H16 ${shl(get('H'), 4)})
  ${loop('k', int(0), get('H16'), int(16), `
    ${sigmoid('rg', vadd(vload(add(int(GI), get('k'))), vload(add(int(GH), get('k')))))}
    ${sigmoid('ug', vadd(vload(add(int(GI), get('H16'), get('k'))), vload(add(int(GH), get('H16'), get('k')))))}
    (local.set $acc ${vadd(vload(add(int(GI), shl(get('H16'), 1), get('k'))), vmul(get('rg'), vload(add(int(GH), shl(get('H16'), 1), get('k')))))})
    ${sigmoid('cg', vadd(get('acc'), get('acc')))}
    (local.set $cg (f32x4.sub ${vadd(get('cg'), get('cg'))} ${splat(1)}))
    ${vstore(get('op'), vadd(vmul(`(f32x4.sub ${splat(1)} ${get('ug')})`, get('cg')), vmul(get('ug'), vload(get('hp')))))}
    (local.set $op ${add(get('op'), get('os'))})
    (local.set $hp ${add(get('hp'), get('hs'))})`)}
)`;

// ---- fc16: 16 -> 16 fully connected layer on vectors ----
const fc16 = `(func $fc16 (param $yp i32) (param $ys i32) (param $w i32) (param $b i32) (param $vp i32) (param $vs i32)
  (local $o i32) (local $k i32) (local $p i32) (local $acc v128)
  ${loop('o', int(0), int(16), int(1), `
    (local.set $acc ${vsplat(add(get('b'), shl(get('o'), 2)))})
    (local.set $p ${get('yp')})
    ${loop('k', int(0), int(16), int(1), `
      (local.set $acc ${vadd(get('acc'), vmul(vsplat(get('w')), vload(get('p'))))})
      (local.set $w ${add(get('w'), int(4))})
      (local.set $p ${add(get('p'), get('ys'))})`)}
    ${vstore(get('vp'), get('acc'))}
    (local.set $vp ${add(get('vp'), get('vs'))})`)}
)`;

// ---- intra: the frequency pass of a dual-path block ----
// Two recurrent layers run along frequency in each frame, forwards and backwards, starting from
// zero in every frame. Frames don't depend on each other here, so four frames go through at once,
// one per vector lane. T must be a multiple of 4. tbl: [fwd1, bwd1, fwd2, bwd2, fc.w, fc.b, ln.w, ln.b].
const gather = (p) => `(f32x4.replace_lane 3 (f32x4.replace_lane 2 (f32x4.replace_lane 1 (v128.load32_zero align=4 ${p})
  (f32.load offset=${FB} ${p})) (f32.load offset=${2 * FB} ${p})) (f32.load offset=${3 * FB} ${p}))`;
const intra = `(func (export "intra") (param $xo i32) (param $x i32) (param $T i32) (param $tbl i32)
  (local $tb i32) (local $c i32) (local $f i32) (local $g i32) (local $p i32) (local $q i32) (local $i i32) (local $hprev i32) (local $ynew i32)
  (local $fcw i32) (local $fcb i32) (local $lw i32) (local $lb i32)
  (local $v v128) (local $sum v128) (local $mean v128) (local $scale v128)
  (local.set $fcw (i32.load offset=16 ${get('tbl')}))
  (local.set $fcb (i32.load offset=20 ${get('tbl')}))
  (local.set $lw (i32.load offset=24 ${get('tbl')}))
  (local.set $lb (i32.load offset=28 ${get('tbl')}))
  ${loop('tb', int(0), get('T'), int(4), `
    (local.set $p ${add(get('x'), `(i32.mul ${get('tb')} ${int(FB)})`)})
    ${loop('c', int(0), int(256), int(16), `
      (local.set $q ${add(int(XB), get('c'))})
      ${loop('f', int(0), int(33), int(1), `
        ${vstore(get('q'), gather(get('p')))}
        (local.set $p ${add(get('p'), int(4))})
        (local.set $q ${add(get('q'), int(256))})`)}
      (local.set $p ${add(get('p'), int(RB - 132))})`)}
    ${loop('g', int(0), int(2), int(1), `
      (local.set $hprev ${int(ZERO)})
      ${loop('f', int(0), int(33 * 256), int(256), `
        (local.set $ynew ${add(int(YB), get('f'), shl(get('g'), 7))})
        (call $gru ${add(int(XB), get('f'), shl(get('g'), 7))} ${int(16)} ${get('hprev')} ${int(16)} ${get('ynew')} ${int(16)}
          (i32.load ${add(get('tbl'), shl(get('g'), 3))}) ${int(4)})
        (local.set $hprev ${get('ynew')})`)}
      (local.set $hprev ${int(ZERO)})
      (local.set $f ${int(32 * 256)})
      (loop $back
        (local.set $ynew ${add(int(YB + 64), get('f'), shl(get('g'), 7))})
        (call $gru ${add(int(XB), get('f'), shl(get('g'), 7))} ${int(16)} ${get('hprev')} ${int(16)} ${get('ynew')} ${int(16)}
          (i32.load offset=4 ${add(get('tbl'), shl(get('g'), 3))}) ${int(4)})
        (local.set $hprev ${get('ynew')})
        (local.set $f (i32.sub ${get('f')} ${int(256)}))
        (br_if $back (i32.ge_s ${get('f')} ${int(0)})))`)}
    ${loop('f', int(0), int(33 * 256), int(256), `(call $fc16 ${add(int(YB), get('f'))} ${int(16)} ${get('fcw')} ${get('fcb')} ${add(int(VB), get('f'))} ${int(16)})`)}
    (local.set $sum ${splat(0)})
    ${loop('i', int(0), int(528 * 16), int(16), `(local.set $sum ${vadd(get('sum'), vload(add(int(VB), get('i'))))})`)}
    (local.set $mean (f32x4.div ${get('sum')} ${splat(528)}))
    (local.set $sum ${splat(0)})
    ${loop('i', int(0), int(528 * 16), int(16), `
      (local.set $v (f32x4.sub ${vload(add(int(VB), get('i')))} ${get('mean')}))
      ${vstore(add(int(VB), get('i')), get('v'))}
      (local.set $sum ${vadd(get('sum'), vmul(get('v'), get('v')))})`)}
    (local.set $scale (f32x4.div ${splat(1)} (f32x4.sqrt ${vadd(`(f32x4.div ${get('sum')} ${splat(528)})`, splat('1e-8'))})))
    (local.set $p ${add(get('xo'), `(i32.mul ${get('tb')} ${int(FB)})`)})
    ${loop('c', int(0), int(16), int(1), `
      (local.set $q ${shl(get('c'), 4)})
      (local.set $i ${shl(get('c'), 2)})
      ${loop('f', int(0), int(33), int(1), `
        (local.set $v ${vadd(vload(add(int(XB), get('q'))),
      vadd(vmul(vmul(vload(add(int(VB), get('q'))), get('scale')), vsplat(add(get('lw'), get('i')))), vsplat(add(get('lb'), get('i')))))})
        (f32.store ${get('p')} (f32x4.extract_lane 0 ${get('v')}))
        (f32.store offset=${FB} ${get('p')} (f32x4.extract_lane 1 ${get('v')}))
        (f32.store offset=${2 * FB} ${get('p')} (f32x4.extract_lane 2 ${get('v')}))
        (f32.store offset=${3 * FB} ${get('p')} (f32x4.extract_lane 3 ${get('v')}))
        (local.set $p ${add(get('p'), int(4))})
        (local.set $q ${add(get('q'), int(256))})
        (local.set $i ${add(get('i'), int(64))})`)}
      (local.set $p ${add(get('p'), int(RB - 132))})`)}`)}
)`;

// ---- inter: the time pass of a dual-path block ----
// Two recurrent layers run along time, one state per frequency bin. Bins don't depend on each
// other, so four neighbouring bins go through at once. The padding lanes compute too; `mask`
// (ones over the 33 values of a row) keeps them out of the layer-norm statistics, and the
// layer-norm weights, stored as rows with zero padding, keep them out of the output.
// tbl: [gru1, gru2, fc.w, fc.b, ln.w rows, ln.b rows, mask row].
const inter = `(func (export "inter") (param $xo i32) (param $x i32) (param $T i32) (param $tbl i32)
  (local $t i32) (local $g i32) (local $bf i32) (local $o i32) (local $i i32) (local $p i32) (local $q i32) (local $xf i32) (local $of i32)
  (local $fcw i32) (local $fcb i32) (local $lw i32) (local $lb i32) (local $mask i32)
  (local $v v128) (local $sum v128) (local $mean v128) (local $scale v128) (local $mk v128)
  (local.set $fcw (i32.load offset=8 ${get('tbl')}))
  (local.set $fcb (i32.load offset=12 ${get('tbl')}))
  (local.set $lw (i32.load offset=16 ${get('tbl')}))
  (local.set $lb (i32.load offset=20 ${get('tbl')}))
  (local.set $mask (i32.load offset=24 ${get('tbl')}))
  ${loop('i', int(0), int(16 * RB), int(16), vstore(add(int(HS), get('i')), splat(0)))}
  (local.set $xf (i32.sub ${get('x')} ${int(4)}))
  (local.set $of (i32.sub ${get('xo')} ${int(4)}))
  ${loop('t', int(0), get('T'), int(1), `
    ${loop('g', int(0), int(2), int(1), `
      (local.set $p (i32.mul ${get('g')} ${int(8 * RB)}))
      ${loop('bf', int(0), int(144), int(16), `
        (local.set $q ${add(int(HS), get('p'), get('bf'))})
        (call $gru ${add(get('xf'), get('p'), get('bf'))} ${int(RB)} ${get('q')} ${int(RB)} ${get('q')} ${int(RB)}
          (i32.load ${add(get('tbl'), shl(get('g'), 2))}) ${int(8)})`)}`)}
    ${loop('bf', int(0), int(144), int(16), `(call $fc16 ${add(int(HS), get('bf'))} ${int(RB)} ${get('fcw')} ${get('fcb')} ${add(int(VB), shl(get('bf'), 4))} ${int(16)})`)}
    (local.set $sum ${splat(0)})
    ${loop('bf', int(0), int(144), int(16), `
      (local.set $mk ${vload(add(get('mask'), get('bf')))})
      (local.set $q ${add(int(VB), shl(get('bf'), 4))})
      ${loop('o', int(0), int(256), int(16), `(local.set $sum ${vadd(get('sum'), vmul(vload(add(get('q'), get('o'))), get('mk')))})`)}`)}
    (local.set $mean (f32x4.splat (f32.div ${hsum('sum')} (f32.const 528))))
    (local.set $sum ${splat(0)})
    ${loop('bf', int(0), int(144), int(16), `
      (local.set $mk ${vload(add(get('mask'), get('bf')))})
      (local.set $q ${add(int(VB), shl(get('bf'), 4))})
      ${loop('o', int(0), int(256), int(16), `
        (local.set $v (f32x4.sub ${vload(add(get('q'), get('o')))} ${get('mean')}))
        ${vstore(add(get('q'), get('o')), get('v'))}
        (local.set $v ${vmul(get('v'), get('mk'))})
        (local.set $sum ${vadd(get('sum'), vmul(get('v'), get('v')))})`)}`)}
    (local.set $scale (f32x4.splat (f32.div (f32.const 1) (f32.sqrt (f32.add (f32.div ${hsum('sum')} (f32.const 528)) (f32.const 1e-8))))))
    ${loop('o', int(0), int(16), int(1), `
      (local.set $p (i32.mul ${get('o')} ${int(RB)}))
      ${loop('bf', int(0), int(144), int(16), `
        (local.set $q ${add(get('p'), get('bf'))})
        ${vstore(add(get('of'), get('q')), vadd(vload(add(get('xf'), get('q'))),
      vadd(vmul(vmul(vload(add(int(VB), shl(get('bf'), 4), shl(get('o'), 4))), get('scale')), vload(add(get('lw'), get('q')))), vload(add(get('lb'), get('q'))))))}`)}`)}
    (local.set $xf ${add(get('xf'), int(FB))})
    (local.set $of ${add(get('of'), int(FB))})`)}
)`;

// ---- tra: temporal recurrent attention + channel shuffle, the tail of a GT block ----
// Per frame: the energy of each of the 8 processed channels goes through a recurrent layer
// (16 units) and a fully connected layer to a gain per channel. Output rows 2c = processed
// channel c times its gain, rows 2c + 1 = untouched input channel 8 + c.
// out, x, h point at the leading zero of row 0. tbl: [gru, fc.w, fc.b].
const tra = `(func (export "tra") (param $out i32) (param $x i32) (param $h i32) (param $T i32) (param $tbl i32)
  (local $t i32) (local $c i32) (local $bf i32) (local $k i32) (local $p i32) (local $q i32) (local $o i32) (local $w i32)
  (local $gru i32) (local $fcw i32) (local $fcb i32)
  (local $acc v128) (local $g v128) (local $v v128) ${SIGMOID_LOCALS}
  (local.set $gru (i32.load ${get('tbl')}))
  (local.set $fcw (i32.load offset=4 ${get('tbl')}))
  (local.set $fcb (i32.load offset=8 ${get('tbl')}))
  ${loop('k', int(0), int(256), int(16), vstore(add(int(TH), get('k')), splat(0)))}
  ${loop('t', int(0), get('T'), int(1), `
    (local.set $p ${get('h')})
    ${loop('c', int(0), int(128), int(16), `
      (local.set $acc ${splat(0)})
      ${loop('bf', int(0), int(144), int(16), `
        (local.set $v ${vload(add(get('p'), get('bf')))})
        (local.set $acc ${vadd(get('acc'), vmul(get('v'), get('v')))})`)}
      ${vstore(add(int(TZ), get('c')), `(f32x4.splat (f32.div ${hsum('acc')} (f32.const 33)))`)}
      (local.set $p ${add(get('p'), int(RB))})`)}
    (call $gru ${int(TZ)} ${int(16)} ${int(TH)} ${int(16)} ${int(TH)} ${int(16)} ${get('gru')} ${int(16)})
    (local.set $w ${get('fcw')})
    (local.set $p ${get('h')})
    (local.set $o ${get('out')})
    (local.set $q ${add(get('x'), int(8 * RB))})
    ${loop('c', int(0), int(8), int(1), `
      (local.set $acc ${vsplat(add(get('fcb'), shl(get('c'), 2)))})
      ${loop('k', int(0), int(256), int(16), `
        (local.set $acc ${vadd(get('acc'), vmul(vsplat(get('w')), vload(add(int(TH), get('k')))))})
        (local.set $w ${add(get('w'), int(4))})`)}
      ${sigmoid('g', get('acc'))}
      ${loop('bf', int(0), int(144), int(16), `
        ${vstore(add(get('o'), get('bf')), vmul(vload(add(get('p'), get('bf'))), get('g')))}
        ${vstore(add(get('o'), get('bf'), int(RB)), vload(add(get('q'), get('bf'))))}`)}
      (local.set $p ${add(get('p'), int(RB))})
      (local.set $q ${add(get('q'), int(RB))})
      (local.set $o ${add(get('o'), int(2 * RB))})`)}
    (local.set $h ${add(get('h'), int(8 * RB))})
    (local.set $x ${add(get('x'), int(FB))})
    (local.set $out ${add(get('out'), int(FB))})`)}
)`;

// ---- element-wise helpers over whole tensors (n bytes, a multiple of 16) ----
const addRows = `(func (export "add") (param $out i32) (param $a i32) (param $b i32) (param $n i32) (local $i i32)
  ${loop('i', int(0), get('n'), int(16), vstore(add(get('out'), get('i')), vadd(vload(add(get('a'), get('i'))), vload(add(get('b'), get('i'))))))}
)`;
const tanhRows = `(func (export "tanh") (param $p i32) (param $n i32) (local $i i32) (local $v v128) (local $c v128) ${SIGMOID_LOCALS}
  ${loop('i', int(0), get('n'), int(16), `
    (local.set $v ${vload(add(get('p'), get('i')))})
    ${sigmoid('c', vadd(get('v'), get('v')))}
    ${vstore(add(get('p'), get('i')), `(f32x4.sub ${vadd(get('c'), get('c'))} ${splat(1)})`)}`)}
)`;

const wat = `;; Generated by e2e/faint/build-gtcrn-wasm.mjs - edit that file, not this one.
(module
  (memory (export "memory") 16)
${[layer, point, gru, fc16, intra, inter, tra, addRows, tanhRows].join('\n')}
)
`;

const require = createRequire(import.meta.url);
const wabt = await require('wabt')();
const parsed = wabt.parseWat('gtcrn-simd.wat', wat, {simd: true});
parsed.validate();
const {buffer} = parsed.toBinary({});
const target = fileURLToPath(new URL('../../chrome/player/transcription/denoise/gtcrn-simd.wasm', import.meta.url));
const watArg = process.argv.indexOf('--wat');
if (watArg !== -1) fs.writeFileSync(process.argv[watArg + 1], wat);
if (process.argv.includes('--check')) {
  // For the unit tests: the committed binary must be the one this file describes.
  const same = fs.existsSync(target) && Buffer.compare(fs.readFileSync(target), Buffer.from(buffer)) === 0;
  console.log(same ? `${target} is up to date` : `${target} is stale: run node e2e/faint/build-gtcrn-wasm.mjs`);
  process.exit(same ? 0 : 1);
}
fs.writeFileSync(target, buffer);
console.log(`wrote ${target} (${buffer.length} bytes)`);
