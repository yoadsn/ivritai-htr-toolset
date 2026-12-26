// Run with: node alignheb/test_experiments_zoom.js
const assert = require('assert');
const fs = require('fs');
const vm = require('vm');

const html = fs.readFileSync('alignheb/experiments.html', 'utf8');
const script = html.slice(html.indexOf('function renderZoom('), html.indexOf('function renderHeat('));
let mainCanvas, imageData, pendingSource, referenceDraws = 0;
const rotations = [];
const context = {
  createImageData: (w, h) => ({data: new Uint8ClampedArray(w * h * 4)}),
  putImageData: img => { imageData = img.data; },
  drawImage: (...args) => { if (args[0] === reference) referenceDraws++; },
  getImageData: () => ({data: new Uint8ClampedArray([0, 0, 0, 255])}),
  save() {}, restore() {}, translate() {}, rotate(angle) { rotations.push(angle); }, strokeRect() {}, fillText() {},
};
function canvas() {
  return {width: 1000, height: 1680, isConnected: true,
    getContext: () => context, getBoundingClientRect: () => ({left: 0, top: 0, width: 1000, height: 1680})};
}
const host = {set innerHTML(value) { this.html = value; this.firstElementChild = value.includes('<canvas') ? mainCanvas = canvas() : null; },
  querySelector: () => mainCanvas};
const score = {textContent: ''};
const reference = {complete: false, naturalWidth: 100, getAttribute: () => 'ref'};
const els = {zoom: host, zoomscore: score, reference, showzoom: {checked: false}, zoomarea: {}};
const values = [0, 10000, 20000, 30000, 40000, 50000]; // 2 source × 3 reference
const bytes = Buffer.alloc(values.length * 2);
values.forEach((v, i) => bytes.writeUInt16LE(v, i * 2));
const result = {spans: [[0, 1]], seams: [], word_edges: [0, 1], closeup: {
  size: 3, reference_bbox: [0, 0, 100, 20], metric: 'cosine', cost_scale: 2,
  lines: [{x0: 0, x1: 3, y0: 0, y1: 2, cost_u16: bytes.toString('base64')}] }};
const data = {reference_png: 'ref', lines: [{png: 'src'}], results: {jepa_gap: result}};
const sandbox = {document: {createElement: canvas}, $: id => els[id], data, selected: 0,
  method: 'jepa_gap', atob: s => Buffer.from(s, 'base64').toString('binary'),
  Image: class { constructor() { this.naturalWidth = this.naturalHeight = 1; pendingSource = this; } },
  drawRenderedCutouts() {}};
vm.createContext(sandbox);
vm.runInContext(script, sandbox);
const onload = html.match(/\$\('reference'\)\.onload=.*;/)[0];
vm.runInContext(onload, sandbox);
sandbox.renderZoom(result);
assert.strictEqual(mainCanvas, undefined, 'close-up is disabled by default');
els.showzoom.checked = true;
sandbox.renderZoom(result);
assert.strictEqual(referenceDraws, 0, 'not-yet-loaded reference must not be drawn');
// Rows in the displayed image are reference frames; columns are source frames.
assert.deepStrictEqual(Array.from(imageData).filter((_, i) => i % 4 === 0),
  [117, 0, 156, 39, 195, 78]);
mainCanvas.onmousemove({clientX: 100 + 880 * .25, clientY: 110 + 1550 * .5});
assert.match(score.textContent, /Source frame 1, rendered frame 1 · cosine similarity ≈ -0\.2207/);
reference.complete = true;
reference.onload();
assert.strictEqual(referenceDraws, 1, 'reference onload must redraw the current close-up');
assert(rotations.includes(-Math.PI / 2), 'reference must rotate 90 degrees counterclockwise');
pendingSource.onload();
assert(!rotations.includes(Math.PI), 'source must remain upright and unflipped');
result.closeup.metric = 'mse';
result.closeup.cost_scale = 4;
mainCanvas.onmousemove({clientX: 100 + 880 * .25, clientY: 110 + 1550 * .5});
assert.match(score.textContent, /mean squared feature distance ≈ 2\.44144/);
result.closeup.diagnostic = true;
sandbox.renderZoom(result);
assert.match(host.html, /Diagnostic: ink projection DTW local cost/);
assert.match(host.html, /does not use visual similarity/);
mainCanvas.onmousemove({clientX: 100 + 880 * .25, clientY: 110 + 1550 * .5});
assert.match(score.textContent, /projection diagnostic · mean squared feature distance/);
console.log('Close-up opt-in, transpose, upright source, hover and delayed loading OK');
