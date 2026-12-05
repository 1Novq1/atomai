// Exercise async UI transitions without a browser or model dependency.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function fixture() {
  const elements = new Map(), pending = [], revoked = [];
  function element(selector) {
    if (!elements.has(selector)) {
      const classes = new Set();
      elements.set(selector, {
        value: selector === '#confRange' ? '0.35' : '', disabled: false, checked: false,
        textContent: '', innerHTML: '', listeners: {},
        classList: {
          add: (...names) => names.forEach(name => classes.add(name)),
          remove: (...names) => names.forEach(name => classes.delete(name)),
          contains: name => classes.has(name),
          toggle: (name, force) => force ? classes.add(name) : classes.delete(name),
        },
        addEventListener(name, callback) { this.listeners[name] = callback; },
        querySelector: element, querySelectorAll: () => [],
      });
    }
    return elements.get(selector);
  }
  const config = { max_upload_mb: 15, classes: ['apple', 'banana', 'pear', 'orange'].map(name => ({
    name, color: '#008800', label_ru: name, nutrition: { per_100g: { kcal: 50, protein_g: 1, fat_g: 1, carbs_g: 10 } },
  })) };
  const context = vm.createContext({
    document: { querySelector: element, querySelectorAll: () => [], addEventListener() {} },
    AbortController, FormData: class { append() {} },
    URL: { createObjectURL: file => 'blob:' + file.name, revokeObjectURL: url => revoked.push(url) },
    setTimeout: () => 1, clearTimeout() {},
    fetch: (url, options) => new Promise((resolve, reject) => pending.push({
      url, options, reject, resolve: result => resolve({ ok: true, status: 200, json: async () => result }),
    })),
    config,
  });
  const html = fs.readFileSync(path.join(__dirname, '../app/static/index.html'), 'utf8');
  const source = html.match(/<script>([\s\S]*?)<\/script>/)[1].split('/* ---------------- Init ---------------- */')[0];
  vm.runInContext(source + '\nstate.config = config;', context);
  return {
    context, pending, revoked, element,
    run: source => vm.runInContext(source, context),
    async flush() { for (let i = 0; i < 8; i++) await Promise.resolve(); },
    upload(name) { context.file = { name, type: 'image/jpeg', size: 100 }; vm.runInContext('setFile(file)', context); },
    response(id) { return {
      analysis_id: id, total_objects: 1, counts: { pear: 1 },
      detections: [{ class_id: 2, class_name: 'pear', confidence: .8, bbox: [1, 2, 3, 4] }],
      default_weights_g: { pear: 178 }, annotated_url: '/annotated/' + id, original_url: '/original/' + id,
      model: { weights: 'best.pt', custom: true, loaded: true, supported_classes: ['pear'] },
    }; },
  };
}

test('late response from previous photo cannot overwrite the newest photo', async () => {
  const f = fixture();
  f.upload('first.jpg');
  const first = f.pending[0];
  f.upload('second.jpg');
  const second = f.pending[1];
  assert.equal(first.options.signal.aborted, true);
  assert.deepEqual(f.revoked, ['blob:first.jpg']);
  first.resolve(f.response('first'));
  await f.flush();
  assert.equal(f.element('#previewImg').src, 'blob:second.jpg');
  assert.equal(f.element('#saveBtn').disabled, true);
  assert.equal(f.element('#loader').classList.contains('hidden'), false);
  second.resolve(f.response('second'));
  await f.flush();
  assert.equal(f.element('#previewImg').src, '/annotated/second');
  assert.equal(f.element('#saveBtn').disabled, false);
  assert.equal(f.element('#loader').classList.contains('hidden'), true);
  assert.match(f.element('#detTbody').innerHTML, /80%/);
});

test('failed repeat detection clears previous counts, nutrition and detections', async () => {
  const f = fixture();
  f.upload('fruit.jpg');
  f.pending[0].resolve(f.response('first'));
  await f.flush();
  f.run('detect()');
  assert.equal(f.element('#detTableWrap').classList.contains('hidden'), true);
  assert.equal(f.element('#previewImg').src, 'blob:fruit.jpg');
  assert.equal(f.element('#totWeight').textContent, '0 г');
  assert.match(f.element('#countCards').innerHTML, /—/);
  f.pending[1].reject(new Error('offline'));
  await f.flush();
  assert.equal(f.element('#saveBtn').disabled, true);
  assert.equal(f.element('#detectBtn').disabled, false);
  assert.match(f.element('#analysisStatus').textContent, /offline/);
});

test('late save completion cannot enable saving a new pending photo or erase its note', async () => {
  const f = fixture();
  f.upload('first.jpg');
  f.pending[0].resolve(f.response('first'));
  await f.flush();
  f.element('#noteInput').value = 'first note';
  const save = f.element('#saveBtn').listeners.click();
  assert.equal(f.pending[1].url, '/api/history');
  f.upload('second.jpg');
  f.element('#noteInput').value = 'second note';
  f.pending[1].resolve({ id: 1 });
  await save;
  assert.equal(f.element('#saveBtn').disabled, true);
  assert.equal(f.element('#noteInput').value, 'second note');
  assert.equal(f.element('#previewImg').src, 'blob:second.jpg');
});
