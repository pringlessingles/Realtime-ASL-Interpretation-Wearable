import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../web/app.js', import.meta.url), 'utf8');
const flush = () => new Promise(resolve => setImmediate(resolve));
function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
function boot() {
  const elements = new Map(), timers = new Map(), requests = [], decodes = [], revoked = [];
  let timerId = 0, blobId = 0;
  const document = {
    visibilityState: 'visible', addEventListener() {},
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, { style: {}, addEventListener() {}, setAttribute() {} });
      return elements.get(id);
    }
  };
  const context = {
    document, navigator: {}, window: { location: { search: '', reload() {} } },
    URLSearchParams, AbortController, performance: { now: () => 0 },
    URL: {
      createObjectURL: () => 'blob:' + (++blobId),
      revokeObjectURL: url => revoked.push(url)
    },
    setTimeout(fn, delay) { timers.set(++timerId, { fn, delay }); return timerId; },
    clearTimeout(id) { timers.delete(id); },
    Image: class { decode() { const d = deferred(); decodes.push(d); return d.promise; } },
    fetch(url, options) {
      if (url === '/api/state') return Promise.resolve({ json: async () => ({
        has_frame: false, paired: false, fps: 0, glosses: [], english: '', top: '', confidence: 0
      }) });
      const request = { url, options, ...deferred() };
      requests.push(request);
      return request.promise;
    }
  };
  vm.runInNewContext(source, context);
  return {
    requests, decodes, revoked, elements, document,
    nextFrame() {
      const entry = [...timers].find(([, timer]) => timer.fn.name === 'pullFrame');
      assert.ok(entry, 'viewer should schedule the next frame');
      timers.delete(entry[0]);
      entry[1].fn();
      return entry[1].delay;
    }
  };
}
const jpeg = seq => ({ status: 200, ok: true, blob: async () => new Uint8Array([1]),
  headers: { get: name => name === 'X-Frame-Sequence' ? String(seq) : null } });

test('slow download and image decode cannot queue additional frame requests', async () => {
  const app = boot();
  await flush();
  assert.equal(app.requests.length, 1);
  app.requests[0].resolve(jpeg(1));
  await flush();
  assert.equal(app.decodes.length, 1);
  assert.equal(app.requests.length, 1);
  assert.equal(app.elements.get('stream')?.src, undefined);
  app.decodes[0].resolve();
  await flush();
  assert.equal(app.elements.get('stream').src, 'blob:1');
  app.nextFrame();
  assert.equal(app.requests.length, 2);
  assert.match(app.requests[1].url, /after=1$/);
  app.requests[1].resolve(jpeg(8)); // a slow viewer jumps over intermediate frames
  await flush();
  app.decodes[1].resolve();
  await flush();
  assert.equal(app.elements.get('stream').src, 'blob:2');
  assert.deepEqual(app.revoked, ['blob:1']);
});

test('temporary fetch failure retries and an unchanged frame is not decoded', async () => {
  const app = boot();
  app.requests[0].reject(new Error('temporary Wi-Fi loss'));
  await flush();
  assert.equal(app.nextFrame(), 500);
  app.requests[1].resolve({ status: 204 });
  await flush();
  assert.equal(app.decodes.length, 0);
  assert.equal(app.nextFrame(), 67);
  assert.equal(app.requests.length, 3);
});

test('hidden viewer pauses frame downloads and resumes when visible', async () => {
  const app = boot();
  app.requests[0].resolve({ status: 204 });
  await flush();
  app.document.visibilityState = 'hidden';
  app.nextFrame();
  assert.equal(app.requests.length, 1);
  app.document.visibilityState = 'visible';
  assert.equal(app.nextFrame(), 500);
  assert.equal(app.requests.length, 2);
});
