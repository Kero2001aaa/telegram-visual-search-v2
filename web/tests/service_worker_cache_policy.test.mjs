import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const source = await readFile(new URL('../../app/static/sw.js', import.meta.url), 'utf8');

test('service worker rotates only app shell caches', () => {
  assert.match(source, /const CACHE = 'tvs-shell-v[0-9.]+/);
  assert.match(source, /key\.startsWith\('tvs-shell-'\) && key !== CACHE/);
  assert.doesNotMatch(source, /keys\.filter\(\(key\) => !\[CACHE, MODEL_CACHE\]\.includes\(key\)\)/);
  assert.match(source, /CacheStorage is shared with Transformers\.js/);
});
