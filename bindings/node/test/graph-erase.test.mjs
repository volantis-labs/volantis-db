import assert from 'node:assert/strict';
import { mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { openNamespace, TextStore } from '../index.js';

function includes(directory, marker) {
  return readdirSync(directory, { withFileTypes: true }).some(entry => {
    const path = join(directory, entry.name);
    return entry.isDirectory() ? includes(path, marker) : readFileSync(path).includes(marker);
  });
}

test('graph erase removes sealed documents, graph text, and explicit edge history', async () => {
  const root = mkdtempSync(join(tmpdir(), 'vdb2-graph-'));
  const path = join(root, 'people');
  const store = openNamespace(root, 'people', { vectorSpace: { dimensions: 2 } });
  try {
    store.enableGraph();
    const gone = 'Vdb2SealedDocument_08be264';
    const graph = 'Vdb2GraphText_09aa720';
    const key = 'Vdb2EdgeKey_ca072df' + 'x'.repeat(900);
    const value = 'Vdb2EdgeProperty_1ee22a4';
    const live = 'Vdb2LiveNeighbour_11d3de0';
    store.upsert([{ id: 77n, revision: 1n, text: gone, vector: new Float32Array([1, 0]) }]);
    store.seal();
    const { receipts: [first, second, edge] } = store.graphApply([
      {kind: 'node', operation: 'create', namespace: 'people', key: 'one', revision: 1n, text: graph},
      {kind: 'node', operation: 'create', namespace: 'people', key: 'two', revision: 1n, text: live},
      {kind: 'relationship', operation: 'create', namespace: 'people', key, revision: 1n, type: 'LINK',
       source: {local: 0}, target: {local: 1}, properties: {note: value}},
    ]);
    store.graphApply([
      {kind: 'relationship', operation: 'delete', namespace: 'people', key, revision: 2n, expectedId: edge.id},
      {kind: 'node', operation: 'delete', namespace: 'people', key: 'one', revision: 2n, expectedId: first.id},
    ]);
    store.delete([77n]);
    for (const marker of [gone, graph, key, value]) assert.ok(includes(path, marker), marker);
    const snapshot = store.openSnapshot();
    try {
      assert.throws(() => store.graphErase(), {code: 'ZE_ERR_STORE_BUSY'});
    } finally {
      snapshot.close();
    }
    await store.graphEraseAsync();
    for (const marker of [gone, graph, key, value]) assert.ok(!includes(path, marker), marker);
    assert.equal(store.graphGetNodes([second.id], {text: true})[0].text, live);
    assert.equal(store.graphGetRelationships([edge.id])[0], null);
    assert.equal(store.get([77n], {text: true}).documents[0], null);
  } finally {
    store.close();
    rmSync(root, {recursive: true, force: true});
  }
});

test('erase removes overflow keys from a split fence tree', () => {
  const root = mkdtempSync(join(tmpdir(), 'vdb2-keys-'));
  const path = join(root, 'people');
  const store = openNamespace(root, 'people', {});
  try {
    store.enableGraph();
    const keys = Array.from({length: 151}, (_, i) =>
      `Vdb2Fence_${String(i).padStart(3, '0')}_` + 'abcdefghij'.repeat(90));
    const {receipts} = store.graphApply(keys.map(key =>
      ({kind: 'node', operation: 'create', namespace: 'people', key, revision: 1n})));
    const dropped = keys.filter((_, i) => i % 2 === 1);
    store.graphApply(keys.flatMap((key, i) => i % 2 === 1 ? [
      {kind: 'node', operation: 'delete', namespace: 'people', key, revision: 2n, expectedId: receipts[i].id},
    ] : []));
    for (const marker of dropped) assert.ok(includes(path, marker));
    store.graphErase();
    for (const marker of dropped) assert.ok(!includes(path, marker));
    for (const [i, record] of store.graphGetNodes(receipts.map(r => r.id)).entries()) {
      if (i % 2 === 1) assert.equal(record, null);
      else assert.equal(record.key, keys[i]);
    }
  } finally {
    store.close();
    rmSync(root, {recursive: true, force: true});
  }
});

test('standalone text erase removes deleted chunks and keeps surviving chunks', {
  skip: process.platform !== 'darwin',
}, async () => {
  const root = mkdtempSync(join(tmpdir(), 'vdb2-text-'));
  const path = join(root, 'text');
  const fixture = process.arch === 'x64' ? 'bert.zem' : 'gte.zem';
  const model = fileURLToPath(new URL(`../../../crates/volantis-db-text/tests/fixtures/ze115/${fixture}`, import.meta.url));
  const store = TextStore.open(path, model);
  try {
    const gone = 'Vdb2EmbeddedMarker_e052c3';
    const live = 'Vdb2EmbeddedNeighbour_992cef';
    store.ingest([{id: 1n, text: gone}, {id: 2n, text: live}]);
    store.delete([1n]);
    assert.ok(includes(path, gone));
    await store.eraseAsync();
    assert.ok(!includes(path, gone));
    assert.ok(includes(path, live));
    assert.deepEqual(store.query({text: live, legs: 'lexical', k: 2}).hits.map(hit => hit.id), [2n]);
  } finally {
    store.close();
    rmSync(root, {recursive: true, force: true});
  }
});
