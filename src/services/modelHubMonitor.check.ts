import assert from 'node:assert/strict';
import {
  ModelHubMonitor,
  type ModelHubBundleQueueState,
  type ModelHubMonitorDeps,
} from './modelHubMonitorCore.ts';
import type { ModelHubCatalogSnapshot, ModelHubJobEvent } from './backendService.ts';

function makeCatalog(installedIds: string[]): ModelHubCatalogSnapshot {
  const installed = new Set(installedIds);
  return {
    items: [
      { id: 'kokoro_onnx', tier: 'tts', ux_tier: 'essential', experimental: false, size_mb: 310, languages: ['pt', 'en', 'ja', 'zh'], installed: installed.has('kokoro_onnx'), recommended: true },
      { id: 'duplex_turn_nano', tier: 'stt', ux_tier: 'essential', experimental: false, size_mb: 21, languages: ['pt', 'en', 'ja', 'zh'], installed: installed.has('duplex_turn_nano'), recommended: true },
      { id: 'lipsync_2d', tier: 'avatar', ux_tier: 'essential', experimental: false, size_mb: 7, languages: ['pt', 'en', 'ja', 'zh'], installed: installed.has('lipsync_2d'), recommended: true },
      { id: 'multilingual_e5_small', tier: 'memory', ux_tier: 'essential', experimental: false, size_mb: 135, languages: ['pt', 'en', 'ja', 'zh'], installed: installed.has('multilingual_e5_small'), recommended: true },
    ],
    recommended_voice_tier: 'kokoro_onnx',
    weights_dir: { path: '/tmp/weights', free_mb: 50000, total_mb: 100000, writable: true },
    uv_available: true,
  };
}

async function runChecks(): Promise<void> {
  // 1) Sequential bundle install skips already-installed items, tracks X/N, and tolerates single-item failure
  const installedSet = new Set<string>(['kokoro_onnx']);
  const startedOrder: string[] = [];
  const observedSteps: Array<{ current: number; total: number; item: string | null }> = [];

  const deps1: ModelHubMonitorDeps = {
    getModelHubCatalog: async () => makeCatalog(Array.from(installedSet)),
    installModelHubItem: async (itemId) => {
      startedOrder.push(itemId);
      return { job_id: `job_${itemId}`, item_id: itemId };
    },
    repairModelHubItem: async (itemId) => ({ job_id: `repair_${itemId}`, item_id: itemId }),
    cancelModelHubJob: async () => true,
    deleteModelHubWeights: async () => ({}),
    updateModelHubMirror: async () => makeCatalog(Array.from(installedSet)),
    subscribeModelHubJob: (jobId, onEvent) => {
      const itemId = jobId.replace(/^job_/, '');
      queueMicrotask(() => {
        if (itemId === 'lipsync_2d') {
          onEvent({
            job_id: jobId,
            item_id: itemId,
            stage: 'error',
            percent: 40,
            downloaded_mb: 3,
            total_mb: 7,
            eta_s: null,
            message: 'network error',
            done: true,
            cancelled: false,
            error: 'network error',
          });
        } else {
          installedSet.add(itemId);
          onEvent({
            job_id: jobId,
            item_id: itemId,
            stage: 'done',
            percent: 100,
            downloaded_mb: 10,
            total_mb: 10,
            eta_s: 0,
            message: 'ok',
            done: true,
            cancelled: false,
            error: null,
          });
        }
      });
      return () => {};
    },
    getVisionStatus: async () => null,
    syncSpeechFlags: () => {},
  };

  const monitor1 = new ModelHubMonitor(deps1);
  monitor1.subscribe((st) => {
    if (st.bundleQueue?.active) {
      const last = observedSteps[observedSteps.length - 1];
      if (!last || last.item !== st.bundleQueue.currentItemId) {
        observedSteps.push({
          current: st.bundleQueue.currentIndex,
          total: st.bundleQueue.total,
          item: st.bundleQueue.currentItemId,
        });
      }
    }
  });

  await monitor1.refreshCatalog(false);
  const res1: ModelHubBundleQueueState = await monitor1.startBundleInstall([
    'kokoro_onnx', // already installed -> must be skipped
    'duplex_turn_nano',
    'lipsync_2d', // fails -> must not abort queue
    'multilingual_e5_small',
  ]);

  assert.deepEqual(startedOrder, ['duplex_turn_nano', 'lipsync_2d', 'multilingual_e5_small']);
  assert.deepEqual(res1.skippedItemIds, ['kokoro_onnx']);
  assert.deepEqual(res1.succeededItemIds, ['duplex_turn_nano', 'multilingual_e5_small']);
  assert.equal(res1.failedItems.length, 1);
  assert.equal(res1.failedItems[0].itemId, 'lipsync_2d');
  assert.equal(res1.total, 3);
  assert.equal(res1.completed, 3);
  assert.equal(res1.active, false);
  assert.equal(res1.cancelled, false);
  assert.deepEqual(observedSteps, [
    { current: 1, total: 3, item: 'duplex_turn_nano' },
    { current: 2, total: 3, item: 'lipsync_2d' },
    { current: 3, total: 3, item: 'multilingual_e5_small' },
  ]);

  // 2) cancelBundle() cancels active job and stops remaining queued items
  const cancelledJobs: string[] = [];
  const started2: string[] = [];
  let emitCurrent: ((ev: ModelHubJobEvent) => void) | null = null;

  const deps2: ModelHubMonitorDeps = {
    ...deps1,
    getModelHubCatalog: async () => makeCatalog([]),
    installModelHubItem: async (itemId) => {
      started2.push(itemId);
      return { job_id: `job_${itemId}`, item_id: itemId };
    },
    cancelModelHubJob: async (jobId) => {
      cancelledJobs.push(jobId);
      emitCurrent?.({
        job_id: jobId,
        item_id: jobId.replace(/^job_/, ''),
        stage: 'cancelled',
        percent: 15,
        downloaded_mb: 1,
        total_mb: 10,
        eta_s: null,
        message: 'cancelled',
        done: true,
        cancelled: true,
        error: null,
      });
      return true;
    },
    subscribeModelHubJob: (_jobId, onEvent) => {
      emitCurrent = onEvent;
      return () => {};
    },
  };

  const monitor2 = new ModelHubMonitor(deps2);
  await monitor2.refreshCatalog(false);
  const runPromise = monitor2.startBundleInstall(['duplex_turn_nano', 'lipsync_2d', 'multilingual_e5_small']);
  await new Promise((r) => setTimeout(r, 10));
  const cancelOk = await monitor2.cancelBundle();
  assert.equal(cancelOk, true);
  const res2 = await runPromise;
  assert.equal(res2.active, false);
  assert.equal(res2.cancelled, true);
  assert.deepEqual(started2, ['duplex_turn_nano']);
  assert.deepEqual(cancelledJobs, ['job_duplex_turn_nano']);

  console.log('modelHubMonitor.check.ts OK');
}

void runChecks();
