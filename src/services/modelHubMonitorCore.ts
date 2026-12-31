import type {
  ModelHubCatalogParams,
  ModelHubCatalogSnapshot,
  ModelHubItem,
  ModelHubJobEvent,
  VisionStatusSnapshot,
} from './backendService.ts';

export interface ModelHubBundleQueueState {
  active: boolean;
  cancelled: boolean;
  total: number;
  completed: number;
  currentIndex: number; // 1-based while active
  currentItemId: string | null;
  itemIds: string[];
  skippedItemIds: string[];
  succeededItemIds: string[];
  failedItems: Array<{ itemId: string; error: string }>;
}

export interface ModelHubMonitorState {
  catalog: ModelHubCatalogSnapshot | null;
  loading: boolean;
  jobsByItemId: Record<string, ModelHubJobEvent>;
  bundleQueue: ModelHubBundleQueueState | null;
  errorMsg: string | null;
}

export interface ModelHubMonitorDeps {
  getModelHubCatalog: (force?: boolean, params?: ModelHubCatalogParams) => Promise<ModelHubCatalogSnapshot | null>;
  installModelHubItem: (itemId: string) => Promise<{ job_id: string; item_id: string }>;
  repairModelHubItem: (itemId: string) => Promise<{ job_id: string; item_id: string }>;
  cancelModelHubJob: (jobId: string) => Promise<boolean>;
  deleteModelHubWeights: (itemId: string) => Promise<unknown>;
  updateModelHubMirror: (hfEndpoint: string | null) => Promise<ModelHubCatalogSnapshot>;
  subscribeModelHubJob: (
    jobId: string,
    onEvent: (ev: ModelHubJobEvent) => void,
    onError?: (err: string) => void,
  ) => () => void;
  getVisionStatus: () => Promise<VisionStatusSnapshot | null>;
  syncSpeechFlags: (catalog: ModelHubCatalogSnapshot) => void;
}

type StateListener = (state: ModelHubMonitorState) => void;
type CatalogListener = (catalog: ModelHubCatalogSnapshot) => void;
type VisionListener = (status: VisionStatusSnapshot) => void;

const TERMINAL_STAGES = new Set(['done', 'cancelled', 'error']);

function isTerminalJob(ev: ModelHubJobEvent): boolean {
  return Boolean(ev.done || ev.cancelled || TERMINAL_STAGES.has(ev.stage));
}

function normalizeJobEvent(ev: ModelHubJobEvent): ModelHubJobEvent {
  const pct = typeof ev.percent === 'number' ? ev.percent : typeof ev.progress === 'number' ? ev.progress : 0;
  return {
    ...ev,
    percent: pct,
    progress: pct,
    done: isTerminalJob(ev),
  };
}

/**
 * Pure monitor core with injectable deps so Model Hub downloads, sequential
 * bundle installs, SSE progress streams, and side-effects survive modal close
 * and remain 100% unit-testable in Node.
 */
export class ModelHubMonitor {
  private readonly deps: ModelHubMonitorDeps;
  private state: ModelHubMonitorState = {
    catalog: null,
    loading: false,
    jobsByItemId: {},
    bundleQueue: null,
    errorMsg: null,
  };

  private readonly stateListeners = new Set<StateListener>();
  private readonly catalogListeners = new Set<CatalogListener>();
  private readonly visionListeners = new Set<VisionListener>();
  private readonly sseUnsubs = new Map<string, () => void>();
  private readonly jobWaiters = new Map<string, Array<(ev: ModelHubJobEvent) => void>>();
  private fetchSeq = 0;
  private lastCatalogParams: ModelHubCatalogParams | undefined;
  private bundleCancelRequested = false;
  private activeBundleJobId: string | null = null;

  constructor(deps: ModelHubMonitorDeps) {
    this.deps = deps;
  }

  getState(): ModelHubMonitorState {
    return this.state;
  }

  subscribe(listener: StateListener): () => void {
    this.stateListeners.add(listener);
    listener(this.state);
    return () => {
      this.stateListeners.delete(listener);
    };
  }

  onCatalogUpdated(listener: CatalogListener): () => void {
    this.catalogListeners.add(listener);
    return () => {
      this.catalogListeners.delete(listener);
    };
  }

  onVisionStatusRefreshed(listener: VisionListener): () => void {
    this.visionListeners.add(listener);
    return () => {
      this.visionListeners.delete(listener);
    };
  }

  private setState(patch: Partial<ModelHubMonitorState>): void {
    this.state = { ...this.state, ...patch };
    for (const listener of this.stateListeners) {
      listener(this.state);
    }
  }

  private resolveJobWaiters(jobId: string, ev: ModelHubJobEvent): void {
    const waiters = this.jobWaiters.get(jobId);
    if (!waiters || waiters.length === 0) return;
    this.jobWaiters.delete(jobId);
    for (const resolve of waiters) {
      resolve(ev);
    }
  }

  private waitForJobCompletion(jobId: string): Promise<ModelHubJobEvent> {
    const existing = Object.values(this.state.jobsByItemId).find((j) => j.job_id === jobId);
    if (existing && existing.done) {
      return Promise.resolve(existing);
    }
    return new Promise<ModelHubJobEvent>((resolve) => {
      const list = this.jobWaiters.get(jobId) ?? [];
      list.push(resolve);
      this.jobWaiters.set(jobId, list);
    });
  }

  private closeJobStream(jobId: string): void {
    const unsub = this.sseUnsubs.get(jobId);
    if (unsub) {
      this.sseUnsubs.delete(jobId);
      try {
        unsub();
      } catch {
        // Ignore already-aborted fetch stream
      }
    }
  }

  private syncCatalogSideEffects(data: ModelHubCatalogSnapshot, refreshVision: boolean): void {
    this.deps.syncSpeechFlags(data);

    for (const listener of this.catalogListeners) {
      listener(data);
    }

    if (refreshVision) {
      void this.deps
        .getVisionStatus()
        .then((st) => {
          if (!st) return;
          for (const listener of this.visionListeners) {
            listener(st);
          }
        })
        .catch(() => {
          // Sidecar may still be booting; stay silent
        });
    }
  }

  private attachJobStream(jobId: string, itemId: string, opts?: { skipAutoRefresh?: boolean }): void {
    if (!jobId || this.sseUnsubs.has(jobId)) return;

    const unsub = this.deps.subscribeModelHubJob(
      jobId,
      (rawEv) => {
        const ev = normalizeJobEvent(rawEv);
        this.setState({
          jobsByItemId: {
            ...this.state.jobsByItemId,
            [ev.item_id || itemId]: ev,
          },
          ...(ev.done && ev.error && !ev.cancelled ? { errorMsg: ev.error } : {}),
        });

        if (ev.done) {
          this.closeJobStream(jobId);
          if (ev.catalog && !opts?.skipAutoRefresh) {
            this.setState({ catalog: ev.catalog });
            this.syncCatalogSideEffects(ev.catalog, true);
          } else if (!opts?.skipAutoRefresh) {
            void this.refreshCatalog(true, { silent: true, refreshVision: true });
          }
          this.resolveJobWaiters(jobId, ev);
        }
      },
      (err) => {
        this.closeJobStream(jobId);
        const prev = this.state.jobsByItemId[itemId];
        const failedEv: ModelHubJobEvent = {
          ...(prev ?? {
            job_id: jobId,
            item_id: itemId,
            percent: 0,
            progress: 0,
            downloaded_mb: 0,
            total_mb: 0,
            eta_s: null,
            message: '',
            cancelled: false,
          }),
          done: true,
          status: 'error',
          stage: 'error',
          error: err,
        };
        if (prev && !prev.done) {
          this.setState({
            errorMsg: err,
            jobsByItemId: {
              ...this.state.jobsByItemId,
              [itemId]: failedEv,
            },
          });
        }
        this.resolveJobWaiters(jobId, failedEv);
      },
    );

    this.sseUnsubs.set(jobId, unsub);
  }

  async refreshCatalog(
    force = false,
    opts?: {
      silent?: boolean;
      offlineMessage?: string;
      refreshVision?: boolean;
      params?: ModelHubCatalogParams;
    },
  ): Promise<ModelHubCatalogSnapshot | null> {
    if (opts?.params) {
      this.lastCatalogParams = { ...this.lastCatalogParams, ...opts.params };
    }
    const seq = ++this.fetchSeq;
    if (!opts?.silent) {
      this.setState({ loading: true });
    }

    let data: ModelHubCatalogSnapshot | null = null;
    try {
      data = await this.deps.getModelHubCatalog(force, this.lastCatalogParams);
    } catch {
      data = null;
    }

    if (seq !== this.fetchSeq) return data;

    if (!data) {
      this.setState({
        loading: false,
        ...(opts?.silent ? {} : { errorMsg: opts?.offlineMessage ?? this.state.errorMsg }),
      });
      return null;
    }

    const nextJobs: Record<string, ModelHubJobEvent> = { ...this.state.jobsByItemId };
    for (const item of data.items) {
      if (item.active_job && !isTerminalJob(item.active_job)) {
        const normalized = normalizeJobEvent(item.active_job);
        nextJobs[item.id] = normalized;
        this.attachJobStream(normalized.job_id, item.id);
      } else if (nextJobs[item.id] && !nextJobs[item.id].done && !this.sseUnsubs.has(nextJobs[item.id].job_id)) {
        delete nextJobs[item.id];
      }
    }

    this.setState({
      catalog: data,
      loading: false,
      jobsByItemId: nextJobs,
      errorMsg: null,
    });
    this.syncCatalogSideEffects(data, Boolean(opts?.refreshVision));
    return data;
  }

  async startInstall(item: ModelHubItem, repair = false): Promise<void> {
    this.setState({ errorMsg: null });
    const { job_id } = repair
      ? await this.deps.repairModelHubItem(item.id)
      : await this.deps.installModelHubItem(item.id);

    const existing = this.state.jobsByItemId[item.id];
    if (!existing || existing.job_id !== job_id || existing.done) {
      this.setState({
        jobsByItemId: {
          ...this.state.jobsByItemId,
          [item.id]: {
            job_id,
            item_id: item.id,
            status: 'queued',
            stage: 'queued',
            progress: 2,
            percent: 2,
            downloaded_mb: 0,
            total_mb: item.size_mb,
            eta_s: null,
            message: '',
            done: false,
            cancelled: false,
            error: null,
          },
        },
      });
    }

    this.attachJobStream(job_id, item.id);
  }

  async startBundleInstall(itemIds: string[]): Promise<ModelHubBundleQueueState> {
    if (this.state.bundleQueue?.active) {
      return this.state.bundleQueue;
    }

    const uniqueIds = Array.from(new Set(itemIds.filter((id) => Boolean(id && id.trim()))));
    const catalogItemsById = new Map((this.state.catalog?.items ?? []).map((it) => [it.id, it]));
    const skippedItemIds: string[] = [];
    const pendingIds: string[] = [];

    for (const id of uniqueIds) {
      if (catalogItemsById.get(id)?.installed) {
        skippedItemIds.push(id);
      } else {
        pendingIds.push(id);
      }
    }

    if (pendingIds.length === 0) {
      const doneState: ModelHubBundleQueueState = {
        active: false,
        cancelled: false,
        total: 0,
        completed: 0,
        currentIndex: 0,
        currentItemId: null,
        itemIds: [],
        skippedItemIds,
        succeededItemIds: [],
        failedItems: [],
      };
      this.setState({ bundleQueue: doneState, errorMsg: null });
      return doneState;
    }

    this.bundleCancelRequested = false;
    this.activeBundleJobId = null;

    let queueState: ModelHubBundleQueueState = {
      active: true,
      cancelled: false,
      total: pendingIds.length,
      completed: 0,
      currentIndex: 1,
      currentItemId: pendingIds[0],
      itemIds: pendingIds,
      skippedItemIds,
      succeededItemIds: [],
      failedItems: [],
    };
    this.setState({ bundleQueue: queueState, errorMsg: null });

    for (let i = 0; i < pendingIds.length; i++) {
      if (this.bundleCancelRequested) {
        queueState = { ...queueState, cancelled: true };
        break;
      }

      const itemId = pendingIds[i];
      const latestItem = this.state.catalog?.items.find((it) => it.id === itemId);
      if (latestItem?.installed) {
        queueState = {
          ...queueState,
          currentIndex: i + 1,
          currentItemId: itemId,
          skippedItemIds: [...queueState.skippedItemIds, itemId],
          completed: i + 1,
        };
        this.setState({ bundleQueue: queueState });
        continue;
      }

      queueState = {
        ...queueState,
        currentIndex: i + 1,
        currentItemId: itemId,
      };
      this.setState({ bundleQueue: queueState });

      try {
        const { job_id } = await this.deps.installModelHubItem(itemId);
        this.activeBundleJobId = job_id;
        this.setState({
          jobsByItemId: {
            ...this.state.jobsByItemId,
            [itemId]: {
              job_id,
              item_id: itemId,
              status: 'queued',
              stage: 'queued',
              progress: 2,
              percent: 2,
              downloaded_mb: 0,
              total_mb: latestItem?.size_mb ?? 0,
              eta_s: null,
              message: '',
              done: false,
              cancelled: false,
              error: null,
            },
          },
        });
        this.attachJobStream(job_id, itemId, { skipAutoRefresh: true });
        const finalEv = await this.waitForJobCompletion(job_id);
        this.activeBundleJobId = null;

        if (this.bundleCancelRequested || finalEv.cancelled || finalEv.stage === 'cancelled') {
          queueState = { ...queueState, cancelled: true };
          this.setState({ bundleQueue: queueState });
          break;
        }
        if (finalEv.error || finalEv.stage === 'error') {
          queueState = {
            ...queueState,
            completed: i + 1,
            failedItems: [...queueState.failedItems, { itemId, error: finalEv.error || 'install_failed' }],
          };
        } else {
          queueState = {
            ...queueState,
            completed: i + 1,
            succeededItemIds: [...queueState.succeededItemIds, itemId],
          };
        }
        this.setState({ bundleQueue: queueState });
      } catch (err: any) {
        this.activeBundleJobId = null;
        if (this.bundleCancelRequested) {
          queueState = { ...queueState, cancelled: true };
          this.setState({ bundleQueue: queueState });
          break;
        }
        queueState = {
          ...queueState,
          completed: i + 1,
          failedItems: [
            ...queueState.failedItems,
            { itemId, error: err?.message || 'install_request_failed' },
          ],
        };
        this.setState({ bundleQueue: queueState });
      }
    }

    const finalState: ModelHubBundleQueueState = {
      ...queueState,
      active: false,
      currentItemId: null,
    };
    this.setState({ bundleQueue: finalState });
    await this.refreshCatalog(true, { silent: true, refreshVision: true });
    return finalState;
  }

  async cancelBundle(): Promise<boolean> {
    if (!this.state.bundleQueue?.active) {
      return false;
    }
    this.bundleCancelRequested = true;
    this.setState({
      bundleQueue: {
        ...this.state.bundleQueue,
        cancelled: true,
      },
    });
    if (this.activeBundleJobId) {
      try {
        await this.deps.cancelModelHubJob(this.activeBundleJobId);
      } catch {
        // Best-effort cancel
      }
    }
    return true;
  }

  async cancelJob(jobId: string): Promise<boolean> {
    return this.deps.cancelModelHubJob(jobId);
  }

  async deleteWeights(itemId: string): Promise<void> {
    this.setState({ errorMsg: null });
    await this.deps.deleteModelHubWeights(itemId);
    await this.refreshCatalog(true, { refreshVision: true });
  }

  async updateMirror(hfEndpoint: string | null): Promise<ModelHubCatalogSnapshot> {
    const data = await this.deps.updateModelHubMirror(hfEndpoint);
    this.setState({ catalog: data });
    this.syncCatalogSideEffects(data, false);
    return data;
  }

  clearError(): void {
    if (this.state.errorMsg !== null) {
      this.setState({ errorMsg: null });
    }
  }
}
