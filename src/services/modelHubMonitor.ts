import {
  BackendService,
  type ModelHubCatalogSnapshot,
  type ModelHubItem,
  type ModelHubJobEvent,
  type VisionStatusSnapshot,
} from './backendService';
import { SpeechService } from './speechService';

export interface ModelHubMonitorState {
  catalog: ModelHubCatalogSnapshot | null;
  loading: boolean;
  jobsByItemId: Record<string, ModelHubJobEvent>;
  errorMsg: string | null;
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
 * Lightweight singleton monitor above SettingsModal so Model Hub downloads, SSE
 * progress streams, SpeechService flags, and VisionStatus refreshes survive modal
 * close / tab switches without ever cancelling backend jobs.
 */
class ModelHubMonitor {
  private state: ModelHubMonitorState = {
    catalog: null,
    loading: false,
    jobsByItemId: {},
    errorMsg: null,
  };

  private readonly stateListeners = new Set<StateListener>();
  private readonly catalogListeners = new Set<CatalogListener>();
  private readonly visionListeners = new Set<VisionListener>();
  private readonly sseUnsubs = new Map<string, () => void>();
  private fetchSeq = 0;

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
    const localStt = data.items.find((i) => i.id === 'whisper_local')?.installed ?? false;
    SpeechService.setLocalSttAvailable(localStt);
    const lipsyncReady = data.items.find((i) => i.id === 'lipsync_2d')?.installed ?? false;
    SpeechService.setLipSync2dAvailable(lipsyncReady);
    const callableReady = data.items.find((i) => i.id === 'callable_lipsync_tiny')?.installed ?? false;
    SpeechService.setCallableLipsyncAvailable(callableReady);

    for (const listener of this.catalogListeners) {
      listener(data);
    }

    if (refreshVision) {
      void BackendService.getVisionStatus()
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

  private attachJobStream(jobId: string, itemId: string): void {
    if (!jobId || this.sseUnsubs.has(jobId)) return;

    const unsub = BackendService.subscribeModelHubJob(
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
          if (ev.catalog) {
            this.setState({ catalog: ev.catalog });
            this.syncCatalogSideEffects(ev.catalog, true);
          } else {
            void this.refreshCatalog(true, { silent: true, refreshVision: true });
          }
        }
      },
      (err) => {
        this.closeJobStream(jobId);
        const prev = this.state.jobsByItemId[itemId];
        if (prev && !prev.done) {
          this.setState({
            errorMsg: err,
            jobsByItemId: {
              ...this.state.jobsByItemId,
              [itemId]: {
                ...prev,
                done: true,
                status: 'error',
                stage: 'error',
                error: err,
              },
            },
          });
        }
      },
    );

    this.sseUnsubs.set(jobId, unsub);
  }

  async refreshCatalog(
    force = false,
    opts?: { silent?: boolean; offlineMessage?: string; refreshVision?: boolean },
  ): Promise<ModelHubCatalogSnapshot | null> {
    const seq = ++this.fetchSeq;
    if (!opts?.silent) {
      this.setState({ loading: true });
    }

    let data: ModelHubCatalogSnapshot | null = null;
    try {
      data = await BackendService.getModelHubCatalog(force);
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
    const activeJobIds = new Set<string>();

    for (const item of data.items) {
      if (item.active_job && !isTerminalJob(item.active_job)) {
        const normalized = normalizeJobEvent(item.active_job);
        nextJobs[item.id] = normalized;
        activeJobIds.add(normalized.job_id);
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
      ? await BackendService.repairModelHubItem(item.id)
      : await BackendService.installModelHubItem(item.id);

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

  async cancelJob(jobId: string): Promise<boolean> {
    return BackendService.cancelModelHubJob(jobId);
  }

  async deleteWeights(itemId: string): Promise<void> {
    this.setState({ errorMsg: null });
    await BackendService.deleteModelHubWeights(itemId);
    await this.refreshCatalog(true, { refreshVision: true });
  }

  async updateMirror(hfEndpoint: string | null): Promise<ModelHubCatalogSnapshot> {
    const data = await BackendService.updateModelHubMirror(hfEndpoint);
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

export const modelHubMonitor = new ModelHubMonitor();
