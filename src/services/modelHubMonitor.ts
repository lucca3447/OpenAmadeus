import { BackendService } from './backendService';
import { SpeechService } from './speechService';
import { ModelHubMonitor, type ModelHubMonitorDeps } from './modelHubMonitorCore';

export {
  ModelHubMonitor,
  type ModelHubBundleQueueState,
  type ModelHubMonitorDeps,
  type ModelHubMonitorState,
} from './modelHubMonitorCore';

const DEFAULT_DEPS: ModelHubMonitorDeps = {
  getModelHubCatalog: (force, params) => BackendService.getModelHubCatalog(force, params),
  installModelHubItem: (itemId) => BackendService.installModelHubItem(itemId),
  repairModelHubItem: (itemId) => BackendService.repairModelHubItem(itemId),
  cancelModelHubJob: (jobId) => BackendService.cancelModelHubJob(jobId),
  deleteModelHubWeights: (itemId) => BackendService.deleteModelHubWeights(itemId),
  updateModelHubMirror: (hfEndpoint) => BackendService.updateModelHubMirror(hfEndpoint),
  subscribeModelHubJob: (jobId, onEvent, onError) => BackendService.subscribeModelHubJob(jobId, onEvent, onError),
  getVisionStatus: () => BackendService.getVisionStatus(),
  syncSpeechFlags: (data) => {
    const localStt = data.items.find((i) => i.id === 'whisper_local')?.installed ?? false;
    SpeechService.setLocalSttAvailable(localStt);
    const lipsyncReady = data.items.find((i) => i.id === 'lipsync_2d')?.installed ?? false;
    SpeechService.setLipSync2dAvailable(lipsyncReady);
    const callableReady = data.items.find((i) => i.id === 'callable_lipsync_tiny')?.installed ?? false;
    SpeechService.setCallableLipsyncAvailable(callableReady);
  },
};

export const modelHubMonitor = new ModelHubMonitor(DEFAULT_DEPS);
