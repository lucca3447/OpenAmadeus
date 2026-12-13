const { contextBridge, ipcRenderer } = require('electron');

const ALLOWED_INVOKE_CHANNELS = new Set([
  'get_backend_port',
  'get_floating_mode',
  'set_floating_mode',
  'get_floating_size',
  'set_floating_size',
  'set_always_on_top',
  'get_click_through',
  'set_click_through',
  'update_interactive_rects',
  'set_close_to_tray',
  'set_global_ptt_shortcut',
  'pick_folder_dialog',
  'list_desktop_sources',
  'select_desktop_source',
  'hide_window',
  'open_logs_folder',
  'companion_publish',
  'companion_command',
  'companion_reply',
]);

const ALLOWED_EVENT_CHANNELS = new Set([
  'amadeus://floating-mode',
  'amadeus://floating-size',
  'amadeus://click-through',
  'amadeus://boot-progress',
  'amadeus://global-ptt',
  'amadeus://companion-state',
  'amadeus://companion-command',
]);

contextBridge.exposeInMainWorld('amadeusDesktop', {
  platform: process.platform,
  invoke: (cmd: string, args?: Record<string, unknown>) => {
    if (!ALLOWED_INVOKE_CHANNELS.has(cmd)) {
      return Promise.reject(new Error(`Blocked IPC command: ${cmd}`));
    }
    return ipcRenderer.invoke(cmd, args ?? {});
  },
  onEvent: (eventName: string, handler: (payload: unknown) => void) => {
    if (!ALLOWED_EVENT_CHANNELS.has(eventName)) {
      return () => {};
    }
    const listener = (_event: unknown, payload: unknown) => {
      handler(payload);
    };
    ipcRenderer.on(eventName, listener);
    return () => {
      ipcRenderer.removeListener(eventName, listener);
    };
  },
});
