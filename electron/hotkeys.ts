import { globalShortcut } from 'electron';
import { normalizeAccelerator } from './sidecarHelpers.js';

export const DEFAULT_PTT_SHORTCUT = 'CommandOrControl+Shift+Space';

export function registerGlobalPtt(
  shortcutStr: string,
  onTrigger: () => void
): { ok: boolean; error?: string } {
  const accel = normalizeAccelerator(shortcutStr);
  if (!accel) {
    return { ok: false, error: 'Atalho Push-to-Talk vazio.' };
  }
  globalShortcut.unregisterAll();
  const registered = globalShortcut.register(accel, () => {
    // shortcut: Electron globalShortcut only emits key-down (no key-up), so PTT acts as a toggle.
    onTrigger();
  });
  if (!registered) {
    return { ok: false, error: `Falha ao registrar atalho global '${accel}'.` };
  }
  return { ok: true };
}
