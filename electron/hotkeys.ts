import { globalShortcut } from 'electron';
import { normalizeAccelerator } from './sidecarHelpers.js';

export const DEFAULT_PTT_SHORTCUT = 'CommandOrControl+Shift+Space';
export const TOGGLE_COMPANION_SHORTCUT = 'CommandOrControl+Shift+M';

let currentPttAccel: string | null = null;
let currentCompanionAccel: string | null = null;

export function registerGlobalPtt(
  shortcutStr: string,
  onTrigger: () => void
): { ok: boolean; error?: string } {
  const accel = normalizeAccelerator(shortcutStr);
  if (!accel) {
    return { ok: false, error: 'Atalho Push-to-Talk vazio.' };
  }
  if (currentPttAccel) {
    globalShortcut.unregister(currentPttAccel);
    currentPttAccel = null;
  }
  const registered = globalShortcut.register(accel, () => {
    // shortcut: Electron globalShortcut only emits key-down (no key-up), so PTT acts as a toggle.
    onTrigger();
  });
  if (!registered) {
    return { ok: false, error: `Falha ao registrar atalho global '${accel}'.` };
  }
  currentPttAccel = accel;
  return { ok: true };
}

export function registerCompanionToggleShortcut(onToggle: () => void): boolean {
  if (currentCompanionAccel) {
    globalShortcut.unregister(currentCompanionAccel);
    currentCompanionAccel = null;
  }
  const registered = globalShortcut.register(TOGGLE_COMPANION_SHORTCUT, onToggle);
  if (registered) {
    currentCompanionAccel = TOGGLE_COMPANION_SHORTCUT;
  }
  return registered;
}
