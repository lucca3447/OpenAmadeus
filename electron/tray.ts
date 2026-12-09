import { app, Menu, nativeImage, shell, Tray } from 'electron';
import { OverlayController } from './overlay.js';
import { SidecarManager } from './sidecar.js';

export interface TrayController {
  refreshMenu: () => void;
  destroy: () => void;
}

export function setupSystemTray(
  iconPath: string,
  overlay: OverlayController,
  sidecar: SidecarManager,
  onQuit: () => void
): TrayController {
  const icon = nativeImage.createFromPath(iconPath);
  const tray = new Tray(icon);
  tray.setToolTip('OpenAmadeus Companion');

  const refreshMenu = () => {
    const menu = Menu.buildFromTemplate([
      {
        label: 'Abrir Amadeus',
        click: () => overlay.showAndFocus(),
      },
      {
        label: 'Modo Mascote Flutuante',
        type: 'checkbox',
        checked: overlay.isFloatingMode(),
        click: () => {
          overlay.setFloatingMode(!overlay.isFloatingMode());
          refreshMenu();
        },
      },
      {
        label: 'Sempre no Topo',
        type: 'checkbox',
        checked: overlay.isAlwaysOnTop(),
        click: () => {
          overlay.setAlwaysOnTop(!overlay.isAlwaysOnTop());
          refreshMenu();
        },
      },
      {
        label: 'Alternar Click-Through',
        type: 'checkbox',
        checked: overlay.isClickThrough(),
        click: () => {
          overlay.setClickThrough(!overlay.isClickThrough());
          refreshMenu();
        },
      },
      {
        label: 'Liberar VRAM (GPU)',
        click: () => {
          void sidecar.postLocal('/api/voice/hub/unload-vram', 1500);
        },
      },
      {
        label: 'Ocultar para Bandeja',
        click: () => overlay.hide(),
      },
      {
        label: 'Abrir Pasta de Logs',
        click: () => {
          void shell.openPath(sidecar.dataDir);
        },
      },
      { type: 'separator' },
      {
        label: 'Sair',
        click: () => {
          onQuit();
          app.quit();
        },
      },
    ]);
    tray.setContextMenu(menu);
  };

  tray.on('click', () => overlay.showAndFocus());
  refreshMenu();

  return {
    refreshMenu,
    destroy: () => tray.destroy(),
  };
}
