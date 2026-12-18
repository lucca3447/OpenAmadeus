import { useEffect, useRef, useState } from 'react';
import {
  BackendHealth,
  BackendService,
  type DesktopSensorsSnapshot,
} from '../services/backendService';

const POLL_INTERVAL_MS = 7_000;

interface UseDesktopSensorsParams {
  callState: 'incoming' | 'connected' | 'disconnected';
  backendHealth: BackendHealth | null;
  autoPauseGames: boolean;
  musicSensorEnabled: boolean;
}

export interface DesktopSensorsState {
  isGamePaused: boolean;
  gameState: string | null;
  vramReleased: boolean;
  nowPlaying: string | null;
  media: DesktopSensorsSnapshot['media'] | null;
}

export function useDesktopSensors({
  callState,
  backendHealth,
  autoPauseGames,
  musicSensorEnabled,
}: UseDesktopSensorsParams): DesktopSensorsState {
  const [isGamePaused, setIsGamePaused] = useState(false);
  const [gameState, setGameState] = useState<string | null>(null);
  const [vramReleased, setVramReleased] = useState(false);
  const [nowPlaying, setNowPlaying] = useState<string | null>(null);
  const [media, setMedia] = useState<DesktopSensorsSnapshot['media'] | null>(null);

  const wasGameActiveRef = useRef(false);

  useEffect(() => {
    if (callState !== 'connected' || !backendHealth || (!autoPauseGames && !musicSensorEnabled)) {
      wasGameActiveRef.current = false;
      setIsGamePaused(false);
      setGameState(null);
      setVramReleased(false);
      if (!musicSensorEnabled) {
        setNowPlaying(null);
        setMedia(null);
      }
      return;
    }

    let cancelled = false;
    let inFlight = false;

    const poll = async () => {
      if (cancelled || inFlight) return;
      inFlight = true;
      try {
        const snap = await BackendService.getSensorsContext({
          includeBusy: true,
          includeMedia: musicSensorEnabled,
        });
        if (cancelled || !snap) return;

        const gameActive = autoPauseGames && Boolean(snap.gameMode?.active);
        setGameState(snap.gameMode?.state ?? null);
        setIsGamePaused(gameActive);

        if (gameActive && !wasGameActiveRef.current) {
          wasGameActiveRef.current = true;
          const unloaded = await BackendService.releaseVramForGameMode();
          if (!cancelled) {
            setVramReleased(true);
            if (unloaded.length > 0) {
              console.info(`[OpenAmadeus] Game mode auto-pause freed VRAM/RAM: ${unloaded.join(', ')}`);
            }
          }
        } else if (!gameActive && wasGameActiveRef.current) {
          wasGameActiveRef.current = false;
          setVramReleased(false);
        }

        if (musicSensorEnabled) {
          setMedia(snap.media ?? null);
          setNowPlaying(snap.nowPlaying ?? null);
        } else {
          setMedia(null);
          setNowPlaying(null);
        }
      } finally {
        inFlight = false;
      }
    };

    void poll();
    const timer = window.setInterval(() => {
      void poll();
    }, POLL_INTERVAL_MS);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [callState, backendHealth, autoPauseGames, musicSensorEnabled]);

  return {
    isGamePaused,
    gameState,
    vramReleased,
    nowPlaying,
    media,
  };
}
