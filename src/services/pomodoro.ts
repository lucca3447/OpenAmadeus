/**
 * Pure Pomodoro companion timer state machine (zero DOM/React dependencies).
 */

export type PomodoroPhase = 'idle' | 'focus' | 'short_break' | 'long_break';
export type PomodoroPresetId = '25/5' | '50/10';

export interface PomodoroPreset {
  id: PomodoroPresetId;
  focusSec: number;
  shortBreakSec: number;
  longBreakSec: number;
  cyclesBeforeLongBreak: number;
}

export const POMODORO_PRESETS: Record<PomodoroPresetId, PomodoroPreset> = {
  '25/5': {
    id: '25/5',
    focusSec: 25 * 60,
    shortBreakSec: 5 * 60,
    longBreakSec: 15 * 60,
    cyclesBeforeLongBreak: 4,
  },
  '50/10': {
    id: '50/10',
    focusSec: 50 * 60,
    shortBreakSec: 10 * 60,
    longBreakSec: 20 * 60,
    cyclesBeforeLongBreak: 4,
  },
};

export interface PomodoroState {
  phase: PomodoroPhase;
  presetId: PomodoroPresetId;
  remainingSec: number;
  isPaused: boolean;
  completedFocusCycles: number;
}

export function createPomodoroState(presetId: PomodoroPresetId = '25/5'): PomodoroState {
  return {
    phase: 'idle',
    presetId,
    remainingSec: POMODORO_PRESETS[presetId].focusSec,
    isPaused: false,
    completedFocusCycles: 0,
  };
}

export function startPomodoroFocus(state: PomodoroState): PomodoroState {
  const preset = POMODORO_PRESETS[state.presetId];
  return {
    ...state,
    phase: 'focus',
    remainingSec: preset.focusSec,
    isPaused: false,
  };
}

export function advancePomodoroPhase(state: PomodoroState): {
  next: PomodoroState;
  transition: 'to_break' | 'to_focus';
} {
  const preset = POMODORO_PRESETS[state.presetId];
  if (state.phase === 'focus') {
    const completed = state.completedFocusCycles + 1;
    const isLong = completed % preset.cyclesBeforeLongBreak === 0;
    return {
      next: {
        ...state,
        phase: isLong ? 'long_break' : 'short_break',
        remainingSec: isLong ? preset.longBreakSec : preset.shortBreakSec,
        isPaused: false,
        completedFocusCycles: completed,
      },
      transition: 'to_break',
    };
  }

  return {
    next: {
      ...state,
      phase: 'focus',
      remainingSec: preset.focusSec,
      isPaused: false,
    },
    transition: 'to_focus',
  };
}

export function formatPomodoroClock(totalSec: number): string {
  const clamped = Math.max(0, Math.floor(totalSec));
  const mins = Math.floor(clamped / 60);
  const secs = clamped % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}
