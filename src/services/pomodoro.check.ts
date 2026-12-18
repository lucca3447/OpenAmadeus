import assert from 'node:assert/strict';
import {
  advancePomodoroPhase,
  createPomodoroState,
  formatPomodoroClock,
  startPomodoroFocus,
} from './pomodoro.ts';

assert.equal(formatPomodoroClock(25 * 60), '25:00');
assert.equal(formatPomodoroClock(65), '01:05');
assert.equal(formatPomodoroClock(-5), '00:00');

let st = createPomodoroState('25/5');
assert.equal(st.phase, 'idle');
assert.equal(st.remainingSec, 1500);

st = startPomodoroFocus(st);
assert.equal(st.phase, 'focus');

// Cycles 1..3 go to short_break, cycle 4 goes to long_break
for (let i = 1; i <= 3; i++) {
  const toBreak = advancePomodoroPhase(st);
  assert.equal(toBreak.transition, 'to_break');
  assert.equal(toBreak.next.phase, 'short_break');
  assert.equal(toBreak.next.remainingSec, 300);
  assert.equal(toBreak.next.completedFocusCycles, i);

  const toFocus = advancePomodoroPhase(toBreak.next);
  assert.equal(toFocus.transition, 'to_focus');
  assert.equal(toFocus.next.phase, 'focus');
  st = toFocus.next;
}

const fourth = advancePomodoroPhase(st);
assert.equal(fourth.next.phase, 'long_break');
assert.equal(fourth.next.remainingSec, 900);
assert.equal(fourth.next.completedFocusCycles, 4);

console.log('pomodoro.check.ts OK');
