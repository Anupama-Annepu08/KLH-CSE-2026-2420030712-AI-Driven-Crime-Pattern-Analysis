// Tracks the last time any dashboard request succeeded (shown in the top bar).
let lastSync = null;
const listeners = new Set();

export function markSync() {
  lastSync = new Date();
  listeners.forEach((fn) => fn());
}
export function subscribeSync(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}
export function getLastSync() {
  return lastSync;
}
