// Auto-update for unpacked (developer-mode) installs.
//
// The git hooks in .githooks/ write chrome/dev-build.txt (commit hash + time) after
// every commit, pull, checkout and rebase. This module remembers the stamp the
// extension was loaded with and calls chrome.runtime.reload() when the file on disk
// changes, so the browser runs the newest commit without a manual reload.
// Store installs (installType 'normal') never run it, and packaged builds do not
// contain dev-build.txt, so the stamp stays empty there.

const STAMP_FILE = 'dev-build.txt';
// Stamp the running code was loaded with. storage.session is cleared on every extension
// reload, but survives the service worker sleeping and waking up.
const SESSION_KEY = 'devAutoReloadLoadedStamp';
// How often to look at the file while the service worker is awake. It also checks on
// every wake-up, and it wakes on any page load (webRequest listeners).
const CHECK_INTERVAL_MS = 10000;
// A reload closes every extension page, so it waits while one of these is open.
const BUSY_PAGES = ['player/index.html'];

export class DevAutoReload {
  static async start() {
    try {
      const self = await chrome.management.getSelf();
      if (self.installType !== 'development') return;
    } catch (e) {
      return;
    }

    const stored = await chrome.storage.session.get(SESSION_KEY);
    let loadedStamp = stored[SESSION_KEY];
    if (loadedStamp === undefined) {
      // First start after (re)load: the code on disk is the code that is running.
      loadedStamp = await DevAutoReload.readStamp();
      await chrome.storage.session.set({[SESSION_KEY]: loadedStamp});
      // Persisted record of the last load, so you can check which build the browser runs.
      await chrome.storage.local.set({devAutoReloadLoaded: {stamp: loadedStamp, at: new Date().toISOString()}});
    }

    const check = async () => {
      const current = await DevAutoReload.readStamp();
      if (!current || current === loadedStamp) return;
      if (await DevAutoReload.isBusy()) {
        console.log('[DevAutoReload] new build on disk, waiting until no player is open');
        return;
      }
      console.log('[DevAutoReload] reloading for build', current);
      chrome.runtime.reload();
    };
    await check();
    setInterval(check, CHECK_INTERVAL_MS);
  }

  static async readStamp() {
    try {
      const res = await fetch(chrome.runtime.getURL(STAMP_FILE), {cache: 'no-store'});
      return res.ok ? (await res.text()).trim() : '';
    } catch (e) {
      return '';
    }
  }

  // True while a player is open in a tab or in an iframe on a website.
  static async isBusy() {
    if (!chrome.runtime.getContexts) return false;
    const contexts = await chrome.runtime.getContexts({contextTypes: ['TAB']});
    return contexts.some((c) => BUSY_PAGES.some((page) => String(c.documentUrl || '').includes(page)));
  }
}
