// Opening this page reloads the unpacked extension, unless a player is open.
// Used once to load DevAutoReload into a browser that still runs older code;
// after that the extension reloads itself on every commit.
import {DevAutoReload} from './background/DevAutoReload.mjs';

const status = document.getElementById('status');
if (await DevAutoReload.isBusy()) {
  status.textContent = 'A FastStream player is open. Close it, then reload this page.';
} else {
  chrome.runtime.reload();
}
