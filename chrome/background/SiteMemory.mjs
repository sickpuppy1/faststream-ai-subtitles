/**
 * Remembers sites the user turned FastStream on for, by storing one regex entry per
 * hostname in the existing "Auto-enable URLs" list (Options.autoEnableURLs).
 * Entries look like `~^https?://www\.example\.com(:\d+)?/` so they match every page on
 * that exact hostname over http or https, and stay visible/editable on the Options page.
 * Pure functions only, so they run under `node --test`.
 */

/**
 * Builds the auto-enable entry for a page URL.
 * @param {string} url - Page URL.
 * @return {string|null} The `~regex` entry, or null for non-web URLs (chrome:, file:, about:, ...).
 */
export function siteEntryFor(url) {
  let parsed;
  try {
    parsed = new URL(url);
  } catch (e) {
    return null;
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;
  // URL() already lowercases the hostname and wraps IPv6 in [] - escape those too.
  const host = parsed.hostname.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  if (!host) return null;
  return `~^https?://${host}(:\\d+)?/`;
}

/**
 * Adds the site of `url` to the list (if not already there).
 * Also drops a `!` exclusion for the same entry, since the user just asked for the site.
 * @param {string[]} list - Current autoEnableURLs.
 * @param {string} url - Page URL the user enabled FastStream on.
 * @return {{list: string[], changed: boolean}} New list (input is not mutated).
 */
export function rememberSite(list, url) {
  const entry = siteEntryFor(url);
  const current = Array.isArray(list) ? list : [];
  if (!entry) return {list: current, changed: false};
  const next = current.filter((e) => e !== '!' + entry);
  if (!next.includes(entry)) next.push(entry);
  const changed = next.length !== current.length || next.some((e, i) => e !== current[i]);
  return {list: changed ? next : current, changed};
}

/**
 * Removes the remembered entry for the site of `url`. Hand-written entries are left alone.
 * @param {string[]} list - Current autoEnableURLs.
 * @param {string} url - Page URL the user turned FastStream off on.
 * @return {{list: string[], changed: boolean}} New list (input is not mutated).
 */
export function forgetSite(list, url) {
  const entry = siteEntryFor(url);
  const current = Array.isArray(list) ? list : [];
  if (!entry || !current.includes(entry)) return {list: current, changed: false};
  return {list: current.filter((e) => e !== entry), changed: true};
}
