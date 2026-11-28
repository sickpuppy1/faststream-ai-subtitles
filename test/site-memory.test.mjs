import {test} from 'node:test';
import assert from 'node:assert/strict';
import {forgetSite, rememberSite, siteEntryFor} from '../chrome/background/SiteMemory.mjs';

// Same matching the background script does for `~regex` entries.
const matches = (entry, url) => new RegExp(entry.slice(1)).test(url);

test('siteEntryFor matches every page on the same hostname, http or https, any port', () => {
  const entry = siteEntryFor('https://www.Example.com/watch?v=1#t=3');
  assert.equal(entry, '~^https?://www\\.example\\.com(:\\d+)?/');
  assert.ok(matches(entry, 'https://www.example.com/'));
  assert.ok(matches(entry, 'http://www.example.com/a/b?c=d'));
  assert.ok(matches(entry, 'https://www.example.com:8443/x'));
});

test('siteEntryFor does not match other hosts, subdomains or look-alikes', () => {
  const entry = siteEntryFor('https://www.example.com/');
  assert.ok(!matches(entry, 'https://video.example.com/'));
  assert.ok(!matches(entry, 'https://example.com/'));
  assert.ok(!matches(entry, 'https://www.example.com.evil.net/'));
  assert.ok(!matches(entry, 'https://wwwXexampleYcom/')); // dots are escaped
  assert.ok(!matches(entry, 'https://evil.net/?u=https://www.example.com/'));
});

test('siteEntryFor rejects non-web URLs and garbage', () => {
  for (const url of ['chrome://extensions/', 'about:blank', 'file:///tmp/a.mp4', 'chrome-extension://abc/x.html', 'not a url', '', undefined]) {
    assert.equal(siteEntryFor(url), null, String(url));
  }
});

test('siteEntryFor handles IPs and localhost', () => {
  assert.ok(matches(siteEntryFor('http://192.168.1.5:8080/v'), 'http://192.168.1.5:8080/other'));
  assert.ok(!matches(siteEntryFor('http://192.168.1.5/'), 'http://192.168.1.50/'));
  assert.ok(matches(siteEntryFor('http://localhost:8765/site/a.html'), 'http://localhost:8765/b'));
  assert.ok(matches(siteEntryFor('http://[::1]:8000/a'), 'http://[::1]:8000/b'));
});

test('rememberSite appends once and never mutates the input', () => {
  const start = ['https://kept.com/'];
  const a = rememberSite(start, 'https://site.com/page');
  assert.equal(a.changed, true);
  assert.deepEqual(a.list, ['https://kept.com/', siteEntryFor('https://site.com/')]);
  assert.deepEqual(start, ['https://kept.com/']);
  const b = rememberSite(a.list, 'http://site.com/other');
  assert.equal(b.changed, false);
  assert.equal(b.list, a.list);
});

test('rememberSite removes a matching ! exclusion for the same site', () => {
  const entry = siteEntryFor('https://site.com/');
  const r = rememberSite(['!' + entry, 'x'], 'https://site.com/v');
  assert.deepEqual(r.list, ['x', entry]);
  assert.equal(r.changed, true);
});

test('rememberSite ignores non-web URLs and bad lists', () => {
  assert.deepEqual(rememberSite(['a'], 'chrome://newtab/'), {list: ['a'], changed: false});
  assert.deepEqual(rememberSite(undefined, 'https://s.com/').list, [siteEntryFor('https://s.com/')]);
});

test('forgetSite removes only the generated entry, leaving hand-written rules', () => {
  const entry = siteEntryFor('https://site.com/');
  const list = ['https://site.com/', '~site', entry, 'other'];
  const r = forgetSite(list, 'https://site.com/watch');
  assert.equal(r.changed, true);
  assert.deepEqual(r.list, ['https://site.com/', '~site', 'other']);
  assert.deepEqual(forgetSite(r.list, 'https://site.com/'), {list: r.list, changed: false});
  assert.deepEqual(forgetSite(list, 'about:blank'), {list, changed: false});
});
