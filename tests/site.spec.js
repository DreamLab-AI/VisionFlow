import AxeBuilder from '@axe-core/playwright';
import { test, expect } from './fixtures/cdp.js';

// Every top-level <section> on the page, in document order.
const sections = [
  'hero',
  'questions',
  'problem',
  'evolution',
  'substrates',
  'stratum',
  'dreaming',
  'guarantees',
  'immersive',
  'broker',
  'economic',
  'sidechains',
  'loom',
  'cases',
  'competitive',
  'scaling',
  'doors',
  'status',
  'estate',
  'repos',
  'contact'
];

test('renders the complete VisionFlow landing page', async ({ page }) => {
  const consoleErrors = [];
  page.on('console', (message) => {
    if (message.type() === 'error') consoleErrors.push(message.text());
  });

  await page.goto('/');
  await expect(page).toHaveTitle(/VisionFlow/);
  await expect(page.getByRole('heading', { level: 1, name: /AI agents.*Human control/i })).toBeVisible();

  for (const section of sections) {
    await expect(page.locator(`section#${section}`), `${section} section`).toHaveCount(1);
  }

  // The page has one decorative WebGL mesh backdrop (static/js/mesh-webgl.js),
  // hidden from assistive technology. The earlier #mesh-canvas and four
  // particle-canvas-* elements were removed in c5ac1da (WASM particles replaced
  // by the WebGL mesh), so none may reappear.
  const mesh = page.locator('canvas#mesh-gl');
  await expect(mesh).toHaveCount(1);
  await expect(mesh).toHaveAttribute('aria-hidden', 'true');
  await expect(page.locator('canvas')).toHaveCount(1);
  await expect(mesh).toHaveClass(/ready/);
  expect(consoleErrors).toEqual([]);
});

test('navigation exposes all primary page sections', async ({ page }) => {
  await page.goto('/');

  const expectedLinks = [
    ['Architecture', '#substrates'],
    ['Use cases', '#cases'],
    ['Project status', '#status'],
    ['Repositories', '#repos'],
    ['Contact', '#contact']
  ];

  for (const [name, href] of expectedLinks) {
    const link = page.locator(`#nav-links a[href="${href}"]`);
    await expect(link, `${name} nav link`).toHaveCount(1);
    await expect(link).toContainText(name);
    await expect(page.locator(href), `${name} target`).toHaveCount(1);
  }
});

test('section index follows document order, restores focus and navigates', async ({ page }) => {
  await page.goto('/');
  const toggle = page.getByRole('button', { name: /toggle navigation/i });
  const overlay = page.locator('#m-index');
  await expect(overlay).toBeHidden();
  await toggle.click();
  await expect(overlay).toBeVisible();
  await expect(toggle).toHaveAttribute('aria-expanded', 'true');
  const rows = overlay.locator('a.m-index-row');
  await expect(rows).toHaveCount(sections.length);
  expect(await rows.evaluateAll(links => links.map(link => link.hash.slice(1)))).toEqual(sections);
  await page.keyboard.press('Escape');
  await expect(toggle).toBeFocused();
  await toggle.click();
  await overlay.locator('a[href="#evolution"]').click();
  await expect(overlay).toBeHidden();
  await expect(toggle).toHaveAttribute('aria-expanded', 'false');
  await expect(page).toHaveURL(/#evolution$/);
  await expect(page.locator('#evolution h2').first()).toBeInViewport();
});

test('each system on the map links to its own architecture card', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('/');
  const links = page.locator('.system-map a');
  await expect(links).toHaveCount(6);
  for (const link of await links.all()) {
    const card = page.locator(await link.getAttribute('href'));
    await expect(card.locator('h3')).toHaveText(await link.innerText());
  }
  await links.first().click();
  await expect(page.locator('#system-visionclaw')).toBeFocused();
  await expect(page.locator('#system-visionclaw h3')).toBeInViewport();
  await page.goBack();
  await expect(page).toHaveURL(/\/$/);
  await expect(links.first()).toBeInViewport();
});

test('reading switch swaps technical copy for plain English and back', async ({ page }) => {
  await page.goto('/');

  const problem = page.locator('#problem');
  const technical = problem.locator('.rl-face-tech');
  const plain = problem.locator('.rl-face-plain').first();
  await expect(problem.getByRole('heading', { name: 'Hard problems share a common shape' })).toBeVisible();
  await expect(technical.first()).toHaveAttribute('aria-hidden', 'false');
  await expect(plain).toHaveAttribute('aria-hidden', 'true');

  // The floating pill is CSS-hidden below 768px, where the nav knob replaces it.
  const narrow = (page.viewportSize()?.width ?? 1280) < 768;
  const toPlain = narrow ? page.locator('#m-reading') : page.getByRole('button', { name: 'Plain English' });
  const toTechnical = narrow ? page.locator('#m-reading') : page.getByRole('button', { name: 'Technical' });

  await toPlain.click();
  await expect(page.locator('body')).toHaveClass(/reading-plain/);
  await expect(plain).toHaveAttribute('aria-hidden', 'false');
  await expect(technical.first()).toHaveAttribute('aria-hidden', 'true');
  await expect(problem.getByRole('heading', { name: 'More AI means more coordination, not less' })).toBeVisible();
  await expect(problem.getByText('Teams are wiring AI tools together faster')).toBeVisible();
  expect(await page.evaluate(() => localStorage.getItem('vf-reading'))).toBe('plain');

  await expect(page.locator('#stratum .rl-face-plain').first()).toHaveAttribute('aria-hidden', 'false');
  await expect(page.locator('#status .st-what .rl-face-plain')).toHaveCount(13);
  await expect(page.locator('#status .st-what .rl-face-plain').nth(9)).toContainText('Explore the code');
  await expect(page.locator('#sidechains .st-payment .rl-face-plain')).toHaveCount(2);
  await toTechnical.click();
  await expect(page.locator('body')).not.toHaveClass(/reading-plain/);
  await expect(plain).toHaveAttribute('aria-hidden', 'true');
  await expect(problem.getByRole('heading', { name: 'Hard problems share a common shape' })).toBeVisible();
});

test('@a11y has no automatically detectable accessibility violations', async ({ page }) => {
  await page.goto('/');
  const results = await new AxeBuilder({ page }).analyze();
  expect(results.violations).toEqual([]);
});

test('@perf initial static payload stays within the PRD budget', async ({ page }) => {
  // Not `networkidle`: the page carries two <video> elements
  // (a scroll-activated backdrop and the immersive demo). Chrome leaves their
  // open-ended `Range: bytes=0-` requests pending, which Playwright counts as
  // in-flight, so the network never goes idle however small the payload is.
  // 'load' plus settled fonts covers every stylesheet, script, image and font
  // the first screen needs.
  // The estate-health data is fetched from script and nothing makes 'load' wait
  // for it, so wait for it by name: it is part of the payload being budgeted.
  const estateHealth = page.waitForResponse((response) => /estate-health\.json(\?|$)/.test(response.url()));
  await page.goto('/', { waitUntil: 'load' });
  await estateHealth;
  await page.evaluate(() => document.fonts.ready);

  // Video is left out of the sum below, which is only sound while no video is
  // fetched eagerly. Hold that here; the bytes a metadata preload does fetch
  // (the container index) are not measured by this test.
  const preloads = await page.locator('video').evaluateAll((videos) => videos.map((video) => video.getAttribute('preload')));
  expect(preloads.length).toBeGreaterThan(0);
  for (const preload of preloads) expect(['metadata', 'none']).toContain(preload);
  expect(await page.locator('video[autoplay]').count()).toBe(0);

  const metrics = await page.evaluate(() => {
    const entries = performance.getEntriesByType('navigation').concat(performance.getEntriesByType('resource'));
    // Streamed media is not part of the static-payload budget. It is excluded
    // here and capped separately by the media-bytes test below.
    const resources = entries
      .filter((entry) => !/\.(mp4|webm)(\?|$)/.test(entry.name))
      .map((entry) => ({
        name: entry.name,
        transferSize: entry.transferSize || entry.encodedBodySize || 0
      }));

    return {
      resourceCount: resources.length,
      totalBytes: resources.reduce((total, resource) => total + resource.transferSize, 0)
    };
  });

  expect(metrics.resourceCount).toBeGreaterThan(0);
  expect(metrics.totalBytes).toBeLessThanOrEqual(800 * 1024);
});

// The static budget above leaves video out, so the bytes the browser fetches
// for media while the page loads are bounded here instead. They are counted at
// the protocol level (Network.dataReceived) because a media request is an
// open-ended Range request that never "finishes", so Playwright's own response
// and resource-timing entries do not report what was actually read.
//
// Measured on 2026-11-21 with the Chrome sidecar, page loaded and left idle for
// 2 s: with `preload="metadata"` on both videos the browser read about 1.0 MiB
// from each (2.1 MiB in total on desktop, 1.3 MiB on the mobile project, against
// a 280 KB page), because Chrome buffers
// well past the container index. With `preload="none"` (the featured film shows
// a poster frame instead) it reads nothing. The cap leaves 64 KiB of headroom
// over that zero, so a return to a metadata preload, or an eager video of any
// size, fails this test. Playback after a click or after scrolling past the hero
// is not part of the load window.
const MEDIA_BYTES_CAP = 64 * 1024;

test('@perf media bytes fetched during load stay within the media cap', async ({ page }) => {
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Network.enable');
  const mediaRequests = new Map();
  const received = new Map();
  cdp.on('Network.requestWillBeSent', (event) => {
    if (/\.(mp4|webm)(\?|$)/.test(event.request.url)) mediaRequests.set(event.requestId, event.request.url);
  });
  cdp.on('Network.dataReceived', (event) => {
    if (mediaRequests.has(event.requestId)) {
      received.set(event.requestId, (received.get(event.requestId) ?? 0) + event.dataLength);
    }
  });

  await page.goto('/', { waitUntil: 'load' });
  await page.evaluate(() => document.fonts.ready);
  // Chrome starts a metadata preload shortly after load; give it time to show.
  await page.waitForTimeout(2000);

  // The measurement is only meaningful while the videos are on the page.
  expect(await page.locator('video').count()).toBeGreaterThan(0);
  const mediaBytes = [...received.values()].reduce((total, bytes) => total + bytes, 0);
  expect(mediaBytes, `media bytes read during load: ${mediaBytes}`).toBeLessThanOrEqual(MEDIA_BYTES_CAP);
});

test('knowledge flow separates reading, review and application in both modes', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('/#knowledge-flow');
  const flow = page.locator('.knowledge-flow');
  await expect(flow.locator('.kf-read li')).toHaveCount(4);
  await expect(flow.locator('.kf-tech').first()).toBeVisible();
  await expect(flow.getByRole('status')).toContainText('Source updated');
  await flow.getByLabel('Declined').check();
  await expect(flow.locator('.kf-decline')).toBeVisible();
  await expect(flow.locator('.kf-merge')).toBeHidden();
  const narrow = page.viewportSize().width <= 768;
  await page.locator(narrow ? '#m-reading' : '#reading-switch [data-plain="true"]').click();
  await expect(flow.locator('.kf-plain').first()).toBeVisible();
  await expect(flow.getByLabel('Declined')).toBeChecked();
  await flow.getByLabel('Approved with a conflict').check();
  await expect(flow.locator('.kf-conflict')).toBeVisible();
  await expect(flow.locator('.kf-decline')).toBeHidden();
  expect(await flow.evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true);
  await expect(page.locator('.community-note')).toContainText('250,000 posts');
  await expect(page.locator(".peer-map figcaption .rl-face-plain")).toHaveCount(3);
  await expect(page.locator('.peer-map .peer-count')).toContainText('Five nodes connected');
  await expect(page.locator('.peer-map svg')).toContainText('E · Robotics / Haptics');
  await expect(page.locator('.peer-map svg')).toHaveAccessibleName(/robotics and haptics/);
});

test('Loom separates the research track from the implementation in both modes', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('/#loom');
  const section = page.locator('#loom');
  for (const plain of [false, true]) {
    if (plain) {
      const mobile = page.viewportSize().width <= 768;
      await page.locator(mobile ? '#m-reading' : '#reading-switch [data-plain="true"]').click();
    }
    await expect(section.getByRole('heading', { level: 2 })).toContainText(plain ? 'right name about 92%' : 'recall from 26.5% to about 92%');
    await expect(section.getByRole('link', { name: /preprints/ })).toHaveAttribute('href', 'https://arxiv.org/search/cs?searchtype=author&query=O%27Hare,+J+J');
    await expect(section.locator('.research-track a[href^="https://arxiv.org/abs/"]')).toHaveCount(6);
    await expect(section.getByRole('link', { name: 'The Copy Ceiling', exact: true })).toHaveAttribute('href', 'https://arxiv.org/abs/2609.24885');
    await expect(section.getByRole('table')).toContainText('96.4%');
    await expect(section.locator('.owned-study').getByText(plain ? /simulated records/ : /small ReLU network/)).toBeVisible();
    await expect(page.locator('#evolution a[href="#owned-edits"]')).toHaveCount(1);
    await expect(section.getByRole('link', { name: /source code/ })).toHaveAttribute('href', 'https://github.com/DreamLab-AI/loom');
  }
});
