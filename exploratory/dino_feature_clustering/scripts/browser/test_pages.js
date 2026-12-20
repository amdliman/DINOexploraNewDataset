// Smoke test of the generated pages in headless Chromium: loads each page from disk, drives every control,
// hovers real points and writes screenshots. Exits non-zero on any failed check, console error or page error.
const { chromium } = require('playwright');
const path = require('path');
const fs = require('fs');

const HTML = process.env.HTML_DIR || '/mnt/data/dino_feature_clustering/outputs/html';
const SHOTS = process.env.SHOTS_DIR || '/mnt/data/.tmp/pw_test/shots';
const INDEX_TABLES = Number(process.env.INDEX_TABLES || 9);
fs.mkdirSync(SHOTS, { recursive: true });
let failures = 0;
function check(name, ok, detail = '') {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  [' + detail + ']' : ''}`);
  if (!ok) failures++;
}

async function open(browser, file) {
  const page = await browser.newPage({ viewport: { width: 1700, height: 1000 } });
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
  page.on('pageerror', e => errors.push('pageerror: ' + e.message));
  page.on('requestfailed', r => errors.push('requestfailed: ' + r.url()));
  await page.goto('file://' + path.join(HTML, file));
  return { page, errors };
}

// Pixel position of point `i` of trace `t` in a Plotly graph.
async function pointPixel(page, t, i) {
  return page.evaluate(([t, i]) => {
    const gd = document.getElementById('plot'); const fl = gd._fullLayout; const tr = gd.data[t];
    const box = gd.getBoundingClientRect();
    return { x: box.left + fl.xaxis._offset + fl.xaxis.l2p(tr.x[i]), y: box.top + fl.yaxis._offset + fl.yaxis.l2p(tr.y[i]),
             custom: tr.customdata[i] };
  }, [t, i]);
}
async function plotState(page) {
  return page.evaluate(() => { const gd = document.getElementById('plot');
    return { traces: gd.data.length, points: gd.data.reduce((s, t) => s + t.x.length, 0),
             finite: gd.data.every(t => t.x.every(Number.isFinite) && t.y.every(Number.isFinite)) }; });
}

(async () => {
  const browser = await chromium.launch({ args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--ignore-gpu-blocklist'] });

  // ---- index
  {
    const { page, errors } = await open(browser, 'index.html');
    const tables = await page.locator('table').count();
    const nan = await page.evaluate(() => document.body.innerText.includes('NaN') || document.body.innerText.includes('nan'));
    check(`index: ${INDEX_TABLES} score table(s)`, tables === INDEX_TABLES, `tables ${tables}`);
    check('index: no NaN in tables', !nan);
    check('index: no errors', errors.length === 0, errors.join(' | '));
    await page.screenshot({ path: path.join(SHOTS, 'index.png'), fullPage: true });
    await page.close();
  }

  // ---- frames
  {
    const { page, errors } = await open(browser, 'frames.html');
    await page.waitForFunction(() => document.getElementById('plot').data && document.getElementById('plot').data.length > 0);
    let s = await plotState(page);
    check('frames: default view shows 2,500 frames in 34 specimen groups', s.points === 2500 && s.traces === 34 && s.finite, JSON.stringify(s));
    const options = await page.evaluate(() => Object.fromEntries(['set', 'subset', 'nb', 'color'].map(id =>
      [id, [...document.getElementById(id).options].map(o => o.value)])));
    console.log('      frames controls:', JSON.stringify(options));
    const expected = { alpha: 3, heldout: 2, thickness: 1, centres: 1, k3: 3, k6: 6, k12: 12, k24: 24 };
    for (const [c, n] of Object.entries(expected)) {
      await page.selectOption('#color', c); s = await plotState(page);
      check(`frames: colour by ${c} gives ${n} group(s)`, s.traces === n && s.points === 2500, JSON.stringify(s));
    }
    for (const sub of options.subset) for (const set of options.set) for (const nb of options.nb) {
      await page.selectOption('#subset', sub); await page.selectOption('#set', set); await page.selectOption('#nb', nb);
      s = await plotState(page);
      const want = sub === 'all angles' ? 2500 : (sub === '4 mrad' ? 850 : 825);
      check(`frames: ${set} / ${sub} / n=${nb}`, s.points === want && s.finite, `points ${s.points}`);
    }
    await page.selectOption('#subset', 'all angles'); await page.selectOption('#color', 'alpha');
    await page.waitForTimeout(800);
    // Hover the most isolated point of the 2 mrad group, so that no neighbour can win the hover.
    const isolated = await page.evaluate(() => { const gd = document.getElementById('plot'); const fl = gd._fullLayout;
      const all = []; gd.data.forEach((t, ti) => t.x.forEach((x, i) => all.push([fl.xaxis.l2p(x), fl.yaxis.l2p(t.y[i]), ti, i])));
      let best = -1, bestD = -1;
      all.forEach((a, n) => { if (a[2] !== 1) return; let d = Infinity;
        all.forEach((b, m) => { if (m !== n) d = Math.min(d, Math.hypot(a[0] - b[0], a[1] - b[1])); });
        if (d > bestD) { bestD = d; best = a[3]; } });
      return { index: best, gap: bestD }; });
    console.log('      isolated point', JSON.stringify(isolated));
    const p = await pointPixel(page, 1, isolated.index);
    await page.mouse.move(p.x - 30, p.y - 30); await page.mouse.move(p.x, p.y, { steps: 5 });
    // The pointer crosses other points on its way, so wait for the panel to settle on the target frame.
    const wanted = await page.evaluate(f => imgPath(f), p.custom);
    await page.waitForFunction(src => { const im = document.getElementById('thumb');
      return im.getAttribute('src') === src && im.naturalWidth === 256; }, wanted, { timeout: 8000 }).catch(() => {});
    const hover = await page.evaluate(() => ({ src: document.getElementById('thumb').getAttribute('src'),
      w: document.getElementById('thumb').naturalWidth, info: document.getElementById('info').innerText }));
    check('frames: hovering a point loads that frame image', hover.w === 256 && hover.src === wanted,
      `${hover.src} for frame ${p.custom}`);
    check('frames: hover panel names the angle of the hovered group', hover.info.includes('2 mrad'), hover.info.replace(/\n/g, ' '));
    await page.mouse.click(p.x, p.y);
    await page.waitForFunction(() => { const im = [...document.querySelectorAll('#gallery img.nb')];
      return im.length === 9 && im.every(i => i.naturalWidth === 256); }, null, { timeout: 8000 }).catch(() => {});
    const gallery = await page.evaluate(() => ({ items: [...document.querySelectorAll('#gallery img.nb')].map(i => i.getAttribute('src')),
      loaded: [...document.querySelectorAll('#gallery img.nb')].filter(i => i.naturalWidth === 256).length,
      note: document.querySelector('#gallery .note').innerText }));
    check('frames: clicking a point shows it and its 8 nearest frames', gallery.items.length === 9 && gallery.loaded === 9 && gallery.items[0] === wanted
      && new Set(gallery.items).size === 9 && /\d of 8/.test(gallery.note), `${gallery.items.length} items, first ${gallery.items[0]}; ${gallery.note}`);
    check('frames: no errors', errors.length === 0, errors.slice(0, 3).join(' | '));
    await page.screenshot({ path: path.join(SHOTS, 'frames_angle.png') });
    await page.selectOption('#color', 'specimen'); await page.selectOption('#subset', '1 mrad'); await page.waitForTimeout(800);
    await page.screenshot({ path: path.join(SHOTS, 'frames_specimen_1mrad.png') });
    await page.selectOption('#color', 'thickness'); await page.waitForTimeout(800);
    await page.screenshot({ path: path.join(SHOTS, 'frames_thickness_1mrad.png') });
    await page.close();
  }

  // ---- patches
  {
    const { page, errors } = await open(browser, 'patches.html');
    await page.waitForFunction(() => document.getElementById('plot').data && document.getElementById('plot').data.length > 0);
    let s = await plotState(page);
    check('patches: default view is 12 clusters over 40,000 tokens', s.traces === 12 && s.points === 40000 && s.finite, JSON.stringify(s));
    const colors = await page.evaluate(() => [...document.getElementById('color').options].map(o => o.value));
    const groups = { k5: 5, k8: 8, k12: 12, k16: 16, k20: 20, centres: 4, intensity: 1, strength: 1, radius: 1, beam: 1, alpha: 3, thickness: 1, heldout: 2 };
    check('patches: all colour options present', Object.keys(groups).every(c => colors.includes(c)), colors.join(','));
    for (const [c, n] of Object.entries(groups)) {
      await page.selectOption('#color', c); s = await plotState(page);
      check(`patches: colour by ${c} gives ${n} group(s)`, s.traces === n && s.points === 40000, JSON.stringify(s));
    }
    await page.selectOption('#nb', '50'); s = await plotState(page);
    check('patches: second UMAP setting draws', s.points === 40000 && s.finite);
    await page.selectOption('#nb', '15'); await page.selectOption('#color', 'k12'); await page.waitForTimeout(1500);
    await page.screenshot({ path: path.join(SHOTS, 'patches_k12.png') });
    const p = await pointPixel(page, 0, 5);
    await page.mouse.move(p.x - 25, p.y - 25); await page.mouse.move(p.x, p.y, { steps: 5 });
    await page.waitForFunction(() => document.getElementById('info').innerText.includes('patch'), null, { timeout: 8000 }).catch(() => {});
    const info = await page.evaluate(() => document.getElementById('info').innerText.replace(/\n/g, ' '));
    check('patches: hovering a point fills the side panel', info.includes('row') && info.includes('cluster (k = 12)'), info);
    await page.mouse.click(p.x, p.y);
    await page.waitForFunction(() => { const cv = [...document.querySelectorAll('#gallery canvas.nb')];
      return cv.length === 9 && cv.every(c => c.dataset.drawn === '1'); }, null, { timeout: 8000 }).catch(() => {});
    const tiles = await page.evaluate(() => ({ n: document.querySelectorAll('#gallery canvas.nb').length,
      drawn: [...document.querySelectorAll('#gallery canvas.nb')].filter(c => c.dataset.drawn === '1').length,
      text: document.querySelector('#gallery').innerText.slice(0, 120).replace(/\n/g, ' ') }));
    check('patches: clicking a point shows it and its 8 nearest patches', tiles.n === 9 && tiles.drawn === 9, JSON.stringify(tiles));
    await page.waitForTimeout(500);
    await page.screenshot({ path: path.join(SHOTS, 'patches_hover.png') });
    await page.selectOption('#color', 'centres'); await page.waitForTimeout(1500);
    await page.screenshot({ path: path.join(SHOTS, 'patches_centres.png') });
    await page.selectOption('#color', 'radius'); await page.waitForTimeout(1500);
    await page.screenshot({ path: path.join(SHOTS, 'patches_radius.png') });
    await page.selectOption('#color', 'intensity'); await page.waitForTimeout(1500);
    await page.screenshot({ path: path.join(SHOTS, 'patches_intensity.png') });
    check('patches: no errors', errors.length === 0, errors.slice(0, 3).join(' | '));
    await page.close();
  }

  // ---- overlay
  {
    const { page, errors } = await open(browser, 'overlay.html');
    await page.waitForFunction(() => document.querySelectorAll('#legend tr[data-c]').length > 0 &&
      document.querySelector('#legend tr[data-c] td:nth-child(2)').innerText !== '', null, { timeout: 10000 });
    const state = async () => page.evaluate(() => ({ rows: document.querySelectorAll('#legend tr[data-c]').length,
      here: [...document.querySelectorAll('#legend tr[data-c] td:nth-child(2)')].reduce((s, td) => s + Number(td.innerText), 0),
      depth: document.getElementById('depthText').innerText, angles: [...document.getElementById('angle').options].map(o => o.textContent),
      specimens: document.getElementById('specimen').options.length }));
    let s = await state();
    check('overlay: 34 crystals, 12 clusters, 256 patches counted', s.specimens === 34 && s.rows === 12 && s.here === 256, JSON.stringify(s));
    for (const k of ['5', '8', '16', '20']) {
      await page.selectOption('#k', k); await page.waitForTimeout(150); s = await state();
      check(`overlay: k=${k} legend`, s.rows === Number(k) && s.here === 256, JSON.stringify(s));
    }
    await page.selectOption('#k', '12');
    await page.fill('#depth', '12'); await page.dispatchEvent('#depth', 'input'); await page.waitForTimeout(300); s = await state();
    check('overlay: thickness slider moves to 260 \u00c5', s.depth.startsWith('260'), s.depth);
    await page.check('#centres'); await page.waitForTimeout(300);
    await page.screenshot({ path: path.join(SHOTS, 'overlay_1.png') });
    const box = await page.locator('#right').boundingBox();
    await page.mouse.move(box.x + box.width * (5.5 / 16), box.y + box.height * (9.5 / 16));
    const info = await page.evaluate(() => document.getElementById('info').innerText.replace(/\n/g, ' '));
    check('overlay: hovering patch (row 9, column 5) reports it', info.includes('row 9, column 5') && info.includes('Bragg centres'), info);
    // Every crystal and angle must load its data file.
    const combos = await page.evaluate(() => window.OVERLAY.files.length);
    let loaded = 0;
    for (let sp = 0; sp < 34; sp++) {
      await page.selectOption('#specimen', String(sp));
      const angles = await page.evaluate(() => [...document.getElementById('angle').options].map(o => o.value));
      for (const a of angles) {
        await page.selectOption('#angle', a);
        await page.waitForFunction(() => document.querySelector('#legend tr[data-c] td:nth-child(2)').innerText !== '', null, { timeout: 8000 }).catch(() => {});
        s = await state(); if (s.here === 256) loaded++;
      }
    }
    check('overlay: all 100 files load and paint 256 patches', loaded === combos && combos === 100, `${loaded}/${combos}`);
    await page.selectOption('#specimen', '3'); await page.waitForTimeout(400);
    const anglesFor3 = await page.evaluate(() => [...document.getElementById('angle').options].map(o => o.textContent));
    await page.selectOption('#angle', { label: '4 mrad' }).catch(() => {});
    await page.waitForTimeout(500);
    await page.screenshot({ path: path.join(SHOTS, 'overlay_4mrad.png') });
    await page.locator('#legend tr[data-c="0"]').click(); await page.waitForTimeout(400);
    const solo = await page.evaluate(() => document.querySelector('#legend tr[data-c="0"]').getAttribute('style'));
    check('overlay: clicking a legend row isolates the cluster', solo.includes('background'), solo);
    await page.screenshot({ path: path.join(SHOTS, 'overlay_solo.png') });
    check('overlay: no errors', errors.length === 0, errors.slice(0, 3).join(' | '));
    console.log('      angles for crystal 3:', anglesFor3.join(', '));
    await page.close();
  }

  // ---- compare (main page set only)
  if (fs.existsSync(path.join(HTML, 'compare.html'))) {
    const { page, errors } = await open(browser, 'compare.html');
    await page.waitForFunction(() => document.getElementById('bars').data && document.getElementById('bars').data.length > 0);
    const barState = async () => page.evaluate(() => { const gd = document.getElementById('bars');
      return { traces: gd.data.length, shown: gd.data.filter(t => t.visible === true).length, quantities: gd.data[0].x.length,
               finite: gd.data.every(t => t.y.every(Number.isFinite)), max: Math.max(...gd.data.flatMap(t => t.y)),
               title: gd.layout.yaxis.title.text }; });
    let b = await barState();
    check('compare: bar chart has 13 quantities and 5 representations shown', b.quantities === 13 && b.shown === 5 && b.finite && b.max <= 1.0001, JSON.stringify(b));
    await page.selectOption('#metric', 'r2'); b = await barState();
    check('compare: switching to the linear read-out redraws', b.title.includes('R2') && b.finite, b.title);
    await page.selectOption('#metric', 'eta2');
    const ready = () => page.waitForFunction(() => window.__lastPainted !== undefined || true).then(() => page.waitForTimeout(700));
    await ready();
    const state = async () => page.evaluate(() => ({ panels: document.querySelectorAll('#panels canvas').length,
      subs: [...document.querySelectorAll('[id^=sub_]')].map(e => e.innerText).filter(t => t.length > 0),
      cap: document.getElementById('cap_quantity').innerText, info: document.getElementById('frameinfo').innerText,
      quantities: [...document.getElementById('quantity').options].map(o => o.value),
      loaded: Object.keys(window.COMPARE.files).length }));
    let s = await state();
    check('compare: five panels, three captions with a percentage', s.panels === 5 && s.subs.length === 3 && s.subs.every(t => /\d+%/.test(t)), JSON.stringify(s.subs));
    check('compare: nine quantity maps offered', s.quantities.length === 9, s.quantities.join(','));
    check('compare: frame line reports dynamical measures', s.info.includes('scattered') && s.info.includes('kinematic'), s.info);
    await page.screenshot({ path: path.join(SHOTS, 'compare_overlap.png'), fullPage: true });
    for (const q of s.quantities) {
      await page.selectOption('#quantity', q); await page.waitForTimeout(120);
      const cap = await page.evaluate(() => document.getElementById('cap_quantity').innerText);
      check(`compare: quantity ${q} draws`, cap.length > 10, cap);
    }
    await page.selectOption('#quantity', 'disk coverage'); await page.selectOption('#angle', { label: '4 mrad' }).catch(() => {});
    await page.fill('#depth', '2'); await page.dispatchEvent('#depth', 'input'); await page.waitForTimeout(900);
    const box = await page.locator('#cv_physics').boundingBox();
    await page.mouse.move(box.x + box.width * (8.5 / 16), box.y + box.height * (3.5 / 16));
    const info = await page.evaluate(() => document.getElementById('info').innerText.replace(/\n/g, ' '));
    check('compare: hovering a patch reports its value and three clusters', info.includes('row 3, column 8') && (info.match(/cluster,/g) || []).length === 3, info);
    // every crystal and angle loads its comparison file
    let ok = 0, total = 0;
    for (let sp = 0; sp < 34; sp++) {
      await page.selectOption('#specimen', String(sp));
      const angles = await page.evaluate(() => [...document.getElementById('angle').options].map(o => o.value));
      for (const a of angles) { total++; await page.selectOption('#angle', a);
        const got = await page.waitForFunction(i => { try { return !!cache[i]; } catch (e) { return false; } }, Number(a), { timeout: 8000 }).then(() => true).catch(() => false);
        if (got) ok++; }
    }
    check('compare: all 100 comparison files load', ok === total && total === 100, `${ok}/${total}`);
    await page.selectOption('#specimen', '2'); await page.waitForTimeout(300);
    await page.selectOption('#angle', { label: '2 mrad' }).catch(() => {}); await page.selectOption('#quantity', 'disk multiplicity');
    await page.waitForTimeout(900);
    await page.screenshot({ path: path.join(SHOTS, 'compare_multiplicity.png'), fullPage: true });
    check('compare: no errors', errors.length === 0, errors.slice(0, 3).join(' | '));
    await page.close();
  }

  // ---- blocks (main page set only)
  if (fs.existsSync(path.join(HTML, 'blocks.html'))) {
    const { page, errors } = await open(browser, 'blocks.html');
    await page.waitForFunction(() => ['single', 'frame', 'all'].every(id => document.getElementById(id).data && document.getElementById(id).data.length > 0));
    const info = async id => page.evaluate(id => { const gd = document.getElementById(id);
      return { traces: gd.data.length, points: gd.data.map(t => t.x.length), finite: gd.data.every(t => t.y.every(Number.isFinite)),
               names: gd.data.map(t => t.name) }; }, id);
    let a = await info('single');
    check('blocks: four goals over twelve blocks, each with its position-only line', a.traces === 8 && a.points.every(n => n === 12) && a.finite, JSON.stringify(a.points));
    for (const [view, lines] of [['Bragg position', 2], ['Bragg content', 5], ['scattering', 5], ['other', 3]]) {
      await page.selectOption('#singleView', view); a = await info('single');
      check(`blocks: view "${view}" draws ${lines} quantities`, a.traces === 2 * lines && a.finite, `${a.traces} traces`);
    }
    const metrics = await page.evaluate(() => [...document.getElementById('frameMetric').options].map(o => o.value));
    for (const m of metrics) { await page.selectOption('#frameMetric', m); a = await info('frame');
      check(`blocks: frame score "${m}" has mean and CLS lines`, a.traces === 2 && a.points.every(n => n === 12) && a.finite, JSON.stringify(a.points)); }
    a = await info('all');
    const patchCount = await page.evaluate(() => Object.keys(window.BLOCKS.patch).length);
    check('blocks: scatter shows every patch-level combination', a.points[0] === patchCount && patchCount > 300 && a.finite, `${a.points[0]} of ${patchCount}`);
    const goalOptions = await page.evaluate(() => [...document.getElementById('goal').options].map(o => o.value));
    for (const g of goalOptions.slice(0, 6)) { await page.selectOption('#goal', g); a = await info('all');
      check(`blocks: patch goal "${g}" draws`, a.finite && a.traces === 3, `${a.traces} traces`); }
    await page.selectOption('#goal', 'Bragg position');
    await page.screenshot({ path: path.join(SHOTS, 'blocks_patch.png'), fullPage: true });
    await page.selectOption('#level', 'frame'); a = await info('all');
    const frameCount = await page.evaluate(() => Object.keys(window.BLOCKS.frame).length);
    check('blocks: scatter shows every frame-level combination', a.points[0] === frameCount && frameCount > 2000 && a.finite, `${a.points[0]} of ${frameCount}`);
    const tables = await page.locator('table').count();
    const rows = await page.locator('table tr').count();
    check('blocks: two summary tables', tables === 2 && rows === 11, `${tables} tables, ${rows} rows`);
    await page.locator('#all').screenshot({ path: path.join(SHOTS, 'blocks_frame_scatter.png') });
    check('blocks: no errors', errors.length === 0, errors.slice(0, 3).join(' | '));
    await page.close();
  }

  await browser.close();
  console.log(failures ? `\n${failures} check(s) FAILED` : '\nall checks passed');
  process.exit(failures ? 1 : 0);
})();
