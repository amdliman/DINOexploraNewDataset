// Static figures for the report: screenshots of the interactive pages in fixed, named states.
const { chromium } = require('playwright');
const path = require('path');
const fs = require('fs');

const HTML = '/mnt/data/dino_feature_clustering/outputs/html';
const OUT = '/mnt/data/dino_feature_clustering/outputs/figures';
fs.mkdirSync(OUT, { recursive: true });

(async () => {
  const browser = await chromium.launch({ args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--ignore-gpu-blocklist'] });
  const open = async file => { const page = await browser.newPage({ viewport: { width: 1700, height: 1000 } });
    await page.goto('file://' + path.join(HTML, file)); return page; };

  // Overlay: one crystal at 1, 2 and 4 mrad, 260 Angstrom, k = 12.
  {
    const page = await open('overlay.html');
    const ready = () => page.waitForFunction(() => { const td = document.querySelector('#legend tr[data-c] td:nth-child(2)');
      return td && td.innerText !== ''; }, null, { timeout: 10000 });
    await ready();
    await page.selectOption('#specimen', '0'); await page.fill('#depth', '12'); await page.dispatchEvent('#depth', 'input');
    for (const [label, centres] of [['1 mrad', true], ['2 mrad', false], ['4 mrad', false]]) {
      await page.selectOption('#angle', { label }); await ready();
      if (centres) await page.check('#centres'); else await page.uncheck('#centres');
      await page.waitForTimeout(700);
      await page.locator('.wrap').screenshot({ path: path.join(OUT, `overlay_${label.replace(' ', '')}.png`) });
    }
    await page.close();
  }

  // Patch tokens: UMAP coloured four ways.
  {
    const page = await open('patches.html');
    await page.waitForFunction(() => document.getElementById('plot').data && document.getElementById('plot').data.length > 0);
    for (const [value, name] of [['k12', 'cluster'], ['intensity', 'intensity'], ['radius', 'radius'], ['centres', 'centres']]) {
      await page.selectOption('#color', value); await page.waitForTimeout(2000);
      await page.locator('#plot').screenshot({ path: path.join(OUT, `patches_${name}.png`) });
    }
    await page.close();
  }

  // Frames: angle (all frames), then thickness and crystal within 1 mrad.
  {
    const page = await open('frames.html');
    await page.waitForFunction(() => document.getElementById('plot').data && document.getElementById('plot').data.length > 0);
    const shot = async (set, subset, color, name) => {
      await page.selectOption('#set', set); await page.selectOption('#subset', subset); await page.selectOption('#color', color);
      await page.waitForTimeout(1200);
      await page.locator('#plot').screenshot({ path: path.join(OUT, name) });
    };
    await shot('mean block-2 token', 'all angles', 'alpha', 'frames_block2_angle.png');
    await shot('mean block-2 token', '1 mrad', 'thickness', 'frames_block2_1mrad_thickness.png');
    await shot('mean block-2 token', '1 mrad', 'specimen', 'frames_block2_1mrad_crystal.png');
    await shot('CLS token', '1 mrad', 'specimen', 'frames_cls_1mrad_crystal.png');
    await page.close();
  }
  await browser.close();
  for (const f of fs.readdirSync(OUT).sort()) console.log(f, fs.statSync(path.join(OUT, f)).size);
})();
