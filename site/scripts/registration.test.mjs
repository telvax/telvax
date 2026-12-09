// A guide or a reference page is registered in three places: PAGES in `convert.mjs` (where the
// Markdown becomes a site page), `astro.config.mjs` (where it enters the sidebar) and the sidebar
// labels of every language in `locales.mjs`. `models` was missing from all three for a release;
// these tests make the next one fail in CI instead.

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { PAGES } from './convert.mjs';
import { LOCALES } from './locales.mjs';

const site = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const root = path.resolve(site, '..');
const astro = fs.readFileSync(path.join(site, 'astro.config.mjs'), 'utf8');

test('every guide and reference page is converted', () => {
  const sources = new Set(PAGES.map((p) => p.src));
  for (const dir of ['docs/guide', 'docs/reference']) {
    const folder = path.join(root, dir);
    if (!fs.existsSync(folder)) continue;
    for (const name of fs.readdirSync(folder).filter((f) => f.endsWith('.md'))) {
      const src = `${dir}/${name}`;
      assert.ok(sources.has(src), `${src} is not in PAGES in site/scripts/convert.mjs`);
    }
  }
});

test('every converted page has a sidebar entry', () => {
  for (const page of PAGES) {
    // Licenses and the home page are not sidebar entries; the rest are.
    if (page.text || page.raw) continue;
    assert.ok(
      astro.includes(`slug: '${page.out}'`),
      `${page.out} is not in the sidebar in site/astro.config.mjs`
    );
  }
});

test('every sidebar key has a label in every language', () => {
  const keys = [...astro.matchAll(/\bentry\('([A-Za-z]+)'/g)].map((m) => m[1]);
  assert.ok(keys.length > 0, 'no sidebar entries were found');
  for (const locale of LOCALES) {
    for (const key of keys) {
      assert.ok(
        typeof locale.sidebar[key] === 'string' && locale.sidebar[key] !== '',
        `${locale.code} has no sidebar label for '${key}' in site/scripts/locales.mjs`
      );
    }
  }
});
