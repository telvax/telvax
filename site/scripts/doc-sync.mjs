// Keeps the translation repositories in sync with the English docs without a translation service.
//
// For each translatable Markdown page, the translation's source note says which commit of telvax/telvax it
// was translated from. Sections whose English text has not changed since that commit keep their translation;
// sections that changed (or are new) get the English text with a localized pending-translation notice.
// The result is opened as a pull request in each translation repository, so a human only has to translate the
// sections that actually changed. The site never shows stale content: pending sections fall back to English.

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { PAGES, localePages, takeSourceNote } from './convert.mjs';
import { LOCALES } from './locales.mjs';

const site = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const root = path.resolve(site, '..');
const token = process.env.GH_TOKEN || process.env.GITHUB_TOKEN || '';
const dryRun = process.env.DRY_RUN === '1' || !token;
const work = process.env.TRANSLATIONS_DIR || fs.mkdtempSync(path.join(os.tmpdir(), 'telvax-doc-sync-'));

function git(args, cwd, env = {}) {
  return execFileSync('git', args, {
    cwd,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    env: { ...process.env, ...env },
  }).trim();
}

function gh(args, cwd) {
  return execFileSync('gh', args, {
    cwd,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    env: { ...process.env, GH_TOKEN: token },
  }).trim();
}

/** English source of a translated page (`localePages` entries mirror `PAGES` by basename). */
function englishSource(page) {
  const name = path.basename(page.src);
  if (page.src.startsWith('docs/about/')) {
    const map = {
      'contributing.md': 'CONTRIBUTING.md',
      'security.md': 'SECURITY.md',
      'code-of-conduct.md': 'CODE_OF_CONDUCT.md',
    };
    if (map[name]) return map[name];
  }
  return PAGES.find((p) => path.basename(p.src) === name)?.src ?? null;
}

const normalize = (s) => s.replace(/\s+/g, ' ').trim();

/** Splits Markdown into heading-delimited sections: `{ key, heading, body, text }`. */
function sections(text) {
  const lines = text.split('\n');
  const out = [];
  let current = { key: '__intro__', heading: '', body: [] };
  let depth = 0;
  for (const line of lines) {
    const m = /^(#{1,6})\s+(.+)$/.exec(line);
    if (m) {
      if (current.heading || current.body.length) out.push({ ...current, body: current.body.join('\n') });
      depth = m[1].length;
      const key = `h${depth}:${normalize(m[2]).toLowerCase()}`;
      current = { key, heading: line, body: [] };
    } else {
      current.body.push(line);
    }
  }
  if (current.heading || current.body.length) out.push({ ...current, body: current.body.join('\n') });
  return out.map((s) => ({ ...s, text: `${s.heading ? s.heading + '\n' : ''}${s.body}` }));
}

/** Source note of a translated file, plus the file without that note. */
function noteAndBody(locale, lines) {
  const copy = [...lines];
  const noteText = takeSourceNote(copy);
  const sha = noteText?.match(/telvax\/telvax@([0-9a-f]{7,40})/)?.[1] ?? null;
  const prefix = copy.length && copy[0] === '' ? copy.slice(1) : copy;
  return { sha, body: prefix.join('\n'), noteText };
}

function noteLine(locale, sha, sourcePath) {
  const label = locale.repo === 'docs-pt-br' ? 'Traduzido de' : locale.repo === 'docs-es' ? 'Traducido de' : '译自';
  const tail = locale.repo === 'docs-zh-cn' ? `（\`${sourcePath}\`）。` : ` (\`${sourcePath}\`).`;
  return `> ${label} [telvax/telvax@${sha.slice(0, 7)}](https://github.com/telvax/telvax/commit/${sha})${tail}`;
}

const head = git(['rev-parse', 'HEAD'], root);

function syncFile(locale, dir, page, pendingText) {
  const file = path.join(dir, page.src);
  if (!fs.existsSync(file)) return { file: page.src, status: 'missing' };
  const enPath = englishSource(page);
  if (!enPath) return { file: page.src, status: 'no-english-source' };

  const { sha, body } = noteAndBody(locale, fs.readFileSync(file, 'utf8').split('\n'));
  if (!sha) return { file: page.src, status: 'no-source-note' };

  let oldEn;
  try {
    oldEn = git(['show', `${sha}:${enPath}`], root);
  } catch {
    return { file: page.src, status: 'baseline-unavailable' };
  }
  const curEn = fs.readFileSync(path.join(root, enPath), 'utf8');
  const oldSections = sections(oldEn);
  const curSections = sections(curEn);
  const trSections = sections(body);

  if (normalize(oldEn) === normalize(curEn)) return { file: page.src, status: 'unchanged' };
  // Positional alignment: translations keep the order of the English sections. A different section count
  // means the translation diverged structurally; fall back to the whole English page rather than mangling it.
  if (trSections.length !== curSections.length) {
    const updated = `${noteLine(locale, head, enPath)}\n\n${locale.texts.fallback}\n\n${curEn.trimEnd()}\n`;
    if (updated !== fs.readFileSync(file, 'utf8')) fs.writeFileSync(file, updated);
    return { file: page.src, status: 'whole-fallback', sections: curSections.length };
  }

  let pending = 0;
  const out = curSections.map((en, i) => {
    const old = oldSections[i];
    const unchanged = old && normalize(old.body) === normalize(en.body);
    if (unchanged) return trSections[i].text;
    pending += 1;
    const notice = `> ${pendingText}\n\n`;
    return `${notice}${en.text}`;
  });
  const updated = `${noteLine(locale, head, enPath)}\n\n${out.join('\n\n').trimEnd()}\n`;
  if (updated !== fs.readFileSync(file, 'utf8')) fs.writeFileSync(file, updated);
  return { file: page.src, status: pending ? 'partial-fallback' : 'note-only', pending };
}

const results = [];
for (const locale of LOCALES) {
  const remote = dryRun
    ? `https://github.com/telvax/${locale.repo}.git`
    : `https://x-access-token:${token}@github.com/telvax/${locale.repo}.git`;
  const dir = path.join(work, locale.repo);
  fs.rmSync(dir, { recursive: true, force: true });
  git(['clone', '-q', remote, dir], work, { GIT_TERMINAL_PROMPT: '0' });
  git(['config', 'user.name', 'github-actions[bot]'], dir);
  git(['config', 'user.email', '41898282+github-actions[bot]@users.noreply.github.com'], dir);
  const branch = 'docs/auto-sync';
  git(['checkout', '-q', '-b', branch], dir);

  const changed = [];
  for (const page of localePages(locale)) {
    if (page.reference || page.whatsNew || page.raw) continue;
    const r = syncFile(locale, dir, page, locale.texts.pending);
    if (r.status !== 'unchanged' && r.status !== 'missing' && r.status !== 'no-source-note' && r.status !== 'baseline-unavailable') {
      changed.push(r);
    }
  }
  results.push({ repo: locale.repo, changed, dryRun });

  if (dryRun || !changed.length) continue;
  git(['add', '-A'], dir);
  if (!git(['diff', '--cached', '--name-only'], dir)) continue;
  git(['commit', '-qm', `docs: sync translation from telvax/telvax@${head.slice(0, 7)}`], dir);
  git(['push', '-qf', 'origin', branch], dir);
  const title = `docs: automatic sync with telvax/telvax@${head.slice(0, 7)}`;
  const body = [
    `Automatic sync of the sections that changed in \`telvax/telvax@${head.slice(0, 7)}\`.`,
    'Sections with pending translation show the English original and a notice until translated.',
    '',
    ...changed.map((c) => `- \`${c.file}\`: ${c.status}${c.pending ? ` (${c.pending} pending section(s))` : ''}`),
  ].join('\n');
  let pr;
  try {
    pr = gh(['pr', 'list', '--base', 'main', '--head', branch, '--json', 'number', '--jq', '.[].number'], dir);
  } catch {
    pr = '';
  }
  if (pr) {
    gh(['pr', 'edit', pr, '--title', title, '--body', body], dir);
  } else {
    gh(['pr', 'create', '--base', 'main', '--head', branch, '--title', title, '--body', body], dir);
  }
}

console.log(JSON.stringify({ head, results }, null, 2));
