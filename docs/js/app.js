/**
 * Main application coordinator for the numethods interactive documentation site.
 */

import { API_CATALOG, GH_BLOB, REFERENCES, TUTORIALS } from './catalog.js';
import { initHeroPreview, initLabs } from './labs.js';
import { fetchRealSourceFile, initPyodidePlayground } from './pyodide-runner.js';

function renderTutorials(onOpenLab) {
  const grid = document.getElementById('tutorials-grid');
  if (!grid) return;
  grid.innerHTML = TUTORIALS.map(
    (t) => `
    <article class="tut-card">
      <div class="tut-meta">
        <span>TUTORIAL ${t.num}</span>
        <span>${t.mod}</span>
      </div>
      <h3>${t.title}</h3>
      <p>${t.summary}</p>
      <ul class="tut-topics">
        ${t.topics.map((tp) => `<li>${tp}</li>`).join('')}
      </ul>
      <div class="tut-actions">
        <a href="${GH_BLOB}/tutorials/${t.file}" target="_blank" rel="noopener noreferrer">Open Notebook ↗</a>
        <a href="#labs" data-tut-lab="${t.lab}">Try Interactive Lab →</a>
      </div>
    </article>`
  ).join('');

  grid.querySelectorAll('[data-tut-lab]').forEach((a) => {
    a.addEventListener('click', () => onOpenLab(a.dataset.tutLab));
  });
}

function renderReferences() {
  const container = document.getElementById('refs-list');
  if (!container) return;
  container.innerHTML = REFERENCES.map(
    (r) => `
    <article class="ref-item">
      <div class="ref-tag">${r.id}</div>
      <div class="ref-cite">${r.cite}</div>
      <p style="font-size:13px; color:var(--ink-secondary); margin:0 0 8px;">${r.note}</p>
      <div class="ref-mapping">
        <span>Implemented in:</span>
        ${r.modules
          .map(
            (m) =>
              `<a class="file-chip" href="${GH_BLOB}/numethods/${m}" target="_blank" rel="noopener noreferrer">${m}</a>`
          )
          .join('')}
      </div>
    </article>`
  ).join('');
}

function initApiReference(onOpenSource) {
  const searchEl = document.getElementById('api-search');
  const filtersEl = document.getElementById('api-filters');
  const countEl = document.getElementById('api-count');
  const gridEl = document.getElementById('api-grid');
  if (!gridEl) return;

  const modules = ['all', ...new Set(API_CATALOG.map((item) => item.mod))];
  let activeMod = 'all';

  filtersEl.innerHTML = modules
    .map(
      (m) =>
        `<button type="button" class="filter-btn ${m === 'all' ? 'active' : ''}" data-mod="${m}">${
          m === 'all' ? 'All (' + API_CATALOG.length + ')' : m
        }</button>`
    )
    .join('');

  function render() {
    const q = (searchEl.value || '').trim().toLowerCase();
    const filtered = API_CATALOG.filter((item) => {
      if (activeMod !== 'all' && item.mod !== activeMod) return false;
      if (!q) return true;
      return (
        item.name.toLowerCase().includes(q) ||
        item.mod.toLowerCase().includes(q) ||
        item.desc.toLowerCase().includes(q) ||
        item.sig.toLowerCase().includes(q) ||
        item.note.toLowerCase().includes(q)
      );
    });

    countEl.textContent = `Showing ${filtered.length} of ${API_CATALOG.length} public symbols in numethods.__all__`;
    gridEl.innerHTML = filtered
      .map(
        (item) => `
      <article class="api-card">
        <div class="api-card-top">
          <span class="api-symbol">${item.name}</span>
          <span class="api-mod-tag">numethods.${item.mod}</span>
        </div>
        <div class="api-sig">${item.sig.replace(/</g, '&lt;')}</div>
        <p class="api-desc">${item.desc}</p>
        <div class="api-foot">
          <span class="api-note">${item.note}</span>
          <div class="api-links">
            <button type="button" class="source-modal-trigger" data-src-file="${item.file}" data-src-line="${item.line}">View Source</button>
            <a href="${GH_BLOB}/numethods/${item.file}#L${item.line}" target="_blank" rel="noopener noreferrer">${item.file}:L${item.line} ↗</a>
          </div>
        </div>
      </article>`
      )
      .join('');

    gridEl.querySelectorAll('.source-modal-trigger').forEach((btn) => {
      btn.addEventListener('click', () => onOpenSource(btn.dataset.srcFile, parseInt(btn.dataset.srcLine, 10)));
    });
  }

  function setModule(mod) {
    activeMod = mod;
    filtersEl.querySelectorAll('.filter-btn').forEach((b) => {
      b.classList.toggle('active', b.dataset.mod === mod);
    });
    render();
  }

  filtersEl.addEventListener('click', (e) => {
    const btn = e.target.closest('.filter-btn');
    if (btn) setModule(btn.dataset.mod);
  });
  searchEl.addEventListener('input', render);

  render();
  return { setModule };
}

function initSourceModal() {
  const modal = document.getElementById('source-modal');
  const titleEl = document.getElementById('source-modal-title');
  const ghEl = document.getElementById('source-modal-gh');
  const codeEl = document.getElementById('source-modal-code');
  const closeBtn = document.getElementById('source-modal-close');

  function close() {
    modal.classList.remove('open');
  }

  closeBtn.addEventListener('click', close);
  modal.addEventListener('click', (e) => {
    if (e.target === modal) close();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && modal.classList.contains('open')) close();
  });

  return async function openSource(filename, line = 1) {
    titleEl.textContent = `numethods/${filename} (line ${line})`;
    ghEl.href = `${GH_BLOB}/numethods/${filename}#L${line}`;
    codeEl.textContent = `Loading numethods/${filename}...`;
    modal.classList.add('open');
    try {
      const text = await fetchRealSourceFile(filename);
      const lines = text.split('\n');
      const numbered = lines
        .map((ln, idx) => {
          const n = idx + 1;
          const marker = n === line ? '▶' : ' ';
          return `${marker}${String(n).padStart(4)} | ${ln}`;
        })
        .join('\n');
      codeEl.textContent = numbered;
      // Approximate scroll to target line
      const modalBody = codeEl.parentElement;
      modalBody.scrollTop = Math.max(0, (line - 6) * 19.3);
    } catch (err) {
      codeEl.textContent = `Could not load file locally: ${err.message}\nUse "Open on GitHub" above to inspect the file directly.`;
    }
  };
}

function initTheme(onThemeChange) {
  const btn = document.getElementById('theme-toggle');
  const icon = document.getElementById('theme-icon');
  const label = document.getElementById('theme-label');

  function apply(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    if (theme === 'dark') {
      icon.textContent = '☀';
      label.textContent = 'Paper';
    } else {
      icon.textContent = '☾';
      label.textContent = 'Slate';
    }
    onThemeChange();
  }

  const saved = localStorage.getItem('numethods-theme');
  if (saved === 'dark') apply('dark');

  btn.addEventListener('click', () => {
    const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    localStorage.setItem('numethods-theme', next);
    apply(next);
  });
}

function initUI() {
  // Mobile nav toggle
  const menuBtn = document.getElementById('menu-toggle');
  const navLinks = document.getElementById('nav-links');
  if (menuBtn && navLinks) {
    menuBtn.addEventListener('click', () => {
      const open = navLinks.classList.toggle('open');
      menuBtn.setAttribute('aria-expanded', String(open));
    });
    navLinks.querySelectorAll('a').forEach((a) =>
      a.addEventListener('click', () => {
        navLinks.classList.remove('open');
        menuBtn.setAttribute('aria-expanded', 'false');
      })
    );
  }

  // Copy install command
  const copyInstall = document.getElementById('copy-install-btn');
  if (copyInstall) {
    copyInstall.addEventListener('click', () => {
      navigator.clipboard?.writeText(
        'pip install git+https://github.com/denizd1/numethods.git'
      );
      copyInstall.textContent = 'Copied';
      setTimeout(() => (copyInstall.textContent = 'Copy'), 1300);
    });
  }
}

function bootstrap() {
  initUI();
  const playground = initPyodidePlayground();
  const labs = initLabs((code) => playground.sendAndRun(code));
  const hero = initHeroPreview((labKey) => labs.selectLab(labKey));
  const openSource = initSourceModal();
  const api = initApiReference(openSource);
  renderTutorials((labKey) => labs.selectLab(labKey));
  renderReferences();

  // Module architecture map links -> filter API reference
  document.querySelectorAll('[data-jump-mod]').forEach((el) => {
    el.addEventListener('click', () => api?.setModule(el.dataset.jumpMod));
  });

  initTheme(() => {
    hero.redraw();
    labs.redraw();
  });

  // Render static KaTeX expressions once deferred script loads
  const renderAllMath = () => {
    if (window.renderMathInElement) {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: '$$', right: '$$', display: true },
          { left: '\\(', right: '\\)', display: false },
        ],
        throwOnError: false,
      });
    }
  };
  if (window.renderMathInElement) renderAllMath();
  else window.addEventListener('load', renderAllMath);
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootstrap);
} else {
  bootstrap();
}
