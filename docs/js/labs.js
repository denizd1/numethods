/**
 * 10 Interactive Numerical Laboratories + Hero Live Preview for numethods.
 * Every lab mirrors real problems from examples/demo.py and Tutorials 1–10,
 * generates live equivalent Python code, and integrates with the Pyodide runner.
 */

import * as M from './math-engine.js?v=0.4.0';
import { getThemeColors, renderContourPlot, renderLegend, renderPlot } from './charts.js?v=0.4.0';

const GH_REPO = 'https://github.com/denizd1/numethods/blob/main';

function fmt(v, digits = 6) {
  if (!Number.isFinite(v)) return String(v);
  if (Math.abs(v) === 0) return '0';
  if (Math.abs(v) < 1e-4 || Math.abs(v) >= 1e5) return v.toExponential(digits > 4 ? 3 : 2);
  return Number(v.toFixed(digits)).toString();
}

function fmtExp(v) {
  if (!Number.isFinite(v)) return String(v);
  if (v === 0) return '0.00e+0';
  return v.toExponential(2);
}

function fmtMatrix(A) {
  return A.map((row) => '[ ' + row.map((v) => v.toFixed(4).padStart(8)).join('  ') + ' ]').join('\n');
}

function latexToReadable(tex) {
  return tex
    .replace(/\\text\{([^}]*)\}/g, '$1')
    .replace(/\\mathbf\{([^}]*)\}/g, '$1')
    .replace(/\\left|\\right|\\!|\\;|\\,/g, '')
    .replace(/\\qquad/g, '   ·   ')
    .replace(/\\quad/g, '  ')
    .replace(/\\frac\{([^}]*)\}\{([^}]*)\}/g, '($1) / ($2)')
    .replace(/\\tfrac\{([^}]*)\}\{([^}]*)\}/g, '$1/$2')
    .replace(/\\sqrt\{([^}]*)\}/g, '√($1)')
    .replace(/\\begin\{bmatrix\}([\s\S]*?)\\end\{bmatrix\}/g, (_, body) => '[' + body.replace(/\\\\/g, '; ').replace(/&/g, ', ') + ']')
    .replace(/\\sum/g, '∑')
    .replace(/\\int/g, '∫')
    .replace(/\\approx/g, '≈')
    .replace(/\\le/g, '≤')
    .replace(/\\ge/g, '≥')
    .replace(/\\Rightarrow/g, '=>')
    .replace(/\\cdot/g, '·')
    .replace(/\\omega/g, 'ω')
    .replace(/\\varepsilon/g, 'ε')
    .replace(/\\lambda/g, 'λ')
    .replace(/\\Delta/g, 'Δ')
    .replace(/\\Sigma/g, 'Σ')
    .replace(/\\mu/g, 'μ')
    .replace(/\\delta/g, 'δ')
    .replace(/\\pi/g, 'π')
    .replace(/\\rho/g, 'ρ')
    .replace(/\\sin/g, 'sin')
    .replace(/\\cos/g, 'cos')
    .replace(/\\ln/g, 'ln')
    .replace(/\\arctan/g, 'arctan')
    .replace(/\\max/g, 'max')
    .replace(/\\min/g, 'min')
    .replace(/\\\|/g, '‖')
    .replace(/[{}]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

export function renderMathIn(el) {
  if (!el) return;
  if (window.renderMathInElement) {
    window.renderMathInElement(el, {
      delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '\\(', right: '\\)', display: false },
      ],
      throwOnError: false,
    });
    return;
  }
  // Clean Unicode fallback if KaTeX CDN is offline or blocked
  const walk = (node) => {
    if (node.nodeType === Node.TEXT_NODE && (node.nodeValue.includes('$$') || node.nodeValue.includes('\\('))) {
      node.nodeValue = node.nodeValue
        .replace(/\$\$([\s\S]*?)\$\$/g, (_, tex) => latexToReadable(tex))
        .replace(/\\\(([\s\S]*?)\\\)/g, (_, tex) => latexToReadable(tex));
    } else if (node.nodeType === Node.ELEMENT_NODE && node.tagName !== 'CODE' && node.tagName !== 'PRE' && node.tagName !== 'SCRIPT') {
      node.childNodes.forEach(walk);
    }
  };
  walk(el);
}

function bindCodeBlock(stage, code, onRunInPython) {
  const codeEl = stage.querySelector('#lab-py-code');
  if (codeEl) codeEl.textContent = code;
  const copyBtn = stage.querySelector('#lab-copy-code');
  if (copyBtn) {
    copyBtn.onclick = () => {
      navigator.clipboard?.writeText(code);
      copyBtn.textContent = 'Copied';
      setTimeout(() => (copyBtn.textContent = 'Copy'), 1200);
    };
  }
  const runBtn = stage.querySelector('#lab-run-py');
  if (runBtn) {
    runBtn.onclick = () => onRunInPython(code);
  }
}

function codePanelHtml(filename) {
  return `
    <div class="lab-code-wrap">
      <div class="code-bar">
        <span>Equivalent <code>numethods</code> Python - ${filename}</span>
        <div class="code-actions">
          <button id="lab-copy-code" class="copy-btn" type="button">Copy</button>
          <button id="lab-run-py" class="run-in-py-btn" type="button">Run in Live Python</button>
        </div>
      </div>
      <pre class="code-pre"><code id="lab-py-code"></code></pre>
    </div>`;
}

/* =========================================================================
   HERO LIVE PREVIEW WIDGET
   ========================================================================= */

export function initHeroPreview(onJumpToLab) {
  const canvas = document.getElementById('hero-canvas');
  const legend = document.getElementById('hero-legend');
  const slider = document.getElementById('hero-slider');
  const sliderLabel = document.getElementById('hero-slider-label');
  const readout = document.getElementById('hero-readout');
  const jumpLink = document.getElementById('hero-demo-jump');
  const tabs = document.querySelectorAll('[data-hero-demo]');
  let current = 'runge';

  const labMap = { runge: 'interp', sor: 'linear', stiff: 'ode' };

  function configureSlider(mode) {
    if (mode === 'runge') {
      slider.min = '5';
      slider.max = '19';
      slider.step = '2';
      slider.value = '11';
    } else if (mode === 'sor') {
      slider.min = '0.6';
      slider.max = '1.85';
      slider.step = '0.05';
      slider.value = '1.15';
    } else {
      slider.min = '0.01';
      slider.max = '0.06';
      slider.step = '0.005';
      slider.value = '0.03';
    }
  }

  function draw() {
    const c = getThemeColors();
    if (current === 'runge') {
      const m = parseInt(slider.value, 10);
      sliderLabel.textContent = `Nodes m = ${m}`;
      const runge = (x) => 1 / (1 + 25 * x * x);
      const xsEq = Array.from({ length: m }, (_, i) => -1 + (2 * i) / (m - 1));
      const xsCh = M.chebyshevNodes(m, -1, 1);
      const pEq = M.newtonInterp(xsEq, xsEq.map(runge));
      const pCh = M.barycentricLagrange(xsCh, xsCh.map(runge));
      const spl = M.cubicSpline(xsEq, xsEq.map(runge), 'natural');

      const xs = Array.from({ length: 240 }, (_, i) => -1 + (2 * i) / 239);
      let errEq = 0, errCh = 0;
      const ptsTrue = [], ptsEq = [], ptsCh = [], ptsSp = [];
      for (const x of xs) {
        const yt = runge(x);
        const yEq = pEq.evaluate(x);
        const yCh = pCh.evaluate(x);
        errEq = Math.max(errEq, Math.abs(yEq - yt));
        errCh = Math.max(errCh, Math.abs(yCh - yt));
        ptsTrue.push([x, yt]);
        ptsEq.push([x, Math.max(-0.8, Math.min(2.2, yEq))]);
        ptsCh.push([x, yCh]);
        ptsSp.push([x, spl.evaluate(x)]);
      }
      renderPlot(canvas, {
        xLabel: 'x ∈ [-1, 1]',
        yLabel: 'f(x) = 1 / (1 + 25x²)',
        xRange: [-1, 1],
        yRange: [-0.45, 1.5],
        zeroLine: true,
        series: [
          { points: ptsTrue, color: c.ink, dashed: true, width: 1.5 },
          { points: ptsEq, color: c.c2, width: 1.9 },
          { points: ptsCh, color: c.c1, width: 2.1 },
          { points: ptsSp, color: c.c3, width: 1.9 },
        ],
      });
      renderLegend(legend, [
        { label: 'True 1/(1+25x²)', color: c.ink, dashed: true },
        { label: 'Equispaced Newton', color: c.c2 },
        { label: 'Chebyshev Lagrange', color: c.c1 },
        { label: 'CubicSpline', color: c.c3 },
      ]);
      readout.textContent = `max|err|: eq=${fmtExp(errEq)} · cheb=${fmtExp(errCh)}`;
    } else if (current === 'sor') {
      const w = parseFloat(slider.value);
      sliderLabel.textContent = `SOR ω = ${w.toFixed(2)}`;
      const A = [[4, -1, 0], [-1, 4, -1], [0, -1, 3]];
      const b = [15, 10, 10];
      const jac = M.jacobiSolve(A, b, 1e-12, 80);
      const gs = M.sorSolve(A, b, 1.0, 1e-12, 80);
      const sor = M.sorSolve(A, b, w, 1e-12, 80);
      renderPlot(canvas, {
        xLabel: 'Iteration k',
        yLabel: '||Ax - b||₂ (log)',
        logY: true,
        yRange: [1e-13, 1e2],
        series: [
          { points: jac.history.map((r, k) => [k + 1, Math.max(r, 1e-14)]), color: c.c2, width: 2 },
          { points: gs.history.map((r, k) => [k + 1, Math.max(r, 1e-14)]), color: c.c4, width: 2 },
          { points: sor.history.map((r, k) => [k + 1, Math.max(r, 1e-14)]), color: c.c1, width: 2.3 },
        ],
      });
      renderLegend(legend, [
        { label: `Jacobi (${jac.history.length} it)`, color: c.c2 },
        { label: `Gauss-Seidel (${gs.history.length} it)`, color: c.c4 },
        { label: `SOR ω=${w.toFixed(2)} (${sor.history.length} it)`, color: c.c1 },
      ]);
      readout.textContent = sor.converged ? `SOR converged in ${sor.history.length} steps` : 'SOR slow / diverging';
    } else {
      const h = parseFloat(slider.value);
      sliderLabel.textContent = `Step h = ${h.toFixed(3)}`;
      const f = (t, y) => -100 * (y - Math.sin(t)) + Math.cos(t);
      const exactPts = Array.from({ length: 120 }, (_, i) => {
        const t = (2 * i) / 119;
        return [t, Math.sin(t)];
      });
      const eu = M.odeSolveFixed('euler', f, 0, 0, h, 2.0);
      const be = M.odeSolveFixed('backward_euler', f, 0, 0, h, 2.0);
      const tr = M.odeSolveFixed('trapezoidal', f, 0, 0, h, 2.0);
      renderPlot(canvas, {
        xLabel: 't ∈ [0, 2]',
        yLabel: "y' = -100(y - sin t) + cos t",
        xRange: [0, 2],
        yRange: [-1.5, 2.0],
        zeroLine: true,
        series: [
          { points: exactPts, color: c.ink, dashed: true, width: 1.5 },
          { points: eu.ts.map((t, i) => [t, Math.max(-2.5, Math.min(2.5, eu.ys[i]))]), color: c.c2, width: 1.8 },
          { points: be.ts.map((t, i) => [t, be.ys[i]]), color: c.c3, width: 2 },
          { points: tr.ts.map((t, i) => [t, tr.ys[i]]), color: c.c1, width: 2.1 },
        ],
      });
      renderLegend(legend, [
        { label: 'Exact sin(t)', color: c.ink, dashed: true },
        { label: eu.unstable ? 'Euler (UNSTABLE!)' : 'Euler (explicit)', color: c.c2 },
        { label: 'BackwardEuler', color: c.c3 },
        { label: 'ODETrapezoidal', color: c.c1 },
      ]);
      const errTr = Math.abs(tr.ys[tr.ys.length - 1] - Math.sin(2));
      readout.textContent = `|hλ| = ${(h * 100).toFixed(1)} · Trap err=${fmtExp(errTr)}`;
    }
  }

  tabs.forEach((btn) => {
    btn.addEventListener('click', () => {
      tabs.forEach((b) => {
        b.classList.remove('active');
        b.setAttribute('aria-selected', 'false');
      });
      btn.classList.add('active');
      btn.setAttribute('aria-selected', 'true');
      current = btn.dataset.heroDemo;
      configureSlider(current);
      draw();
    });
  });

  slider.addEventListener('input', draw);
  jumpLink.addEventListener('click', () => onJumpToLab(labMap[current]));
  window.addEventListener('resize', draw);
  configureSlider(current);
  draw();

  return { redraw: draw };
}

/* =========================================================================
   LAB 1 - LINEAR SYSTEMS & ITERATIVE RELAXATION
   ========================================================================= */

function renderLinearLab(stage, onRunInPython) {
  const presets = {
    demo: {
      label: 'SPD Tridiagonal (examples/demo.py)',
      A: [[4, -1, 0], [-1, 4, -1], [0, -1, 3]],
      b: [15, 10, 10],
    },
    hilbert: {
      label: '3×3 Hilbert Matrix (Ill-Conditioned SPD)',
      A: [[1, 0.5, 1 / 3], [0.5, 1 / 3, 0.25], [1 / 3, 0.25, 0.2]],
      b: [1, 0.5, 0.25],
    },
    pivot: {
      label: 'Near-Zero Pivot (Requires Partial Pivoting)',
      A: [[0.0001, 2, 1], [3, -1, 2], [1, 4, -2]],
      b: [5, 7, 1],
    },
  };

  let curA = M.cloneMat(presets.demo.A);
  let curB = presets.demo.b.slice();
  let omega = 1.1;

  stage.innerHTML = `
    <div class="lab-header">
      <div>
        <h3>01. Linear Systems: Direct Factorizations, Stationary Relaxation &amp; Conjugate Gradient</h3>
        <p class="lab-subtitle">Solve \\(Ax = b\\) via <code>LUDecomposition</code> (\\(PA = LU\\)), <code>Cholesky</code> (\\(A = LL^T\\)), stationary relaxation (<code>Jacobi</code>, <code>GaussSeidel</code>, <code>SOR</code>), and Krylov <code>ConjugateGradient</code> (plain &amp; Jacobi-preconditioned PCG).</p>
      </div>
      <div class="lab-source-links">
        <a class="source-pill" href="${GH_REPO}/numethods/solvers.py" target="_blank" rel="noopener noreferrer">solvers.py</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial2_linear_systems.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 2</a>
      </div>
    </div>
    <div class="lab-body">
      <div class="lab-formula-bar">
        $$PA = LU, \\qquad A = LL^T \\text{ (SPD)}, \\qquad \\alpha_k = \\frac{r_k^T z_k}{p_k^T A p_k} \\text{ (PCG)}, \\qquad \\|Ax_k - b\\|_2 \\le \\text{tol}\\left(\\|b\\|_2 + \\|A\\|_F\\|x_k\\|_2\\right)$$
      </div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="lin-preset">System Preset</label>
          <select id="lin-preset">
            <option value="demo">SPD Tridiagonal (demo.py)</option>
            <option value="hilbert">3×3 Hilbert Matrix (SPD)</option>
            <option value="pivot">Small Pivot (Pivoting Test)</option>
          </select>
        </div>
        <div class="ctrl-group">
          <label for="lin-omega">SOR Relaxation ω <span id="lin-omega-val" class="ctrl-val">1.10</span></label>
          <input id="lin-omega" type="range" min="0.2" max="1.9" step="0.05" value="1.1" />
        </div>
        <div class="ctrl-group">
          <label>Editable Matrix A</label>
          <div id="lin-mat-A" class="matrix-editor"></div>
        </div>
        <div class="ctrl-group">
          <label>RHS b</label>
          <div id="lin-vec-b" class="vec-editor"></div>
        </div>
      </div>

      <div id="lin-stats" class="stat-row"></div>

      <div class="lab-split">
        <div class="chart-box">
          <div class="chart-title">
            <span>Iterative Residual Decay</span>
            <span class="chart-sub">log₁₀ ||Ax⁽ᵏ⁾ − b||₂ vs iteration</span>
          </div>
          <canvas id="lin-chart" class="chart-canvas"></canvas>
          <div id="lin-legend" class="chart-legend"></div>
        </div>

        <div style="display:flex; flex-direction:column; gap:12px;">
          <div class="chart-box">
            <div class="chart-title"><span>LU Factorization Factors (PA = LU)</span></div>
            <div id="lin-factors" style="display:flex; flex-wrap:wrap; gap:12px;"></div>
          </div>
          <div class="chart-box">
            <div class="chart-title"><span>Cholesky Factor L (A = LLᵀ)</span></div>
            <div id="lin-chol"></div>
          </div>
        </div>
      </div>

      ${codePanelHtml('solvers.py')}
    </div>`;

  const matContainer = stage.querySelector('#lin-mat-A');
  const vecContainer = stage.querySelector('#lin-vec-b');
  const presetSel = stage.querySelector('#lin-preset');
  const omegaEl = stage.querySelector('#lin-omega');
  const omegaVal = stage.querySelector('#lin-omega-val');

  function buildMatrixInputs() {
    matContainer.innerHTML = '';
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        const inp = document.createElement('input');
        inp.type = 'number';
        inp.step = 'any';
        inp.value = Number(curA[i][j].toFixed(4));
        inp.setAttribute('aria-label', `A[${i},${j}]`);
        inp.addEventListener('input', () => {
          const v = parseFloat(inp.value);
          if (Number.isFinite(v)) {
            curA[i][j] = v;
            update();
          }
        });
        matContainer.appendChild(inp);
      }
    }
    vecContainer.innerHTML = '';
    for (let i = 0; i < 3; i++) {
      const inp = document.createElement('input');
      inp.type = 'number';
      inp.step = 'any';
      inp.value = Number(curB[i].toFixed(4));
      inp.setAttribute('aria-label', `b[${i}]`);
      inp.addEventListener('input', () => {
        const v = parseFloat(inp.value);
        if (Number.isFinite(v)) {
          curB[i] = v;
          update();
        }
      });
      vecContainer.appendChild(inp);
    }
  }

  function update() {
    const c = getThemeColors();
    omega = parseFloat(omegaEl.value);
    omegaVal.textContent = omega.toFixed(2);

    let lu, xSol, res, svd;
    try {
      lu = M.luDecompose(curA);
      xSol = lu.solve(curB);
      res = M.residualNorm(curA, xSol, curB);
      svd = M.svdJacobi(curA);
    } catch (e) {
      stage.querySelector('#lin-stats').innerHTML = `<div class="stat-box"><div class="stat-label">Status</div><div class="stat-value warn">${e.message}</div></div>`;
      return;
    }

    const cond2 = svd.S[svd.S.length - 1] > 1e-15 ? svd.S[0] / svd.S[svd.S.length - 1] : Infinity;
    const chol = M.choleskyDecompose(curA);
    const jac = M.jacobiSolve(curA, curB, 1e-12, 120);
    const gs = M.sorSolve(curA, curB, 1.0, 1e-12, 120);
    const sor = M.sorSolve(curA, curB, omega, 1e-12, 120);
    const cg = M.conjugateGradient(curA, curB, 1e-12, 120);
    const pcg = M.conjugateGradient(curA, curB, 1e-12, 120, 'jacobi');

    stage.querySelector('#lin-stats').innerHTML = `
      <div class="stat-box"><div class="stat-label">Solution x (LU)</div><div class="stat-value">[${xSol.map((v) => fmt(v, 4)).join(', ')}]</div></div>
      <div class="stat-box"><div class="stat-label">det(A)</div><div class="stat-value">${fmt(lu.det, 5)}</div></div>
      <div class="stat-box"><div class="stat-label">κ₂(A) = σ_max/σ_min</div><div class="stat-value ${cond2 > 100 ? 'warn' : ''}">${fmt(cond2, 3)}</div></div>
      <div class="stat-box"><div class="stat-label">||Ax − b||₂</div><div class="stat-value good">${fmtExp(res)}</div></div>
      <div class="stat-box"><div class="stat-label">Iters (J / GS / SOR / CG)</div><div class="stat-value">${jac.converged ? jac.history.length : '-'} / ${gs.converged ? gs.history.length : '-'} / ${sor.converged ? sor.history.length : '-'} / <span class="${cg.converged ? 'good' : 'warn'}">${cg.converged ? cg.history.length : 'SPD req.'}</span></div></div>`;

    stage.querySelector('#lin-factors').innerHTML = `
      <div><div class="stat-label">L (unit lower)</div><div class="matrix-display">${fmtMatrix(lu.L)}</div></div>
      <div><div class="stat-label">U (upper)</div><div class="matrix-display">${fmtMatrix(lu.U)}</div></div>`;

    stage.querySelector('#lin-chol').innerHTML = chol.ok
      ? `<div class="matrix-display">${fmtMatrix(chol.L)}</div>`
      : `<span class="mono" style="font-size:12.5px; color: var(--terracotta);">Raises ${chol.reason} (Cholesky &amp; ConjugateGradient require symmetric positive definite A).</span>`;

    const series = [
      { points: jac.history.map((r, k) => [k + 1, Math.max(r, 1e-15)]), color: c.c2, width: 2 },
      { points: gs.history.map((r, k) => [k + 1, Math.max(r, 1e-15)]), color: c.c4, width: 2 },
      { points: sor.history.map((r, k) => [k + 1, Math.max(r, 1e-15)]), color: c.c1, width: 2.3 },
    ];
    const legendItems = [
      { label: `Jacobi (${jac.converged ? jac.history.length + ' it' : jac.reason})`, color: c.c2 },
      { label: `GaussSeidel (${gs.converged ? gs.history.length + ' it' : gs.reason})`, color: c.c4 },
      { label: `SOR ω=${omega.toFixed(2)} (${sor.converged ? sor.history.length + ' it' : sor.reason})`, color: c.c1 },
    ];
    if (cg.history.length > 0) {
      series.push({ points: cg.history.map((r, k) => [k + 1, Math.max(r, 1e-15)]), color: c.c3, width: 2.3, markers: true });
      legendItems.push({ label: `ConjugateGradient (${cg.converged ? cg.history.length + ' it' : cg.reason})`, color: c.c3 });
    }
    if (pcg.history.length > 0) {
      series.push({ points: pcg.history.map((r, k) => [k + 1, Math.max(r, 1e-15)]), color: c.c5, width: 2.0, dashed: true, markers: true });
      legendItems.push({ label: `PCG Jacobi (${pcg.converged ? pcg.history.length + ' it' : pcg.reason})`, color: c.c5, dashed: true });
    }

    renderPlot(stage.querySelector('#lin-chart'), {
      xLabel: 'Iteration k',
      yLabel: '||Ax - b||₂',
      logY: true,
      yRange: [1e-15, 1e3],
      series,
    });
    renderLegend(stage.querySelector('#lin-legend'), legendItems);

    const fmtRows = curA.map((r) => `    [${r.map((v) => Number(v.toFixed(5))).join(', ')}]`).join(',\n');
    const pyCode = `from numethods import Matrix, Vector, LUDecomposition, Cholesky, Jacobi, GaussSeidel, SOR, ConjugateGradient

A = Matrix([
${fmtRows}
])
b = Vector([${curB.map((v) => Number(v.toFixed(5))).join(', ')}])

lu = LUDecomposition(A)
print("LU solution:  ", lu.solve(b))
print(f"det(A) = {lu.det():.6g},  cond_2(A) = {A.condition_number('2'):.6g}")

for name, solver in [
    ("Jacobi",        Jacobi(A, b, tol=1e-12, max_iter=500)),
    ("Gauss-Seidel",  GaussSeidel(A, b, tol=1e-12, max_iter=500)),
    ("SOR (w=${omega.toFixed(2)})",  SOR(A, b, omega=${omega.toFixed(2)}, tol=1e-12, max_iter=500)),
    ("CG",            ConjugateGradient(A, b, tol=1e-12)),
    ("PCG (Jacobi)",  ConjugateGradient(A, b, tol=1e-12, preconditioner="jacobi")),
]:
    try:
        x = solver.solve()
        print(f"{name:<14}: {len(solver.history):3d} iters, x = {[round(v, 6) for v in x.data]}")
    except Exception as e:
        print(f"{name:<14}: {type(e).__name__}: {e}")`;
    bindCodeBlock(stage, pyCode, onRunInPython);
  }

  presetSel.addEventListener('change', () => {
    const p = presets[presetSel.value];
    curA = M.cloneMat(p.A);
    curB = p.b.slice();
    buildMatrixInputs();
    update();
  });
  omegaEl.addEventListener('input', update);

  buildMatrixInputs();
  update();
  renderMathIn(stage);
  return { redraw: update };
}

/* =========================================================================
   LAB 2 - QR & LOSS OF ORTHOGONALITY (LÄUCHLI MATRIX - TUTORIAL 3)
   ========================================================================= */

function renderQRLab(stage, onRunInPython) {
  stage.innerHTML = `
    <div class="lab-header">
      <div>
        <h3>02. Orthogonalization &amp; QR: CGS vs. MGS vs. Householder</h3>
        <p class="lab-subtitle">Reproduces the classic Läuchli matrix experiment from Tutorial 3: observe how Classical Gram–Schmidt loses orthogonality catastrophically at \\(\\varepsilon \\approx \\sqrt{\\varepsilon_{\\text{mach}}}\\) while Householder reflectors preserve orthogonality to machine precision.</p>
      </div>
      <div class="lab-source-links">
        <a class="source-pill" href="${GH_REPO}/numethods/orthogonal.py" target="_blank" rel="noopener noreferrer">orthogonal.py</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial3_orthogonalization.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 3</a>
      </div>
    </div>
    <div class="lab-body">
      <div class="lab-formula-bar">
        $$L(\\varepsilon) = \\begin{bmatrix} 1 & 1 & 1 \\\\ \\varepsilon & 0 & 0 \\\\ 0 & \\varepsilon & 0 \\\\ 0 & 0 & \\varepsilon \\end{bmatrix}, \\qquad \\text{Orthogonality Error} = \\max_{i,j}\\left|(Q^TQ - I)_{ij}\\right|$$
      </div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="qr-exp">Perturbation ε = 10⁻ᵖ <span id="qr-exp-val" class="ctrl-val">1e-7</span></label>
          <input id="qr-exp" type="range" min="1" max="8" step="0.5" value="7" />
        </div>
      </div>

      <div id="qr-stats" class="stat-row"></div>

      <div class="lab-split">
        <div class="chart-box">
          <div class="chart-title">
            <span>Loss of Orthogonality Sweep</span>
            <span class="chart-sub">max |QᵀQ − I| across ε = 10⁻¹ … 10⁻⁸</span>
          </div>
          <canvas id="qr-chart" class="chart-canvas"></canvas>
          <div id="qr-legend" class="chart-legend"></div>
        </div>

        <div class="chart-box">
          <div class="chart-title"><span>QᵀQ Deviation Matrices at Selected ε</span></div>
          <div id="qr-matrices" style="display:flex; flex-direction:column; gap:10px;"></div>
        </div>
      </div>

      ${codePanelHtml('orthogonal.py')}
    </div>`;

  const expEl = stage.querySelector('#qr-exp');
  const expVal = stage.querySelector('#qr-exp-val');

  function makeLauchli(eps) {
    return [[1, 1, 1], [eps, 0, 0], [0, eps, 0], [0, 0, eps]];
  }

  function update() {
    const c = getThemeColors();
    const p = parseFloat(expEl.value);
    const eps = Math.pow(10, -p);
    expVal.textContent = eps.toExponential(1);

    const L = makeLauchli(eps);
    const cgs = M.qrClassicalGS(L);
    const mgs = M.qrModifiedGS(L);
    const hh = M.qrHouseholder(L);

    const eCgs = M.orthogonalityError(cgs.Q);
    const eMgs = M.orthogonalityError(mgs.Q);
    const eHh = M.orthogonalityError(hh.Q);

    stage.querySelector('#qr-stats').innerHTML = `
      <div class="stat-box"><div class="stat-label">Classical GS (CGS)</div><div class="stat-value ${eCgs > 1e-4 ? 'warn' : ''}">${fmtExp(eCgs)}</div></div>
      <div class="stat-box"><div class="stat-label">Modified GS (MGS)</div><div class="stat-value">${fmtExp(eMgs)}</div></div>
      <div class="stat-box"><div class="stat-label">Householder QR</div><div class="stat-value good">${fmtExp(eHh)}</div></div>
      <div class="stat-box"><div class="stat-label">Condition κ₂(L)</div><div class="stat-value">${fmtExp(Math.sqrt(3) / eps)}</div></div>`;

    // Sweep curve
    const ptsCgs = [], ptsMgs = [], ptsHh = [];
    for (let ep = 1; ep <= 8; ep += 0.25) {
      const e = Math.pow(10, -ep);
      const A = makeLauchli(e);
      ptsCgs.push([e, Math.max(M.orthogonalityError(M.qrClassicalGS(A).Q), 1e-17)]);
      ptsMgs.push([e, Math.max(M.orthogonalityError(M.qrModifiedGS(A).Q), 1e-17)]);
      ptsHh.push([e, Math.max(M.orthogonalityError(M.qrHouseholder(A).Q), 1e-17)]);
    }

    renderPlot(stage.querySelector('#qr-chart'), {
      xLabel: 'Läuchli parameter ε (log)',
      yLabel: 'max |QᵀQ - I| (log)',
      logX: true,
      logY: true,
      yRange: [1e-17, 1e1],
      vLines: [{ x: eps, color: c.inkMuted, label: `ε=${eps.toExponential(0)}` }],
      series: [
        { points: ptsCgs, color: c.c2, width: 2.2 },
        { points: ptsMgs, color: c.c4, width: 2.1 },
        { points: ptsHh, color: c.c3, width: 2.2 },
      ],
    });
    renderLegend(stage.querySelector('#qr-legend'), [
      { label: 'QRGramSchmidt (CGS ~ κ²ε_mach)', color: c.c2 },
      { label: 'QRModifiedGramSchmidt (MGS ~ κε_mach)', color: c.c4 },
      { label: 'QRHouseholder (~ ε_mach)', color: c.c3 },
    ]);

    const qtqCgs = M.matMul(M.transpose(cgs.Q), cgs.Q);
    const qtqHh = M.matMul(M.transpose(hh.Q), hh.Q).slice(0, 3).map((r) => r.slice(0, 3));
    stage.querySelector('#qr-matrices').innerHTML = `
      <div><div class="stat-label">Classical GS: QᵀQ (note off-diagonal drift)</div><div class="matrix-display">${fmtMatrix(qtqCgs)}</div></div>
      <div><div class="stat-label">Householder: (QᵀQ)₃ₓ₃ (stays identity)</div><div class="matrix-display">${fmtMatrix(qtqHh)}</div></div>`;

    const pyCode = `from numethods import Matrix, QRGramSchmidt, QRModifiedGramSchmidt, QRHouseholder

eps = ${eps.toExponential(1)}
L = Matrix([[1, 1, 1], [eps, 0, 0], [0, eps, 0], [0, 0, eps]])

def orth_error(Q):
    QtQ = Q.T @ Q
    return max(abs(QtQ[i, j] - (1.0 if i == j else 0.0))
               for i in range(QtQ.m) for j in range(QtQ.n))

for name, cls in [
    ("Classical GS", QRGramSchmidt),
    ("Modified GS",  QRModifiedGramSchmidt),
    ("Householder",  QRHouseholder),
]:
    qr = cls(L)
    print(f"{name:<13}: max |Q^T Q - I| = {orth_error(qr.Q):.3e}")`;
    bindCodeBlock(stage, pyCode, onRunInPython);
  }

  expEl.addEventListener('input', update);
  update();
  renderMathIn(stage);
  return { redraw: update };
}

/* =========================================================================
   LAB 3 - ROOT-FINDING ARENA & LIVE TRACE (TUTORIAL 4)
   ========================================================================= */

function renderRootsLab(stage, onRunInPython) {
  let sub = '1d';

  const problems = {
    x10: {
      name: 'x¹⁰ − 1  (Tutorial 4: Flat Left Side - Illinois vs Plain Regula Falsi)',
      f: (x) => Math.pow(x, 10) - 1,
      df: (x) => 10 * Math.pow(x, 9),
      a: 0, b: 1.3, x0: 0.8, root: 1.0,
      pyF: 'lambda x: x**10 - 1',
      pyDf: 'lambda x: 10 * x**9',
      latex: 'f(x) = x^{10} - 1, \\quad [a, b] = [0, 1.3], \\quad r^* = 1',
    },
    sqrt2: {
      name: 'x² − 2  (examples/demo.py)',
      f: (x) => x * x - 2,
      df: (x) => 2 * x,
      a: 0, b: 2, x0: 1.0, root: Math.SQRT2,
      pyF: 'lambda x: x**2 - 2',
      pyDf: 'lambda x: 2 * x',
      latex: 'f(x) = x^2 - 2, \\quad [a, b] = [0, 2], \\quad r^* = \\sqrt{2}',
    },
    dottie: {
      name: 'cos(x) − x  (Dottie Number)',
      f: (x) => Math.cos(x) - x,
      df: (x) => -Math.sin(x) - 1,
      a: 0, b: 1.5, x0: 0.2, root: 0.7390851332151607,
      pyF: 'lambda x: math.cos(x) - x',
      pyDf: 'lambda x: -math.sin(x) - 1',
      latex: 'f(x) = \\cos(x) - x, \\quad [a, b] = [0, 1.5], \\quad r^* \\approx 0.739085',
    },
    triple: {
      name: '(x − 1)³  (Multiplicity 3 - Linear Newton Degradation)',
      f: (x) => Math.pow(x - 1, 3),
      df: (x) => 3 * Math.pow(x - 1, 2),
      a: 0, b: 2.2, x0: 2.0, root: 1.0,
      pyF: 'lambda x: (x - 1)**3',
      pyDf: 'lambda x: 3 * (x - 1)**2',
      latex: 'f(x) = (x - 1)^3, \\quad \\text{multiplicity } m = 3 \\;\\Rightarrow\\; \\text{Newton drops to linear rate } \\frac{2}{3}',
    },
  };

  const systems2d = {
    circle: {
      name: 'Circle–Hyperbola Intersection (Tutorial 4)',
      F: ([x, y]) => [x * x + y * y - 4, x * y - 1],
      J: ([x, y]) => [[2 * x, 2 * y], [y, x]],
      x0: [2.4, 0.2],
      latex: 'F(x, y) = \\begin{bmatrix} x^2 + y^2 - 4 \\\\ x y - 1 \\end{bmatrix} = \\mathbf{0}, \\qquad (x^*, y^*) = \\left(\\sqrt{2+\\sqrt{3}},\\; \\sqrt{2-\\sqrt{3}}\\right)',
      pyDef: `def F(v):
    x, y = v
    return [x**2 + y**2 - 4.0, x * y - 1.0]

def J(v):
    x, y = v
    return [[2.0 * x, 2.0 * y], [y, x]]`,
    },
    expcirc: {
      name: 'Exponential–Circle Intersection',
      F: ([x, y]) => [Math.exp(x) + y - 2, x * x + y * y - 2],
      J: ([x, y]) => [[Math.exp(x), 1], [2 * x, 2 * y]],
      x0: [0.8, 1.0],
      latex: 'F(x, y) = \\begin{bmatrix} e^x + y - 2 \\\\ x^2 + y^2 - 2 \\end{bmatrix} = \\mathbf{0}',
      pyDef: `def F(v):
    x, y = v
    return [math.exp(x) + y - 2.0, x**2 + y**2 - 2.0]

def J(v):
    x, y = v
    return [[math.exp(x), 1.0], [2.0 * x, 2.0 * y]]`,
    },
    coupled: {
      name: 'Coupled Quadratic System',
      F: ([x, y]) => [x * x - y - 1, x - y * y + 1],
      J: ([x, y]) => [[2 * x, -1], [1, -2 * y]],
      x0: [1.8, 1.6],
      latex: 'F(x, y) = \\begin{bmatrix} x^2 - y - 1 \\\\ x - y^2 + 1 \\end{bmatrix} = \\mathbf{0}',
      pyDef: `def F(v):
    x, y = v
    return [x**2 - y - 1.0, x - y**2 + 1.0]

def J(v):
    x, y = v
    return [[2.0 * x, -1.0], [1.0, -2.0 * y]]`,
    },
  };

  stage.innerHTML = `
    <div class="lab-header">
      <div>
        <h3>03. Root-Finding Arena: 1D Solvers &amp; Multidimensional Nonlinear Systems</h3>
        <p class="lab-subtitle">Compare 1D solvers (<code>Bisection</code>, <code>RegulaFalsi</code>, <code>Brent</code>, <code>Secant</code>, <code>NewtonRoot</code>) or solve coupled nonlinear systems \\(F(\\mathbf{x}) = \\mathbf{0}\\) with damped <code>NewtonSystem</code> and \\(O(n^2)\\) <code>Broyden</code>.</p>
      </div>
      <div class="lab-source-links">
        <a class="source-pill" href="${GH_REPO}/numethods/roots.py" target="_blank" rel="noopener noreferrer">roots.py</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial4_root_finding.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 4</a>
      </div>
    </div>
    <div class="lab-body">
      <div class="subtab-bar">
        <button class="subtab-btn active" data-root-sub="1d" type="button">Part A · 1D Scalar Equations</button>
        <button class="subtab-btn" data-root-sub="2d" type="button">Part B · 2D Nonlinear Systems (NewtonSystem &amp; Broyden)</button>
      </div>
      <div id="root-content"></div>
      ${codePanelHtml('roots.py')}
    </div>`;

  const content = stage.querySelector('#root-content');
  const subBtns = stage.querySelectorAll('[data-root-sub]');
  renderMathIn(stage.querySelector('.lab-header'));

  function draw1D() {
    content.innerHTML = `
      <div id="root-formula" class="lab-formula-bar"></div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="root-prob">Benchmark Equation</label>
          <select id="root-prob">
            <option value="x10">x¹⁰ − 1 (Flat Left Side · Tutorial 4)</option>
            <option value="sqrt2">x² − 2 (demo.py)</option>
            <option value="dottie">cos(x) − x (Dottie Number)</option>
            <option value="triple">(x − 1)³ (Multiplicity 3)</option>
          </select>
        </div>
        <div class="ctrl-group">
          <label for="root-tol">Tolerance 10⁻ᵏ <span id="root-tol-val" class="ctrl-val">1e-12</span></label>
          <input id="root-tol" type="range" min="4" max="13" step="1" value="12" />
        </div>
        <div class="ctrl-group">
          <label for="root-trace-sel">Trace Table Solver</label>
          <select id="root-trace-sel">
            <option value="brent">Brent</option>
            <option value="newton">NewtonRoot</option>
            <option value="illinois">RegulaFalsi (Illinois)</option>
            <option value="secant">Secant</option>
            <option value="bisection">Bisection</option>
          </select>
        </div>
      </div>

      <div id="root-stats" class="stat-row"></div>

      <div class="lab-split-equal">
        <div class="chart-box">
          <div class="chart-title">
            <span>Convergence Rate Race</span>
            <span class="chart-sub">log₁₀ |xₖ − r*| vs iteration k</span>
          </div>
          <canvas id="root-err-chart" class="chart-canvas"></canvas>
          <div id="root-legend" class="chart-legend"></div>
        </div>

        <div class="chart-box">
          <div class="chart-title">
            <span id="root-trace-title">Step-by-Step Trace</span>
            <span class="chart-sub">matches numethods.print_trace()</span>
          </div>
          <div class="table-wrap">
            <table class="num-table" id="root-trace-table"></table>
          </div>
        </div>
      </div>`;

    const probSel = content.querySelector('#root-prob');
    const tolEl = content.querySelector('#root-tol');
    const tolVal = content.querySelector('#root-tol-val');
    const traceSel = content.querySelector('#root-trace-sel');

    const render = () => {
      const c = getThemeColors();
      const p = problems[probSel.value];
      const tol = Math.pow(10, -parseInt(tolEl.value, 10));
      tolVal.textContent = tol.toExponential(0);

      const formEl = content.querySelector('#root-formula');
      formEl.innerHTML = `$$${p.latex}$$`;
      renderMathIn(formEl);

      const res = {
        bisection: M.bisection(p.f, p.a, p.b, tol, 150),
        plainRF: M.regulaFalsi(p.f, p.a, p.b, tol, 150, false),
        illinois: M.regulaFalsi(p.f, p.a, p.b, tol, 150, true),
        brent: M.brentRoot(p.f, p.a, p.b, tol, 150),
        secant: M.secantRoot(p.f, p.a, p.b, tol, 150),
        newton: M.newtonRoot(p.f, p.df, p.x0, tol, 150),
      };

      content.querySelector('#root-stats').innerHTML = [
        ['Brent', res.brent, true],
        ['NewtonRoot', res.newton, false],
        ['RegulaFalsi (Illinois)', res.illinois, false],
        ['RegulaFalsi (Plain)', res.plainRF, false],
        ['Bisection', res.bisection, false],
      ]
        .map(
          ([label, r, hi]) => `
          <div class="stat-box">
            <div class="stat-label">${label}</div>
            <div class="stat-value ${hi ? 'good' : !r.converged ? 'warn' : ''}">${r.converged ? r.steps.length + ' iters' : '>' + r.steps.length + ' (stalled)'}</div>
          </div>`
        )
        .join('');

      const mkPts = (r) => r.steps.slice(0, 60).map((s, idx) => [idx + 1, Math.max(Math.abs(s.x - p.root), 1e-16)]);
      renderPlot(content.querySelector('#root-err-chart'), {
        xLabel: 'Iteration k',
        yLabel: '|xₖ - r*| (log)',
        logY: true,
        yRange: [1e-16, 1e1],
        series: [
          { points: mkPts(res.bisection), color: c.c6, width: 1.8 },
          { points: mkPts(res.plainRF), color: c.c2, width: 1.8, dashed: true },
          { points: mkPts(res.illinois), color: c.c4, width: 2.0 },
          { points: mkPts(res.brent), color: c.c1, width: 2.3 },
          { points: mkPts(res.newton), color: c.c3, width: 2.1 },
        ],
      });
      renderLegend(content.querySelector('#root-legend'), [
        { label: 'Bisection', color: c.c6 },
        { label: 'RegulaFalsi (plain)', color: c.c2, dashed: true },
        { label: 'RegulaFalsi (Illinois)', color: c.c4 },
        { label: 'Brent', color: c.c1 },
        { label: 'NewtonRoot', color: c.c3 },
      ]);

      const chosen = res[traceSel.value];
      content.querySelector('#root-trace-title').textContent = `Trace - ${traceSel.options[traceSel.selectedIndex].text} (root ≈ ${chosen.root.toFixed(10)})`;
      const rowsHtml = chosen.steps
        .slice(0, 30)
        .map(
          (s) => `<tr>
            <td>${s.iter}</td>
            <td>${s.x.toFixed(10)}</td>
            <td>${fmtExp(s.fx)}</td>
            <td>${fmtExp(Math.abs(s.x - p.root))}</td>
            <td>${s.step ? s.step : fmtExp(s.err)}</td>
          </tr>`
        )
        .join('');
      content.querySelector('#root-trace-table').innerHTML = `
        <thead><tr><th>iter</th><th>x_k</th><th>f(x_k)</th><th>|x_k − r*|</th><th>${traceSel.value === 'brent' ? 'step type' : 'Δ / bracket'}</th></tr></thead>
        <tbody>${rowsHtml}</tbody>`;

      const pyCode = `import math
from numethods import Bisection, RegulaFalsi, Brent, Secant, NewtonRoot, print_trace

f  = ${p.pyF}
df = ${p.pyDf}
tol = ${tol.toExponential(0)}

for name, solver in [
    ("Bisection",               Bisection(f, ${p.a}, ${p.b}, tol=tol)),
    ("RegulaFalsi (plain)",     RegulaFalsi(f, ${p.a}, ${p.b}, tol=tol, illinois=False, max_iter=5000)),
    ("RegulaFalsi (Illinois)",  RegulaFalsi(f, ${p.a}, ${p.b}, tol=tol)),
    ("Brent",                   Brent(f, ${p.a}, ${p.b}, tol=tol)),
    ("Secant",                  Secant(f, ${p.a}, ${p.b}, tol=tol)),
    ("NewtonRoot",              NewtonRoot(f, df, x0=${p.x0}, tol=tol)),
]:
    steps = solver.trace()
    print(f"{name:<24}: root = {solver.solve():.12f}  ({len(steps)} steps)")

print("\\nBrent Trace:")
print_trace(Brent(f, ${p.a}, ${p.b}, tol=tol).trace())`;
      bindCodeBlock(stage, pyCode, onRunInPython);
    };

    probSel.addEventListener('change', render);
    tolEl.addEventListener('input', render);
    traceSel.addEventListener('change', render);
    render();
  }

  function draw2D() {
    content.innerHTML = `
      <div id="sys-formula" class="lab-formula-bar"></div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="sys-prob">Nonlinear System F(x, y) = 0</label>
          <select id="sys-prob">
            <option value="circle">Circle–Hyperbola Intersection (Tutorial 4)</option>
            <option value="expcirc">Exponential–Circle Intersection</option>
            <option value="coupled">Coupled Quadratic System</option>
          </select>
        </div>
        <div class="ctrl-group">
          <label for="sys-x0">Start x₀ <span id="sys-x0-val" class="ctrl-val">2.4</span></label>
          <input id="sys-x0" type="range" min="0.4" max="3.2" step="0.1" value="2.4" />
        </div>
        <div class="ctrl-group">
          <label for="sys-y0">Start y₀ <span id="sys-y0-val" class="ctrl-val">0.2</span></label>
          <input id="sys-y0" type="range" min="0.1" max="2.5" step="0.1" value="0.2" />
        </div>
        <div class="ctrl-group">
          <label for="sys-trace-sel">Trace Table Solver</label>
          <select id="sys-trace-sel">
            <option value="newton">NewtonSystem (Armijo damped)</option>
            <option value="broyden">Broyden (O(n²) rank-1)</option>
          </select>
        </div>
      </div>

      <div id="sys-stats" class="stat-row"></div>

      <div class="lab-split-equal">
        <div class="chart-box">
          <div class="chart-title">
            <span>Residual Norm Convergence</span>
            <span class="chart-sub">log₁₀ ||F(xₖ)||₂: Quadratic Newton vs. Superlinear Broyden</span>
          </div>
          <canvas id="sys-chart" class="chart-canvas"></canvas>
          <div id="sys-legend" class="chart-legend"></div>
        </div>
        <div class="chart-box">
          <div class="chart-title">
            <span id="sys-trace-title">Iteration Trace</span>
            <span class="chart-sub">NewtonSystem / Broyden .trace()</span>
          </div>
          <div class="table-wrap">
            <table class="num-table" id="sys-trace-table"></table>
          </div>
        </div>
      </div>`;

    const probSel = content.querySelector('#sys-prob');
    const x0El = content.querySelector('#sys-x0');
    const y0El = content.querySelector('#sys-y0');
    const x0Val = content.querySelector('#sys-x0-val');
    const y0Val = content.querySelector('#sys-y0-val');
    const traceSel = content.querySelector('#sys-trace-sel');

    const render = () => {
      const c = getThemeColors();
      const prob = systems2d[probSel.value];
      const x0 = [parseFloat(x0El.value), parseFloat(y0El.value)];
      x0Val.textContent = x0[0].toFixed(1);
      y0Val.textContent = x0[1].toFixed(1);

      const formEl = content.querySelector('#sys-formula');
      formEl.innerHTML = `$$${prob.latex}$$`;
      renderMathIn(formEl);

      const nsExact = M.newtonSystem(prob.F, x0, prob.J, 1e-12, 60, true);
      const nsFD = M.newtonSystem(prob.F, x0, null, 1e-12, 60, true);
      const br = M.broydenSystem(prob.F, x0, null, 1e-12, 100);

      content.querySelector('#sys-stats').innerHTML = `
        <div class="stat-box"><div class="stat-label">Solution (x*, y*)</div><div class="stat-value good">[${nsExact.x[0].toFixed(6)}, ${nsExact.x[1].toFixed(6)}]</div></div>
        <div class="stat-box"><div class="stat-label">NewtonSystem (exact J)</div><div class="stat-value good">${nsExact.converged ? (nsExact.steps.length - 1) + ' iters' : 'failed'}</div></div>
        <div class="stat-box"><div class="stat-label">NewtonSystem (FD J)</div><div class="stat-value">${nsFD.converged ? (nsFD.steps.length - 1) + ' iters' : 'failed'}</div></div>
        <div class="stat-box"><div class="stat-label">Broyden (rank-1 O(n²))</div><div class="stat-value">${br.converged ? (br.steps.length - 1) + ' iters' : 'failed'}</div></div>`;

      renderPlot(content.querySelector('#sys-chart'), {
        xLabel: 'Iteration k',
        yLabel: '||F(xₖ)||₂ (log)',
        logY: true,
        yRange: [1e-15, 1e2],
        series: [
          { points: nsExact.steps.map((s) => [s.iter, Math.max(s.fnorm, 1e-16)]), color: c.c1, width: 2.3, markers: true },
          { points: nsFD.steps.map((s) => [s.iter, Math.max(s.fnorm, 1e-16)]), color: c.c3, width: 1.9, dashed: true },
          { points: br.steps.map((s) => [s.iter, Math.max(s.fnorm, 1e-16)]), color: c.c2, width: 2.1, markers: true },
        ],
      });
      renderLegend(content.querySelector('#sys-legend'), [
        { label: `NewtonSystem exact J (${nsExact.steps.length - 1} it)`, color: c.c1 },
        { label: `NewtonSystem central FD (${nsFD.steps.length - 1} it)`, color: c.c3, dashed: true },
        { label: `Broyden O(n²) (${br.steps.length - 1} it)`, color: c.c2 },
      ]);

      const chosen = traceSel.value === 'newton' ? nsExact : br;
      content.querySelector('#sys-trace-title').textContent = `Trace - ${traceSel.value === 'newton' ? 'NewtonSystem' : 'Broyden'}`;
      const rowsHtml = chosen.steps
        .slice(0, 25)
        .map(
          (s) => `<tr>
            <td>${s.iter}</td>
            <td>${s.x[0].toFixed(7)}</td>
            <td>${s.x[1].toFixed(7)}</td>
            <td>${fmtExp(s.fnorm)}</td>
            <td>${s.alpha !== undefined ? s.alpha.toFixed(2) : fmtExp(s.stepNorm)}</td>
          </tr>`
        )
        .join('');
      content.querySelector('#sys-trace-table').innerHTML = `
        <thead><tr><th>iter</th><th>x</th><th>y</th><th>||F(x)||₂</th><th>${traceSel.value === 'newton' ? 'α (Armijo)' : '||s_k||₂'}</th></tr></thead>
        <tbody>${rowsHtml}</tbody>`;

      const pyCode = `import math
from numethods import NewtonSystem, Broyden, print_trace

${prob.pyDef}

x0 = [${x0[0].toFixed(2)}, ${x0[1].toFixed(2)}]
ns = NewtonSystem(F, x0, J=J, tol=1e-12)
ns_fd = NewtonSystem(F, x0, tol=1e-12)
br = Broyden(F, x0, tol=1e-12)

print(f"NewtonSystem (exact J): {[round(v, 8) for v in ns.solve().data]}  ({len(ns.trace())-1} iters)")
print(f"NewtonSystem (FD J):    {[round(v, 8) for v in ns_fd.solve().data]}  ({len(ns_fd.trace())-1} iters)")
print(f"Broyden (rank-1):       {[round(v, 8) for v in br.solve().data]}  ({len(br.trace())-1} iters)")
print("\\nNewtonSystem trace:")
print_trace(ns.trace())`;
      bindCodeBlock(stage, pyCode, onRunInPython);
    };

    probSel.addEventListener('change', () => {
      const p = systems2d[probSel.value];
      x0El.value = String(p.x0[0]);
      y0El.value = String(p.x0[1]);
      render();
    });
    x0El.addEventListener('input', render);
    y0El.addEventListener('input', render);
    traceSel.addEventListener('change', render);
    render();
  }

  function redraw() {
    if (sub === '1d') draw1D();
    else draw2D();
  }

  subBtns.forEach((b) => {
    b.addEventListener('click', () => {
      subBtns.forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      sub = b.dataset.rootSub;
      redraw();
    });
  });

  redraw();
  return { redraw };
}

/* =========================================================================
   LAB 4 - INTERPOLATION: RUNGE, CHEBYSHEV & CUBIC SPLINES (TUTORIAL 5)
   ========================================================================= */

function renderInterpLab(stage, onRunInPython) {
  const funcs = {
    runge: {
      name: 'Runge Function 1 / (1 + 25x²)',
      f: (x) => 1 / (1 + 25 * x * x),
      df: (x) => (-50 * x) / Math.pow(1 + 25 * x * x, 2),
      a: -1, b: 1, yRange: [-0.5, 1.5],
      pyDef: 'def f(x): return 1.0 / (1.0 + 25.0 * x**2)',
    },
    velocity: {
      name: 'Geophysical Velocity Profile (Tutorial 5)',
      f: (z) => 2.0 + 0.8 * z + 0.1 * Math.sin((2 * Math.PI * z) / 3),
      df: (z) => 0.8 + (0.2 * Math.PI / 3) * Math.cos((2 * Math.PI * z) / 3),
      a: 0, b: 5, yRange: [1.8, 6.4],
      pyDef: 'def f(z): return 2.0 + 0.8 * z + 0.1 * math.sin(2 * math.pi * z / 3)',
    },
    absx: {
      name: 'Non-Smooth |x| on [-1, 1]',
      f: (x) => Math.abs(x),
      df: (x) => (x >= 0 ? 1 : -1),
      a: -1, b: 1, yRange: [-0.2, 1.35],
      pyDef: 'def f(x): return abs(x)',
    },
  };

  stage.innerHTML = `
    <div class="lab-header">
      <div>
        <h3>04. Interpolation: Runge Phenomenon, Chebyshev Nodes &amp; Cubic Splines</h3>
        <p class="lab-subtitle">Compare equispaced <code>NewtonInterpolation</code>, barycentric <code>LagrangeInterpolation</code> on <code>chebyshev_nodes</code>, and natural/clamped <code>CubicSpline</code> (Thomas tridiagonal solver).</p>
      </div>
      <div class="lab-source-links">
        <a class="source-pill" href="${GH_REPO}/numethods/interpolation.py" target="_blank" rel="noopener noreferrer">interpolation.py</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial5_interpolation.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 5</a>
      </div>
    </div>
    <div class="lab-body">
      <div class="lab-formula-bar">
        $$p(t) = \\frac{\\sum_{i=0}^n \\frac{w_i}{t - x_i} y_i}{\\sum_{i=0}^n \\frac{w_i}{t - x_i}}, \\qquad x_k^{\\text{Cheb}} = \\frac{a+b}{2} + \\frac{b-a}{2}\\cos\\!\\left(\\frac{2k+1}{2m}\\pi\\right)$$
      </div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="int-fn">Target Function</label>
          <select id="int-fn">
            <option value="runge">Runge Function 1 / (1 + 25x²)</option>
            <option value="velocity">Geophysical Borehole Velocity v(z)</option>
            <option value="absx">Non-Smooth |x|</option>
          </select>
        </div>
        <div class="ctrl-group">
          <label for="int-m">Nodes m <span id="int-m-val" class="ctrl-val">11</span></label>
          <input id="int-m" type="range" min="4" max="23" step="1" value="11" />
        </div>
        <div class="ctrl-group">
          <label>Methods Displayed</label>
          <div class="ctrl-checks">
            <label class="ctrl-check"><input type="checkbox" id="int-show-eq" checked /> Equispaced Newton</label>
            <label class="ctrl-check"><input type="checkbox" id="int-show-ch" checked /> Chebyshev Lagrange</label>
            <label class="ctrl-check"><input type="checkbox" id="int-show-sp" checked /> Natural Spline</label>
            <label class="ctrl-check"><input type="checkbox" id="int-show-cl" /> Clamped Spline</label>
          </div>
        </div>
      </div>

      <div id="int-stats" class="stat-row"></div>

      <div class="lab-split-equal">
        <div class="chart-box">
          <div class="chart-title"><span>Interpolants vs. True Function</span></div>
          <canvas id="int-curve-chart" class="chart-canvas"></canvas>
          <div id="int-legend" class="chart-legend"></div>
        </div>
        <div class="chart-box">
          <div class="chart-title">
            <span>Pointwise Error |p(x) − f(x)|</span>
            <span class="chart-sub">log₁₀ scale across domain</span>
          </div>
          <canvas id="int-err-chart" class="chart-canvas"></canvas>
        </div>
      </div>

      ${codePanelHtml('interpolation.py')}
    </div>`;

  const fnSel = stage.querySelector('#int-fn');
  const mEl = stage.querySelector('#int-m');
  const mVal = stage.querySelector('#int-m-val');
  const chkEq = stage.querySelector('#int-show-eq');
  const chkCh = stage.querySelector('#int-show-ch');
  const chkSp = stage.querySelector('#int-show-sp');
  const chkCl = stage.querySelector('#int-show-cl');

  function update() {
    const c = getThemeColors();
    const fn = funcs[fnSel.value];
    const m = parseInt(mEl.value, 10);
    mVal.textContent = String(m);

    const xsEq = Array.from({ length: m }, (_, i) => fn.a + ((fn.b - fn.a) * i) / (m - 1));
    const ysEq = xsEq.map(fn.f);
    const xsCh = M.chebyshevNodes(m, fn.a, fn.b);
    const ysCh = xsCh.map(fn.f);

    const pEq = M.newtonInterp(xsEq, ysEq);
    const pCh = M.barycentricLagrange(xsCh, ysCh);
    const spNat = M.cubicSpline(xsEq, ysEq, 'natural');
    const spCl = M.cubicSpline(xsEq, ysEq, 'clamped', [fn.df(fn.a), fn.df(fn.b)]);

    const N = 320;
    const grid = Array.from({ length: N }, (_, i) => fn.a + ((fn.b - fn.a) * i) / (N - 1));
    const maxErr = (ev) => Math.max(...grid.map((x) => Math.abs(ev.evaluate(x) - fn.f(x))));

    const eEq = maxErr(pEq);
    const eCh = maxErr(pCh);
    const eNat = maxErr(spNat);
    const eCl = maxErr(spCl);

    stage.querySelector('#int-stats').innerHTML = `
      <div class="stat-box"><div class="stat-label">Equispaced Newton ||e||_∞</div><div class="stat-value ${eEq > 0.1 ? 'warn' : ''}">${fmtExp(eEq)}</div></div>
      <div class="stat-box"><div class="stat-label">Chebyshev Lagrange ||e||_∞</div><div class="stat-value good">${fmtExp(eCh)}</div></div>
      <div class="stat-box"><div class="stat-label">Natural Spline ||e||_∞</div><div class="stat-value good">${fmtExp(eNat)}</div></div>
      <div class="stat-box"><div class="stat-label">Clamped Spline ||e||_∞</div><div class="stat-value good">${fmtExp(eCl)}</div></div>`;

    const curveSeries = [{ points: grid.map((x) => [x, fn.f(x)]), color: c.ink, dashed: true, width: 1.6 }];
    const errSeries = [];
    const legendItems = [{ label: 'True f(x)', color: c.ink, dashed: true }];

    const clampY = (y) => Math.max(fn.yRange[0] - 1.5, Math.min(fn.yRange[1] + 1.5, y));
    if (chkEq.checked) {
      curveSeries.push({ points: grid.map((x) => [x, clampY(pEq.evaluate(x))]), color: c.c2, width: 1.9 });
      errSeries.push({ points: grid.map((x) => [x, Math.max(Math.abs(pEq.evaluate(x) - fn.f(x)), 1e-16)]), color: c.c2, width: 1.9 });
      legendItems.push({ label: 'Equispaced Newton', color: c.c2 });
    }
    if (chkCh.checked) {
      curveSeries.push({ points: grid.map((x) => [x, clampY(pCh.evaluate(x))]), color: c.c1, width: 2.1 });
      errSeries.push({ points: grid.map((x) => [x, Math.max(Math.abs(pCh.evaluate(x) - fn.f(x)), 1e-16)]), color: c.c1, width: 2.1 });
      legendItems.push({ label: 'Chebyshev Lagrange', color: c.c1 });
    }
    if (chkSp.checked) {
      curveSeries.push({ points: grid.map((x) => [x, spNat.evaluate(x)]), color: c.c3, width: 2.0 });
      errSeries.push({ points: grid.map((x) => [x, Math.max(Math.abs(spNat.evaluate(x) - fn.f(x)), 1e-16)]), color: c.c3, width: 2.0 });
      legendItems.push({ label: 'Natural CubicSpline', color: c.c3 });
    }
    if (chkCl.checked) {
      curveSeries.push({ points: grid.map((x) => [x, spCl.evaluate(x)]), color: c.c4, width: 2.0 });
      errSeries.push({ points: grid.map((x) => [x, Math.max(Math.abs(spCl.evaluate(x) - fn.f(x)), 1e-16)]), color: c.c4, width: 2.0 });
      legendItems.push({ label: 'Clamped CubicSpline', color: c.c4 });
    }
    curveSeries.push({ type: 'scatter', points: xsEq.map((x, i) => [x, ysEq[i]]), color: c.ink, radius: 3 });

    renderPlot(stage.querySelector('#int-curve-chart'), {
      xLabel: 'x',
      yLabel: 'y',
      xRange: [fn.a, fn.b],
      yRange: fn.yRange,
      zeroLine: true,
      series: curveSeries,
    });
    renderLegend(stage.querySelector('#int-legend'), legendItems);

    renderPlot(stage.querySelector('#int-err-chart'), {
      xLabel: 'x',
      yLabel: '|p(x) - f(x)| (log)',
      xRange: [fn.a, fn.b],
      logY: true,
      yRange: [1e-12, 1e2],
      series: errSeries,
    });

    const pyCode = `import math
from numethods import NewtonInterpolation, LagrangeInterpolation, CubicSpline, chebyshev_nodes

${fn.pyDef}
a, b, m = ${fn.a}, ${fn.b}, ${m}
xs_eq = [a + (b - a) * i / (m - 1) for i in range(m)]
xs_ch = chebyshev_nodes(m, a, b)

p_eq = NewtonInterpolation(xs_eq, [f(x) for x in xs_eq])
p_ch = LagrangeInterpolation(xs_ch, [f(x) for x in xs_ch])
spl  = CubicSpline(xs_eq, [f(x) for x in xs_eq], bc="natural")

grid = [a + (b - a) * i / 499 for i in range(500)]
for name, obj in [("Equispaced Newton", p_eq), ("Chebyshev Lagrange", p_ch), ("Natural CubicSpline", spl)]:
    err = max(abs(obj.evaluate(t) - f(t)) for t in grid)
    print(f"{name:<20}: max error = {err:.3e}")`;
    bindCodeBlock(stage, pyCode, onRunInPython);
  }

  [fnSel, mEl, chkEq, chkCh, chkSp, chkCl].forEach((el) => el.addEventListener('input', update));
  update();
  renderMathIn(stage);
  return { redraw: update };
}

/* =========================================================================
   LAB 5 - EIGENVALUES, FRANCIS QR & ONE-SIDED JACOBI SVD (TUTORIAL 6)
   ========================================================================= */

function renderEigenLab(stage, onRunInPython) {
  const matrices = {
    sym: {
      name: 'Symmetric 3×3 (Tutorial 6)',
      A: [[6, 2, 1], [2, 3, 1], [1, 1, 1]],
      shiftRange: [-1, 8], defaultShift: 2.2,
    },
    demo: {
      name: 'Symmetric 3×3 (examples/demo.py)',
      A: [[4, 1, 1], [1, 3, 0], [1, 0, 2]],
      shiftRange: [0, 6], defaultShift: 2.8,
    },
    complex: {
      name: 'Cyclic Permutation 3×3 (Complex Cube Roots of Unity)',
      A: [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
      shiftRange: [-2, 2], defaultShift: 0.8,
    },
    svd_2x2: {
      name: '2×2 Upper-Triangular [[1, 1], [0, ε]] (SVD vs AᵀA + |det A| Check)',
      shiftRange: [-1, 2], defaultShift: 0.0,
      svdMode: 'tri2x2',
    },
    svd_ill: {
      name: '3×2 Ill-Conditioned Läuchli (SVD vs AᵀA)',
      shiftRange: [-1, 2], defaultShift: 0.0,
      svdMode: 'lauchli3x2',
    },
  };

  stage.innerHTML = `
    <div class="lab-header">
      <div>
        <h3>05. Eigenvalues, Francis Double-Shift QR &amp; One-Sided Jacobi SVD</h3>
        <p class="lab-subtitle">Sweep the shift \\(\\mu\\) in <code>InversePowerIteration</code>, compare linear <code>PowerIteration</code> against cubic <code>RayleighQuotientIteration</code>, compute complex spectra via Francis <code>QREigenvalues</code>, or drag \\(\\varepsilon\\) to watch forming \\(A^TA\\) lose small singular values while one-sided Jacobi <code>SVD</code> preserves \\(\\sigma_1\\sigma_2 = |\\det A|\\).</p>
      </div>
      <div class="lab-source-links">
        <a class="source-pill" href="${GH_REPO}/numethods/eigen.py" target="_blank" rel="noopener noreferrer">eigen.py</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial6_eigenvalues_svd.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 6</a>
      </div>
    </div>
    <div class="lab-body">
      <div id="eig-formula" class="lab-formula-bar"></div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="eig-mat">Test Matrix</label>
          <select id="eig-mat">
            <option value="sym">Symmetric 3×3 [[6,2,1],[2,3,1],[1,1,1]] (Tutorial 6)</option>
            <option value="demo">Symmetric 3×3 [[4,1,1],[1,3,0],[1,0,2]] (demo.py)</option>
            <option value="complex">Cyclic Permutation (Complex Eigenvalues!)</option>
            <option value="svd_2x2">2×2 [[1, 1], [0, ε]] - SVD vs AᵀA (|det A| = σ₁σ₂)</option>
            <option value="svd_ill">3×2 Läuchli [[1,1],[ε,0],[0,ε]] - SVD vs AᵀA</option>
          </select>
        </div>
        <div class="ctrl-group" id="eig-shift-wrap">
          <label for="eig-shift">Inverse Iteration Shift μ <span id="eig-shift-val" class="ctrl-val">2.20</span></label>
          <input id="eig-shift" type="range" min="-1" max="8" step="0.1" value="2.2" />
        </div>
        <div class="ctrl-group" id="eig-eps-wrap" style="display:none;">
          <label for="eig-eps">Perturbation ε = 10⁻ᵖ <span id="eig-eps-val" class="ctrl-val">1.0e-9</span></label>
          <input id="eig-eps" type="range" min="2" max="14" step="0.25" value="9" />
        </div>
      </div>

      <div id="eig-stats" class="stat-row"></div>

      <div class="lab-split-equal">
        <div class="chart-box">
          <div class="chart-title">
            <span id="eig-chart-title">Eigenvalue Convergence: Power vs. Shifted Inverse vs. RQI</span>
            <span class="chart-sub" id="eig-chart-sub">log₁₀ |λₖ − λₖ₋₁|</span>
          </div>
          <canvas id="eig-chart" class="chart-canvas"></canvas>
          <div id="eig-legend" class="chart-legend"></div>
        </div>
        <div class="chart-box">
          <div class="chart-title"><span id="eig-details-title">Spectrum &amp; Singular Values</span></div>
          <div id="eig-details"></div>
        </div>
      </div>

      ${codePanelHtml('eigen.py')}
    </div>`;

  const matSel = stage.querySelector('#eig-mat');
  const shiftEl = stage.querySelector('#eig-shift');
  const shiftVal = stage.querySelector('#eig-shift-val');
  const epsEl = stage.querySelector('#eig-eps');
  const epsVal = stage.querySelector('#eig-eps-val');

  function formatComplex(z) {
    if (Math.abs(z.im) < 1e-10) return z.re.toFixed(6);
    const sign = z.im >= 0 ? '+' : '−';
    return `${z.re.toFixed(5)} ${sign} ${Math.abs(z.im).toFixed(5)}i`;
  }

  function update() {
    const c = getThemeColors();
    const spec = matrices[matSel.value];
    const shift = parseFloat(shiftEl.value);
    shiftVal.textContent = shift.toFixed(2);
    const isSvdMode = Boolean(spec.svdMode);
    stage.querySelector('#eig-shift-wrap').style.display = isSvdMode ? 'none' : '';
    stage.querySelector('#eig-eps-wrap').style.display = isSvdMode ? '' : 'none';

    const formEl = stage.querySelector('#eig-formula');

    if (isSvdMode) {
      const pVal = parseFloat(epsEl.value);
      const eps = Math.pow(10, -pVal);
      epsVal.textContent = eps.toExponential(1);
      const is2x2 = spec.svdMode === 'tri2x2';

      const Acur = is2x2
        ? [[1, 1], [0, eps]]
        : [[1, 1], [eps, 0], [0, eps]];
      const svd = M.svdJacobi(Acur);
      const AtA = M.matMul(M.transpose(Acur), Acur);
      const eigAtA = M.qrEigenvalues(AtA).eigenvalues;
      const sigmaFromAtA = eigAtA.map((z) => Math.sqrt(Math.max(z.re, 0)));

      const exactS1 = is2x2
        ? Math.sqrt(0.5 * ((2 + eps * eps) + Math.sqrt(4 + Math.pow(eps, 4))))
        : Math.sqrt(2 + eps * eps);
      const exactS2 = is2x2 ? eps / exactS1 : eps;

      const relErrAtA = Math.abs(sigmaFromAtA[1] - exactS2) / exactS2;
      const atACollapsed = sigmaFromAtA[1] === 0;
      const atAWarn = relErrAtA > 1e-3 || atACollapsed;

      if (is2x2) {
        formEl.innerHTML = '$$A = \\begin{bmatrix} 1 & 1 \\\\ 0 & \\varepsilon \\end{bmatrix}, \\qquad A^T A = \\begin{bmatrix} 1 & 1 \\\\ 1 & 1 + \\varepsilon^2 \\end{bmatrix}, \\qquad \\sigma_1 \\sigma_2 = |\\det A| = \\varepsilon$$';
        const prodJac = svd.S[0] * svd.S[1];
        const prodAtA = sigmaFromAtA[0] * sigmaFromAtA[1];
        const ratioJac = prodJac / eps;
        const ratioAtA = prodAtA / eps;

        stage.querySelector('#eig-stats').innerHTML = `
          <div class="stat-box"><div class="stat-label">Exact σ_min (= ε / σ_max)</div><div class="stat-value">${exactS2.toExponential(6)}</div></div>
          <div class="stat-box"><div class="stat-label">One-Sided Jacobi σ_min</div><div class="stat-value good">${svd.S[1].toExponential(6)}</div></div>
          <div class="stat-box"><div class="stat-label">Naive √λ(AᵀA) σ_min</div><div class="stat-value ${atAWarn ? 'warn' : ''}">${atACollapsed ? '0.000e+0 (collapsed!)' : sigmaFromAtA[1].toExponential(6)}</div></div>
          <div class="stat-box"><div class="stat-label">σ₁·σ₂ / |det A| (Jacobi vs AᵀA)</div><div class="stat-value"><span class="good">${ratioJac.toFixed(6)}</span> / <span class="${atAWarn ? 'warn' : ''}">${ratioAtA.toFixed(6)}</span></div></div>`;
      } else {
        formEl.innerHTML = '$$A = \\begin{bmatrix} 1 & 1 \\\\ \\varepsilon & 0 \\\\ 0 & \\varepsilon \\end{bmatrix}, \\qquad A^T A = \\begin{bmatrix} 1 + \\varepsilon^2 & 1 \\\\ 1 & 1 + \\varepsilon^2 \\end{bmatrix}, \\qquad \\sigma_1 = \\sqrt{2+\\varepsilon^2}, \\; \\sigma_2 = \\varepsilon$$';
        stage.querySelector('#eig-stats').innerHTML = `
          <div class="stat-box"><div class="stat-label">Exact σ_min (= ε)</div><div class="stat-value">${exactS2.toExponential(6)}</div></div>
          <div class="stat-box"><div class="stat-label">One-Sided Jacobi σ_min</div><div class="stat-value good">${svd.S[1].toExponential(6)}</div></div>
          <div class="stat-box"><div class="stat-label">Naive √λ(AᵀA) σ_min</div><div class="stat-value ${atAWarn ? 'warn' : ''}">${atACollapsed ? '0.000e+0 (collapsed!)' : sigmaFromAtA[1].toExponential(6)}</div></div>
          <div class="stat-box"><div class="stat-label">AᵀA Relative Error</div><div class="stat-value ${atAWarn ? 'warn' : 'good'}">${fmtExp(relErrAtA)}</div></div>`;
      }
      renderMathIn(formEl);

      // Sweep eps = 1e-2 .. 1e-14
      const ptsJac = [];
      const ptsAtA = [];
      for (let p = 2; p <= 14; p += 0.25) {
        const e = Math.pow(10, -p);
        const A = is2x2 ? [[1, 1], [0, e]] : [[1, 1], [e, 0], [0, e]];
        const s1Ex = is2x2 ? Math.sqrt(0.5 * ((2 + e * e) + Math.sqrt(4 + Math.pow(e, 4)))) : Math.sqrt(2 + e * e);
        const s2Ex = is2x2 ? e / s1Ex : e;
        const sj = M.svdJacobi(A).S[1];
        const ata = M.matMul(M.transpose(A), A);
        const sa = Math.sqrt(Math.max(M.qrEigenvalues(ata).eigenvalues[1].re, 0));
        ptsJac.push([e, Math.max(Math.abs(sj - s2Ex) / s2Ex, 1e-16)]);
        ptsAtA.push([e, Math.max(Math.abs(sa - s2Ex) / s2Ex, 1e-16)]);
      }

      const roundCliff = Math.sqrt(M.EPS / 2); // ~1.05e-8 where 1 + eps^2 rounds to 1.0
      stage.querySelector('#eig-chart-title').textContent = 'Relative Error in σ_min: Jacobi vs. AᵀA';
      stage.querySelector('#eig-chart-sub').textContent = 'drag ε slider to explore breakdown';
      renderPlot(stage.querySelector('#eig-chart'), {
        xLabel: 'Perturbation ε (log)',
        yLabel: 'Relative error in σ_min (log)',
        logX: true,
        logY: true,
        yRange: [1e-16, 5e0],
        vLines: [
          { x: roundCliff, color: c.c4, label: '1+eps^2=1', yOffset: 42, align: 'right' },
          { x: eps, color: c.c1, label: `ε=${eps.toExponential(0)}`, yOffset: 22, align: eps < roundCliff ? 'right' : 'left' },
        ],
        series: [
          { points: ptsAtA, color: c.c2, width: 2.2 },
          { points: ptsJac, color: c.c3, width: 2.3 },
        ],
      });
      renderLegend(stage.querySelector('#eig-legend'), [
        { label: 'Forming AᵀA (drifts ~1e-6, collapses at 1+eps^2=1)', color: c.c2 },
        { label: 'numethods.SVD (one-sided Jacobi on A)', color: c.c3 },
      ]);

      const fmt16 = (v) => v.toFixed(16);
      const roundedToOne = AtA[1][1] === 1.0;
      const ataStr = `[ ${fmt16(AtA[0][0])}   ${fmt16(AtA[0][1])} ]\n[ ${fmt16(AtA[1][0])}   ${fmt16(AtA[1][1])} ]`;
      stage.querySelector('#eig-details-title').textContent = is2x2
        ? 'IEEE-754 Float64 AᵀA & Hand-Checkable |det A| = σ₁σ₂'
        : 'IEEE-754 Float64 AᵀA & Orthogonal Factors';

      const detCheckHtml = is2x2
        ? `<div class="table-wrap" style="margin-bottom:10px;">
            <table class="num-table">
              <thead><tr><th>Quantity</th><th>Value</th><th>Ratio to |det A|</th></tr></thead>
              <tbody>
                <tr><td>|det A| = ε</td><td>${eps.toExponential(6)}</td><td>1.000000000000</td></tr>
                <tr><td>Jacobi σ₁·σ₂</td><td>${(svd.S[0] * svd.S[1]).toExponential(6)}</td><td>${((svd.S[0] * svd.S[1]) / eps).toFixed(12)}</td></tr>
                <tr><td>AᵀA σ₁·σ₂</td><td>${(sigmaFromAtA[0] * sigmaFromAtA[1]).toExponential(6)}</td><td>${((sigmaFromAtA[0] * sigmaFromAtA[1]) / eps).toFixed(12)}</td></tr>
              </tbody>
            </table>
          </div>`
        : '';

      stage.querySelector('#eig-details').innerHTML = `
        <p style="font-size:13.2px; color:var(--ink-secondary); margin-bottom:8px;">
          In IEEE-754 float64, \\(1 + \\varepsilon^2\\) currently evaluates to <code>${fmt16(1 + eps * eps)}</code>:
          ${roundedToOne
            ? '<strong style="color:var(--terracotta);">rounded to exactly 1.0, so all four entries of AᵀA are 1 and rank drops to 1!</strong>'
            : 'still distinguishable from 1.0, though cancellation already erodes trailing digits.'}
        </p>
        <div class="stat-label">Computed float64 AᵀA</div>
        <div class="matrix-display" style="margin-bottom:10px;">${ataStr}</div>
        ${detCheckHtml}
        <div style="display:flex; flex-wrap:wrap; gap:12px;">
          <div><div class="stat-label">U (${Acur.length}×2)</div><div class="matrix-display">${fmtMatrix(svd.U)}</div></div>
          <div><div class="stat-label">V (2×2)</div><div class="matrix-display">${fmtMatrix(svd.V)}</div></div>
        </div>`;
      renderMathIn(stage.querySelector('#eig-details'));

      const pyCode = is2x2
        ? `import math
from numethods import Matrix, SVD, QREigenvalues

eps = ${eps.toExponential(2)}
A = Matrix([[1.0, 1.0], [0.0, eps]])

s_jacobi = SVD(A).singular_values()
AtA = A.T @ A
s_ata = [math.sqrt(max(l, 0.0)) for l in QREigenvalues(AtA).eigenvalues()]

s1_exact = math.sqrt(0.5 * ((2.0 + eps**2) + math.sqrt(4.0 + eps**4)))
s2_exact = eps / s1_exact

print(f"float64 (A^T A)[1,1] = {AtA[1, 1]:.16f}")
print(f"Exact                : sigma_min = {s2_exact:.6e},  |det A| = {eps:.6e}")
print(f"One-sided Jacobi SVD : sigma_min = {s_jacobi[1]:.6e},  s1*s2   = {s_jacobi[0]*s_jacobi[1]:.6e}")
print(f"Via forming A^T A    : sigma_min = {s_ata[1]:.6e},  s1*s2   = {s_ata[0]*s_ata[1]:.6e}")`
        : `import math
from numethods import Matrix, SVD, QREigenvalues

eps = ${eps.toExponential(2)}
A_ill = Matrix([[1.0, 1.0], [eps, 0.0], [0.0, eps]])
s_jacobi = SVD(A_ill).singular_values()
AtA = A_ill.T @ A_ill
lam_small = QREigenvalues(AtA).eigenvalues()[-1]

print(f"float64 (A^T A)[1,1] = {AtA[1, 1]:.16f}")
print(f"One-sided Jacobi SVD : sigma_min = {s_jacobi[-1]:.6e}")
print(f"Via forming A^T A    : sigma_min = {math.sqrt(max(lam_small, 0.0)):.6e}")
print(f"Exact                : sigma_min = {eps:.6e}")`;
      bindCodeBlock(stage, pyCode, onRunInPython);
      return;
    }

    formEl.innerHTML = '$$(A - \\mu I)y = x, \\qquad R(x) = \\frac{x^T A x}{x^T x}, \\qquad A = U\\Sigma V^T \\;\\text{(Hestenes–Jacobi on } A \\text{ directly, never } A^TA\\text{)}$$';
    renderMathIn(formEl);

    const svd = M.svdJacobi(spec.A);
    const qr = M.qrEigenvalues(spec.A);
    const pi = M.powerIteration(spec.A, 1e-12, 80);
    const ip = M.inversePowerIteration(spec.A, shift, 1e-12, 80);
    const rqi = M.rayleighQuotientIteration(spec.A, 1e-13, 25);

    stage.querySelector('#eig-stats').innerHTML = `
      <div class="stat-box"><div class="stat-label">Francis QR Sweeps</div><div class="stat-value good">${qr.sweeps} sweeps</div></div>
      <div class="stat-box"><div class="stat-label">Power Iter (dominant)</div><div class="stat-value">${fmt(pi.eigenvalue, 5)} (${pi.history.length} it)</div></div>
      <div class="stat-box"><div class="stat-label">Inverse Iter (μ=${shift.toFixed(1)})</div><div class="stat-value good">${fmt(ip.eigenvalue, 5)} (${ip.history.length} it)</div></div>
      <div class="stat-box"><div class="stat-label">RQI (cubic)</div><div class="stat-value good">${fmt(rqi.eigenvalue, 5)} (${rqi.history.length} it)</div></div>`;

    stage.querySelector('#eig-chart-title').textContent = 'Eigenvalue Convergence: Power vs. Shifted Inverse vs. RQI';
    stage.querySelector('#eig-chart-sub').textContent = 'log₁₀ |λₖ − λₖ₋₁|';
    stage.querySelector('#eig-details-title').textContent = 'Spectrum & Singular Values';
    renderPlot(stage.querySelector('#eig-chart'), {
      xLabel: 'Iteration k',
      yLabel: '|λₖ − λₖ₋₁| (log)',
      logY: true,
      yRange: [1e-15, 1e2],
      series: [
        { points: pi.history.map((h) => [h.iter + 1, Math.max(h.error, 1e-15)]), color: c.c2, width: 2 },
        { points: ip.history.filter((h) => Number.isFinite(h.error)).map((h) => [h.iter + 1, Math.max(h.error, 1e-15)]), color: c.c1, width: 2.1 },
        { points: rqi.history.map((h) => [h.iter + 1, Math.max(h.error, 1e-15)]), color: c.c3, width: 2.3, markers: true },
      ],
    });
    renderLegend(stage.querySelector('#eig-legend'), [
      { label: `PowerIteration (${pi.history.length} it)`, color: c.c2 },
      { label: `InversePower μ=${shift.toFixed(1)} (${ip.history.length} it)`, color: c.c1 },
      { label: `RayleighQuotientIteration (${rqi.history.length} it)`, color: c.c3 },
    ]);

    const evHtml = qr.eigenvalues.map((z, i) => `<tr><td>λ_${i + 1}</td><td>${formatComplex(z)}</td><td>${Math.hypot(z.re, z.im).toFixed(6)}</td></tr>`).join('');
    stage.querySelector('#eig-details').innerHTML = `
      <div class="table-wrap" style="margin-bottom:12px;">
        <table class="num-table">
          <thead><tr><th>Index</th><th>Francis QR Eigenvalue</th><th>|λ|</th></tr></thead>
          <tbody>${evHtml}</tbody>
        </table>
      </div>
      <div class="stat-label">Singular Values σ (SVD, ${svd.sweeps} Jacobi sweeps)</div>
      <div class="mono" style="font-size:13px; color:var(--ink); margin-bottom:10px;">[${svd.S.map((s) => s.toFixed(6)).join(', ')}]</div>
      <div class="stat-label">Input Matrix A</div>
      <div class="matrix-display">${fmtMatrix(spec.A)}</div>`;

    const rowsPy = spec.A.map((r) => `    [${r.join(', ')}]`).join(',\n');
    const pyCode = `from numethods import Matrix, PowerIteration, InversePowerIteration, RayleighQuotientIteration, QREigenvalues, SVD

A = Matrix([
${rowsPy}
])

qr = QREigenvalues(A)
print("Francis QR eigenvalues:", qr.eigenvalues())
print("QR sweeps:", qr.iterations)

ip = InversePowerIteration(A, shift=${shift.toFixed(2)}, tol=1e-12)
mu, v = ip.solve()
print(f"InversePower (shift=${shift.toFixed(2)}): mu = {mu:.8f} in {len(ip.history)} iters")

rqi = RayleighQuotientIteration(A, tol=1e-13)
lam_r, _ = rqi.solve()
print(f"RQI (cubic convergence):  mu = {lam_r:.10f} in {len(rqi.history)} iters")
print("Singular values (Jacobi SVD):", [round(s, 6) for s in SVD(A).singular_values()])`;
    bindCodeBlock(stage, pyCode, onRunInPython);
  }

  matSel.addEventListener('change', () => {
    const spec = matrices[matSel.value];
    shiftEl.min = String(spec.shiftRange[0]);
    shiftEl.max = String(spec.shiftRange[1]);
    shiftEl.value = String(spec.defaultShift);
    update();
  });
  shiftEl.addEventListener('input', update);
  epsEl.addEventListener('input', update);
  update();
  renderMathIn(stage);
  return { redraw: update };
}

/* =========================================================================
   LAB 6 - ODE SOLVERS: STIFFNESS, ADAPTIVE DOPRI5 & DECAY CHAIN (TUTORIAL 7)
   ========================================================================= */

function renderOdeLab(stage, onRunInPython) {
  stage.innerHTML = `
    <div class="lab-header">
      <div>
        <h3>06. ODE Solvers: Stiffness, Adaptive RK45/DOPRI5 &amp; Radioactive Decay Chain</h3>
        <p class="lab-subtitle">Explore all 11 IVP solvers in <code>numethods.ode</code>: stiff stability (explicit vs. implicit Newton), adaptive step-size control with FSAL <code>DormandPrince</code>, and coupled ODE systems.</p>
      </div>
      <div class="lab-source-links">
        <a class="source-pill" href="${GH_REPO}/numethods/ode.py" target="_blank" rel="noopener noreferrer">ode.py</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial7_ode_solvers.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 7</a>
      </div>
    </div>
    <div class="lab-body">
      <div id="ode-formula" class="lab-formula-bar"></div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="ode-mode">ODE Scenario</label>
          <select id="ode-mode">
            <option value="stiff">Stiff IVP: y' = -100(y - sin t) + cos t (Tutorial 7)</option>
            <option value="adaptive">Adaptive Step Control: RK45 vs DormandPrince (FSAL)</option>
            <option value="decay">Coupled System: Radioactive Decay A -> B -> C (Tutorial 7)</option>
          </select>
        </div>
        <div class="ctrl-group" id="ode-p1-wrap">
          <label for="ode-p1"><span id="ode-p1-lbl">Step Size h</span> <span id="ode-p1-val" class="ctrl-val">0.030</span></label>
          <input id="ode-p1" type="range" min="0.005" max="0.06" step="0.005" value="0.03" />
        </div>
        <div class="ctrl-group" id="ode-p2-wrap" style="display:none;">
          <label for="ode-p2"><span id="ode-p2-lbl">Daughter Half-Life t½(B)</span> <span id="ode-p2-val" class="ctrl-val">3.0 yr</span></label>
          <input id="ode-p2" type="range" min="1" max="20" step="0.5" value="3.0" />
        </div>
      </div>

      <div id="ode-stats" class="stat-row"></div>

      <div class="lab-split-equal">
        <div class="chart-box">
          <div class="chart-title"><span id="ode-c1-title">Solution Trajectory y(t)</span></div>
          <canvas id="ode-chart-1" class="chart-canvas"></canvas>
          <div id="ode-legend-1" class="chart-legend"></div>
        </div>
        <div class="chart-box">
          <div class="chart-title"><span id="ode-c2-title">Global Error |y(t) − y_exact(t)|</span></div>
          <canvas id="ode-chart-2" class="chart-canvas"></canvas>
          <div id="ode-legend-2" class="chart-legend"></div>
        </div>
      </div>

      ${codePanelHtml('ode.py')}
    </div>`;

  const modeSel = stage.querySelector('#ode-mode');
  const p1 = stage.querySelector('#ode-p1');
  const p1Lbl = stage.querySelector('#ode-p1-lbl');
  const p1Val = stage.querySelector('#ode-p1-val');
  const p2Wrap = stage.querySelector('#ode-p2-wrap');
  const p2 = stage.querySelector('#ode-p2');
  const p2Val = stage.querySelector('#ode-p2-val');

  function configureControls() {
    const m = modeSel.value;
    if (m === 'stiff') {
      p1Lbl.textContent = 'Step size h';
      p1.min = '0.005'; p1.max = '0.06'; p1.step = '0.005'; p1.value = '0.03';
      p2Wrap.style.display = 'none';
    } else if (m === 'adaptive') {
      p1Lbl.textContent = 'Relative tol 10⁻ᵏ';
      p1.min = '3'; p1.max = '9'; p1.step = '1'; p1.value = '6';
      p2Wrap.style.display = 'none';
    } else {
      p1Lbl.textContent = 'Parent half-life t½(A)';
      p1.min = '2'; p1.max = '25'; p1.step = '1'; p1.value = '10';
      p2Wrap.style.display = '';
    }
  }

  function update() {
    const c = getThemeColors();
    const m = modeSel.value;
    const formEl = stage.querySelector('#ode-formula');

    if (m === 'stiff') {
      const h = parseFloat(p1.value);
      p1Val.textContent = h.toFixed(3);
      formEl.innerHTML = `$$y'(t) = -100\\,(y - \\sin t) + \\cos t, \\quad y(0)=0, \\quad y_{\\text{exact}}(t) = \\sin t, \\quad |h\\lambda| = ${(100 * h).toFixed(2)}$$`;
      renderMathIn(formEl);

      const f = (t, y) => -100 * (y - Math.sin(t)) + Math.cos(t);
      const eu = M.odeSolveFixed('euler', f, 0, 0, h, 2.0);
      const rk = M.odeSolveFixed('rk4', f, 0, 0, h, 2.0);
      const be = M.odeSolveFixed('backward_euler', f, 0, 0, h, 2.0);
      const tr = M.odeSolveFixed('trapezoidal', f, 0, 0, h, 2.0);

      const errOf = (r) => (r.unstable ? Infinity : Math.abs(r.ys[r.ys.length - 1] - Math.sin(2)));
      stage.querySelector('#ode-stats').innerHTML = `
        <div class="stat-box"><div class="stat-label">Euler (explicit)</div><div class="stat-value ${eu.unstable ? 'warn' : ''}">${eu.unstable ? 'UNSTABLE' : fmtExp(errOf(eu))}</div></div>
        <div class="stat-box"><div class="stat-label">RK4 (explicit)</div><div class="stat-value ${rk.unstable ? 'warn' : ''}">${rk.unstable ? 'UNSTABLE' : fmtExp(errOf(rk))}</div></div>
        <div class="stat-box"><div class="stat-label">BackwardEuler (A-stable)</div><div class="stat-value good">${fmtExp(errOf(be))}</div></div>
        <div class="stat-box"><div class="stat-label">ODETrapezoidal (2nd ord)</div><div class="stat-value good">${fmtExp(errOf(tr))}</div></div>`;

      const exact = Array.from({ length: 120 }, (_, i) => [(2 * i) / 119, Math.sin((2 * i) / 119)]);
      stage.querySelector('#ode-c1-title').textContent = 'Stiff Solution y(t) - Explicit vs Implicit';
      renderPlot(stage.querySelector('#ode-chart-1'), {
        xLabel: 't', yLabel: 'y(t)', xRange: [0, 2], yRange: [-1.6, 2.0], zeroLine: true,
        series: [
          { points: exact, color: c.ink, dashed: true, width: 1.5 },
          { points: eu.ts.map((t, i) => [t, Math.max(-3, Math.min(3, eu.ys[i]))]), color: c.c2, width: 1.8 },
          { points: rk.ts.map((t, i) => [t, Math.max(-3, Math.min(3, rk.ys[i]))]), color: c.c4, width: 1.8 },
          { points: be.ts.map((t, i) => [t, be.ys[i]]), color: c.c3, width: 2.0 },
          { points: tr.ts.map((t, i) => [t, tr.ys[i]]), color: c.c1, width: 2.1 },
        ],
      });
      renderLegend(stage.querySelector('#ode-legend-1'), [
        { label: 'Exact sin(t)', color: c.ink, dashed: true },
        { label: 'Euler', color: c.c2 },
        { label: 'RK4', color: c.c4 },
        { label: 'BackwardEuler', color: c.c3 },
        { label: 'ODETrapezoidal', color: c.c1 },
      ]);

      stage.querySelector('#ode-c2-title').textContent = 'Implicit Method Error |y(t) − sin(t)|';
      renderPlot(stage.querySelector('#ode-chart-2'), {
        xLabel: 't', yLabel: '|Error| (log)', logY: true, yRange: [1e-7, 1e1],
        series: [
          { points: be.ts.slice(1).map((t, i) => [t, Math.max(Math.abs(be.ys[i + 1] - Math.sin(t)), 1e-12)]), color: c.c3, width: 2.1 },
          { points: tr.ts.slice(1).map((t, i) => [t, Math.max(Math.abs(tr.ys[i + 1] - Math.sin(t)), 1e-12)]), color: c.c1, width: 2.1 },
        ],
      });
      renderLegend(stage.querySelector('#ode-legend-2'), [
        { label: 'BackwardEuler O(h)', color: c.c3 },
        { label: 'ODETrapezoidal O(h²)', color: c.c1 },
      ]);

      const pyCode = `import math
from numethods import Euler, RK4, BackwardEuler, ODETrapezoidal

f = lambda t, y: -100.0 * (y - math.sin(t)) + math.cos(t)
h = ${h.toFixed(3)}
exact = math.sin(2.0)

for name, cls in [("Euler", Euler), ("RK4", RK4), ("BackwardEuler", BackwardEuler), ("ODETrapezoidal", ODETrapezoidal)]:
    ts, ys = cls(f, 0.0, 0.0, h).solve(2.0)
    y_end = ys[-1]
    status = f"{abs(y_end - exact):.3e}" if math.isfinite(y_end) and abs(y_end) < 1e6 else "UNSTABLE"
    print(f"{name:<16}: y(2) = {y_end:12.6g}  |  error = {status}")`;
      bindCodeBlock(stage, pyCode, onRunInPython);
    } else if (m === 'adaptive') {
      const rtol = Math.pow(10, -parseInt(p1.value, 10));
      p1Val.textContent = rtol.toExponential(0);
      // Sharp Gaussian pulse derivative: y' = -200(t - 1) exp(-100(t - 1)^2), y(0) = exp(-100)
      formEl.innerHTML = `$$y'(t) = -200(t - 1)\\,e^{-100(t-1)^2}, \\quad y_{\\text{exact}}(t) = e^{-100(t-1)^2} \\;\\text{ (sharp localized peak at } t=1\\text{)}$$`;
      renderMathIn(formEl);

      const f = (t) => -200 * (t - 1) * Math.exp(-100 * (t - 1) * (t - 1));
      const exactF = (t) => Math.exp(-100 * (t - 1) * (t - 1));
      const y0 = exactF(0);
      const rkf = M.odeSolveAdaptive('rk45', f, 0, y0, 0.1, 2.0, rtol, rtol * 1e-3);
      const dp = M.odeSolveAdaptive('dopri', f, 0, y0, 0.1, 2.0, rtol, rtol * 1e-3);

      const errRkf = Math.max(...rkf.ts.map((t, i) => Math.abs(rkf.ys[i] - exactF(t))));
      const errDp = Math.max(...dp.ts.map((t, i) => Math.abs(dp.ys[i] - exactF(t))));

      stage.querySelector('#ode-stats').innerHTML = `
        <div class="stat-box"><div class="stat-label">RK45 Steps (Rejected)</div><div class="stat-value">${rkf.hs.length} (${rkf.rejected} rej)</div></div>
        <div class="stat-box"><div class="stat-label">RK45 Max Error</div><div class="stat-value">${fmtExp(errRkf)}</div></div>
        <div class="stat-box"><div class="stat-label">DormandPrince Steps</div><div class="stat-value good">${dp.hs.length} (${dp.rejected} rej)</div></div>
        <div class="stat-box"><div class="stat-label">DormandPrince Max Error</div><div class="stat-value good">${fmtExp(errDp)}</div></div>`;

      const dense = Array.from({ length: 200 }, (_, i) => [(2 * i) / 199, exactF((2 * i) / 199)]);
      stage.querySelector('#ode-c1-title').textContent = 'Adaptive Nodes Cluster Around the Peak';
      renderPlot(stage.querySelector('#ode-chart-1'), {
        xLabel: 't', yLabel: 'y(t)', xRange: [0, 2], yRange: [-0.08, 1.12],
        series: [
          { points: dense, color: c.ink, dashed: true, width: 1.4 },
          { points: dp.ts.map((t, i) => [t, dp.ys[i]]), color: c.c1, width: 2, markers: true, markerRadius: 3 },
        ],
      });
      renderLegend(stage.querySelector('#ode-legend-1'), [
        { label: 'Exact Gaussian pulse', color: c.ink, dashed: true },
        { label: `DormandPrince nodes (${dp.ts.length} pts)`, color: c.c1 },
      ]);

      stage.querySelector('#ode-c2-title').textContent = 'Adaptive Step Size h(t) History';
      renderPlot(stage.querySelector('#ode-chart-2'), {
        xLabel: 't', yLabel: 'step size h (log)', logY: true, xRange: [0, 2],
        series: [
          { points: rkf.hs.map((h, i) => [rkf.ts[i + 1], h]), color: c.c2, width: 2, markers: true },
          { points: dp.hs.map((h, i) => [dp.ts[i + 1], h]), color: c.c1, width: 2.1, markers: true },
        ],
      });
      renderLegend(stage.querySelector('#ode-legend-2'), [
        { label: `RK45 (${rkf.evals} f-evals)`, color: c.c2 },
        { label: `DormandPrince FSAL (${dp.evals} f-evals)`, color: c.c1 },
      ]);

      const pyCode = `import math
from numethods import RK45, DormandPrince

f = lambda t, y: -200.0 * (t - 1.0) * math.exp(-100.0 * (t - 1.0)**2)
exact = lambda t: math.exp(-100.0 * (t - 1.0)**2)
y0 = exact(0.0)
rtol = ${rtol.toExponential(0)}

for name, cls in [("RK45", RK45), ("DormandPrince", DormandPrince)]:
    s = cls(f, 0.0, y0, h=0.1, rtol=rtol, atol=rtol*1e-3)
    ts, ys = s.solve(2.0)
    err = max(abs(y - exact(t)) for t, y in zip(ts, ys))
    print(f"{name:<14}: {len(ts)-1:3d} steps ({s.rejected} rejected), max error = {err:.3e}")`;
      bindCodeBlock(stage, pyCode, onRunInPython);
    } else {
      const tA = parseFloat(p1.value);
      const tB = parseFloat(p2.value);
      p1Val.textContent = `${tA.toFixed(1)} yr`;
      p2Val.textContent = `${tB.toFixed(1)} yr`;
      formEl.innerHTML = `$$\\frac{dA}{dt} = -\\lambda_A A, \\qquad \\frac{dB}{dt} = \\lambda_A A - \\lambda_B B, \\qquad C(t) = A_0 - A(t) - B(t)$$`;
      renderMathIn(formEl);

      const lamA = Math.LN2 / tA;
      const lamB = Math.LN2 / tB;
      const A0 = 1000;
      const f = (t, y) => [-lamA * y[0], lamA * y[0] - lamB * y[1]];
      const sol = M.odeSolveFixed('rk4', f, 0, [A0, 0], 0.25, 50);

      const As = sol.ys.map((v) => v[0]);
      const Bs = sol.ys.map((v) => v[1]);
      const Cs = sol.ys.map((v) => A0 - v[0] - v[1]);
      const BExact = (t) =>
        Math.abs(lamB - lamA) > 1e-8
          ? ((A0 * lamA) / (lamB - lamA)) * (Math.exp(-lamA * t) - Math.exp(-lamB * t))
          : A0 * lamA * t * Math.exp(-lamA * t);
      const maxErr = Math.max(...sol.ts.map((t, i) => Math.abs(Bs[i] - BExact(t))));
      const peakB = Math.max(...Bs);
      const peakT = sol.ts[Bs.indexOf(peakB)];

      stage.querySelector('#ode-stats').innerHTML = `
        <div class="stat-box"><div class="stat-label">Parent Half-Life t½(A)</div><div class="stat-value">${tA.toFixed(1)} yr</div></div>
        <div class="stat-box"><div class="stat-label">Daughter Peak B_max</div><div class="stat-value good">${peakB.toFixed(1)} at t=${peakT.toFixed(1)}</div></div>
        <div class="stat-box"><div class="stat-label">Stable C(50 yr)</div><div class="stat-value">${Cs[Cs.length - 1].toFixed(1)}</div></div>
        <div class="stat-box"><div class="stat-label">RK4 Error vs Bateman</div><div class="stat-value good">${fmtExp(maxErr)}</div></div>`;

      stage.querySelector('#ode-c1-title').textContent = 'Isotope Populations A(t), B(t), C(t)';
      renderPlot(stage.querySelector('#ode-chart-1'), {
        xLabel: 'Time t (years)', yLabel: 'Nuclei count', xRange: [0, 50], yRange: [0, 1050],
        series: [
          { points: sol.ts.map((t, i) => [t, As[i]]), color: c.c1, width: 2.2 },
          { points: sol.ts.map((t, i) => [t, Bs[i]]), color: c.c2, width: 2.2 },
          { points: sol.ts.map((t, i) => [t, Cs[i]]), color: c.c3, width: 2.2 },
        ],
      });
      renderLegend(stage.querySelector('#ode-legend-1'), [
        { label: 'Parent A(t)', color: c.c1 },
        { label: 'Daughter B(t)', color: c.c2 },
        { label: 'Stable C(t)', color: c.c3 },
      ]);

      stage.querySelector('#ode-c2-title').textContent = 'RK4 Error Against Exact Bateman Solution';
      renderPlot(stage.querySelector('#ode-chart-2'), {
        xLabel: 'Time t (years)', yLabel: '|B_RK4 − B_exact| (log)', logY: true, yRange: [1e-11, 1e-1],
        series: [
          { points: sol.ts.slice(1).map((t, i) => [t, Math.max(Math.abs(Bs[i + 1] - BExact(t)), 1e-12)]), color: c.c1, width: 2 },
        ],
      });
      renderLegend(stage.querySelector('#ode-legend-2'), [{ label: 'RK4 (h=0.25) global error', color: c.c1 }]);

      const pyCode = `import math
from numethods import RK4

lam_A = math.log(2) / ${tA.toFixed(1)}
lam_B = math.log(2) / ${tB.toFixed(1)}
A0 = 1000.0

def decay(t, y):
    A, B = y
    return [-lam_A * A, lam_A * A - lam_B * B]

ts, ys = RK4(decay, 0.0, [A0, 0.0], h=0.25).solve(50.0)
A_end, B_end = ys[-1][0], ys[-1][1]
print(f"At t=50 yr: A={A_end:.3f}, B={B_end:.3f}, C={A0 - A_end - B_end:.3f}")`;
      bindCodeBlock(stage, pyCode, onRunInPython);
    }
  }

  modeSel.addEventListener('change', () => {
    configureControls();
    update();
  });
  p1.addEventListener('input', update);
  p2.addEventListener('input', update);
  configureControls();
  update();
  return { redraw: update };
}

/* =========================================================================
   LAB 7 - DIFFERENTIATION V-CURVE & QUADRATURE / GRAVITY ANOMALY (TUTORIAL 8)
   ========================================================================= */

function renderCalcLab(stage, onRunInPython) {
  let sub = 'diff';

  stage.innerHTML = `
    <div class="lab-header">
      <div>
        <h3>07. Differentiation (Truncation vs. Rounding) &amp; Quadrature (Gravity Anomaly)</h3>
        <p class="lab-subtitle">Inspect the classic finite-difference V-curve showing <code>numethods</code>'s automatic optimal step \\(h^* = \\varepsilon^p\\max(1,|x|)\\), or compute geophysical gravity anomalies, Romberg triangles, and kink-singularity quadrature.</p>
      </div>
      <div class="lab-source-links">
        <a class="source-pill" href="${GH_REPO}/numethods/differentiation.py" target="_blank" rel="noopener noreferrer">differentiation.py</a>
        <a class="source-pill" href="${GH_REPO}/numethods/quadrature.py" target="_blank" rel="noopener noreferrer">quadrature.py</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial8_quadrature_differentiation.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 8</a>
      </div>
    </div>
    <div class="lab-body">
      <div class="subtab-bar">
        <button class="subtab-btn active" data-calc-sub="diff" type="button">Part A · Finite Differences V-Curve</button>
        <button class="subtab-btn" data-calc-sub="gravity" type="button">Part B · Gravity Anomaly (Quadrature)</button>
        <button class="subtab-btn" data-calc-sub="romberg" type="button">Part C · Romberg &amp; Adaptive Simpson</button>
      </div>
      <div id="calc-content"></div>
      ${codePanelHtml('differentiation.py / quadrature.py')}
    </div>`;

  const content = stage.querySelector('#calc-content');
  const subBtns = stage.querySelectorAll('[data-calc-sub]');
  renderMathIn(stage.querySelector('.lab-header'));

  function drawDiff() {
    content.innerHTML = `
      <div class="lab-formula-bar">
        $$h_{\\text{opt}} = \\varepsilon_{\\text{mach}}^{\\,p}\\max(1, |x|), \\quad p = \\tfrac{1}{2}\\text{ (Forward/Backward)},\\; \\tfrac{1}{3}\\text{ (Central)},\\; \\tfrac{1}{5}\\text{ (4th-order and Richardson)},\\; \\tfrac{1}{4}\\text{ (2nd deriv)}$$
      </div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="diff-fn">Function f(x)</label>
          <select id="diff-fn">
            <option value="exp">eˣ (at x = 1.0)</option>
            <option value="sin">sin(x) (at x = 0.7)</option>
            <option value="cubic">x³ (at x = 2.0 · demo.py)</option>
          </select>
        </div>
      </div>
      <div id="diff-stats" class="stat-row"></div>
      <div class="chart-box">
        <div class="chart-title">
          <span>Truncation Error vs. Floating-Point Cancellation (Log-Log V-Curve)</span>
          <span class="chart-sub">dashed vertical markers = numethods auto optimal h*</span>
        </div>
        <canvas id="diff-chart" class="chart-canvas"></canvas>
        <div id="diff-legend" class="chart-legend"></div>
      </div>`;
    renderMathIn(content);

    const fnMap = {
      exp: { f: Math.exp, df: Math.exp, x0: 1.0, py: 'math.exp', pyDf: 'math.exp(1.0)' },
      sin: { f: Math.sin, df: Math.cos, x0: 0.7, py: 'math.sin', pyDf: 'math.cos(0.7)' },
      cubic: { f: (x) => x * x * x, df: (x) => 3 * x * x, x0: 2.0, py: 'lambda x: x**3', pyDf: '12.0' },
    };

    const fnSel = content.querySelector('#diff-fn');
    const render = () => {
      const c = getThemeColors();
      const spec = fnMap[fnSel.value];
      const exact = spec.df(spec.x0);

      const eFwd = Math.abs(M.diffMethods.forward(spec.f, spec.x0) - exact);
      const eCen = Math.abs(M.diffMethods.central(spec.f, spec.x0) - exact);
      const eC4 = Math.abs(M.diffMethods.central4th(spec.f, spec.x0) - exact);
      const eRich = Math.abs(M.diffMethods.richardson(spec.f, spec.x0) - exact);

      content.querySelector('#diff-stats').innerHTML = `
        <div class="stat-box"><div class="stat-label">ForwardDiff (auto h)</div><div class="stat-value">${fmtExp(eFwd)}</div></div>
        <div class="stat-box"><div class="stat-label">CentralDiff (auto h)</div><div class="stat-value">${fmtExp(eCen)}</div></div>
        <div class="stat-box"><div class="stat-label">CentralDiff4th (auto h)</div><div class="stat-value good">${fmtExp(eC4)}</div></div>
        <div class="stat-box"><div class="stat-label">RichardsonExtrap (auto h)</div><div class="stat-value good">${fmtExp(eRich)}</div></div>`;

      const hs = Array.from({ length: 75 }, (_, i) => Math.pow(10, -14 + (13 * i) / 74));
      const ptsFwd = hs.map((h) => [h, Math.max(Math.abs(M.diffMethods.forward(spec.f, spec.x0, h) - exact), 1e-16)]);
      const ptsCen = hs.map((h) => [h, Math.max(Math.abs(M.diffMethods.central(spec.f, spec.x0, h) - exact), 1e-16)]);
      const ptsC4 = hs.map((h) => [h, Math.max(Math.abs(M.diffMethods.central4th(spec.f, spec.x0, h) - exact), 1e-16)]);

      renderPlot(content.querySelector('#diff-chart'), {
        xLabel: 'Step size h (log)',
        yLabel: "|D_h f(x₀) − f'(x₀)| (log)",
        logX: true,
        logY: true,
        yRange: [1e-15, 1e1],
        vLines: [
          { x: M.optStep(spec.x0, 1 / 2), color: c.c2, label: 'h*(fwd)' },
          { x: M.optStep(spec.x0, 1 / 3), color: c.c1, label: 'h*(cen)' },
          { x: M.optStep(spec.x0, 1 / 5), color: c.c3, label: 'h*(4th)' },
        ],
        series: [
          { points: ptsFwd, color: c.c2, width: 2 },
          { points: ptsCen, color: c.c1, width: 2.1 },
          { points: ptsC4, color: c.c3, width: 2.2 },
        ],
      });
      renderLegend(content.querySelector('#diff-legend'), [
        { label: 'ForwardDiff O(h)', color: c.c2 },
        { label: 'CentralDiff O(h²)', color: c.c1 },
        { label: 'CentralDiff4th O(h⁴)', color: c.c3 },
      ]);

      const pyCode = `import math
from numethods import ForwardDiff, BackwardDiff, CentralDiff, CentralDiff4th, RichardsonExtrap, SecondDerivative

f = ${spec.py}
x0 = ${spec.x0}
exact = ${spec.pyDf}

for name, fn in [
    ("ForwardDiff",      ForwardDiff),
    ("BackwardDiff",     BackwardDiff),
    ("CentralDiff",      CentralDiff),
    ("CentralDiff4th",   CentralDiff4th),
    ("RichardsonExtrap", RichardsonExtrap),
]:
    val = fn(f, x0)  # automatic optimal step h = eps**p * max(1, |x0|)
    print(f"{name:<18}: {val:.12f}  |  error = {abs(val - exact):.2e}")`;
      bindCodeBlock(stage, pyCode, onRunInPython);
    };
    fnSel.addEventListener('change', render);
    render();
  }

  function drawGravity() {
    content.innerHTML = `
      <div class="lab-formula-bar">
        $$g_z(x) = 2G\\Delta\\rho \\int_{z_0-R}^{z_0+R} \\!\\left[\\arctan\\!\\left(\\frac{w(z')-x}{z'}\\right) + \\arctan\\!\\left(\\frac{w(z')+x}{z'}\\right)\\right] dz' \\;=\\; \\frac{2G\\Delta\\rho\\,\\pi R^2 z_0}{x^2 + z_0^2}$$
      </div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="grav-z0">Depth z₀ (m) <span id="grav-z0-val" class="ctrl-val">50 m</span></label>
          <input id="grav-z0" type="range" min="25" max="120" step="5" value="50" />
        </div>
        <div class="ctrl-group">
          <label for="grav-r">Cylinder Radius R (m) <span id="grav-r-val" class="ctrl-val">10 m</span></label>
          <input id="grav-r" type="range" min="5" max="22" step="1" value="10" />
        </div>
        <div class="ctrl-group">
          <label for="grav-n">Gauss-Legendre Points n <span id="grav-n-val" class="ctrl-val">6</span></label>
          <input id="grav-n" type="range" min="2" max="14" step="1" value="6" />
        </div>
      </div>
      <div id="grav-stats" class="stat-row"></div>
      <div class="chart-box">
        <div class="chart-title">
          <span>Buried Horizontal Cylinder Gravity Anomaly g_z(x) [mGal] (Tutorial 8)</span>
          <span class="chart-sub">Δρ = 2700 kg/m³ · Gauss-Legendre in θ vs Exact Line-Mass</span>
        </div>
        <canvas id="grav-chart" class="chart-canvas"></canvas>
        <div id="grav-legend" class="chart-legend"></div>
      </div>`;
    renderMathIn(content);

    const z0El = content.querySelector('#grav-z0');
    const rEl = content.querySelector('#grav-r');
    const nEl = content.querySelector('#grav-n');

    const render = () => {
      const c = getThemeColors();
      const G = 6.674e-11, rho = 2700, TO_MGAL = 1e5;
      const z0 = parseFloat(z0El.value);
      const R = parseFloat(rEl.value);
      const n = parseInt(nEl.value, 10);
      content.querySelector('#grav-z0-val').textContent = `${z0} m`;
      content.querySelector('#grav-r-val').textContent = `${R} m`;
      content.querySelector('#grav-n-val').textContent = String(n);

      const strip = (x, zp) => {
        const w = Math.sqrt(Math.max(R * R - (zp - z0) * (zp - z0), 0));
        return Math.atan((w - x) / zp) + Math.atan((w + x) / zp);
      };
      const gzExact = (x) => (2 * G * rho * Math.PI * R * R * z0) / (x * x + z0 * z0) * TO_MGAL;
      const gzGL = (x) =>
        2 * G * rho * M.gaussLegendre((th) => strip(x, z0 + R * Math.sin(th)) * R * Math.cos(th), -Math.PI / 2, Math.PI / 2, n) * TO_MGAL;
      const gzSimp = (x) => 2 * G * rho * M.simpson((zp) => strip(x, zp), z0 - R, z0 + R, 40) * TO_MGAL;

      const xs = Array.from({ length: 81 }, (_, i) => -200 + 5 * i);
      const peakExact = gzExact(0);
      const peakGL = gzGL(0);
      const peakSimp = gzSimp(0);

      content.querySelector('#grav-stats').innerHTML = `
        <div class="stat-box"><div class="stat-label">Exact Peak g_z(0)</div><div class="stat-value">${peakExact.toFixed(6)} mGal</div></div>
        <div class="stat-box"><div class="stat-label">Gauss-Legendre (n=${n}) Err</div><div class="stat-value good">${fmtExp(Math.abs(peakGL - peakExact))}</div></div>
        <div class="stat-box"><div class="stat-label">Simpson (40 panels) Err</div><div class="stat-value">${fmtExp(Math.abs(peakSimp - peakExact))}</div></div>`;

      renderPlot(content.querySelector('#grav-chart'), {
        xLabel: 'Profile distance x (m)',
        yLabel: 'Gravity anomaly g_z (mGal)',
        xRange: [-200, 200],
        series: [
          { points: xs.map((x) => [x, gzExact(x)]), color: c.ink, dashed: true, width: 1.6 },
          { points: xs.map((x) => [x, gzGL(x)]), color: c.c1, width: 2.3 },
          { points: xs.filter((_, i) => i % 4 === 0).map((x) => [x, gzSimp(x)]), color: c.c2, type: 'scatter', radius: 3.2 },
        ],
      });
      renderLegend(content.querySelector('#grav-legend'), [
        { label: 'Exact Analytical (Blakely 1995)', color: c.ink, dashed: true },
        { label: `GaussLegendre (n=${n} in θ)`, color: c.c1 },
        { label: 'Composite Simpson (n=40)', color: c.c2 },
      ]);

      const pyCode = `import math
from numethods import Simpson, GaussLegendre, AdaptiveSimpson

G, rho, z0, R, TO_MGAL = 6.674e-11, 2700.0, ${z0}.0, ${R}.0, 1e5

def gz_exact(x):
    return 2 * G * rho * math.pi * R**2 * z0 / (x**2 + z0**2) * TO_MGAL

def strip(x, zp):
    w = math.sqrt(max(R**2 - (zp - z0)**2, 0.0))
    return math.atan((w - x) / zp) + math.atan((w + x) / zp)

g_theta = lambda th: strip(0.0, z0 + R * math.sin(th)) * R * math.cos(th)
gl_val   = 2 * G * rho * GaussLegendre(g_theta, -math.pi/2, math.pi/2, n=${n}).integrate() * TO_MGAL
simp_val = 2 * G * rho * Simpson(lambda zp: strip(0.0, zp), z0 - R, z0 + R, n=40).integrate() * TO_MGAL
adap     = AdaptiveSimpson(lambda zp: strip(0.0, zp), z0 - R, z0 + R, tol=1e-10)
adap_val = 2 * G * rho * adap.integrate() * TO_MGAL

print(f"Exact peak g_z(0)     = {gz_exact(0.0):.8f} mGal")
print(f"GaussLegendre (n=${String(n).padEnd(2)})  = {gl_val:.8f} mGal  (err = {abs(gl_val - gz_exact(0.0)):.2e})")
print(f"Simpson (n=40)        = {simp_val:.8f} mGal  (err = {abs(simp_val - gz_exact(0.0)):.2e})")
print(f"AdaptiveSimpson       = {adap_val:.8f} mGal  ({adap.evaluations} evals)")`;
      bindCodeBlock(stage, pyCode, onRunInPython);
    };
    [z0El, rEl, nEl].forEach((el) => el.addEventListener('input', render));
    render();
  }

  function drawRomberg() {
    content.innerHTML = `
      <div class="lab-formula-bar">
        $$R_{k,j} = \\frac{4^j R_{k,j-1} - R_{k-1,j-1}}{4^j - 1} \\quad \\text{(Romberg)}, \\qquad \\int_0^1 \\sqrt{\\left|x - \\tfrac{1}{3}\\right|}\\,dx = \\frac{2}{3}\\left(\\left(\\tfrac{1}{3}\\right)^{3/2} + \\left(\\tfrac{2}{3}\\right)^{3/2}\\right)$$
      </div>
      <div class="lab-split-equal">
        <div class="chart-box">
          <div class="chart-title">
            <span>Adaptive Simpson Refinement Near Kink x = 1/3</span>
            <span class="chart-sub">vertical ticks = adaptive sample points</span>
          </div>
          <canvas id="kink-chart" class="chart-canvas"></canvas>
          <div id="kink-legend" class="chart-legend"></div>
        </div>
        <div class="chart-box">
          <div class="chart-title">
            <span>Romberg Extrapolation Table for ∫₀¹ eˣ dx</span>
            <span class="chart-sub">exact = e − 1 = 1.718281828459</span>
          </div>
          <div class="table-wrap">
            <table class="num-table" id="romberg-table"></table>
          </div>
        </div>
      </div>`;
    renderMathIn(content);

    const c = getThemeColors();
    const kink = (x) => Math.sqrt(Math.abs(x - 1 / 3));
    const exactKink = (2 / 3) * (Math.pow(1 / 3, 1.5) + Math.pow(2 / 3, 1.5));
    const adap = M.adaptiveSimpson(kink, 0, 1, 1e-6);
    const curvePts = Array.from({ length: 240 }, (_, i) => [i / 239, kink(i / 239)]);
    const samplePts = adap.samplePoints.map((x) => [x, kink(x)]);

    renderPlot(content.querySelector('#kink-chart'), {
      xLabel: 'x ∈ [0, 1]',
      yLabel: '√|x − 1/3|',
      xRange: [0, 1],
      yRange: [0, 0.9],
      vLines: [{ x: 1 / 3, color: c.c2, label: 'kink x=1/3' }],
      series: [
        { points: curvePts, color: c.ink, width: 1.8 },
        { points: samplePts, color: c.c1, type: 'scatter', radius: 2.5 },
      ],
    });
    renderLegend(content.querySelector('#kink-legend'), [
      { label: `AdaptiveSimpson: ${adap.evals} evals, err=${fmtExp(Math.abs(adap.value - exactKink))}`, color: c.c1 },
    ]);

    const rom = M.romberg(Math.exp, 0, 1, 1e-12, 6);
    const maxCols = rom.table.length;
    const head = '<thead><tr><th>k</th>' + Array.from({ length: maxCols }, (_, j) => `<th>R[k,${j}]</th>`).join('') + '</tr></thead>';
    const body =
      '<tbody>' +
      rom.table
        .map(
          (row, k) =>
            `<tr><td>${k}</td>` +
            Array.from({ length: maxCols }, (_, j) => `<td>${j <= k ? row[j].toFixed(10) : ''}</td>`).join('') +
            '</tr>'
        )
        .join('') +
      '</tbody>';
    content.querySelector('#romberg-table').innerHTML = head + body;

    const pyCode = `import math
from numethods import Romberg, AdaptiveSimpson, Simpson

# 1. Romberg extrapolation triangle for integral_0^1 e^x dx
rom = Romberg(math.exp, 0.0, 1.0, tol=1e-12)
val = rom.integrate()
print(f"Romberg(e^x, 0, 1) = {val:.14f}  (err = {abs(val - (math.e - 1)):.2e})")
for k, row in enumerate(rom.table):
    print(f"  level {k}: " + "  ".join(f"{v:.10f}" for v in row))

# 2. Adaptive Simpson on kink singularity sqrt(|x - 1/3|)
c = 1.0 / 3.0
kink = lambda x: math.sqrt(abs(x - c))
exact = (2.0 / 3.0) * (c**1.5 + (1.0 - c)**1.5)
q = AdaptiveSimpson(kink, 0.0, 1.0, tol=1e-7)
v_ad = q.integrate()
v_sp = Simpson(kink, 0.0, 1.0, n=1000).integrate()
print(f"\\nKink AdaptiveSimpson: err = {abs(v_ad - exact):.2e} ({q.evaluations} evals)")
print(f"Kink Simpson(n=1000): err = {abs(v_sp - exact):.2e} (1001 evals)")`;
    bindCodeBlock(stage, pyCode, onRunInPython);
  }

  function redraw() {
    if (sub === 'diff') drawDiff();
    else if (sub === 'gravity') drawGravity();
    else drawRomberg();
  }

  subBtns.forEach((b) => {
    b.addEventListener('click', () => {
      subBtns.forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      sub = b.dataset.calcSub;
      redraw();
    });
  });

  redraw();
  return { redraw };
}

/* =========================================================================
   LAB 8 - CURVE FITTING & LEVENBERG–MARQUARDT (TUTORIAL 9)
   ========================================================================= */

function renderFittingLab(stage, onRunInPython) {
  // Deterministic real datasets matching Tutorial 9 & demo.py
  const boreholeZ = [0, 100, 250, 400, 600, 800, 1000, 1300, 1600, 2000];
  const boreholeV = [1795.7, 1854.8, 1946.7, 2061.1, 2156.2, 2235.1, 2410.0, 2571.9, 2753.5, 3003.4];

  const sinX = Array.from({ length: 16 }, (_, i) => Number((i * 0.4).toFixed(2)));
  const sinNoise = [-0.02, -0.03, -0.02, 0.11, -0.02, -0.22, 0.05, -0.04, -0.03, 0.02, 0.03, 0.17, 0.10, 0.02, -0.10, -0.15];
  const sinY = sinX.map((x, i) => Number((2.5 * Math.sin(1.3 * x + 0.5) + sinNoise[i]).toFixed(4)));

  stage.innerHTML = `
    <div class="lab-header">
      <div>
        <h3>08. Curve Fitting: Scaled Polynomial, Model Selection (AICc) &amp; Levenberg–Marquardt</h3>
        <p class="lab-subtitle">Explore bias–variance trade-offs on borehole seismic velocity data with <code>PolyFit</code> / <code>LinearFit</code>, or watch damped QR <code>NonlinearFit</code> (Levenberg–Marquardt) converge on a nonlinear sinusoidal model.</p>
      </div>
      <div class="lab-source-links">
        <a class="source-pill" href="${GH_REPO}/numethods/fitting.py" target="_blank" rel="noopener noreferrer">fitting.py</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial9_curve_fitting.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 9</a>
      </div>
    </div>
    <div class="lab-body">
      <div class="lab-formula-bar">
        $$\\min_{\\delta}\\left\\|\\begin{bmatrix} J \\\\ \\sqrt{\\lambda}\\,I \\end{bmatrix}\\delta + \\begin{bmatrix} \\mathbf{r} \\\\ \\mathbf{0} \\end{bmatrix}\\right\\|_2, \\qquad \\text{AIC}_c = n\\ln\\!\\left(\\frac{\\text{RSS}}{n}\\right) + 2k + \\frac{2k(k+1)}{n - k - 1}$$
      </div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="fit-mode">Dataset &amp; Method</label>
          <select id="fit-mode">
            <option value="lm">Nonlinear Sinusoid - Levenberg–Marquardt (Tutorial 9)</option>
            <option value="borehole">Borehole Velocity–Depth - PolyFit &amp; AICc (Tutorial 9)</option>
            <option value="exp">Exponential Growth - ExpFit vs PolyFit (demo.py)</option>
          </select>
        </div>
        <div class="ctrl-group" id="fit-deg-wrap" style="display:none;">
          <label for="fit-deg">Polynomial Degree d <span id="fit-deg-val" class="ctrl-val">1</span></label>
          <input id="fit-deg" type="range" min="1" max="7" step="1" value="1" />
        </div>
        <div class="ctrl-group" id="fit-lam-wrap">
          <label for="fit-lam">Initial Damping λ₀ = 10ᵖ <span id="fit-lam-val" class="ctrl-val">1e-3</span></label>
          <input id="fit-lam" type="range" min="-5" max="2" step="1" value="-3" />
        </div>
      </div>

      <div id="fit-stats" class="stat-row"></div>

      <div class="lab-split-equal">
        <div class="chart-box">
          <div class="chart-title"><span id="fit-c1-title">Fitted Model vs. Data</span></div>
          <canvas id="fit-chart-1" class="chart-canvas"></canvas>
          <div id="fit-legend-1" class="chart-legend"></div>
        </div>
        <div class="chart-box">
          <div class="chart-title"><span id="fit-c2-title">Levenberg–Marquardt Residual Convergence</span></div>
          <canvas id="fit-chart-2" class="chart-canvas"></canvas>
          <div id="fit-legend-2" class="chart-legend"></div>
        </div>
      </div>

      ${codePanelHtml('fitting.py')}
    </div>`;

  const modeSel = stage.querySelector('#fit-mode');
  const degWrap = stage.querySelector('#fit-deg-wrap');
  const degEl = stage.querySelector('#fit-deg');
  const degVal = stage.querySelector('#fit-deg-val');
  const lamWrap = stage.querySelector('#fit-lam-wrap');
  const lamEl = stage.querySelector('#fit-lam');
  const lamVal = stage.querySelector('#fit-lam-val');

  function update() {
    const c = getThemeColors();
    const m = modeSel.value;
    degWrap.style.display = m === 'borehole' ? '' : 'none';
    lamWrap.style.display = m === 'lm' ? '' : 'none';

    if (m === 'lm') {
      const lam0 = Math.pow(10, parseInt(lamEl.value, 10));
      lamVal.textContent = lam0.toExponential(0);
      const model = (x, [A, w, phi]) => A * Math.sin(w * x + phi);
      const nf = M.nonlinearFitLM(model, sinX, sinY, [2.0, 1.0, 0.0], { lam0, tol: 1e-8, maxIter: 80 });
      const acc = nf.history.filter((h) => h.status === 'accepted');

      stage.querySelector('#fit-stats').innerHTML = `
        <div class="stat-box"><div class="stat-label">Amplitude A (true 2.5)</div><div class="stat-value good">${nf.params[0].toFixed(4)}</div></div>
        <div class="stat-box"><div class="stat-label">Freq ω (true 1.3)</div><div class="stat-value good">${nf.params[1].toFixed(4)}</div></div>
        <div class="stat-box"><div class="stat-label">Phase φ (true 0.5)</div><div class="stat-value good">${nf.params[2].toFixed(4)}</div></div>
        <div class="stat-box"><div class="stat-label">||r||₂ (${acc.length} accepted)</div><div class="stat-value">${nf.resNorm.toFixed(4)}</div></div>`;

      const xsFine = Array.from({ length: 160 }, (_, i) => (6.2 * i) / 159);
      stage.querySelector('#fit-c1-title').textContent = 'Sinusoidal Nonlinear Least Squares';
      renderPlot(stage.querySelector('#fit-chart-1'), {
        xLabel: 'x', yLabel: 'y', zeroLine: true,
        series: [
          { points: xsFine.map((x) => [x, model(x, [2.5, 1.3, 0.5])]), color: c.ink, dashed: true, width: 1.5 },
          { points: xsFine.map((x) => [x, nf.evaluate(x)]), color: c.c1, width: 2.3 },
          { points: sinX.map((x, i) => [x, sinY[i]]), color: c.c2, type: 'scatter', radius: 3.6 },
        ],
      });
      renderLegend(stage.querySelector('#fit-legend-1'), [
        { label: 'True 2.5 sin(1.3x + 0.5)', color: c.ink, dashed: true },
        { label: 'NonlinearFit (LM)', color: c.c1 },
        { label: 'Noisy Observations', color: c.c2 },
      ]);

      stage.querySelector('#fit-c2-title').textContent = 'Monotonic ||r||₂ Decay Across Accepted LM Steps';
      renderPlot(stage.querySelector('#fit-chart-2'), {
        xLabel: 'Accepted Step', yLabel: '||r(θ)||₂',
        series: [{ points: acc.map((h, i) => [i + 1, h.resNorm]), color: c.c3, width: 2.2, markers: true }],
      });
      renderLegend(stage.querySelector('#fit-legend-2'), [
        { label: `Total trials: ${nf.history.length} (${acc.length} accepted, ${nf.history.length - acc.length} rejected)`, color: c.c3 },
      ]);

      const pyCode = `import math
from numethods import NonlinearFit

def sin_model(x, params):
    A, omega, phi = params
    return A * math.sin(omega * x + phi)

x_sin = [${sinX.join(', ')}]
y_sin = [${sinY.join(', ')}]

nf = NonlinearFit(sin_model, x_sin, y_sin, init_params=[2.0, 1.0, 0.0], lam=${lam0.toExponential(0)}, tol=1e-8)
nf.summary()
nf.trace()`;
      bindCodeBlock(stage, pyCode, onRunInPython);
    } else if (m === 'borehole') {
      const deg = parseInt(degEl.value, 10);
      degVal.textContent = String(deg);
      const pf = M.polyFit(boreholeZ, boreholeV, deg);
      const pred = boreholeZ.map((z) => pf.evaluate(z));
      const res = boreholeV.map((v, i) => v - pred[i]);
      const rss = res.reduce((s, r) => s + r * r, 0);
      const meanV = boreholeV.reduce((s, v) => s + v, 0) / boreholeV.length;
      const ssTot = boreholeV.reduce((s, v) => s + (v - meanV) ** 2, 0);
      const r2 = 1 - rss / ssTot;
      const n = boreholeZ.length;
      const k = deg + 2; // params + variance
      const aicc = n - k - 1 > 0 ? n * Math.log(rss / n) + 2 * k + (2 * k * (k + 1)) / (n - k - 1) : Infinity;

      stage.querySelector('#fit-stats').innerHTML = `
        <div class="stat-box"><div class="stat-label">Polynomial Degree</div><div class="stat-value">d = ${deg}</div></div>
        <div class="stat-box"><div class="stat-label">R² (Training)</div><div class="stat-value">${r2.toFixed(6)}</div></div>
        <div class="stat-box"><div class="stat-label">RMSE (m/s)</div><div class="stat-value">${Math.sqrt(rss / n).toFixed(2)}</div></div>
        <div class="stat-box"><div class="stat-label">AICc (Lower = Better)</div><div class="stat-value ${deg === 1 ? 'good' : deg >= 5 ? 'warn' : ''}">${Number.isFinite(aicc) ? aicc.toFixed(1) : '∞ (overfit!)'}</div></div>`;

      const zFine = Array.from({ length: 120 }, (_, i) => (2000 * i) / 119);
      stage.querySelector('#fit-c1-title').textContent = 'Borehole Velocity–Depth Fit V(z) = V₀ + kz';
      renderPlot(stage.querySelector('#fit-chart-1'), {
        xLabel: 'Depth z (m)', yLabel: 'Velocity V (m/s)',
        series: [
          { points: zFine.map((z) => [z, 1800 + 0.6 * z]), color: c.ink, dashed: true, width: 1.5 },
          { points: zFine.map((z) => [z, pf.evaluate(z)]), color: deg <= 2 ? c.c1 : c.c2, width: 2.3 },
          { points: boreholeZ.map((z, i) => [z, boreholeV[i]]), color: c.ink, type: 'scatter', radius: 3.6 },
        ],
      });
      renderLegend(stage.querySelector('#fit-legend-1'), [
        { label: 'True V(z) = 1800 + 0.6z', color: c.ink, dashed: true },
        { label: `PolyFit (degree ${deg})`, color: deg <= 2 ? c.c1 : c.c2 },
        { label: 'Borehole Measurements', color: c.ink },
      ]);

      stage.querySelector('#fit-c2-title').textContent = 'Fit Residuals (yᵢ − p(zᵢ))';
      renderPlot(stage.querySelector('#fit-chart-2'), {
        xLabel: 'Depth z (m)', yLabel: 'Residual (m/s)', zeroLine: true,
        series: [{ points: boreholeZ.map((z, i) => [z, res[i]]), color: c.c1, width: 2, markers: true }],
      });
      renderLegend(stage.querySelector('#fit-legend-2'), [
        { label: deg >= 5 ? 'Notice: high R² masks wild oscillation between stations!' : 'Scaled Vandermonde solved via Householder QR', color: c.c1 },
      ]);

      const pyCode = `from numethods import PolyFit, LinearFit

depths = [${boreholeZ.join(', ')}]
vels   = [${boreholeV.join(', ')}]

pf = PolyFit(depths, vels, degree=${deg})
pf.summary()
lf = LinearFit(depths, vels, [lambda z: 1.0, lambda z: z])
print(f"Linear V0 = {lf.coeffs[0]:.1f} m/s (true 1800), gradient k = {lf.coeffs[1]:.4f} (true 0.6)")`;
      bindCodeBlock(stage, pyCode, onRunInPython);
    } else {
      // examples/demo.py exponential dataset
      const xd = [0, 1, 2, 3, 4];
      const yd = [1, 2.7, 7.4, 20.1, 54.6];
      const pf = M.polyFit(xd, yd, 2);
      const ef = M.expFit(xd, yd);
      const nf = M.nonlinearFitLM((x, [a, b]) => a * Math.exp(b * x), xd, yd, [1.0, 0.8]);

      const rmse = (obj) => Math.sqrt(xd.reduce((s, x, i) => s + (yd[i] - obj.evaluate(x)) ** 2, 0) / xd.length);
      stage.querySelector('#fit-stats').innerHTML = `
        <div class="stat-box"><div class="stat-label">PolyFit (deg 2) RMSE</div><div class="stat-value warn">${rmse(pf).toFixed(4)}</div></div>
        <div class="stat-box"><div class="stat-label">ExpFit (log-linear) RMSE</div><div class="stat-value good">${rmse(ef).toFixed(5)}</div></div>
        <div class="stat-box"><div class="stat-label">NonlinearFit (LM) RMSE</div><div class="stat-value good">${rmse(nf).toFixed(5)}</div></div>
        <div class="stat-box"><div class="stat-label">Fitted a, b (LM)</div><div class="stat-value">${nf.params[0].toFixed(4)}, ${nf.params[1].toFixed(4)}</div></div>`;

      const xf = Array.from({ length: 120 }, (_, i) => (4 * i) / 119);
      stage.querySelector('#fit-c1-title').textContent = 'examples/demo.py: PolyFit vs. ExpFit vs. NonlinearFit';
      renderPlot(stage.querySelector('#fit-chart-1'), {
        xLabel: 'x', yLabel: 'y',
        series: [
          { points: xf.map((x) => [x, pf.evaluate(x)]), color: c.c2, width: 1.9, dashed: true },
          { points: xf.map((x) => [x, ef.evaluate(x)]), color: c.c4, width: 2.0 },
          { points: xf.map((x) => [x, nf.evaluate(x)]), color: c.c1, width: 2.3 },
          { points: xd.map((x, i) => [x, yd[i]]), color: c.ink, type: 'scatter', radius: 4 },
        ],
      });
      renderLegend(stage.querySelector('#fit-legend-1'), [
        { label: 'PolyFit (deg 2)', color: c.c2, dashed: true },
        { label: 'ExpFit (log transform)', color: c.c4 },
        { label: 'NonlinearFit (LM)', color: c.c1 },
      ]);

      stage.querySelector('#fit-c2-title').textContent = 'Residuals at Data Points';
      renderPlot(stage.querySelector('#fit-chart-2'), {
        xLabel: 'x', yLabel: 'yᵢ − ŷᵢ', zeroLine: true,
        series: [
          { points: xd.map((x, i) => [x, yd[i] - pf.evaluate(x)]), color: c.c2, width: 2, markers: true },
          { points: xd.map((x, i) => [x, yd[i] - nf.evaluate(x)]), color: c.c1, width: 2.2, markers: true },
        ],
      });
      renderLegend(stage.querySelector('#fit-legend-2'), [
        { label: 'PolyFit residuals', color: c.c2 },
        { label: 'NonlinearFit residuals', color: c.c1 },
      ]);

      const pyCode = `import math
from numethods import PolyFit, ExpFit, NonlinearFit

x = [0, 1, 2, 3, 4]
y = [1, 2.7, 7.4, 20.1, 54.6]

poly = PolyFit(x, y, degree=2)
expf = ExpFit(x, y)
nonlin = NonlinearFit(lambda t, p: p[0] * math.exp(p[1] * t), x, y, init_params=[1.0, 0.8])

poly.summary()
expf.summary()
nonlin.summary()`;
      bindCodeBlock(stage, pyCode, onRunInPython);
    }
  }

  [modeSel, degEl, lamEl].forEach((el) => el.addEventListener('input', update));
  update();
  renderMathIn(stage);
  return { redraw: update };
}

/* =========================================================================
   LAB 9 - BOUNDARY VALUE PROBLEMS (TUTORIAL 10A)
   ========================================================================= */

function renderBvpLab(stage, onRunInPython) {
  let sub = 'bratu';

  stage.innerHTML = `
    <div class="lab-header">
      <div>
        <h3>09. Boundary Value Problems: Linear FD, Ghost-Point Neumann, Shooting &amp; Nonlinear FD</h3>
        <p class="lab-subtitle">Solve two-point BVPs using \\(O(n)\\) pivoted tridiagonal <code>LinearBVP</code> (Dirichlet and 2nd-order Neumann), <code>ShootingBVP</code> (RK4 + Brent/Secant), and damped Newton <code>FiniteDifferenceBVP</code>.</p>
      </div>
      <div class="lab-source-links">
        <a class="source-pill" href="${GH_REPO}/numethods/bvp.py" target="_blank" rel="noopener noreferrer">bvp.py</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial10_bvp_optimization.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 10</a>
      </div>
    </div>
    <div class="lab-body">
      <div class="subtab-bar">
        <button class="subtab-btn active" data-bvp-sub="bratu" type="button">Part A · Nonlinear Bratu (FD vs. Shooting)</button>
        <button class="subtab-btn" data-bvp-sub="convdiff" type="button">Part B · Convection–Diffusion Layer</button>
        <button class="subtab-btn" data-bvp-sub="fin" type="button">Part C · Insulated Thermal Fin (Neumann)</button>
      </div>
      <div id="bvp-content"></div>
      ${codePanelHtml('bvp.py')}
    </div>`;

  const content = stage.querySelector('#bvp-content');
  const subBtns = stage.querySelectorAll('[data-bvp-sub]');
  renderMathIn(stage.querySelector('.lab-header'));

  function drawBratu() {
    content.innerHTML = `
      <div class="lab-formula-bar">
        $$y'' = -\\lambda e^y, \\qquad y(0) = 0, \\quad y(1) = 0 \\qquad (\\lambda \\lt \\lambda_c \\approx 3.5138)$$
      </div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="bvp-lam">Combustion parameter λ <span id="bvp-lam-val" class="ctrl-val">2.00</span></label>
          <input id="bvp-lam" type="range" min="0.2" max="3.3" step="0.1" value="2.0" />
        </div>
        <div class="ctrl-group">
          <label for="bvp-n">Mesh subintervals n <span id="bvp-n-val" class="ctrl-val">40</span></label>
          <input id="bvp-n" type="range" min="20" max="100" step="10" value="40" />
        </div>
      </div>
      <div id="bvp-stats" class="stat-row"></div>
      <div class="lab-split-equal">
        <div class="chart-box">
          <div class="chart-title">
            <span>Bratu Lower-Branch Solution y(x)</span>
            <span class="chart-sub">FiniteDifferenceBVP vs. ShootingBVP</span>
          </div>
          <canvas id="bvp-chart-1" class="chart-canvas"></canvas>
          <div id="bvp-legend-1" class="chart-legend"></div>
        </div>
        <div class="chart-box">
          <div class="chart-title">
            <span>Nonlinear Solver Convergence</span>
            <span class="chart-sub">log₁₀ residual vs iteration</span>
          </div>
          <canvas id="bvp-chart-2" class="chart-canvas"></canvas>
          <div id="bvp-legend-2" class="chart-legend"></div>
        </div>
      </div>`;
    renderMathIn(content);

    const lamEl = content.querySelector('#bvp-lam');
    const lamVal = content.querySelector('#bvp-lam-val');
    const nEl = content.querySelector('#bvp-n');
    const nVal = content.querySelector('#bvp-n-val');

    const render = () => {
      const c = getThemeColors();
      const lam = parseFloat(lamEl.value);
      const n = parseInt(nEl.value, 10);
      lamVal.textContent = lam.toFixed(2);
      nVal.textContent = String(n);

      const f = (_x, y, _yp) => -lam * Math.exp(y);
      const fd = M.finiteDifferenceBVP(f, 0, 1, 0, 0, n, 1e-11, 40);
      const sh = M.shootingBVP(f, 0, 1, 0, 0, 0.0, Math.min(3.8, 0.5 + 1.1 * lam), 1 / n, 1e-10, 40);

      const midIdx = Math.floor(n / 2);
      const yMidFd = fd.ys[midIdx];
      const yMidSh = sh.ys[Math.floor((sh.ys.length - 1) / 2)];
      const diffMid = Math.abs(yMidFd - yMidSh);

      content.querySelector('#bvp-stats').innerHTML = `
        <div class="stat-box"><div class="stat-label">Peak y(0.5) (FD)</div><div class="stat-value good">${yMidFd.toFixed(6)}</div></div>
        <div class="stat-box"><div class="stat-label">Initial Slope y'(0) (Shoot)</div><div class="stat-value">${sh.slope.toFixed(6)}</div></div>
        <div class="stat-box"><div class="stat-label">|FD − Shooting| at x=0.5</div><div class="stat-value">${fmtExp(diffMid)}</div></div>
        <div class="stat-box"><div class="stat-label">Newton / Shooting Evals</div><div class="stat-value">${fd.history.length - 1} / ${sh.history.length}</div></div>`;

      const stride = Math.max(1, Math.floor(sh.xs.length / 22));
      renderPlot(content.querySelector('#bvp-chart-1'), {
        xLabel: 'x ∈ [0, 1]',
        yLabel: 'y(x)',
        xRange: [0, 1],
        series: [
          { points: fd.xs.map((x, i) => [x, fd.ys[i]]), color: c.c1, width: 2.3 },
          { points: sh.xs.filter((_, i) => i % stride === 0 || i === sh.xs.length - 1).map((x, _j, _a) => {
            const idx = sh.xs.indexOf(x);
            return [x, sh.ys[idx]];
          }), color: c.c2, type: 'scatter', radius: 3.3 },
        ],
      });
      renderLegend(content.querySelector('#bvp-legend-1'), [
        { label: `FiniteDifferenceBVP (n=${n})`, color: c.c1 },
        { label: `ShootingBVP (RK4 + Brent, slope=${sh.slope.toFixed(4)})`, color: c.c2 },
      ]);

      renderPlot(content.querySelector('#bvp-chart-2'), {
        xLabel: 'Iteration / Evaluation k',
        yLabel: 'Residual norm (log)',
        logY: true,
        yRange: [1e-14, 1e2],
        series: [
          { points: fd.history.map((h) => [h.iter, Math.max(h.resNorm, 1e-15)]), color: c.c1, width: 2.3, markers: true },
          { points: sh.history.map((h) => [h.iter, Math.max(Math.abs(h.residual), 1e-15)]), color: c.c2, width: 2.0, markers: true },
        ],
      });
      renderLegend(content.querySelector('#bvp-legend-2'), [
        { label: `FiniteDifferenceBVP ||R(y)||₂ (${fd.history.length - 1} Newton steps)`, color: c.c1 },
        { label: `ShootingBVP |y(1; s) − 0| (${sh.history.length} shots)`, color: c.c2 },
      ]);

      const pyCode = `import math
from numethods import FiniteDifferenceBVP, ShootingBVP

lam = ${lam.toFixed(2)}
bratu = lambda x, y, yp: -lam * math.exp(y)

fd = FiniteDifferenceBVP(bratu, 0.0, 1.0, 0.0, 0.0, n=${n}, tol=1e-11)
xf, yf = fd.solve()

sh = ShootingBVP(bratu, 0.0, 1.0, 0.0, 0.0, s0=0.0, s1=${Math.min(3.8, 0.5 + 1.1 * lam).toFixed(2)}, h=${(1 / n).toFixed(4)}, tol=1e-10)
xs, ys = sh.solve()

print(f"Bratu (lambda={lam:.2f}, n=${n}):")
print(f"  FiniteDifferenceBVP: y(0.5) = {yf[${midIdx}]:.8f}  ({len(fd.history)-1} Newton iters)")
print(f"  ShootingBVP (RK4):   y(0.5) = {ys[len(ys)//2]:.8f}  (slope y'(0) = {sh.slope:.8f})")`;
      bindCodeBlock(stage, pyCode, onRunInPython);
    };

    lamEl.addEventListener('input', render);
    nEl.addEventListener('input', render);
    render();
  }

  function drawConvDiff() {
    content.innerHTML = `
      <div class="lab-formula-bar">
        $$y'' + \\text{Pe}\\,y' = 0, \\qquad y(0) = 0, \\quad y(1) = 1 \\;\\Rightarrow\\; y(x) = \\frac{1 - e^{-\\text{Pe}\\,x}}{1 - e^{-\\text{Pe}}}, \\qquad \\text{Pe}_h = \\text{Pe}\\cdot h$$
      </div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="cd-pe">Péclet number Pe <span id="cd-pe-val" class="ctrl-val">20</span></label>
          <input id="cd-pe" type="range" min="1" max="45" step="1" value="20" />
        </div>
        <div class="ctrl-group">
          <label for="cd-n">Mesh subintervals n <span id="cd-n-val" class="ctrl-val">20</span></label>
          <input id="cd-n" type="range" min="6" max="80" step="2" value="20" />
        </div>
      </div>
      <div id="cd-stats" class="stat-row"></div>
      <div class="lab-split-equal">
        <div class="chart-box">
          <div class="chart-title">
            <span>Boundary Layer Solution (LinearBVP vs. Exact)</span>
            <span class="chart-sub">oscillates if cell Péclet Pe·h &gt; 2</span>
          </div>
          <canvas id="cd-chart-1" class="chart-canvas"></canvas>
          <div id="cd-legend-1" class="chart-legend"></div>
        </div>
        <div class="chart-box">
          <div class="chart-title">
            <span>Second-Order Grid Convergence O(h²)</span>
            <span class="chart-sub">max |y_h − y_exact| vs mesh width h</span>
          </div>
          <canvas id="cd-chart-2" class="chart-canvas"></canvas>
          <div id="cd-legend-2" class="chart-legend"></div>
        </div>
      </div>`;
    renderMathIn(content);

    const peEl = content.querySelector('#cd-pe');
    const peVal = content.querySelector('#cd-pe-val');
    const nEl = content.querySelector('#cd-n');
    const nVal = content.querySelector('#cd-n-val');

    const render = () => {
      const c = getThemeColors();
      const pe = parseFloat(peEl.value);
      const n = parseInt(nEl.value, 10);
      peVal.textContent = String(pe);
      nVal.textContent = String(n);
      const h = 1 / n;
      const peH = pe * h;
      const exact = (x) => (1 - Math.exp(-pe * x)) / (1 - Math.exp(-pe));

      const sol = M.linearBVP(() => pe, () => 0, () => 0, 0, 1, 0, 1, n);
      let maxErr = 0;
      for (let i = 0; i <= n; i++) maxErr = Math.max(maxErr, Math.abs(sol.ys[i] - exact(sol.xs[i])));

      const ns = [10, 20, 40, 80, 160];
      const errPts = ns.map((nn) => {
        const s = M.linearBVP(() => pe, () => 0, () => 0, 0, 1, 0, 1, nn);
        let e = 0;
        for (let i = 0; i <= nn; i++) e = Math.max(e, Math.abs(s.ys[i] - exact(s.xs[i])));
        return [1 / nn, Math.max(e, 1e-15)];
      });
      const slope = Math.log(errPts[errPts.length - 2][1] / errPts[errPts.length - 1][1]) / Math.log(2);

      content.querySelector('#cd-stats').innerHTML = `
        <div class="stat-box"><div class="stat-label">Cell Péclet Pe·h</div><div class="stat-value ${peH > 2 ? 'warn' : 'good'}">${peH.toFixed(2)} ${peH > 2 ? '(> 2 wiggles!)' : '(monotone)'}</div></div>
        <div class="stat-box"><div class="stat-label">Max Nodal Error (n=${n})</div><div class="stat-value">${fmtExp(maxErr)}</div></div>
        <div class="stat-box"><div class="stat-label">Observed Order p</div><div class="stat-value good">${slope.toFixed(2)} (theory: 2.00)</div></div>`;

      const xFine = Array.from({ length: 160 }, (_, i) => i / 159);
      renderPlot(content.querySelector('#cd-chart-1'), {
        xLabel: 'x ∈ [0, 1]',
        yLabel: 'y(x)',
        xRange: [0, 1],
        yRange: [-0.2, 1.35],
        zeroLine: true,
        series: [
          { points: xFine.map((x) => [x, exact(x)]), color: c.ink, dashed: true, width: 1.6 },
          { points: sol.xs.map((x, i) => [x, sol.ys[i]]), color: peH > 2 ? c.c2 : c.c1, width: 2.2, markers: n <= 36 },
        ],
      });
      renderLegend(content.querySelector('#cd-legend-1'), [
        { label: 'Exact Analytical Layer', color: c.ink, dashed: true },
        { label: `LinearBVP (n=${n}, Pe·h=${peH.toFixed(2)})`, color: peH > 2 ? c.c2 : c.c1 },
      ]);

      renderPlot(content.querySelector('#cd-chart-2'), {
        xLabel: 'Grid spacing h (log)',
        yLabel: 'max |y_h − y_exact| (log)',
        logX: true,
        logY: true,
        series: [{ points: errPts, color: c.c1, width: 2.2, markers: true }],
      });
      renderLegend(content.querySelector('#cd-legend-2'), [
        { label: `Central FD error (slope ≈ ${slope.toFixed(2)})`, color: c.c1 },
      ]);

      const pyNs = [...new Set([10, 20, 40, 80, n])].sort((a, b) => a - b);
      const pyCode = `import math
from numethods import LinearBVP

Pe = ${pe}.0
exact = lambda x: (1.0 - math.exp(-Pe * x)) / (1.0 - math.exp(-Pe))

for n in [${pyNs.join(', ')}]:
    xs, ys = LinearBVP(lambda x: Pe, lambda x: 0.0, lambda x: 0.0, 0.0, 1.0, 0.0, 1.0, n=n).solve()
    err = max(abs(y - exact(x)) for x, y in zip(xs, ys))
    print(f"n = {n:3d} (Pe*h = {Pe/n:5.2f}): max error = {err:.3e}")`;
      bindCodeBlock(stage, pyCode, onRunInPython);
    };

    peEl.addEventListener('input', render);
    nEl.addEventListener('input', render);
    render();
  }

  function drawFin() {
    content.innerHTML = `
      <div class="lab-formula-bar">
        $$y'' - m^2 y = 0, \\qquad y(0) = 1, \\quad y'(1) = 0 \\;\\Rightarrow\\; y_{\\text{Neumann}}(x) = \\frac{\\cosh\\!(m(1-x))}{\\cosh(m)}$$
      </div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="fin-m">Fin parameter m <span id="fin-m-val" class="ctrl-val">2.0</span></label>
          <input id="fin-m" type="range" min="0.5" max="4.0" step="0.25" value="2.0" />
        </div>
        <div class="ctrl-group">
          <label for="fin-n">Mesh subintervals n <span id="fin-n-val" class="ctrl-val">30</span></label>
          <input id="fin-n" type="range" min="10" max="60" step="5" value="30" />
        </div>
      </div>
      <div id="fin-stats" class="stat-row"></div>
      <div class="lab-split-equal">
        <div class="chart-box">
          <div class="chart-title">
            <span>Cooling Fin Temperature Profile</span>
            <span class="chart-sub">Insulated tip y'(1)=0 vs. Cold tip y(1)=0</span>
          </div>
          <canvas id="fin-chart-1" class="chart-canvas"></canvas>
          <div id="fin-legend-1" class="chart-legend"></div>
        </div>
        <div class="chart-box">
          <div class="chart-title">
            <span>Ghost-Point Neumann O(h²) Verification</span>
            <span class="chart-sub">max |y_h − y_exact| vs h</span>
          </div>
          <canvas id="fin-chart-2" class="chart-canvas"></canvas>
          <div id="fin-legend-2" class="chart-legend"></div>
        </div>
      </div>`;
    renderMathIn(content);

    const mEl = content.querySelector('#fin-m');
    const mVal = content.querySelector('#fin-m-val');
    const nEl = content.querySelector('#fin-n');
    const nVal = content.querySelector('#fin-n-val');

    const render = () => {
      const c = getThemeColors();
      const m = parseFloat(mEl.value);
      const n = parseInt(nEl.value, 10);
      mVal.textContent = m.toFixed(2);
      nVal.textContent = String(n);

      const exactNeu = (x) => Math.cosh(m * (1 - x)) / Math.cosh(m);
      const solNeu = M.linearBVP(() => 0, () => -m * m, () => 0, 0, 1, 1, 0, n, ['dirichlet', 'neumann']);
      const solDir = M.linearBVP(() => 0, () => -m * m, () => 0, 0, 1, 1, 0, n, ['dirichlet', 'dirichlet']);

      let errNeu = 0;
      for (let i = 0; i <= n; i++) errNeu = Math.max(errNeu, Math.abs(solNeu.ys[i] - exactNeu(solNeu.xs[i])));

      const ns = [10, 20, 40, 80, 160];
      const errPts = ns.map((nn) => {
        const s = M.linearBVP(() => 0, () => -m * m, () => 0, 0, 1, 1, 0, nn, ['dirichlet', 'neumann']);
        let e = 0;
        for (let i = 0; i <= nn; i++) e = Math.max(e, Math.abs(s.ys[i] - exactNeu(s.xs[i])));
        return [1 / nn, Math.max(e, 1e-15)];
      });
      const slope = Math.log(errPts[errPts.length - 2][1] / errPts[errPts.length - 1][1]) / Math.log(2);

      content.querySelector('#fin-stats').innerHTML = `
        <div class="stat-box"><div class="stat-label">Insulated Tip y(1)</div><div class="stat-value good">${solNeu.ys[n].toFixed(6)}</div></div>
        <div class="stat-box"><div class="stat-label">Exact sech(m)</div><div class="stat-value">${exactNeu(1).toFixed(6)}</div></div>
        <div class="stat-box"><div class="stat-label">Neumann Max Error</div><div class="stat-value good">${fmtExp(errNeu)}</div></div>
        <div class="stat-box"><div class="stat-label">Ghost-Point Order p</div><div class="stat-value good">${slope.toFixed(2)} (O(h²))</div></div>`;

      const xFine = Array.from({ length: 120 }, (_, i) => i / 119);
      renderPlot(content.querySelector('#fin-chart-1'), {
        xLabel: 'Fin position x ∈ [0, 1]',
        yLabel: 'Normalized Temp y(x)',
        xRange: [0, 1],
        yRange: [0, 1.05],
        series: [
          { points: xFine.map((x) => [x, exactNeu(x)]), color: c.ink, dashed: true, width: 1.5 },
          { points: solNeu.xs.map((x, i) => [x, solNeu.ys[i]]), color: c.c1, width: 2.3 },
          { points: solDir.xs.map((x, i) => [x, solDir.ys[i]]), color: c.c2, width: 2.0 },
        ],
      });
      renderLegend(content.querySelector('#fin-legend-1'), [
        { label: 'Exact cosh(m(1−x))/cosh(m)', color: c.ink, dashed: true },
        { label: 'LinearBVP (Dirichlet–Neumann, insulated tip)', color: c.c1 },
        { label: 'LinearBVP (Dirichlet–Dirichlet, cold tip)', color: c.c2 },
      ]);

      renderPlot(content.querySelector('#fin-chart-2'), {
        xLabel: 'Grid spacing h (log)',
        yLabel: 'max |y_h − y_exact| (log)',
        logX: true,
        logY: true,
        series: [{ points: errPts, color: c.c3, width: 2.2, markers: true }],
      });
      renderLegend(content.querySelector('#fin-legend-2'), [
        { label: `2nd-order ghost-point Neumann error (slope ≈ ${slope.toFixed(2)})`, color: c.c3 },
      ]);

      const pyCode = `import math
from numethods import LinearBVP

m = ${m.toFixed(2)}
exact = lambda x: math.cosh(m * (1.0 - x)) / math.cosh(m)

xs, ys = LinearBVP(
    lambda x: 0.0, lambda x: -(m**2), lambda x: 0.0,
    0.0, 1.0, 1.0, 0.0, n=${n}, bc=("dirichlet", "neumann")
).solve()
err = max(abs(y - exact(x)) for x, y in zip(xs, ys))
print(f"Insulated fin (m={m:.2f}, n=${n}): tip y(1) = {ys[-1]:.6f}, exact = {exact(1.0):.6f}, max err = {err:.3e}")`;
      bindCodeBlock(stage, pyCode, onRunInPython);
    };

    mEl.addEventListener('input', render);
    nEl.addEventListener('input', render);
    render();
  }

  function redraw() {
    if (sub === 'bratu') drawBratu();
    else if (sub === 'convdiff') drawConvDiff();
    else drawFin();
  }

  subBtns.forEach((b) => {
    b.addEventListener('click', () => {
      subBtns.forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      sub = b.dataset.bvpSub;
      redraw();
    });
  });

  redraw();
  return { redraw };
}

/* =========================================================================
   LAB 10 - UNCONSTRAINED, NONSMOOTH & GLOBAL OPTIMIZATION (TUTORIALS 10B & 11)
   ========================================================================= */

function renderOptLab(stage, onRunInPython) {
  let sub = 'rosen';

  stage.innerHTML = `
    <div class="lab-header">
      <div>
        <h3>10. Optimization: Line-Search, Trust-Region, Proximal L1 &amp; Global Search</h3>
        <p class="lab-subtitle">Compare <code>BFGS</code>, <code>LBFGS</code>, <code>NonlinearCG</code>, <code>TrustRegion</code>, and <code>NelderMead</code> on Rosenbrock; run <code>ISTA</code> vs. <code>FISTA</code> vs. <code>ADMM</code> on sparse LASSO; escape local minima with <code>DifferentialEvolution</code> on Rastrigin; or race 1D <code>GoldenSection</code> vs. <code>BrentMinimize</code>.</p>
      </div>
      <div class="lab-source-links">
        <a class="source-pill" href="${GH_REPO}/numethods/optimization.py" target="_blank" rel="noopener noreferrer">optimization.py</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial11_constrained_optimization.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 11</a>
      </div>
    </div>
    <div class="lab-body">
      <div class="subtab-bar">
        <button class="subtab-btn active" data-opt-sub="rosen" type="button">Part A: Rosenbrock &amp; Nelder-Mead</button>
        <button class="subtab-btn" data-opt-sub="lasso" type="button">Part B: Sparse LASSO (ISTA / FISTA / ADMM)</button>
        <button class="subtab-btn" data-opt-sub="global" type="button">Part C: Multimodal Rastrigin (DE / SA)</button>
        <button class="subtab-btn" data-opt-sub="1d" type="button">Part D: 1D GoldenSection vs. Brent</button>
      </div>
      <div id="opt-content"></div>
      ${codePanelHtml('optimization.py')}
    </div>`;

  const content = stage.querySelector('#opt-content');
  const subBtns = stage.querySelectorAll('[data-opt-sub]');
  renderMathIn(stage.querySelector('.lab-header'));

  function drawRosen() {
    content.innerHTML = `
      <div class="lab-formula-bar">
        $$f(x, y) = (1 - x)^2 + b\\,(y - x^2)^2, \\qquad x^* = (1, 1), \\quad f(x^*) = 0$$
      </div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="opt-b">Valley stiffness b <span id="opt-b-val" class="ctrl-val">100</span></label>
          <input id="opt-b" type="range" min="10" max="100" step="10" value="100" />
        </div>
        <div class="ctrl-group">
          <label for="opt-x0">Start x_0 (with y_0 = 1.0) <span id="opt-x0-val" class="ctrl-val">-1.2</span></label>
          <input id="opt-x0" type="range" min="-1.5" max="-0.4" step="0.1" value="-1.2" />
        </div>
        <div class="ctrl-group">
          <label for="opt-tr-mode">Trust-Region Subproblem</label>
          <select id="opt-tr-mode">
            <option value="steihaug">Steihaug-Toint CG (indefinite-safe)</option>
            <option value="dogleg">Powell Dogleg</option>
          </select>
        </div>
      </div>
      <div id="opt-stats" class="stat-row"></div>
      <div class="lab-split-equal">
        <div class="chart-box">
          <div class="chart-title">
            <span>2D Contours, Trajectories &amp; Nelder-Mead Simplices</span>
            <span class="chart-sub">Start x_0 and target minimum (1, 1)</span>
          </div>
          <canvas id="opt-chart-1" class="chart-canvas"></canvas>
          <div id="opt-legend-1" class="chart-legend"></div>
        </div>
        <div class="chart-box">
          <div class="chart-title">
            <span>Gradient Norm &amp; Objective Convergence</span>
            <span class="chart-sub">log_10 ||grad f(x_k)||_2 vs iteration k</span>
          </div>
          <canvas id="opt-chart-2" class="chart-canvas"></canvas>
          <div id="opt-legend-2" class="chart-legend"></div>
        </div>
      </div>`;
    renderMathIn(content);

    const bEl = content.querySelector('#opt-b');
    const bVal = content.querySelector('#opt-b-val');
    const x0El = content.querySelector('#opt-x0');
    const x0Val = content.querySelector('#opt-x0-val');
    const trSel = content.querySelector('#opt-tr-mode');

    const render = () => {
      const c = getThemeColors();
      const b = parseFloat(bEl.value);
      const x0x = parseFloat(x0El.value);
      const trMode = trSel.value;
      bVal.textContent = String(b);
      x0Val.textContent = x0x.toFixed(1);

      const x0 = [x0x, 1.0];
      const f = ([x, y]) => (1 - x) ** 2 + b * (y - x * x) ** 2;
      const g = ([x, y]) => [-2 * (1 - x) - 4 * b * x * (y - x * x), 2 * b * (y - x * x)];
      const h = ([x, y]) => [[2 - 4 * b * y + 12 * b * x * x, -4 * b * x], [-4 * b * x, 2 * b]];

      const lbfgs = M.lbfgsOptimize(f, x0, g, 7, 1e-9, 300);
      const ncg = M.nonlinearCG(f, x0, g, 'pr+', 1e-8, 300);
      const tr = M.trustRegionOptimize(f, x0, g, h, trMode, 1e-9, 150);
      const nm = M.nelderMead(f, x0, 1e-7, 300);

      content.querySelector('#opt-stats').innerHTML = `
        <div class="stat-box"><div class="stat-label">TrustRegion (${trMode})</div><div class="stat-value good">${tr.history.length - 1} iters</div></div>
        <div class="stat-box"><div class="stat-label">L-BFGS (m=7, Strong Wolfe)</div><div class="stat-value good">${lbfgs.history.length - 1} iters</div></div>
        <div class="stat-box"><div class="stat-label">NonlinearCG (PR+)</div><div class="stat-value">${ncg.history.length - 1} iters</div></div>
        <div class="stat-box"><div class="stat-label">NelderMead (derivative-free)</div><div class="stat-value">${nm.history.length - 1} steps (f=${fmtExp(nm.fx)})</div></div>`;

      renderContourPlot(content.querySelector('#opt-chart-1'), {
        fn: (x, y) => f([x, y]),
        xRange: [-1.8, 1.6],
        yRange: [-0.5, 2.5],
        levels: [0.05, 0.25, 1, 4, 15, 50, 160, 450],
        start: x0,
        minimum: [1, 1],
        simplices: nm.simplices,
        xLabel: 'x',
        yLabel: 'y',
        paths: [
          { points: ncg.path, color: c.c4, width: 1.6, dashed: true },
          { points: lbfgs.path, color: c.c1, width: 2.2, markers: true },
          { points: tr.path, color: c.c3, width: 2.3, markers: true },
        ],
      });
      renderLegend(content.querySelector('#opt-legend-1'), [
        { label: `TrustRegion ${trMode} (${tr.history.length - 1} it)`, color: c.c3 },
        { label: `L-BFGS (${lbfgs.history.length - 1} it)`, color: c.c1 },
        { label: `NonlinearCG PR+ (${ncg.history.length - 1} it)`, color: c.c4, dashed: true },
        { label: `Nelder-Mead triangles (${nm.history.length - 1} steps)`, color: c.c2 },
      ]);

      renderPlot(content.querySelector('#opt-chart-2'), {
        xLabel: 'Iteration k (first 90 shown)',
        yLabel: '||grad f(x_k)||_2 (log)',
        logY: true,
        yRange: [1e-12, 1e3],
        series: [
          { points: ncg.history.slice(0, 91).map((r) => [r.iter, Math.max(r.gnorm, 1e-13)]), color: c.c4, width: 1.8, dashed: true },
          { points: lbfgs.history.slice(0, 91).map((r) => [r.iter, Math.max(r.gnorm, 1e-13)]), color: c.c1, width: 2.2 },
          { points: tr.history.slice(0, 91).map((r) => [r.iter, Math.max(r.gnorm, 1e-13)]), color: c.c3, width: 2.3, markers: true },
        ],
      });
      renderLegend(content.querySelector('#opt-legend-2'), [
        { label: `TrustRegion (${trMode})`, color: c.c3 },
        { label: 'L-BFGS (m=7, Strong Wolfe)', color: c.c1 },
        { label: 'NonlinearCG (Polak-Ribiere+)', color: c.c4, dashed: true },
      ]);

      const pyCode = `from numethods import LBFGS, NonlinearCG, TrustRegion, NelderMead

b = ${b}.0
f    = lambda v: (1.0 - v[0])**2 + b * (v[1] - v[0]**2)**2
grad = lambda v: [-2.0 * (1.0 - v[0]) - 4.0 * b * v[0] * (v[1] - v[0]**2), 2.0 * b * (v[1] - v[0]**2)]
hess = lambda v: [[2.0 - 4.0 * b * v[1] + 12.0 * b * v[0]**2, -4.0 * b * v[0]], [-4.0 * b * v[0], 2.0 * b]]

x0 = [${x0[0].toFixed(1)}, 1.0]
for name, opt in [
    ("TrustRegion (${trMode})", TrustRegion(f, x0, grad=grad, hess=hess, subproblem="${trMode}", tol=1e-9)),
    ("LBFGS (m=7)",             LBFGS(f, x0, grad=grad, m=7, tol=1e-9)),
    ("NonlinearCG (PR+)",       NonlinearCG(f, x0, grad=grad, beta_method="pr+", tol=1e-8)),
    ("NelderMead",              NelderMead(f, x0, tol=1e-8)),
]:
    x_opt, f_opt = opt.solve()
    print(f"{name:<24}: x* = [{x_opt[0]:.6f}, {x_opt[1]:.6f}], f = {f_opt:.2e} ({len(opt.history)} steps)")`;
      bindCodeBlock(stage, pyCode, onRunInPython);
    };

    bEl.addEventListener('input', render);
    x0El.addEventListener('input', render);
    trSel.addEventListener('change', render);
    render();
  }

  function drawLasso() {
    const A = [
      [1.0, 0.2, 0.0, -0.1, 0.15, -0.05],
      [0.0, 1.1, 0.1, 0.2, -0.1, 0.08],
      [0.3, 0.0, 1.2, -0.2, 0.05, 0.1],
      [-0.2, 0.1, 0.0, 1.0, 0.2, -0.15],
      [0.5, -0.3, 0.4, 0.1, 1.1, 0.05],
      [-0.1, 0.25, -0.15, 0.3, -0.05, 1.05],
      [0.2, -0.1, 0.3, -0.25, 0.35, 0.2],
    ];
    const xTrue = [2.0, 0.0, -1.5, 0.0, 1.1, 0.0];
    const b = A.map((row) => row.reduce((s, v, j) => s + v * xTrue[j], 0));

    content.innerHTML = `
      <div class="lab-formula-bar">
        $$\\min_{x \\in \\mathbb{R}^6} \\; \\tfrac{1}{2}\\|Ax - b\\|_2^2 + \\lambda \\|x\\|_1, \\qquad S_{\\lambda t}(v)_i = \\operatorname{sign}(v_i)\\max(|v_i| - \\lambda t, 0)$$
      </div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="lasso-lam">L1 Regularization lambda <span id="lasso-lam-val" class="ctrl-val">0.30</span></label>
          <input id="lasso-lam" type="range" min="0.05" max="1.20" step="0.05" value="0.30" />
        </div>
        <div class="ctrl-group">
          <label for="lasso-rho">ADMM Penalty rho <span id="lasso-rho-val" class="ctrl-val">1.5</span></label>
          <input id="lasso-rho" type="range" min="0.3" max="5.0" step="0.2" value="1.5" />
        </div>
      </div>
      <div id="lasso-stats" class="stat-row"></div>
      <div class="lab-split-equal">
        <div class="chart-box">
          <div class="chart-title">
            <span>Composite Objective Gap F(x_k) - F*</span>
            <span class="chart-sub">ISTA O(1/k) vs. FISTA O(1/k^2) vs. ADMM</span>
          </div>
          <canvas id="lasso-c1" class="chart-canvas"></canvas>
          <div id="lasso-l1" class="chart-legend"></div>
        </div>
        <div class="chart-box">
          <div class="chart-title">
            <span>True vs. Recovered Sparse Coefficients</span>
            <span class="chart-sub">Exact zeros induced by L1 soft-thresholding</span>
          </div>
          <div class="table-wrap">
            <table class="num-table" id="lasso-table"></table>
          </div>
        </div>
      </div>`;
    renderMathIn(content);

    const lamEl = content.querySelector('#lasso-lam');
    const lamVal = content.querySelector('#lasso-lam-val');
    const rhoEl = content.querySelector('#lasso-rho');
    const rhoVal = content.querySelector('#lasso-rho-val');

    const render = () => {
      const c = getThemeColors();
      const lam = parseFloat(lamEl.value);
      const rho = parseFloat(rhoEl.value);
      lamVal.textContent = lam.toFixed(2);
      rhoVal.textContent = rho.toFixed(1);

      const ista = M.proximalGradientLasso(A, b, lam, false, 1e-9, 300);
      const fista = M.proximalGradientLasso(A, b, lam, true, 1e-9, 300);
      const admm = M.admmLasso(A, b, lam, rho, 1e-9, 1e-7, 300);
      const Fstar = Math.min(ista.F, fista.F, admm.F);
      const nnz = fista.x.filter((v) => Math.abs(v) > 1e-6).length;

      content.querySelector('#lasso-stats').innerHTML = `
        <div class="stat-box"><div class="stat-label">ISTA O(1/k)</div><div class="stat-value warn">${ista.history.length} iters</div></div>
        <div class="stat-box"><div class="stat-label">FISTA O(1/k^2) + Restart</div><div class="stat-value good">${fista.history.length} iters</div></div>
        <div class="stat-box"><div class="stat-label">ADMM (rho=${rho.toFixed(1)})</div><div class="stat-value good">${admm.history.length} iters</div></div>
        <div class="stat-box"><div class="stat-label">Active Nonzeros</div><div class="stat-value">${nnz} / 6 (true: 3)</div></div>`;

      renderPlot(content.querySelector('#lasso-c1'), {
        xLabel: 'Iteration k (first 120 shown)',
        yLabel: 'F(x_k) - F* (log)',
        logY: true,
        yRange: [1e-11, 1e1],
        series: [
          { points: ista.history.slice(0, 120).map((r) => [r.iter, Math.max(r.F - Fstar, 1e-12)]), color: c.c2, width: 1.9, dashed: true },
          { points: fista.history.slice(0, 120).map((r) => [r.iter, Math.max(r.F - Fstar, 1e-12)]), color: c.c1, width: 2.3 },
          { points: admm.history.slice(0, 120).map((r) => [r.iter, Math.max(r.F - Fstar, 1e-12)]), color: c.c3, width: 2.2 },
        ],
      });
      renderLegend(content.querySelector('#lasso-l1'), [
        { label: `ISTA (${ista.history.length} it)`, color: c.c2, dashed: true },
        { label: `FISTA (${fista.history.length} it)`, color: c.c1 },
        { label: `ADMM (${admm.history.length} it)`, color: c.c3 },
      ]);

      const rows = xTrue.map((xt, i) => `
        <tr>
          <td>x_${i + 1}</td>
          <td>${xt.toFixed(3)}</td>
          <td>${fista.x[i].toFixed(5)}</td>
          <td>${admm.x[i].toFixed(5)}</td>
          <td>${Math.abs(fista.x[i]) <= 1e-6 ? 'zero (pruned)' : 'active'}</td>
        </tr>`).join('');
      content.querySelector('#lasso-table').innerHTML = `
        <thead><tr><th>Coeff</th><th>True</th><th>FISTA</th><th>ADMM</th><th>Support</th></tr></thead>
        <tbody>${rows}</tbody>`;

      const pyCode = `from numethods import Matrix, Vector, soft_threshold, ProximalGradient, ADMM

A = Matrix([
    [1.0, 0.2, 0.0, -0.1, 0.15, -0.05],
    [0.0, 1.1, 0.1, 0.2, -0.1, 0.08],
    [0.3, 0.0, 1.2, -0.2, 0.05, 0.1],
    [-0.2, 0.1, 0.0, 1.0, 0.2, -0.15],
    [0.5, -0.3, 0.4, 0.1, 1.1, 0.05],
    [-0.1, 0.25, -0.15, 0.3, -0.05, 1.05],
    [0.2, -0.1, 0.3, -0.25, 0.35, 0.2],
])
b = A @ Vector([2.0, 0.0, -1.5, 0.0, 1.1, 0.0])
lam = ${lam.toFixed(2)}

f_ls = lambda v: 0.5 * sum(r*r for r in (A @ Vector(v) - b).data)
g_ls = lambda v: (A.T @ (A @ Vector(v) - b)).data
g_l1 = lambda v: lam * sum(abs(vi) for vi in v)

ista  = ProximalGradient(f_ls, g_ls, lambda v, t: soft_threshold(v, lam*t), [0.0]*6, accelerated=False, g=g_l1)
fista = ProximalGradient(f_ls, g_ls, lambda v, t: soft_threshold(v, lam*t), [0.0]*6, accelerated=True,  g=g_l1)
admm  = ADMM(A, b, l1_reg=lam, rho=${rho.toFixed(1)})

for name, s in [("ISTA", ista), ("FISTA", fista), ("ADMM", admm)]:
    xs, fs = s.solve()
    print(f"{name:<6} ({len(s.history):3d} it): F={fs:.6f}, x={[round(v, 4) for v in xs.data]}")`;
      bindCodeBlock(stage, pyCode, onRunInPython);
    };

    lamEl.addEventListener('input', render);
    rhoEl.addEventListener('input', render);
    render();
  }

  function drawGlobal() {
    content.innerHTML = `
      <div class="lab-formula-bar">
        $$f(x, y) = 20 + (x^2 - 10\\cos(2\\pi x)) + (y^2 - 10\\cos(2\\pi y)), \\qquad x^* = (0, 0), \\; f(x^*) = 0$$
      </div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="glob-seed">RNG Seed <span id="glob-seed-val" class="ctrl-val">7</span></label>
          <input id="glob-seed" type="range" min="1" max="20" step="1" value="7" />
        </div>
        <div class="ctrl-group">
          <label for="glob-pop">DE Population Size <span id="glob-pop-val" class="ctrl-val">28</span></label>
          <input id="glob-pop" type="range" min="16" max="44" step="4" value="28" />
        </div>
      </div>
      <div id="glob-stats" class="stat-row"></div>
      <div class="lab-split-equal">
        <div class="chart-box">
          <div class="chart-title">
            <span>2D Rastrigin Landscape: Local BFGS vs. Global DE &amp; SA</span>
            <span class="chart-sub">BFGS trapped in nearest basin; DE/SA find global (0, 0)</span>
          </div>
          <canvas id="glob-c1" class="chart-canvas"></canvas>
          <div id="glob-l1" class="chart-legend"></div>
        </div>
        <div class="chart-box">
          <div class="chart-title">
            <span>Best Objective Value vs. Progress</span>
            <span class="chart-sub">log_10 f_best (DE generations &amp; SA cooling)</span>
          </div>
          <canvas id="glob-c2" class="chart-canvas"></canvas>
          <div id="glob-l2" class="chart-legend"></div>
        </div>
      </div>`;
    renderMathIn(content);

    const seedEl = content.querySelector('#glob-seed');
    const seedVal = content.querySelector('#glob-seed-val');
    const popEl = content.querySelector('#glob-pop');
    const popVal = content.querySelector('#glob-pop-val');

    const render = () => {
      const c = getThemeColors();
      const seed = parseInt(seedEl.value, 10);
      const pop = parseInt(popEl.value, 10);
      seedVal.textContent = String(seed);
      popVal.textContent = String(pop);

      const rast = (v) => 20 + v[0] * v[0] - 10 * Math.cos(2 * Math.PI * v[0]) + v[1] * v[1] - 10 * Math.cos(2 * Math.PI * v[1]);
      const rgrad = (v) => [2 * v[0] + 20 * Math.PI * Math.sin(2 * Math.PI * v[0]), 2 * v[1] + 20 * Math.PI * Math.sin(2 * Math.PI * v[1])];
      const bounds = [[-4.5, 4.5], [-4.5, 4.5]];
      const x0 = [3.2, -2.8];

      const local = M.bfgsOptimize(rast, x0, rgrad, 1e-8, 80);
      const de = M.differentialEvolution(rast, bounds, pop, 150, seed);
      const sa = M.simulatedAnnealing(rast, bounds, x0, 25, 0.997, 3200, seed);

      content.querySelector('#glob-stats').innerHTML = `
        <div class="stat-box"><div class="stat-label">Local BFGS from (3.2, -2.8)</div><div class="stat-value bad">f = ${local.fx.toFixed(2)} (trapped)</div></div>
        <div class="stat-box"><div class="stat-label">DifferentialEvolution</div><div class="stat-value ${de.fx < 1e-2 ? 'good' : 'warn'}">f = ${fmtExp(de.fx)}</div></div>
        <div class="stat-box"><div class="stat-label">SimulatedAnnealing</div><div class="stat-value ${sa.fx < 0.2 ? 'good' : 'warn'}">f = ${fmtExp(sa.fx)}</div></div>
        <div class="stat-box"><div class="stat-label">DE Final x*</div><div class="stat-value">(${de.x[0].toFixed(4)}, ${de.x[1].toFixed(4)})</div></div>`;

      renderContourPlot(content.querySelector('#glob-c1'), {
        fn: (x, y) => rast([x, y]),
        xRange: [-4.5, 4.5],
        yRange: [-4.5, 4.5],
        levels: [1, 5, 12, 22, 35, 50, 70],
        start: x0,
        minimum: [0, 0],
        xLabel: 'x',
        yLabel: 'y',
        paths: [
          { points: local.path, color: c.c2, width: 2.3, markers: true },
          { points: sa.bestPath, color: c.c4, width: 1.7, dashed: true },
          { points: de.bestPath, color: c.c1, width: 2.2, markers: true },
        ],
      });
      renderLegend(content.querySelector('#glob-l1'), [
        { label: `Local BFGS (trapped f=${local.fx.toFixed(1)})`, color: c.c2 },
        { label: `DifferentialEvolution (f=${fmtExp(de.fx)})`, color: c.c1 },
        { label: `SimulatedAnnealing (f=${fmtExp(sa.fx)})`, color: c.c4, dashed: true },
      ]);

      renderPlot(content.querySelector('#glob-c2'), {
        xLabel: 'Normalized Budget (0% to 100%)',
        yLabel: 'Best f(x) (log)',
        logY: true,
        yRange: [1e-9, 1e2],
        series: [
          { points: de.history.map((r, i) => [(100 * i) / Math.max(de.history.length - 1, 1), Math.max(r.fBest, 1e-10)]), color: c.c1, width: 2.3 },
          { points: sa.history.map((r, i) => [(100 * i) / Math.max(sa.history.length - 1, 1), Math.max(r.fBest, 1e-10)]), color: c.c4, width: 2.0, dashed: true },
          { points: [[0, local.fx], [100, local.fx]], color: c.c2, width: 1.6, dashed: true },
        ],
      });
      renderLegend(content.querySelector('#glob-l2'), [
        { label: 'DifferentialEvolution (DE/rand/1/bin)', color: c.c1 },
        { label: 'SimulatedAnnealing (geometric cooling)', color: c.c4, dashed: true },
        { label: `Local BFGS floor (f=${local.fx.toFixed(2)})`, color: c.c2, dashed: true },
      ]);

      const pyCode = `import math
from numethods import BFGS, DifferentialEvolution, SimulatedAnnealing

rast = lambda v: 20.0 + sum(x*x - 10.0 * math.cos(2.0 * math.pi * x) for x in v)
bounds = [(-4.5, 4.5), (-4.5, 4.5)]

x_loc, f_loc = BFGS(rast, [3.2, -2.8]).solve()
x_de, f_de = DifferentialEvolution(rast, bounds, pop_size=${pop}, max_iter=250, seed=${seed}).solve()
x_sa, f_sa = SimulatedAnnealing(rast, bounds, x0=[3.2, -2.8], temp0=25.0, cooling=0.998, max_iter=6000, seed=${seed}).solve()

print(f"Local BFGS : x = {[round(v, 4) for v in x_loc.data]}, f = {f_loc:.4f}")
print(f"DE (seed=${seed}): x = {[round(v, 6) for v in x_de.data]}, f = {f_de:.3e}")
print(f"SA (seed=${seed}): x = {[round(v, 6) for v in x_sa.data]}, f = {f_sa:.3e}")`;
      bindCodeBlock(stage, pyCode, onRunInPython);
    };

    seedEl.addEventListener('input', render);
    popEl.addEventListener('input', render);
    render();
  }

  function draw1D() {
    const funcs1d = {
      quartic: {
        name: 'x^4 - 3x^3 + 2 on [0, 4] (exact x* = 2.25)',
        f: (x) => x ** 4 - 3 * x ** 3 + 2,
        a: 0, b: 4, xStar: 2.25,
        pyF: 'lambda x: x**4 - 3.0 * x**3 + 2.0',
        latex: 'f(x) = x^4 - 3x^3 + 2 \\text{ on } [0, 4], \\qquad x^* = \\frac{9}{4} = 2.25',
      },
      sinquad: {
        name: '(x - 1.2)^2 + sin(2x) on [-1, 3]',
        f: (x) => (x - 1.2) ** 2 + Math.sin(2 * x),
        a: -1, b: 3, xStar: 2.215685978,
        pyF: 'lambda x: (x - 1.2)**2 + math.sin(2.0 * x)',
        latex: 'f(x) = (x - 1.2)^2 + \\sin(2x) \\text{ on } [-1, 3]',
      },
      expx: {
        name: 'e^x - 3x on [0, 3] (exact x* = ln 3)',
        f: (x) => Math.exp(x) - 3 * x,
        a: 0, b: 3, xStar: Math.log(3),
        pyF: 'lambda x: math.exp(x) - 3.0 * x',
        latex: 'f(x) = e^x - 3x \\text{ on } [0, 3], \\qquad x^* = \\ln(3) \\approx 1.098612',
      },
    };

    content.innerHTML = `
      <div id="opt1d-formula" class="lab-formula-bar"></div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="opt1d-fn">1D Objective Function</label>
          <select id="opt1d-fn">
            <option value="quartic">x^4 - 3x^3 + 2 (exact x* = 2.25)</option>
            <option value="expx">e^x - 3x (exact x* = ln 3)</option>
            <option value="sinquad">(x - 1.2)^2 + sin(2x)</option>
          </select>
        </div>
        <div class="ctrl-group">
          <label for="opt1d-tol">Tolerance 10^-k <span id="opt1d-tol-val" class="ctrl-val">1e-10</span></label>
          <input id="opt1d-tol" type="range" min="4" max="12" step="1" value="10" />
        </div>
      </div>
      <div id="opt1d-stats" class="stat-row"></div>
      <div class="lab-split-equal">
        <div class="chart-box">
          <div class="chart-title">
            <span>1D Objective Landscape f(x)</span>
            <span class="chart-sub">vertical line marks converged minimum x*</span>
          </div>
          <canvas id="opt1d-c1" class="chart-canvas"></canvas>
          <div id="opt1d-l1" class="chart-legend"></div>
        </div>
        <div class="chart-box">
          <div class="chart-title">
            <span>Bracket Shrinkage Race</span>
            <span class="chart-sub">log_10(b_k - a_k): Golden ratio phi vs. Brent parabolic</span>
          </div>
          <canvas id="opt1d-c2" class="chart-canvas"></canvas>
          <div id="opt1d-l2" class="chart-legend"></div>
        </div>
      </div>`;

    const fnSel = content.querySelector('#opt1d-fn');
    const tolEl = content.querySelector('#opt1d-tol');
    const tolVal = content.querySelector('#opt1d-tol-val');

    const render = () => {
      const c = getThemeColors();
      const item = funcs1d[fnSel.value];
      const tol = Math.pow(10, -parseInt(tolEl.value, 10));
      tolVal.textContent = tol.toExponential(0);

      const fEl = content.querySelector('#opt1d-formula');
      fEl.innerHTML = `$$${item.latex}$$`;
      renderMathIn(fEl);

      const gs = M.goldenSection(item.f, item.a, item.b, tol);
      const bm = M.brentMinimize(item.f, item.a, item.b, tol);

      content.querySelector('#opt1d-stats').innerHTML = `
        <div class="stat-box"><div class="stat-label">Minimizer x*</div><div class="stat-value good">${bm.x.toFixed(9)}</div></div>
        <div class="stat-box"><div class="stat-label">Minimum f(x*)</div><div class="stat-value">${bm.fx.toFixed(8)}</div></div>
        <div class="stat-box"><div class="stat-label">GoldenSection</div><div class="stat-value">${gs.history.length} iters</div></div>
        <div class="stat-box"><div class="stat-label">BrentMinimize</div><div class="stat-value good">${bm.history.length} iters (${(gs.history.length / Math.max(bm.history.length, 1)).toFixed(1)}x faster)</div></div>`;

      const xs = Array.from({ length: 160 }, (_, i) => item.a + ((item.b - item.a) * i) / 159);
      renderPlot(content.querySelector('#opt1d-c1'), {
        xLabel: 'x',
        yLabel: 'f(x)',
        vLines: [{ x: bm.x, color: c.c3, label: `x*=${bm.x.toFixed(3)}` }],
        series: [
          { points: xs.map((x) => [x, item.f(x)]), color: c.c1, width: 2.2 },
          { points: [[bm.x, bm.fx]], color: c.c3, type: 'scatter', radius: 4.5 },
        ],
      });
      renderLegend(content.querySelector('#opt1d-l1'), [
        { label: 'Objective f(x)', color: c.c1 },
        { label: `Minimum (${bm.x.toFixed(5)}, ${bm.fx.toFixed(5)})`, color: c.c3 },
      ]);

      renderPlot(content.querySelector('#opt1d-c2'), {
        xLabel: 'Iteration k',
        yLabel: 'Bracket width b_k - a_k (log)',
        logY: true,
        yRange: [1e-13, 1e1],
        series: [
          { points: gs.history.map((h) => [h.iter, Math.max(h.width, 1e-14)]), color: c.c2, width: 2.0 },
          { points: bm.history.map((h) => [h.iter, Math.max(h.width, 1e-14)]), color: c.c1, width: 2.3, markers: true },
        ],
      });
      renderLegend(content.querySelector('#opt1d-l2'), [
        { label: `GoldenSection (${gs.history.length} it, linear rate 0.618)`, color: c.c2 },
        { label: `BrentMinimize (${bm.history.length} it, parabolic superlinear)`, color: c.c1 },
      ]);

      const pyCode = `import math
from numethods import GoldenSection, BrentMinimize

f = ${item.pyF}
gs = GoldenSection(f, ${item.a}, ${item.b}, tol=${tol.toExponential(0)})
bm = BrentMinimize(f, ${item.a}, ${item.b}, tol=${tol.toExponential(0)})

x_gs, f_gs = gs.solve()
x_bm, f_bm = bm.solve()
print(f"GoldenSection : x* = {x_gs:.10f}, f(x*) = {f_gs:.10f} ({len(gs.history)} iters)")
print(f"BrentMinimize : x* = {x_bm:.10f}, f(x*) = {f_bm:.10f} ({len(bm.history)} iters)")`;
      bindCodeBlock(stage, pyCode, onRunInPython);
    };

    fnSel.addEventListener('change', render);
    tolEl.addEventListener('input', render);
    render();
  }

  function redraw() {
    if (sub === 'rosen') drawRosen();
    else if (sub === 'lasso') drawLasso();
    else if (sub === 'global') drawGlobal();
    else draw1D();
  }

  subBtns.forEach((b) => {
    b.addEventListener('click', () => {
      subBtns.forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      sub = b.dataset.optSub;
      redraw();
    });
  });

  redraw();
  return { redraw };
}

/* =========================================================================
   LAB 11 - CONSTRAINED OPTIMIZATION: BOX, LP, QP, ALM & SQP (TUTORIAL 11)
   ========================================================================= */

function renderConstrainedLab(stage, onRunInPython) {
  let sub = 'box';

  stage.innerHTML = `
    <div class="lab-header">
      <div>
        <h3>11. Constrained Optimization: Box Bounds, LP/QP &amp; Nonlinear KKT Solvers</h3>
        <p class="lab-subtitle">Explore Bertsekas active-set <code>ProjectedNewton</code>, watch <code>SimplexLP</code> walk polytope vertices against <code>InteriorPointLP</code>'s central path, inspect Active-Set <code>QuadraticProgram</code>, and compare <code>PenaltyMethod</code>, <code>LogBarrier</code>, <code>AugmentedLagrangian</code>, and <code>SQP</code>.</p>
      </div>
      <div class="lab-source-links">
        <a class="source-pill" href="${GH_REPO}/numethods/constrained.py" target="_blank" rel="noopener noreferrer">constrained.py</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial11_constrained_optimization.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 11</a>
      </div>
    </div>
    <div class="lab-body">
      <div class="subtab-bar">
        <button class="subtab-btn active" data-con-sub="box" type="button">Part A: Box Constraints (PG vs. ProjectedNewton)</button>
        <button class="subtab-btn" data-con-sub="lpqp" type="button">Part B: LP (Simplex vs. IPM) &amp; Active-Set QP</button>
        <button class="subtab-btn" data-con-sub="nlp" type="button">Part C: Nonlinear Constraints (Penalty / Barrier / ALM / SQP)</button>
      </div>
      <div id="con-content"></div>
      ${codePanelHtml('constrained.py')}
    </div>`;

  const content = stage.querySelector('#con-content');
  const subBtns = stage.querySelectorAll('[data-con-sub]');
  renderMathIn(stage.querySelector('.lab-header'));

  function drawBox() {
    content.innerHTML = `
      <div class="lab-formula-bar">
        $$\\min_{l \\le x \\le u} \\; (1 - x)^2 + 100\\,(y - x^2)^2, \\qquad x \\in [-1.5, u_x], \\; y \\in [-0.5, u_y]$$
      </div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="box-ux">Upper bound u_x <span id="box-ux-val" class="ctrl-val">0.80</span></label>
          <input id="box-ux" type="range" min="0.20" max="1.20" step="0.05" value="0.80" />
        </div>
        <div class="ctrl-group">
          <label for="box-uy">Upper bound u_y <span id="box-uy-val" class="ctrl-val">0.80</span></label>
          <input id="box-uy" type="range" min="0.20" max="1.20" step="0.05" value="0.80" />
        </div>
      </div>
      <div id="box-stats" class="stat-row"></div>
      <div class="lab-split-equal">
        <div class="chart-box">
          <div class="chart-title">
            <span>Feasible Box &amp; Active-Set Trajectories</span>
            <span class="chart-sub">Shaded exterior is infeasible; dashed boundary = box</span>
          </div>
          <canvas id="box-c1" class="chart-canvas"></canvas>
          <div id="box-l1" class="chart-legend"></div>
        </div>
        <div class="chart-box">
          <div class="chart-title">
            <span>Projected-Gradient KKT Stationarity Decay</span>
            <span class="chart-sub">log_10 ||x_k - Pi(x_k - grad f)||_2 vs iteration</span>
          </div>
          <canvas id="box-c2" class="chart-canvas"></canvas>
          <div id="box-l2" class="chart-legend"></div>
        </div>
      </div>`;
    renderMathIn(content);

    const uxEl = content.querySelector('#box-ux');
    const uyEl = content.querySelector('#box-uy');

    const render = () => {
      const c = getThemeColors();
      const ux = parseFloat(uxEl.value);
      const uy = parseFloat(uyEl.value);
      content.querySelector('#box-ux-val').textContent = ux.toFixed(2);
      content.querySelector('#box-uy-val').textContent = uy.toFixed(2);

      const f = ([x, y]) => (1 - x) ** 2 + 100 * (y - x * x) ** 2;
      const g = ([x, y]) => [-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)];
      const h = ([x, y]) => [[2 - 400 * y + 1200 * x * x, -400 * x], [-400 * x, 200]];
      const bounds = [[-1.5, ux], [-0.5, uy]];
      const x0 = [Math.min(-0.6, ux - 0.1), Math.min(0.4, uy - 0.05)];

      const pg = M.projectedGradient(f, x0, bounds, g, 1e-7, 600);
      const pn = M.projectedNewton(f, x0, bounds, g, h, 1e-9, 100);
      const activeFaces = [];
      if (Math.abs(pn.x[0] - ux) < 1e-5) activeFaces.push(`x=${ux.toFixed(2)}`);
      if (Math.abs(pn.x[1] - uy) < 1e-5) activeFaces.push(`y=${uy.toFixed(2)}`);

      content.querySelector('#box-stats').innerHTML = `
        <div class="stat-box"><div class="stat-label">ProjectedGradient</div><div class="stat-value ${pg.converged ? '' : 'warn'}">${pg.history.length - 1} iters</div></div>
        <div class="stat-box"><div class="stat-label">ProjectedNewton (Bertsekas)</div><div class="stat-value good">${pn.history.length - 1} iters</div></div>
        <div class="stat-box"><div class="stat-label">Constrained Optimum x*</div><div class="stat-value">(${pn.x[0].toFixed(4)}, ${pn.x[1].toFixed(4)})</div></div>
        <div class="stat-box"><div class="stat-label">Active Bounds</div><div class="stat-value">${activeFaces.length ? activeFaces.join(', ') : 'Interior (unconstrained)'}</div></div>`;

      renderContourPlot(content.querySelector('#box-c1'), {
        fn: (x, y) => f([x, y]),
        xRange: [-1.6, 1.4],
        yRange: [-0.6, 1.5],
        levels: [0.05, 0.25, 1, 4, 15, 50, 150],
        boxBounds: bounds,
        start: x0,
        minimum: pn.x,
        xLabel: 'x',
        yLabel: 'y',
        paths: [
          { points: pg.path, color: c.c2, width: 1.9, dashed: true },
          { points: pn.path, color: c.c1, width: 2.3, markers: true },
        ],
      });
      renderLegend(content.querySelector('#box-l1'), [
        { label: `ProjectedGradient (${pg.history.length - 1} it)`, color: c.c2, dashed: true },
        { label: `ProjectedNewton (${pn.history.length - 1} it)`, color: c.c1 },
      ]);

      renderPlot(content.querySelector('#box-c2'), {
        xLabel: 'Iteration k (first 120 shown)',
        yLabel: '||x - Pi(x - grad)||_2 (log)',
        logY: true,
        yRange: [1e-11, 1e2],
        series: [
          { points: pg.history.slice(0, 121).map((r) => [r.iter, Math.max(r.pgNorm, 1e-12)]), color: c.c2, width: 1.9, dashed: true },
          { points: pn.history.slice(0, 121).map((r) => [r.iter, Math.max(r.pgNorm, 1e-12)]), color: c.c1, width: 2.3, markers: true },
        ],
      });
      renderLegend(content.querySelector('#box-l2'), [
        { label: 'ProjectedGradient (Armijo + BB)', color: c.c2, dashed: true },
        { label: 'ProjectedNewton (free-subspace Newton)', color: c.c1 },
      ]);

      const pyCode = `from numethods import ProjectedGradient, ProjectedNewton

rosen = lambda v: (1.0 - v[0])**2 + 100.0 * (v[1] - v[0]**2)**2
rgrad = lambda v: [-2.0 * (1.0 - v[0]) - 400.0 * v[0] * (v[1] - v[0]**2), 200.0 * (v[1] - v[0]**2)]
rhess = lambda v: [[2.0 - 400.0 * v[1] + 1200.0 * v[0]**2, -400.0 * v[0]], [-400.0 * v[0], 200.0]]
bounds = [(-1.5, ${ux.toFixed(2)}), (-0.5, ${uy.toFixed(2)})]
x0 = [${x0[0].toFixed(2)}, ${x0[1].toFixed(2)}]

pg = ProjectedGradient(rosen, x0, bounds, grad=rgrad, tol=1e-7)
pn = ProjectedNewton(rosen, x0, bounds, grad=rgrad, hess=rhess, tol=1e-9)
x_pg, f_pg = pg.solve()
x_pn, f_pn = pn.solve()
print(f"ProjectedGradient ({len(pg.history):3d} it): x* = {x_pg}, f = {f_pg:.6f}")
print(f"ProjectedNewton   ({len(pn.history):3d} it): x* = {x_pn}, f = {f_pn:.6f}")`;
      bindCodeBlock(stage, pyCode, onRunInPython);
    };

    uxEl.addEventListener('input', render);
    uyEl.addEventListener('input', render);
    render();
  }

  function drawLpQp() {
    content.innerHTML = `
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="lpqp-mode">Problem Class</label>
          <select id="lpqp-mode">
            <option value="lp">Linear Program: Two-Phase Simplex vs. Mehrotra Interior-Point</option>
            <option value="qp">Quadratic Program: Active-Set QP (Nocedal &amp; Wright Ex. 16.4)</option>
          </select>
        </div>
        <div class="ctrl-group">
          <label for="lpqp-p1" id="lpqp-p1-lbl">Objective weight c_1 <span id="lpqp-p1-val" class="ctrl-val">-3.0</span></label>
          <input id="lpqp-p1" type="range" min="-5.0" max="-0.5" step="0.5" value="-3.0" />
        </div>
        <div class="ctrl-group">
          <label for="lpqp-p2" id="lpqp-p2-lbl">Objective weight c_2 <span id="lpqp-p2-val" class="ctrl-val">-2.0</span></label>
          <input id="lpqp-p2" type="range" min="-5.0" max="-0.5" step="0.5" value="-2.0" />
        </div>
      </div>
      <div id="lpqp-formula" class="lab-formula-bar"></div>
      <div id="lpqp-stats" class="stat-row"></div>
      <div class="lab-split-equal">
        <div class="chart-box">
          <div class="chart-title">
            <span id="lpqp-c1-title">2D Feasible Polytope &amp; Solver Paths</span>
            <span class="chart-sub" id="lpqp-c1-sub">Shaded region = feasible set</span>
          </div>
          <canvas id="lpqp-c1" class="chart-canvas"></canvas>
          <div id="lpqp-l1" class="chart-legend"></div>
        </div>
        <div class="chart-box">
          <div class="chart-title">
            <span id="lpqp-c2-title">Complementarity Gap mu Decay</span>
            <span class="chart-sub" id="lpqp-c2-sub">Mehrotra predictor-corrector convergence</span>
          </div>
          <canvas id="lpqp-c2" class="chart-canvas"></canvas>
          <div id="lpqp-l2" class="chart-legend"></div>
        </div>
      </div>`;

    const modeSel = content.querySelector('#lpqp-mode');
    const p1 = content.querySelector('#lpqp-p1');
    const p2 = content.querySelector('#lpqp-p2');
    const p1Lbl = content.querySelector('#lpqp-p1-lbl');
    const p2Lbl = content.querySelector('#lpqp-p2-lbl');

    function configure() {
      if (modeSel.value === 'lp') {
        p1.min = '-5.0'; p1.max = '-0.5'; p1.step = '0.5'; p1.value = '-3.0';
        p2.min = '-5.0'; p2.max = '-0.5'; p2.step = '0.5'; p2.value = '-2.0';
        p1Lbl.innerHTML = 'Objective coeff c_1 <span id="lpqp-p1-val" class="ctrl-val">-3.0</span>';
        p2Lbl.innerHTML = 'Objective coeff c_2 <span id="lpqp-p2-val" class="ctrl-val">-2.0</span>';
      } else {
        p1.min = '0.0'; p1.max = '4.0'; p1.step = '0.2'; p1.value = '1.0';
        p2.min = '0.0'; p2.max = '3.5'; p2.step = '0.25'; p2.value = '2.5';
        p1Lbl.innerHTML = 'Target center x_1c <span id="lpqp-p1-val" class="ctrl-val">1.0</span>';
        p2Lbl.innerHTML = 'Target center x_2c <span id="lpqp-p2-val" class="ctrl-val">2.5</span>';
      }
    }

    const render = () => {
      const c = getThemeColors();
      const v1 = parseFloat(p1.value);
      const v2 = parseFloat(p2.value);
      content.querySelector('#lpqp-p1-val').textContent = v1.toFixed(2);
      content.querySelector('#lpqp-p2-val').textContent = v2.toFixed(2);

      if (modeSel.value === 'lp') {
        const Aub = [[1, 1], [2, 1], [1, -4]];
        const bub = [4, 5, -2];
        const poly = [[0, 0.5], [2, 1], [1, 3], [0, 4]];
        const cVec = [v1, v2];
        const simp = M.simplexLP2D(cVec, Aub, bub);
        const ip = M.interiorPointLP(cVec, Aub, bub, 1e-10, 60);

        const fEl = content.querySelector('#lpqp-formula');
        fEl.innerHTML = `$$\\min_{x \\ge 0}\\; (${v1.toFixed(1)})x_1 + (${v2.toFixed(1)})x_2 \\quad \\text{s.t.}\\quad x_1 + x_2 \\le 4,\\; 2x_1 + x_2 \\le 5,\\; x_1 - 4x_2 \\le -2$$`;
        renderMathIn(fEl);

        content.querySelector('#lpqp-stats').innerHTML = `
          <div class="stat-box"><div class="stat-label">SimplexLP Optimum</div><div class="stat-value good">(${simp.x[0].toFixed(3)}, ${simp.x[1].toFixed(3)})</div></div>
          <div class="stat-box"><div class="stat-label">Optimal c^T x*</div><div class="stat-value good">${simp.obj.toFixed(4)}</div></div>
          <div class="stat-box"><div class="stat-label">Simplex Pivots</div><div class="stat-value">${simp.history.length} pivots</div></div>
          <div class="stat-box"><div class="stat-label">InteriorPointLP (Mehrotra)</div><div class="stat-value good">${ip.history.length} iters (mu=${fmtExp(ip.history[ip.history.length - 1].mu)})</div></div>`;

        content.querySelector('#lpqp-c1-title').textContent = 'Feasible Polytope: Vertex Walk vs. Central Path';
        content.querySelector('#lpqp-c1-sub').textContent = 'Simplex rides boundary edges; IPM cuts through interior';
        renderContourPlot(content.querySelector('#lpqp-c1'), {
          fn: (x, y) => Math.max(0.1, 25 + v1 * x + v2 * y),
          xRange: [-0.4, 3.2],
          yRange: [-0.3, 4.5],
          levels: [4, 8, 12, 16, 20, 24],
          polygon: poly,
          minimum: simp.x,
          xLabel: 'x_1',
          yLabel: 'x_2',
          paths: [
            { points: simp.path, color: c.c2, width: 2.4, markers: true },
            { points: ip.path, color: c.c1, width: 2.3, markers: true },
          ],
        });
        renderLegend(content.querySelector('#lpqp-l1'), [
          { label: `SimplexLP vertex path (${simp.history.length} pivots)`, color: c.c2 },
          { label: `InteriorPointLP central path (${ip.history.length} it)`, color: c.c1 },
        ]);

        content.querySelector('#lpqp-c2-title').textContent = 'Mehrotra Interior-Point Complementarity Gap mu';
        content.querySelector('#lpqp-c2-sub').textContent = 'Quadratic/superlinear collapse of duality gap x^T s / n';
        renderPlot(content.querySelector('#lpqp-c2'), {
          xLabel: 'Iteration k',
          yLabel: 'Residual / Gap (log)',
          logY: true,
          yRange: [1e-13, 1e1],
          series: [
            { points: ip.history.map((r) => [r.iter, Math.max(r.mu, 1e-14)]), color: c.c1, width: 2.3, markers: true },
            { points: ip.history.map((r) => [r.iter, Math.max(r.pRes, 1e-14)]), color: c.c3, width: 1.8, dashed: true },
            { points: ip.history.map((r) => [r.iter, Math.max(r.dRes, 1e-14)]), color: c.c2, width: 1.8, dashed: true },
          ],
        });
        renderLegend(content.querySelector('#lpqp-l2'), [
          { label: 'Complementarity gap mu', color: c.c1 },
          { label: 'Primal residual', color: c.c3, dashed: true },
          { label: 'Dual residual', color: c.c2, dashed: true },
        ]);

        const pyCode = `from numethods import SimplexLP, InteriorPointLP

c = [${v1.toFixed(1)}, ${v2.toFixed(1)}]
A_ub = [[1.0, 1.0], [2.0, 1.0], [1.0, -4.0]]
b_ub = [4.0, 5.0, -2.0]

simp = SimplexLP(c, A_ub=A_ub, b_ub=b_ub)
ip   = InteriorPointLP(c, A_ub=A_ub, b_ub=b_ub)
xs, fs = simp.solve()
xi, fi = ip.solve()
print(f"SimplexLP       ({len(simp.history):2d} pivots): x* = {xs}, f = {fs:.8f}")
print(f"InteriorPointLP ({len(ip.history):2d} iters) : x* = {xi}, f = {fi:.8f}")`;
        bindCodeBlock(stage, pyCode, onRunInPython);
      } else {
        // Nocedal & Wright Example 16.4 pentagon with movable target (v1, v2)
        const Q = [[2, 0], [0, 2]];
        const cVec = [-2 * v1, -2 * v2];
        const Aub = [[-1, 2], [1, 2], [1, -2], [-1, 0], [0, -1]];
        const bub = [2, 6, 2, 0, 0];
        const poly = [[0, 0], [2, 0], [4, 1], [2, 2], [0, 1]];
        const qp = M.activeSetQP(Q, cVec, Aub, bub, [2, 0]);
        const cShift = v1 * v1 + v2 * v2;

        const fEl = content.querySelector('#lpqp-formula');
        fEl.innerHTML = `$$\\min\\; (x_1 - ${v1.toFixed(2)})^2 + (x_2 - ${v2.toFixed(2)})^2 \\quad \\text{s.t.}\\quad -x_1 + 2x_2 \\le 2,\\; x_1 + 2x_2 \\le 6,\\; x_1 - 2x_2 \\le 2,\\; x \\ge 0$$`;
        renderMathIn(fEl);

        const activeStr = qp.muUb
          .map((m, idx) => (m > 1e-6 ? `c${idx}: ${m.toFixed(2)}` : null))
          .filter(Boolean)
          .join(', ') || 'None (interior)';

        content.querySelector('#lpqp-stats').innerHTML = `
          <div class="stat-box"><div class="stat-label">Active-Set QP Optimum</div><div class="stat-value good">(${qp.x[0].toFixed(4)}, ${qp.x[1].toFixed(4)})</div></div>
          <div class="stat-box"><div class="stat-label">Distance^2 f(x*)</div><div class="stat-value">${(qp.obj + cShift).toFixed(4)}</div></div>
          <div class="stat-box"><div class="stat-label">Active-Set Steps</div><div class="stat-value">${qp.history.length} iters</div></div>
          <div class="stat-box"><div class="stat-label">Positive Duals mu</div><div class="stat-value">${activeStr}</div></div>`;

        content.querySelector('#lpqp-c1-title').textContent = 'NW Example 16.4 Pentagon & Active-Set Path';
        content.querySelector('#lpqp-c1-sub').textContent = 'Quadratic level sets projected onto feasible pentagon';
        renderContourPlot(content.querySelector('#lpqp-c1'), {
          fn: (x, y) => (x - v1) ** 2 + (y - v2) ** 2,
          xRange: [-0.4, 4.4],
          yRange: [-0.4, 3.8],
          levels: [0.1, 0.4, 1.0, 2.2, 4.0, 7.0, 11.0],
          polygon: poly,
          start: [2, 0],
          minimum: qp.x,
          scatterPoints: [{ points: [[v1, v2]], color: c.c2, radius: 4.5 }],
          xLabel: 'x_1',
          yLabel: 'x_2',
          paths: [{ points: qp.path, color: c.c1, width: 2.5, markers: true }],
        });
        renderLegend(content.querySelector('#lpqp-l1'), [
          { label: `Active-Set QP path (${qp.history.length} steps)`, color: c.c1 },
          { label: `Unconstrained target (${v1.toFixed(1)}, ${v2.toFixed(2)})`, color: c.c2 },
        ]);

        content.querySelector('#lpqp-c2-title').textContent = 'Active-Set QP Objective Descent';
        content.querySelector('#lpqp-c2-sub').textContent = 'Monotone reduction as working set W_k updates';
        renderPlot(content.querySelector('#lpqp-c2'), {
          xLabel: 'Iteration k',
          yLabel: '(x_1 - c_1)^2 + (x_2 - c_2)^2',
          series: [
            { points: qp.history.map((r) => [r.iter, r.obj + cShift]), color: c.c1, width: 2.3, markers: true },
          ],
        });
        renderLegend(content.querySelector('#lpqp-l2'), [
          { label: 'Active-Set QP objective value', color: c.c1 },
        ]);

        const pyCode = `from numethods import QuadraticProgram

Q = [[2.0, 0.0], [0.0, 2.0]]
c = [${(-2 * v1).toFixed(2)}, ${(-2 * v2).toFixed(2)}]
A_ub = [[-1.0, 2.0], [1.0, 2.0], [1.0, -2.0], [-1.0, 0.0], [0.0, -1.0]]
b_ub = [2.0, 6.0, 2.0, 0.0, 0.0]

qp = QuadraticProgram(Q, c, A_ub=A_ub, b_ub=b_ub)
x_opt, f_opt = qp.solve()
print(f"x* = {x_opt}")
print(f"Multipliers mu_ub = {[round(m, 5) for m in qp.multipliers_ub.data]}")
qp.trace()`;
        bindCodeBlock(stage, pyCode, onRunInPython);
      }
    };

    modeSel.addEventListener('change', () => { configure(); render(); });
    p1.addEventListener('input', render);
    p2.addEventListener('input', render);
    configure();
    render();
  }

  function drawNlp() {
    content.innerHTML = `
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="nlp-prob">Nonlinear Constrained Benchmark</label>
          <select id="nlp-prob">
            <option value="disk">Disk-Constrained Rosenbrock (Inequality: x^2 + y^2 <= R^2)</option>
            <option value="circle">Circle Equality Benchmark (min (x-2)^2+(y-2)^2 s.t. x^2+y^2 = R^2)</option>
          </select>
        </div>
        <div class="ctrl-group">
          <label for="nlp-r">Radius R <span id="nlp-r-val" class="ctrl-val">1.00</span></label>
          <input id="nlp-r" type="range" min="0.70" max="1.35" step="0.05" value="1.00" />
        </div>
      </div>
      <div id="nlp-formula" class="lab-formula-bar"></div>
      <div id="nlp-stats" class="stat-row"></div>
      <div class="lab-split-equal">
        <div class="chart-box">
          <div class="chart-title">
            <span id="nlp-c1-title">Constraint Geometry &amp; Solver Paths</span>
            <span class="chart-sub" id="nlp-c1-sub">Exterior Penalty vs. Interior Log-Barrier vs. ALM vs. SQP</span>
          </div>
          <canvas id="nlp-c1" class="chart-canvas"></canvas>
          <div id="nlp-l1" class="chart-legend"></div>
        </div>
        <div class="chart-box">
          <div class="chart-title">
            <span>KKT Stationarity &amp; Feasibility Decay</span>
            <span class="chart-sub">log_10 ||grad L||_2 / violation vs iteration</span>
          </div>
          <canvas id="nlp-c2" class="chart-canvas"></canvas>
          <div id="nlp-l2" class="chart-legend"></div>
        </div>
      </div>`;

    const probSel = content.querySelector('#nlp-prob');
    const rEl = content.querySelector('#nlp-r');

    const render = () => {
      const c = getThemeColors();
      const R = parseFloat(rEl.value);
      content.querySelector('#nlp-r-val').textContent = R.toFixed(2);
      const R2 = R * R;

      if (probSel.value === 'disk') {
        const f = ([x, y]) => (1 - x) ** 2 + 100 * (y - x * x) ** 2;
        const g = ([x, y]) => [-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)];
        const cDisk = [(v) => R2 - v[0] * v[0] - v[1] * v[1]];

        const pen = M.penaltyMethodNLP(f, [0, 0], g, [], cDisk, 1, 10, 1e-5, 8);
        const bar = M.logBarrierNLP(f, [0, 0], g, cDisk, 1, 0.2, 1e-7, 14);
        const alm = M.augmentedLagrangianNLP(f, [0, 0], g, [], cDisk, 1, 5, 1e-8, 25);
        const sqp = M.sqpNLP(f, [0.45 * R, 0.45 * R], g, [], cDisk, 1e-8, 40);

        const fEl = content.querySelector('#nlp-formula');
        fEl.innerHTML = `$$\\min\\; (1-x)^2 + 100(y-x^2)^2 \\qquad \\text{s.t.}\\quad c(x,y) = ${R2.toFixed(2)} - x^2 - y^2 \\ge 0$$`;
        renderMathIn(fEl);

        content.querySelector('#nlp-stats').innerHTML = `
          <div class="stat-box"><div class="stat-label">SQP Optimum x*</div><div class="stat-value good">(${sqp.x[0].toFixed(5)}, ${sqp.x[1].toFixed(5)})</div></div>
          <div class="stat-box"><div class="stat-label">Active Multiplier lambda*</div><div class="stat-value good">${(sqp.lamIn[0] || 0).toFixed(5)}</div></div>
          <div class="stat-box"><div class="stat-label">ALM Outer Steps</div><div class="stat-value">${alm.history.length} outer</div></div>
          <div class="stat-box"><div class="stat-label">SQP Steps</div><div class="stat-value good">${sqp.history.length} steps</div></div>`;

        renderContourPlot(content.querySelector('#nlp-c1'), {
          fn: (x, y) => f([x, y]),
          xRange: [-0.4, 1.5],
          yRange: [-0.4, 1.5],
          levels: [0.05, 0.2, 0.8, 3, 12, 40, 120],
          circleBound: { cx: 0, cy: 0, r: R, mode: 'disk' },
          start: [0, 0],
          minimum: sqp.x,
          xLabel: 'x',
          yLabel: 'y',
          paths: [
            { points: pen.path, color: c.c2, width: 1.9, dashed: true, markers: true },
            { points: bar.path, color: c.c4, width: 2.1, markers: true },
            { points: alm.path, color: c.c3, width: 2.0, dashed: true },
            { points: sqp.path, color: c.c1, width: 2.4, markers: true },
          ],
        });
        renderLegend(content.querySelector('#nlp-l1'), [
          { label: `SQP (${sqp.history.length} it)`, color: c.c1 },
          { label: `LogBarrier central path (${bar.history.length} outer)`, color: c.c4 },
          { label: `AugmentedLagrangian (${alm.history.length} outer)`, color: c.c3, dashed: true },
          { label: `PenaltyMethod (${pen.history.length} outer)`, color: c.c2, dashed: true },
        ]);

        renderPlot(content.querySelector('#nlp-c2'), {
          xLabel: 'Outer / SQP Iteration k',
          yLabel: 'KKT / Barrier Metric (log)',
          logY: true,
          yRange: [1e-10, 1e2],
          series: [
            { points: sqp.history.map((r) => [r.iter, Math.max(r.kktRes, 1e-11)]), color: c.c1, width: 2.4, markers: true },
            { points: alm.history.map((r) => [r.iter, Math.max(r.kktRes, 1e-11)]), color: c.c3, width: 2.1, markers: true },
            { points: bar.history.map((r) => [r.iter, Math.max(r.gap, 1e-11)]), color: c.c4, width: 1.9, dashed: true },
            { points: pen.history.map((r) => [r.iter, Math.max(r.violation, 1e-11)]), color: c.c2, width: 1.9, dashed: true },
          ],
        });
        renderLegend(content.querySelector('#nlp-l2'), [
          { label: 'SQP ||grad L||_2', color: c.c1 },
          { label: 'ALM ||grad L||_2', color: c.c3 },
          { label: 'LogBarrier gap mu', color: c.c4, dashed: true },
          { label: 'Penalty violation', color: c.c2, dashed: true },
        ]);

        const pyCode = `from numethods import PenaltyMethod, LogBarrier, AugmentedLagrangian, SQP

rosen = lambda v: (1.0 - v[0])**2 + 100.0 * (v[1] - v[0]**2)**2
rgrad = lambda v: [-2.0 * (1.0 - v[0]) - 400.0 * v[0] * (v[1] - v[0]**2), 200.0 * (v[1] - v[0]**2)]
c_disk = [lambda v: ${R2.toFixed(4)} - v[0]**2 - v[1]**2]

for name, s in [
    ("PenaltyMethod",       PenaltyMethod(rosen, [0.0, 0.0], ineq_constraints=c_disk, grad=rgrad, tol=1e-5)),
    ("LogBarrier",          LogBarrier(rosen, [0.0, 0.0], ineq_constraints=c_disk, grad=rgrad, tol=1e-7)),
    ("AugmentedLagrangian", AugmentedLagrangian(rosen, [0.0, 0.0], ineq_constraints=c_disk, grad=rgrad, tol=1e-8)),
    ("SQP",                 SQP(rosen, [${(0.45 * R).toFixed(2)}, ${(0.45 * R).toFixed(2)}], ineq_constraints=c_disk, grad=rgrad, tol=1e-8)),
]:
    xv, fv = s.solve()
    print(f"{name:<20}: x* = [{xv[0]:.6f}, {xv[1]:.6f}], f = {fv:.6f} ({len(s.history)} steps)")`;
        bindCodeBlock(stage, pyCode, onRunInPython);
      } else {
        const f = ([x, y]) => (x - 2) ** 2 + (y - 2) ** 2;
        const g = ([x, y]) => [2 * (x - 2), 2 * (y - 2)];
        const ceq = [(v) => v[0] * v[0] + v[1] * v[1] - R2];
        const exactX = [R / Math.SQRT2, R / Math.SQRT2];
        const exactLam = 1 - 2 / exactX[0];

        const pen = M.penaltyMethodNLP(f, [2.0, 0.8], g, ceq, [], 1, 10, 1e-5, 8);
        const alm = M.augmentedLagrangianNLP(f, [2.0, 0.8], g, ceq, [], 1, 5, 1e-8, 25);
        const sqp = M.sqpNLP(f, [2.0, 0.8], g, ceq, [], 1e-9, 30);

        const fEl = content.querySelector('#nlp-formula');
        fEl.innerHTML = `$$\\min\\; (x - 2)^2 + (y - 2)^2 \\qquad \\text{s.t.}\\quad x^2 + y^2 = ${R2.toFixed(2)}, \\qquad x^* = \\left(\\tfrac{R}{\\sqrt{2}}, \\tfrac{R}{\\sqrt{2}}\\right)$$`;
        renderMathIn(fEl);

        content.querySelector('#nlp-stats').innerHTML = `
          <div class="stat-box"><div class="stat-label">Exact x*</div><div class="stat-value">(${exactX[0].toFixed(5)}, ${exactX[1].toFixed(5)})</div></div>
          <div class="stat-box"><div class="stat-label">Exact Multiplier lambda*</div><div class="stat-value">${exactLam.toFixed(5)}</div></div>
          <div class="stat-box"><div class="stat-label">SQP Recovered lambda</div><div class="stat-value good">${(sqp.lamEq[0] || 0).toFixed(5)} (${sqp.history.length} it)</div></div>
          <div class="stat-box"><div class="stat-label">ALM Recovered lambda</div><div class="stat-value good">${(alm.lamEq[0] || 0).toFixed(5)} (${alm.history.length} outer)</div></div>`;

        renderContourPlot(content.querySelector('#nlp-c1'), {
          fn: (x, y) => f([x, y]),
          xRange: [-1.5, 2.6],
          yRange: [-1.5, 2.6],
          levels: [0.2, 0.8, 2, 4, 7, 11, 16],
          circleBound: { cx: 0, cy: 0, r: R, mode: 'circle' },
          start: [2.0, 0.8],
          minimum: exactX,
          xLabel: 'x',
          yLabel: 'y',
          paths: [
            { points: pen.path, color: c.c2, width: 1.9, dashed: true, markers: true },
            { points: alm.path, color: c.c3, width: 2.1, markers: true },
            { points: sqp.path, color: c.c1, width: 2.4, markers: true },
          ],
        });
        renderLegend(content.querySelector('#nlp-l1'), [
          { label: `SQP (${sqp.history.length} it)`, color: c.c1 },
          { label: `AugmentedLagrangian (${alm.history.length} outer)`, color: c.c3 },
          { label: `PenaltyMethod (${pen.history.length} outer)`, color: c.c2, dashed: true },
        ]);

        renderPlot(content.querySelector('#nlp-c2'), {
          xLabel: 'Iteration k',
          yLabel: 'Violation / KKT Residual (log)',
          logY: true,
          yRange: [1e-11, 1e1],
          series: [
            { points: sqp.history.map((r) => [r.iter, Math.max(r.kktRes, 1e-12)]), color: c.c1, width: 2.4, markers: true },
            { points: alm.history.map((r) => [r.iter, Math.max(r.kktRes, 1e-12)]), color: c.c3, width: 2.1, markers: true },
            { points: pen.history.map((r) => [r.iter, Math.max(r.violation, 1e-12)]), color: c.c2, width: 1.9, dashed: true },
          ],
        });
        renderLegend(content.querySelector('#nlp-l2'), [
          { label: 'SQP ||grad L||_2 (superlinear)', color: c.c1 },
          { label: 'ALM ||grad L||_2 (moderate mu)', color: c.c3 },
          { label: 'Penalty |c(x)| (mu -> inf)', color: c.c2, dashed: true },
        ]);

        const pyCode = `import math
from numethods import PenaltyMethod, AugmentedLagrangian, SQP

f  = lambda v: (v[0] - 2.0)**2 + (v[1] - 2.0)**2
g  = lambda v: [2.0 * (v[0] - 2.0), 2.0 * (v[1] - 2.0)]
eq = [lambda v: v[0]**2 + v[1]**2 - ${R2.toFixed(4)}]

pm  = PenaltyMethod(f, [2.0, 0.8], eq_constraints=eq, tol=1e-5)
alm = AugmentedLagrangian(f, [2.0, 0.8], eq_constraints=eq, grad=g, tol=1e-8)
sqp = SQP(f, [2.0, 0.8], eq_constraints=eq, grad=g, tol=1e-9)

for name, s in [("Penalty", pm), ("ALM", alm), ("SQP", sqp)]:
    xv, fv = s.solve()
    print(f"{name:<8}: x* = [{xv[0]:.6f}, {xv[1]:.6f}], f = {fv:.6f} ({len(s.history)} steps)")
print(f"SQP lambda* = {sqp.multipliers_eq[0]:.6f}, ALM lambda* = {alm.multipliers_eq[0]:.6f}")`;
        bindCodeBlock(stage, pyCode, onRunInPython);
      }
    };

    probSel.addEventListener('change', render);
    rEl.addEventListener('input', render);
    render();
  }

  function redraw() {
    if (sub === 'box') drawBox();
    else if (sub === 'lpqp') drawLpQp();
    else drawNlp();
  }

  subBtns.forEach((b) => {
    b.addEventListener('click', () => {
      subBtns.forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      sub = b.dataset.conSub;
      redraw();
    });
  });

  redraw();
  return { redraw };
}

/* =========================================================================
   LAB DISPATCHER
   ========================================================================= */

const LAB_RENDERERS = {
  linear: renderLinearLab,
  qr: renderQRLab,
  roots: renderRootsLab,
  interp: renderInterpLab,
  eigen: renderEigenLab,
  ode: renderOdeLab,
  calc: renderCalcLab,
  fitting: renderFittingLab,
  bvp: renderBvpLab,
  opt: renderOptLab,
  constrained: renderConstrainedLab,
};

export function initLabs(onRunInPython) {
  const stage = document.getElementById('lab-stage');
  const tabs = document.querySelectorAll('#lab-nav .lab-tab');
  let activeKey = 'linear';
  let activeHandle = null;

  function selectLab(key) {
    if (!LAB_RENDERERS[key]) return;
    activeKey = key;
    tabs.forEach((t) => {
      const match = t.dataset.lab === key;
      t.classList.toggle('active', match);
      t.setAttribute('aria-selected', String(match));
    });
    activeHandle = LAB_RENDERERS[key](stage, onRunInPython);
  }

  tabs.forEach((btn) => {
    btn.addEventListener('click', () => selectLab(btn.dataset.lab));
  });

  window.addEventListener('resize', () => activeHandle?.redraw?.());
  selectLab('linear');

  return {
    selectLab,
    redraw: () => activeHandle?.redraw?.(),
  };
}

