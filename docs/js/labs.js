/**
 * 8 Interactive Numerical Laboratories + Hero Live Preview for numethods.
 * Every lab mirrors real problems from examples/demo.py and Tutorials 1–9,
 * generates live equivalent Python code, and integrates with the Pyodide runner.
 */

import * as M from './math-engine.js';
import { getThemeColors, renderLegend, renderPlot } from './charts.js';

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
    .replace(/\\Rightarrow/g, '⇒')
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
        <span>Equivalent <code>numethods</code> Python — ${filename}</span>
        <div class="code-actions">
          <button id="lab-copy-code" class="copy-btn" type="button">Copy</button>
          <button id="lab-run-py" class="run-in-py-btn" type="button">▶ Run in Live Python</button>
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
   LAB 1 — LINEAR SYSTEMS & ITERATIVE RELAXATION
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
        <h3>01. Linear Systems: Direct Factorizations &amp; Stationary Relaxation</h3>
        <p class="lab-subtitle">Solve \\(Ax = b\\) via <code>LUDecomposition</code> (\\(PA = LU\\)), <code>Cholesky</code> (\\(A = LL^T\\) for SPD matrices), and compare iterative residual decay across <code>Jacobi</code>, <code>GaussSeidel</code>, and <code>SOR</code>.</p>
      </div>
      <div class="lab-source-links">
        <a class="source-pill" href="${GH_REPO}/numethods/solvers.py" target="_blank" rel="noopener noreferrer">solvers.py ↗</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial2_linear_systems.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 2 ↗</a>
      </div>
    </div>
    <div class="lab-body">
      <div class="lab-formula-bar">
        $$PA = LU, \\qquad A = LL^T \\text{ (SPD)}, \\qquad x_i^{(k+1)} = (1-\\omega)x_i^{(k)} + \\frac{\\omega}{a_{ii}}\\left(b_i - \\sum_{j \\lt i}a_{ij}x_j^{(k+1)} - \\sum_{j \\gt i}a_{ij}x_j^{(k)}\\right)$$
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

    stage.querySelector('#lin-stats').innerHTML = `
      <div class="stat-box"><div class="stat-label">Solution x (LU)</div><div class="stat-value">[${xSol.map((v) => fmt(v, 4)).join(', ')}]</div></div>
      <div class="stat-box"><div class="stat-label">det(A)</div><div class="stat-value">${fmt(lu.det, 5)}</div></div>
      <div class="stat-box"><div class="stat-label">κ₂(A) = σ_max/σ_min</div><div class="stat-value ${cond2 > 100 ? 'warn' : ''}">${fmt(cond2, 3)}</div></div>
      <div class="stat-box"><div class="stat-label">||Ax − b||₂</div><div class="stat-value good">${fmtExp(res)}</div></div>
      <div class="stat-box"><div class="stat-label">Iterations (J / GS / SOR)</div><div class="stat-value">${jac.converged ? jac.history.length : '—'} / ${gs.converged ? gs.history.length : '—'} / ${sor.converged ? sor.history.length : '—'}</div></div>`;

    stage.querySelector('#lin-factors').innerHTML = `
      <div><div class="stat-label">L (unit lower)</div><div class="matrix-display">${fmtMatrix(lu.L)}</div></div>
      <div><div class="stat-label">U (upper)</div><div class="matrix-display">${fmtMatrix(lu.U)}</div></div>`;

    stage.querySelector('#lin-chol').innerHTML = chol.ok
      ? `<div class="matrix-display">${fmtMatrix(chol.L)}</div>`
      : `<span class="mono" style="font-size:12.5px; color: var(--terracotta);">Raises ${chol.reason} (Cholesky requires symmetric positive definite A).</span>`;

    const series = [
      { points: jac.history.map((r, k) => [k + 1, Math.max(r, 1e-15)]), color: c.c2, width: 2 },
      { points: gs.history.map((r, k) => [k + 1, Math.max(r, 1e-15)]), color: c.c4, width: 2 },
      { points: sor.history.map((r, k) => [k + 1, Math.max(r, 1e-15)]), color: c.c1, width: 2.3 },
    ];
    renderPlot(stage.querySelector('#lin-chart'), {
      xLabel: 'Iteration k',
      yLabel: '||Ax - b||₂',
      logY: true,
      yRange: [1e-14, 1e3],
      series,
    });
    renderLegend(stage.querySelector('#lin-legend'), [
      { label: `Jacobi (${jac.converged ? jac.history.length + ' it' : jac.reason})`, color: c.c2 },
      { label: `GaussSeidel (${gs.converged ? gs.history.length + ' it' : gs.reason})`, color: c.c4 },
      { label: `SOR ω=${omega.toFixed(2)} (${sor.converged ? sor.history.length + ' it' : sor.reason})`, color: c.c1 },
    ]);

    const fmtRows = curA.map((r) => `    [${r.map((v) => Number(v.toFixed(5))).join(', ')}]`).join(',\n');
    const pyCode = `from numethods import Matrix, Vector, LUDecomposition, Cholesky, Jacobi, GaussSeidel, SOR

A = Matrix([
${fmtRows}
])
b = Vector([${curB.map((v) => Number(v.toFixed(5))).join(', ')}])

lu = LUDecomposition(A)
print("LU solution:  ", lu.solve(b))
print(f"det(A) = {lu.det():.6g},  cond_2(A) = {A.condition_number('2'):.6g}")

for name, solver in [
    ("Jacobi",       Jacobi(A, b, tol=1e-12, max_iter=500)),
    ("Gauss-Seidel", GaussSeidel(A, b, tol=1e-12, max_iter=500)),
    ("SOR (w=${omega.toFixed(2)})", SOR(A, b, omega=${omega.toFixed(2)}, tol=1e-12, max_iter=500)),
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
   LAB 2 — QR & LOSS OF ORTHOGONALITY (LÄUCHLI MATRIX — TUTORIAL 3)
   ========================================================================= */

function renderQRLab(stage, onRunInPython) {
  stage.innerHTML = `
    <div class="lab-header">
      <div>
        <h3>02. Orthogonalization &amp; QR: CGS vs. MGS vs. Householder</h3>
        <p class="lab-subtitle">Reproduces the classic Läuchli matrix experiment from Tutorial 3: observe how Classical Gram–Schmidt loses orthogonality catastrophically at \\(\\varepsilon \\approx \\sqrt{\\varepsilon_{\\text{mach}}}\\) while Householder reflectors preserve orthogonality to machine precision.</p>
      </div>
      <div class="lab-source-links">
        <a class="source-pill" href="${GH_REPO}/numethods/orthogonal.py" target="_blank" rel="noopener noreferrer">orthogonal.py ↗</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial3_orthogonalization.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 3 ↗</a>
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
   LAB 3 — ROOT-FINDING ARENA & LIVE TRACE (TUTORIAL 4)
   ========================================================================= */

function renderRootsLab(stage, onRunInPython) {
  const problems = {
    x10: {
      name: 'x¹⁰ − 1  (Tutorial 4: Flat Left Side — Illinois vs Plain Regula Falsi)',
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
      name: '(x − 1)³  (Multiplicity 3 — Linear Newton Degradation)',
      f: (x) => Math.pow(x - 1, 3),
      df: (x) => 3 * Math.pow(x - 1, 2),
      a: 0, b: 2.2, x0: 2.0, root: 1.0,
      pyF: 'lambda x: (x - 1)**3',
      pyDf: 'lambda x: 3 * (x - 1)**2',
      latex: 'f(x) = (x - 1)^3, \\quad \\text{multiplicity } m = 3 \\;\\Rightarrow\\; \\text{Newton drops to linear rate } \\frac{2}{3}',
    },
  };

  stage.innerHTML = `
    <div class="lab-header">
      <div>
        <h3>03. Root-Finding Arena: Bracketing, Superlinear &amp; Quadratic Solvers</h3>
        <p class="lab-subtitle">Compare <code>Bisection</code>, plain vs. Illinois <code>RegulaFalsi</code>, <code>Brent</code>, <code>Secant</code>, and <code>NewtonRoot</code> side by side with full iteration trace tables.</p>
      </div>
      <div class="lab-source-links">
        <a class="source-pill" href="${GH_REPO}/numethods/roots.py" target="_blank" rel="noopener noreferrer">roots.py ↗</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial4_root_finding.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 4 ↗</a>
      </div>
    </div>
    <div class="lab-body">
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
      </div>

      ${codePanelHtml('roots.py')}
    </div>`;

  const probSel = stage.querySelector('#root-prob');
  const tolEl = stage.querySelector('#root-tol');
  const tolVal = stage.querySelector('#root-tol-val');
  const traceSel = stage.querySelector('#root-trace-sel');

  function update() {
    const c = getThemeColors();
    const p = problems[probSel.value];
    const tol = Math.pow(10, -parseInt(tolEl.value, 10));
    tolVal.textContent = tol.toExponential(0);

    const formEl = stage.querySelector('#root-formula');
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

    stage.querySelector('#root-stats').innerHTML = [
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
    renderPlot(stage.querySelector('#root-err-chart'), {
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
    renderLegend(stage.querySelector('#root-legend'), [
      { label: 'Bisection', color: c.c6 },
      { label: 'RegulaFalsi (plain)', color: c.c2, dashed: true },
      { label: 'RegulaFalsi (Illinois)', color: c.c4 },
      { label: 'Brent', color: c.c1 },
      { label: 'NewtonRoot', color: c.c3 },
    ]);

    const chosen = res[traceSel.value];
    stage.querySelector('#root-trace-title').textContent = `Trace — ${traceSel.options[traceSel.selectedIndex].text} (root ≈ ${chosen.root.toFixed(10)})`;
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
    stage.querySelector('#root-trace-table').innerHTML = `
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
  }

  probSel.addEventListener('change', update);
  tolEl.addEventListener('input', update);
  traceSel.addEventListener('change', update);
  update();
  return { redraw: update };
}

/* =========================================================================
   LAB 4 — INTERPOLATION: RUNGE, CHEBYSHEV & CUBIC SPLINES (TUTORIAL 5)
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
        <a class="source-pill" href="${GH_REPO}/numethods/interpolation.py" target="_blank" rel="noopener noreferrer">interpolation.py ↗</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial5_interpolation.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 5 ↗</a>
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
   LAB 5 — EIGENVALUES, FRANCIS QR & ONE-SIDED JACOBI SVD (TUTORIAL 6)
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
    svd_ill: {
      name: 'Ill-Conditioned 3×2 (One-Sided Jacobi SVD vs AᵀA)',
      A: [[1, 1], [1e-8, 0], [0, 1e-8]],
      shiftRange: [-1, 2], defaultShift: 0.0,
      rectangular: true,
    },
  };

  stage.innerHTML = `
    <div class="lab-header">
      <div>
        <h3>05. Eigenvalues, Francis Double-Shift QR &amp; One-Sided Jacobi SVD</h3>
        <p class="lab-subtitle">Sweep the shift \\(\\mu\\) in <code>InversePowerIteration</code>, compare linear <code>PowerIteration</code> against cubic <code>RayleighQuotientIteration</code>, compute complex spectra via Francis <code>QREigenvalues</code>, and inspect one-sided Jacobi <code>SVD</code>.</p>
      </div>
      <div class="lab-source-links">
        <a class="source-pill" href="${GH_REPO}/numethods/eigen.py" target="_blank" rel="noopener noreferrer">eigen.py ↗</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial6_eigenvalues_svd.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 6 ↗</a>
      </div>
    </div>
    <div class="lab-body">
      <div class="lab-formula-bar">
        $$(A - \\mu I)y = x, \\qquad R(x) = \\frac{x^T A x}{x^T x}, \\qquad A = U\\Sigma V^T \\;\\text{(Hestenes–Jacobi on } A \\text{ directly, never } A^TA\\text{)}$$
      </div>
      <div class="lab-controls">
        <div class="ctrl-group">
          <label for="eig-mat">Test Matrix</label>
          <select id="eig-mat">
            <option value="sym">Symmetric 3×3 [[6,2,1],[2,3,1],[1,1,1]] (Tutorial 6)</option>
            <option value="demo">Symmetric 3×3 [[4,1,1],[1,3,0],[1,0,2]] (demo.py)</option>
            <option value="complex">Cyclic Permutation (Complex Eigenvalues!)</option>
            <option value="svd_ill">Ill-Conditioned 3×2 (SVD vs AᵀA Test)</option>
          </select>
        </div>
        <div class="ctrl-group" id="eig-shift-wrap">
          <label for="eig-shift">Inverse Iteration Shift μ <span id="eig-shift-val" class="ctrl-val">2.20</span></label>
          <input id="eig-shift" type="range" min="-1" max="8" step="0.1" value="2.2" />
        </div>
      </div>

      <div id="eig-stats" class="stat-row"></div>

      <div class="lab-split-equal">
        <div class="chart-box">
          <div class="chart-title">
            <span id="eig-chart-title">Eigenvalue Convergence: Power vs. Shifted Inverse vs. RQI</span>
            <span class="chart-sub">log₁₀ |λₖ − λₖ₋₁|</span>
          </div>
          <canvas id="eig-chart" class="chart-canvas"></canvas>
          <div id="eig-legend" class="chart-legend"></div>
        </div>
        <div class="chart-box">
          <div class="chart-title"><span>Spectrum &amp; Singular Values</span></div>
          <div id="eig-details"></div>
        </div>
      </div>

      ${codePanelHtml('eigen.py')}
    </div>`;

  const matSel = stage.querySelector('#eig-mat');
  const shiftEl = stage.querySelector('#eig-shift');
  const shiftVal = stage.querySelector('#eig-shift-val');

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
    stage.querySelector('#eig-shift-wrap').style.display = spec.rectangular ? 'none' : '';

    const svd = M.svdJacobi(spec.A);

    if (spec.rectangular) {
      // Compare one-sided Jacobi SVD vs naive A^T A
      const AtA = M.matMul(M.transpose(spec.A), spec.A);
      const eigAtA = M.qrEigenvalues(AtA).eigenvalues;
      const sigmaFromAtA = eigAtA.map((z) => Math.sqrt(Math.max(z.re, 0)));

      stage.querySelector('#eig-stats').innerHTML = `
        <div class="stat-box"><div class="stat-label">One-Sided Jacobi σ_max</div><div class="stat-value good">${svd.S[0].toFixed(8)}</div></div>
        <div class="stat-box"><div class="stat-label">One-Sided Jacobi σ_min</div><div class="stat-value good">${svd.S[1].toExponential(6)}</div></div>
        <div class="stat-box"><div class="stat-label">Naive √λ(AᵀA) σ_min</div><div class="stat-value warn">${sigmaFromAtA[1].toExponential(3)} (lost!)</div></div>
        <div class="stat-box"><div class="stat-label">Exact σ_min</div><div class="stat-value">1.000000e-8</div></div>`;

      // Sweep eps = 1e-2 .. 1e-10
      const ptsJac = [], ptsAtA = [];
      for (let p = 2; p <= 10; p += 0.5) {
        const e = Math.pow(10, -p);
        const A = [[1, 1], [e, 0], [0, e]];
        const sj = M.svdJacobi(A).S[1];
        const ata = M.matMul(M.transpose(A), A);
        const sa = Math.sqrt(Math.max(M.qrEigenvalues(ata).eigenvalues[1].re, 0));
        ptsJac.push([e, Math.max(Math.abs(sj - e) / e, 1e-16)]);
        ptsAtA.push([e, Math.max(Math.abs(sa - e) / e, 1e-16)]);
      }

      stage.querySelector('#eig-chart-title').textContent = 'Relative Error in σ_min: One-Sided Jacobi vs AᵀA';
      renderPlot(stage.querySelector('#eig-chart'), {
        xLabel: 'True σ_min = ε (log)',
        yLabel: 'Relative error (log)',
        logX: true,
        logY: true,
        yRange: [1e-16, 1e1],
        series: [
          { points: ptsAtA, color: c.c2, width: 2.2 },
          { points: ptsJac, color: c.c3, width: 2.3 },
        ],
      });
      renderLegend(stage.querySelector('#eig-legend'), [
        { label: 'Forming AᵀA (fails below 1e-8!)', color: c.c2 },
        { label: 'numethods.SVD (one-sided Jacobi)', color: c.c3 },
      ]);

      stage.querySelector('#eig-details').innerHTML = `
        <p style="font-size:13.5px; color:var(--ink-secondary); margin-bottom:10px;">
          Because \\(1 + \\varepsilon^2\\) rounds to \\(1.0\\) in IEEE-754 double precision for \\(\\varepsilon \\le 10^{-8}\\), forming \\(A^TA\\) destroys small singular values completely. <code>numethods.SVD</code> rotates columns of \\(A\\) directly (Hestenes–Jacobi), preserving full precision.
        </p>
        <div class="stat-label">U (3×2)</div><div class="matrix-display">${fmtMatrix(svd.U)}</div>
        <div class="stat-label" style="margin-top:8px;">V (2×2)</div><div class="matrix-display">${fmtMatrix(svd.V)}</div>`;
      renderMathIn(stage.querySelector('#eig-details'));

      const pyCode = `import math
from numethods import Matrix, SVD, QREigenvalues

eps = 1e-9
A_ill = Matrix([[1, 1], [eps, 0], [0, eps]])
s_jacobi = SVD(A_ill).singular_values()
AtA = A_ill.T @ A_ill
lam_small = QREigenvalues(AtA).eigenvalues()[-1]

print(f"One-sided Jacobi SVD : sigma_min = {s_jacobi[-1]:.6e}")
print(f"Via forming A^T A    : sigma_min = {math.sqrt(max(lam_small, 0.0)):.6e}")
print(f"Exact                : sigma_min = {eps:.6e}")`;
      bindCodeBlock(stage, pyCode, onRunInPython);
      return;
    }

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
  update();
  renderMathIn(stage);
  return { redraw: update };
}

/* =========================================================================
   LAB 6 — ODE SOLVERS: STIFFNESS, ADAPTIVE DOPRI5 & DECAY CHAIN (TUTORIAL 7)
   ========================================================================= */

function renderOdeLab(stage, onRunInPython) {
  stage.innerHTML = `
    <div class="lab-header">
      <div>
        <h3>06. ODE Solvers: Stiffness, Adaptive RK45/DOPRI5 &amp; Radioactive Decay Chain</h3>
        <p class="lab-subtitle">Explore all 11 IVP solvers in <code>numethods.ode</code>: stiff stability (explicit vs. implicit Newton), adaptive step-size control with FSAL <code>DormandPrince</code>, and coupled ODE systems.</p>
      </div>
      <div class="lab-source-links">
        <a class="source-pill" href="${GH_REPO}/numethods/ode.py" target="_blank" rel="noopener noreferrer">ode.py ↗</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial7_ode_solvers.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 7 ↗</a>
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
            <option value="decay">Coupled System: Radioactive Decay A → B → C (Tutorial 7)</option>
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
      stage.querySelector('#ode-c1-title').textContent = 'Stiff Solution y(t) — Explicit vs Implicit';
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
   LAB 7 — DIFFERENTIATION V-CURVE & QUADRATURE / GRAVITY ANOMALY (TUTORIAL 8)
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
        <a class="source-pill" href="${GH_REPO}/numethods/differentiation.py" target="_blank" rel="noopener noreferrer">differentiation.py ↗</a>
        <a class="source-pill" href="${GH_REPO}/numethods/quadrature.py" target="_blank" rel="noopener noreferrer">quadrature.py ↗</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial8_quadrature_differentiation.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 8 ↗</a>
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
   LAB 8 — CURVE FITTING & LEVENBERG–MARQUARDT (TUTORIAL 9)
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
        <a class="source-pill" href="${GH_REPO}/numethods/fitting.py" target="_blank" rel="noopener noreferrer">fitting.py ↗</a>
        <a class="source-pill" href="${GH_REPO}/tutorials/tutorial9_curve_fitting.ipynb" target="_blank" rel="noopener noreferrer">Tutorial 9 ↗</a>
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
            <option value="lm">Nonlinear Sinusoid — Levenberg–Marquardt (Tutorial 9)</option>
            <option value="borehole">Borehole Velocity–Depth — PolyFit &amp; AICc (Tutorial 9)</option>
            <option value="exp">Exponential Growth — ExpFit vs PolyFit (demo.py)</option>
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
