/**
 * High-DPI Canvas scientific plotting library for numethods laboratories.
 * Supports linear, log-y, and log-log axes, scatter overlays, dashed series,
 * vertical reference lines, and theme-aware typography.
 */

export function getThemeColors() {
  const s = getComputedStyle(document.documentElement);
  return {
    bg: s.getPropertyValue('--bg').trim() || '#faf8f4',
    elevated: s.getPropertyValue('--bg-elevated').trim() || '#ffffff',
    ink: s.getPropertyValue('--ink').trim() || '#151a21',
    inkMuted: s.getPropertyValue('--ink-muted').trim() || '#687382',
    grid: s.getPropertyValue('--chart-grid').trim() || 'rgba(21,26,33,0.08)',
    axis: s.getPropertyValue('--chart-axis').trim() || 'rgba(21,26,33,0.36)',
    c1: s.getPropertyValue('--chart-1').trim() || '#1b4d89',
    c2: s.getPropertyValue('--chart-2').trim() || '#c2410c',
    c3: s.getPropertyValue('--chart-3').trim() || '#176642',
    c4: s.getPropertyValue('--chart-4').trim() || '#9a6700',
    c5: s.getPropertyValue('--chart-5').trim() || '#0e7490',
    c6: s.getPropertyValue('--chart-6').trim() || '#6b4c3b',
  };
}

function fmtTick(v, isLog) {
  if (isLog) {
    const exp = Math.round(v);
    return `1e${exp}`;
  }
  if (Math.abs(v) === 0) return '0';
  if (Math.abs(v) >= 1e4 || Math.abs(v) < 1e-3) return v.toExponential(1);
  return Number(v.toPrecision(4)).toString();
}

export function renderPlot(canvas, config) {
  if (!canvas) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const W = Math.max(rect.width || canvas.clientWidth || 480, 260);
  const H = Math.max(rect.height || canvas.clientHeight || 260, 180);
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);

  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);

  const colors = getThemeColors();
  const pad = { top: 18, right: 20, bottom: 40, left: 64 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  ctx.clearRect(0, 0, W, H);

  const {
    series = [],
    xLabel = '',
    yLabel = '',
    logX = false,
    logY = false,
    xRange = null,
    yRange = null,
    zeroLine = false,
    vLines = [],
    invertY = false,
  } = config;

  // Transform coordinates
  const tx = (x) => (logX ? Math.log10(Math.max(x, 1e-300)) : x);
  const ty = (y) => (logY ? Math.log10(Math.max(y, 1e-300)) : y);

  let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
  for (const s of series) {
    for (const pt of s.points) {
      if (!Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) continue;
      if (logX && pt[0] <= 0) continue;
      if (logY && pt[1] <= 0) continue;
      const xv = tx(pt[0]);
      const yv = ty(pt[1]);
      if (xv < xMin) xMin = xv;
      if (xv > xMax) xMax = xv;
      if (yv < yMin) yMin = yv;
      if (yv > yMax) yMax = yv;
    }
  }

  if (xRange) {
    xMin = logX ? Math.log10(xRange[0]) : xRange[0];
    xMax = logX ? Math.log10(xRange[1]) : xRange[1];
  }
  if (yRange) {
    yMin = logY ? Math.log10(yRange[0]) : yRange[0];
    yMax = logY ? Math.log10(yRange[1]) : yRange[1];
  }

  if (!Number.isFinite(xMin) || xMin === xMax) { xMin = 0; xMax = 1; }
  if (!Number.isFinite(yMin) || yMin === yMax) { yMin -= 1; yMax += 1; }

  // Small y padding if auto-ranged
  if (!yRange) {
    const dy = (yMax - yMin) * 0.08 || 0.5;
    yMin -= dy;
    yMax += dy;
  }

  const mapX = (xv) => pad.left + ((xv - xMin) / (xMax - xMin)) * pw;
  const mapY = (yv) =>
    invertY
      ? pad.top + ((yv - yMin) / (yMax - yMin)) * ph
      : pad.top + ph - ((yv - yMin) / (yMax - yMin)) * ph;

  // Grid lines & ticks
  ctx.font = '11px "IBM Plex Mono", monospace';
  const nXTicks = logX ? Math.min(8, Math.max(3, Math.floor(xMax - xMin) + 1)) : 5;
  const nYTicks = logY ? Math.min(7, Math.max(3, Math.floor(yMax - yMin) + 1)) : 5;

  ctx.strokeStyle = colors.grid;
  ctx.lineWidth = 1;
  ctx.fillStyle = colors.inkMuted;

  // X ticks
  const xTicks = logX
    ? Array.from({ length: Math.ceil(xMax) - Math.floor(xMin) + 1 }, (_, i) => Math.floor(xMin) + i).filter(
        (v, idx, arr) => arr.length <= 7 || idx % Math.ceil(arr.length / 6) === 0
      )
    : Array.from({ length: nXTicks + 1 }, (_, i) => xMin + ((xMax - xMin) * i) / nXTicks);

  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (const tv of xTicks) {
    if (tv < xMin - 1e-9 || tv > xMax + 1e-9) continue;
    const px = mapX(tv);
    ctx.beginPath();
    ctx.moveTo(px, pad.top);
    ctx.lineTo(px, pad.top + ph);
    ctx.stroke();
    ctx.fillText(fmtTick(tv, logX), px, pad.top + ph + 6);
  }

  // Y ticks
  const yTicks = logY
    ? Array.from({ length: Math.ceil(yMax) - Math.floor(yMin) + 1 }, (_, i) => Math.floor(yMin) + i).filter(
        (v, idx, arr) => arr.length <= 7 || idx % Math.ceil(arr.length / 6) === 0
      )
    : Array.from({ length: nYTicks + 1 }, (_, i) => yMin + ((yMax - yMin) * i) / nYTicks);

  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const tv of yTicks) {
    if (tv < yMin - 1e-9 || tv > yMax + 1e-9) continue;
    const py = mapY(tv);
    ctx.beginPath();
    ctx.moveTo(pad.left, py);
    ctx.lineTo(pad.left + pw, py);
    ctx.stroke();
    ctx.fillText(fmtTick(tv, logY), pad.left - 8, py);
  }

  // Zero line if in range
  if (zeroLine && !logY && yMin < 0 && yMax > 0) {
    const py0 = mapY(0);
    ctx.strokeStyle = colors.axis;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, py0);
    ctx.lineTo(pad.left + pw, py0);
    ctx.stroke();
  }

  // Vertical reference lines (e.g. optimal h*, kink location, ε threshold)
  for (const vl of vLines) {
    const xv = tx(vl.x);
    if (xv < xMin || xv > xMax) continue;
    const px = mapX(xv);
    ctx.save();
    ctx.strokeStyle = vl.color || colors.inkMuted;
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(px, pad.top);
    ctx.lineTo(px, pad.top + ph);
    ctx.stroke();
    if (vl.label) {
      ctx.font = '10.5px "IBM Plex Mono", monospace';
      const tw = ctx.measureText(vl.label).width;
      const yOff = vl.yOffset ?? 4;
      const py = pad.top + yOff;
      let align = vl.align || 'left';
      if (align === 'left' && px + 5 + tw > pad.left + pw - 2) align = 'right';
      if (align === 'right' && px - 5 - tw < pad.left + 2) align = 'left';
      const lx = align === 'right' ? px - 5 - tw : px + 5;
      ctx.fillStyle = colors.bg;
      ctx.globalAlpha = 0.88;
      ctx.fillRect(lx - 2, py - 1, tw + 4, 13);
      ctx.globalAlpha = 1;
      ctx.fillStyle = vl.color || colors.inkMuted;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(vl.label, lx, py);
    }
    ctx.restore();
  }

  // Plot frame
  ctx.strokeStyle = colors.axis;
  ctx.lineWidth = 1;
  ctx.strokeRect(pad.left, pad.top, pw, ph);

  // Clip plot area for curves
  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.left, pad.top, pw, ph);
  ctx.clip();

  for (const s of series) {
    const col = s.color || colors.c1;
    if (s.type === 'scatter') {
      ctx.fillStyle = col;
      const r = s.radius || 3.5;
      for (const pt of s.points) {
        if (!Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) continue;
        if ((logX && pt[0] <= 0) || (logY && pt[1] <= 0)) continue;
        ctx.beginPath();
        ctx.arc(mapX(tx(pt[0])), mapY(ty(pt[1])), r, 0, Math.PI * 2);
        ctx.fill();
      }
    } else if (s.type === 'bars') {
      ctx.fillStyle = col;
      const bw = s.barWidth || 8;
      const yBase = mapY(0);
      for (const pt of s.points) {
        const px = mapX(tx(pt[0])) - bw / 2;
        const py = mapY(ty(pt[1]));
        ctx.fillRect(px, Math.min(py, yBase), bw, Math.abs(py - yBase));
      }
    } else {
      ctx.strokeStyle = col;
      ctx.lineWidth = s.width || 2;
      ctx.setLineDash(s.dashed ? [6, 4] : []);
      ctx.beginPath();
      let started = false;
      for (const pt of s.points) {
        if (!Number.isFinite(pt[0]) || !Number.isFinite(pt[1]) || (logX && pt[0] <= 0) || (logY && pt[1] <= 0)) {
          started = false;
          continue;
        }
        const px = mapX(tx(pt[0]));
        const py = mapY(ty(pt[1]));
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.stroke();
      ctx.setLineDash([]);

      if (s.markers) {
        ctx.fillStyle = col;
        for (const pt of s.points) {
          if (!Number.isFinite(pt[0]) || !Number.isFinite(pt[1]) || (logX && pt[0] <= 0) || (logY && pt[1] <= 0)) continue;
          ctx.beginPath();
          ctx.arc(mapX(tx(pt[0])), mapY(ty(pt[1])), s.markerRadius || 2.8, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
  }
  ctx.restore();

  // Axis labels
  ctx.fillStyle = colors.inkMuted;
  ctx.font = '11.5px "IBM Plex Sans", sans-serif';
  if (xLabel) {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(xLabel, pad.left + pw / 2, H - 3);
  }
  if (yLabel) {
    ctx.save();
    ctx.translate(4, pad.top + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
  }
}

export function renderLegend(container, items) {
  if (!container) return;
  container.innerHTML = items
    .map(
      (it) => `
      <span class="legend-item">
        <span class="legend-swatch ${it.dashed ? 'dashed' : ''}" style="background:${it.color}; color:${it.color};"></span>
        <span>${it.label}</span>
      </span>`
    )
    .join('');
}

/**
 * 2D scalar-field contour plot with marching-squares level curves and
 * overlaid multi-solver optimization trajectories.
 */
export function renderContourPlot(canvas, config) {
  if (!canvas) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const W = Math.max(rect.width || canvas.clientWidth || 480, 260);
  const H = Math.max(rect.height || canvas.clientHeight || 280, 200);
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);

  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const colors = getThemeColors();
  const pad = { top: 18, right: 20, bottom: 40, left: 64 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const {
    fn,
    xRange = [-2, 2],
    yRange = [-1, 3],
    levels = [],
    paths = [],
    start = null,
    minimum = null,
    boxBounds = null,
    circleBound = null,
    polygon = null,
    simplices = [],
    scatterPoints = [],
    xLabel = 'x',
    yLabel = 'y',
    nx = 96,
    ny = 76,
  } = config;

  const [xMin, xMax] = xRange;
  const [yMin, yMax] = yRange;
  const mapX = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * pw;
  const mapY = (y) => pad.top + ph - ((y - yMin) / (yMax - yMin)) * ph;

  // Evaluate field on grid
  const vals = Array.from({ length: ny + 1 }, (_, iy) => {
    const y = yMin + ((yMax - yMin) * iy) / ny;
    return Array.from({ length: nx + 1 }, (__, ix) => {
      const x = xMin + ((xMax - xMin) * ix) / nx;
      return fn(x, y);
    });
  });

  // Subtle shaded elevation backdrop inside plot area
  const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.left, pad.top, pw, ph);
  ctx.clip();

  const minL = levels.length ? Math.log10(Math.max(levels[0], 1e-6)) : -2;
  const maxL = levels.length ? Math.log10(Math.max(levels[levels.length - 1], 1e-5)) : 3;
  const cellW = pw / nx;
  const cellH = ph / ny;
  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const v = 0.25 * (vals[iy][ix] + vals[iy][ix + 1] + vals[iy + 1][ix] + vals[iy + 1][ix + 1]);
      const t = Math.max(0, Math.min(1, (Math.log10(Math.max(v, 1e-6)) - minL) / Math.max(maxL - minL, 1e-6)));
      const alpha = isDark ? 0.03 + 0.22 * (1 - t) : 0.02 + 0.14 * (1 - t);
      ctx.fillStyle = isDark ? `rgba(116, 174, 240, ${alpha.toFixed(3)})` : `rgba(27, 77, 137, ${alpha.toFixed(3)})`;
      ctx.fillRect(pad.left + ix * cellW, pad.top + ph - (iy + 1) * cellH, cellW + 0.6, cellH + 0.6);
    }
  }

  // Marching squares contour lines
  const interp = (p1, p2, v1, v2, lv) => {
    const d = v2 - v1;
    const t = Math.abs(d) < 1e-15 ? 0.5 : (lv - v1) / d;
    return [p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])];
  };

  ctx.lineWidth = 1;
  levels.forEach((lv, idx) => {
    const frac = levels.length > 1 ? idx / (levels.length - 1) : 0.5;
    ctx.strokeStyle = isDark
      ? `rgba(162, 198, 240, ${(0.42 - 0.22 * frac).toFixed(2)})`
      : `rgba(27, 77, 137, ${(0.38 - 0.18 * frac).toFixed(2)})`;
    ctx.beginPath();
    for (let iy = 0; iy < ny; iy++) {
      const y0 = yMin + ((yMax - yMin) * iy) / ny;
      const y1 = yMin + ((yMax - yMin) * (iy + 1)) / ny;
      for (let ix = 0; ix < nx; ix++) {
        const x0 = xMin + ((xMax - xMin) * ix) / nx;
        const x1 = xMin + ((xMax - xMin) * (ix + 1)) / nx;
        const v00 = vals[iy][ix];
        const v10 = vals[iy][ix + 1];
        const v11 = vals[iy + 1][ix + 1];
        const v01 = vals[iy + 1][ix];
        const pts = [];
        if ((v00 < lv) !== (v10 < lv)) pts.push(interp([x0, y0], [x1, y0], v00, v10, lv));
        if ((v10 < lv) !== (v11 < lv)) pts.push(interp([x1, y0], [x1, y1], v10, v11, lv));
        if ((v11 < lv) !== (v01 < lv)) pts.push(interp([x1, y1], [x0, y1], v11, v01, lv));
        if ((v01 < lv) !== (v00 < lv)) pts.push(interp([x0, y1], [x0, y0], v01, v00, lv));
        if (pts.length >= 2) {
          ctx.moveTo(mapX(pts[0][0]), mapY(pts[0][1]));
          ctx.lineTo(mapX(pts[1][0]), mapY(pts[1][1]));
        }
        if (pts.length === 4) {
          ctx.moveTo(mapX(pts[2][0]), mapY(pts[2][1]));
          ctx.lineTo(mapX(pts[3][0]), mapY(pts[3][1]));
        }
      }
    }
    ctx.stroke();
  });

  // Optional feasible box overlay [ [lx, ux], [ly, uy] ]
  if (boxBounds) {
    const [[lx, ux], [ly, uy]] = boxBounds;
    const bx0 = mapX(lx);
    const bx1 = mapX(ux);
    const by0 = mapY(uy);
    const by1 = mapY(ly);
    ctx.fillStyle = isDark ? 'rgba(10, 14, 22, 0.42)' : 'rgba(120, 128, 140, 0.18)';
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, pw, ph);
    ctx.rect(bx0, by0, bx1 - bx0, by1 - by0);
    ctx.fill('evenodd');
    ctx.strokeStyle = colors.ink;
    ctx.lineWidth = 1.6;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(bx0, by0, bx1 - bx0, by1 - by0);
    ctx.setLineDash([]);
  }

  // Optional circular feasible disk or equality circle overlay
  if (circleBound) {
    const { cx = 0, cy = 0, r = 1, mode = 'disk' } = circleBound;
    const nSeg = 140;
    if (mode === 'disk') {
      ctx.fillStyle = isDark ? 'rgba(10, 14, 22, 0.44)' : 'rgba(120, 128, 140, 0.18)';
      ctx.beginPath();
      ctx.rect(pad.left, pad.top, pw, ph);
      for (let i = 0; i <= nSeg; i++) {
        const th = (2 * Math.PI * i) / nSeg;
        const px = mapX(cx + r * Math.cos(th));
        const py = mapY(cy + r * Math.sin(th));
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.fill('evenodd');
    }
    ctx.strokeStyle = colors.ink;
    ctx.lineWidth = mode === 'circle' ? 2.0 : 1.7;
    ctx.setLineDash(mode === 'disk' ? [6, 4] : []);
    ctx.beginPath();
    for (let i = 0; i <= nSeg; i++) {
      const th = (2 * Math.PI * i) / nSeg;
      const px = mapX(cx + r * Math.cos(th));
      const py = mapY(cy + r * Math.sin(th));
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Optional convex feasible polygon overlay (for 2D LP / QP)
  if (polygon && polygon.length >= 3) {
    ctx.fillStyle = isDark ? 'rgba(10, 14, 22, 0.44)' : 'rgba(120, 128, 140, 0.18)';
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, pw, ph);
    polygon.forEach((pt, idx) => {
      const px = mapX(pt[0]);
      const py = mapY(pt[1]);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.closePath();
    ctx.fill('evenodd');

    ctx.fillStyle = isDark ? 'rgba(46, 160, 108, 0.10)' : 'rgba(29, 111, 66, 0.08)';
    ctx.beginPath();
    polygon.forEach((pt, idx) => {
      const px = mapX(pt[0]);
      const py = mapY(pt[1]);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = colors.ink;
    ctx.lineWidth = 1.7;
    ctx.stroke();
  }

  // Optional Nelder-Mead simplex triangles
  if (simplices && simplices.length) {
    const stride = Math.max(1, Math.floor(simplices.length / 18));
    simplices.forEach((tri, idx) => {
      if (idx % stride !== 0 && idx !== simplices.length - 1) return;
      const frac = idx / Math.max(simplices.length - 1, 1);
      ctx.strokeStyle = isDark
        ? `rgba(230, 159, 64, ${(0.25 + 0.65 * frac).toFixed(2)})`
        : `rgba(181, 83, 18, ${(0.22 + 0.68 * frac).toFixed(2)})`;
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.moveTo(mapX(tri[0][0]), mapY(tri[0][1]));
      ctx.lineTo(mapX(tri[1][0]), mapY(tri[1][1]));
      ctx.lineTo(mapX(tri[2][0]), mapY(tri[2][1]));
      ctx.closePath();
      ctx.stroke();
    });
  }

  // Optional scatter clouds (e.g. DE population)
  for (const sc of scatterPoints) {
    ctx.fillStyle = sc.color || colors.c4;
    const rad = sc.radius || 2.8;
    for (const pt of sc.points || []) {
      ctx.beginPath();
      ctx.arc(mapX(pt[0]), mapY(pt[1]), rad, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Overlaid optimization trajectories
  for (const path of paths) {
    if (!path.points || path.points.length < 2) continue;
    ctx.strokeStyle = path.color || colors.c1;
    ctx.lineWidth = path.width || 2.1;
    ctx.setLineDash(path.dashed ? [5, 4] : []);
    ctx.beginPath();
    path.points.forEach((pt, idx) => {
      const px = mapX(pt[0]);
      const py = mapY(pt[1]);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.setLineDash([]);
    if (path.markers) {
      ctx.fillStyle = path.color || colors.c1;
      const stride = Math.max(1, Math.floor(path.points.length / 40));
      path.points.forEach((pt, idx) => {
        if (idx % stride !== 0 && idx !== path.points.length - 1) return;
        ctx.beginPath();
        ctx.arc(mapX(pt[0]), mapY(pt[1]), 2.5, 0, Math.PI * 2);
        ctx.fill();
      });
    }
  }

  // Start point x_0
  if (start) {
    const sx = mapX(start[0]);
    const sy = mapY(start[1]);
    ctx.fillStyle = colors.elevated;
    ctx.strokeStyle = colors.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(sx, sy, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  // Exact minimum x*
  if (minimum) {
    const mx = mapX(minimum[0]);
    const my = mapY(minimum[1]);
    ctx.strokeStyle = colors.c3;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(mx - 6, my);
    ctx.lineTo(mx + 6, my);
    ctx.moveTo(mx, my - 6);
    ctx.lineTo(mx, my + 6);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(mx, my, 4.2, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.restore();

  // Axes ticks & frame
  ctx.font = '11px "IBM Plex Mono", monospace';
  ctx.fillStyle = colors.inkMuted;
  ctx.strokeStyle = colors.axis;
  ctx.lineWidth = 1;
  ctx.strokeRect(pad.left, pad.top, pw, ph);

  const nTicks = 4;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let i = 0; i <= nTicks; i++) {
    const xv = xMin + ((xMax - xMin) * i) / nTicks;
    ctx.fillText(fmtTick(xv, false), mapX(xv), pad.top + ph + 6);
  }
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= nTicks; i++) {
    const yv = yMin + ((yMax - yMin) * i) / nTicks;
    ctx.fillText(fmtTick(yv, false), pad.left - 8, mapY(yv));
  }

  ctx.font = '11.5px "IBM Plex Sans", sans-serif';
  if (xLabel) {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(xLabel, pad.left + pw / 2, H - 3);
  }
  if (yLabel) {
    ctx.save();
    ctx.translate(4, pad.top + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
  }
}
