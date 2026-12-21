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
  const pad = { top: 18, right: 20, bottom: 40, left: 58 };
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

  // Vertical reference lines (e.g. optimal h*, kink location)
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
      ctx.fillStyle = vl.color || colors.inkMuted;
      ctx.font = '10.5px "IBM Plex Mono", monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(vl.label, Math.min(px + 4, pad.left + pw - 52), pad.top + 4);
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
    ctx.translate(13, pad.top + ph / 2);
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
