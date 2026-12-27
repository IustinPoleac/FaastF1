/** Lap 1, then round numbers. */
export const lapTicks = (laps: number) => {
  const step = laps > 40 ? 10 : 5;
  return [1, ...Array.from({ length: Math.floor(laps / step) }, (_, i) => (i + 1) * step)];
};

/** Round tick values covering a range. */
export const niceTicks = (from: number, to: number, about = 5) => {
  const raw = (to - from) / about || 1;
  const size = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * size).find((s) => s >= raw)!;
  const out: number[] = [];
  for (let v = Math.ceil(from / step) * step; v <= to + step * 1e-6; v += step) out.push(Math.round(v * 1e6) / 1e6);
  return out;
};
