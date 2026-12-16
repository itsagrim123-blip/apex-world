export function formatRaceClock(sec: number): string {
  const safe = Math.max(0, sec);
  const mins = Math.floor(safe / 60);
  const remSec = safe % 60;
  const wholeSec = Math.floor(remSec);
  const centis = Math.floor((remSec - wholeSec) * 100);
  const mStr = String(mins).padStart(2, '0');
  const sStr = String(wholeSec).padStart(2, '0');
  const cStr = String(centis).padStart(2, '0');
  return `${mStr}:${sStr}.${cStr}`;
}

export function formatOrdinal(pos: number): string {
  const mod100 = pos % 100;
  if (mod100 >= 11 && mod100 <= 13) return `${pos}TH`;
  switch (pos % 10) {
    case 1:
      return `${pos}ST`;
    case 2:
      return `${pos}ND`;
    case 3:
      return `${pos}RD`;
    default:
      return `${pos}TH`;
  }
}

export function formatGapSec(gapSec: number, forceSign = true): string {
  const absVal = Math.abs(gapSec).toFixed(2);
  if (!forceSign) return `${absVal}s`;
  return `${gapSec >= 0 ? '+' : '-'}${absVal}s`;
}
