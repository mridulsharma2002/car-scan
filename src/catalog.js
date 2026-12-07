// The list of cars the scanner knows, the sentences CLIP compares a photo against,
// and the price maths. Shared by the page and the AI worker.
// Prices come from src/data/cars.json: hand-typed approximate MSRPs. Not Kelley Blue Book.
import table from './data/cars.json';

export const CARS = table.cars;
export const CURRENCY = table.currency;
export const NOW = new Date().getFullYear();

export const carName = (c) => `${c.make} ${c.model}`;
// One sentence per car. Adding the body style ("a pickup truck") helps CLIP a lot.
export const carPrompt = (c) => `a photo of a ${carName(c)}, a ${c.kind}`;

// Rough "which generation is this" buckets. CLIP picks one per car.
const ERAS = [[2023, NOW], [2018, 2022], [2013, 2017], [2008, 2012], [2000, 2007], [1990, 1999]];
export function erasFor(c) {
  const last = Math.min(c.to ?? NOW, NOW);
  const out = [];
  for (const [a, b] of ERAS) {
    const from = Math.max(a, c.from), to = Math.min(b, last);
    if (from <= to) out.push([from, to]);
  }
  return out;
}
export const eraPrompt = (c, [a, b]) => `a photo of a ${Math.round((a + b) / 2)} ${carName(c)}`;

// What CLIP is asked about the paint and body, and the grade each answer maps to.
export const CONDITIONS = [
  { key: 'mint', grade: 0, says: 'looks spotless', prompt: 'a photo of a spotless, freshly detailed car that looks brand new' },
  { key: 'clean', grade: 1, says: 'looks clean', prompt: 'a photo of a normal used car in good condition' },
  { key: 'dirty', grade: 2, says: 'looks dirty', prompt: 'a photo of a dirty car covered in mud and dust' },
  { key: 'scratched', grade: 2, says: 'scratches or scuffs', prompt: 'a photo of a car with scratches and scuffed paint' },
  { key: 'dented', grade: 3, says: 'dents or body damage', prompt: 'a photo of a car with dents and body damage' },
  { key: 'rusty', grade: 3, says: 'rust', prompt: 'a photo of an old rusty car' },
  { key: 'wrecked', grade: 4, says: 'looks wrecked', prompt: 'a photo of a wrecked car after a crash, totaled' },
];
export const GRADES = [
  { name: 'Excellent', mult: 1.05 },
  { name: 'Good', mult: 1.0 },
  { name: 'Fair', mult: 0.85 },
  { name: 'Rough', mult: 0.65 },
  { name: 'Salvage', mult: 0.3 },
];

// ---------- price ----------
// A plain depreciation curve, not market data:
//   first year loses 16%, every year after loses about 12% (less if the car "holds" well),
//   and nothing drops below 7% of its sticker price. Then the condition grade scales it.
export function retained(age, hold = 1) {
  if (age <= 0) return 0.95;
  const yearly = Math.min(0.2, 0.12 / hold);
  return Math.max(0.07, 0.84 * Math.pow(1 - yearly, age - 1));
}
const round = (v) => {
  const step = v < 20000 ? 100 : v < 100000 ? 500 : v < 1000000 ? 5000 : 50000;
  return Math.max(step, Math.round(v / step) * step);
};
// years = [oldest, newest] guess for the model year. Returns a low/high range and a middle.
export function estimate(car, years, grade) {
  const m = GRADES[grade].mult;
  const at = (y) => car.msrp * retained(NOW - y, car.hold) * m;
  const lo = at(years[0]) * 0.92, hi = at(years[1]) * 1.08;
  return { low: round(lo), high: round(hi), mid: round(Math.sqrt(lo * hi)) };
}
export const money = (v) => '$' + Math.round(v).toLocaleString('en-US');
