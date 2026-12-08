// The list of cars the scanner knows, the sentences CLIP compares a photo against,
// and the price maths. Shared by the page and the AI worker.
// Prices come from src/data/cars.json: hand-typed approximate MSRPs. Not Kelley Blue Book.
import table from './data/cars.json' with { type: 'json' };

export const CARS = table.cars;
export const CURRENCY = table.currency;
export const NOW = new Date().getFullYear();

export const carName = (c) => `${c.make} ${c.model}`;
// Several sentences per car, averaged into one target ("prompt ensembling"). It makes CLIP's
// zero-shot guesses noticeably steadier than a single sentence. The first one names the body
// style, which helps a lot; the rest are the templates OpenAI used for car photos.
export const carPrompts = (c) => [
  `a photo of a ${carName(c)}, a ${c.kind}.`,
  `a photo of the ${carName(c)}.`,
  `a photo of my ${carName(c)}.`,
  `i love my ${carName(c)}!`,
  `a photo of my old ${carName(c)}.`,
];

// Body styles: what we can still say when the exact model is a guess.
// Every car in the table belongs to exactly one, so each also has a price range.
export const BODIES = [
  { key: 'supercar', label: 'Supercar', prompt: 'an exotic supercar', kinds: ['supercar', 'hypercar'] },
  { key: 'sports', label: 'Sports car', prompt: 'a sports car or coupe', kinds: ['sports car', 'muscle car', 'roadster', 'luxury coupe'] },
  { key: 'pickup', label: 'Pickup truck', prompt: 'a pickup truck', kinds: ['pickup truck', 'electric pickup truck'] },
  { key: 'suv', label: 'SUV', prompt: 'an SUV', kinds: ['SUV', 'luxury SUV', 'electric SUV', 'large SUV', 'off-road SUV', 'small SUV', 'boxy luxury SUV', 'large luxury SUV'] },
  { key: 'minivan', label: 'Minivan', prompt: 'a minivan', kinds: ['minivan'] },
  { key: 'luxury', label: 'Luxury sedan', prompt: 'a luxury sedan', kinds: ['luxury sedan', 'ultra-luxury sedan', 'sport sedan', 'sports sedan', 'muscle sedan'] },
  { key: 'sedan', label: 'Sedan', prompt: 'a sedan', kinds: ['sedan', 'electric sedan', 'compact car'] },
  { key: 'hatch', label: 'Hatchback', prompt: 'a hatchback or small car', kinds: ['hatchback', 'electric hatchback', 'hybrid hatchback', 'boxy hatchback', 'small hatchback', 'small car', 'tiny city car'] },
  { key: 'wagon', label: 'Wagon', prompt: 'a station wagon', kinds: ['wagon'] },
];
export const bodyOf = (c) => BODIES.findIndex((b) => b.kinds.includes(c.kind));
export const bodyPrompt = (b) => `a photo of ${b.prompt}.`;

// "Is there a car in this picture at all?" Used only when the detector finds nothing, so
// renders, toys and odd angles still get scanned instead of a flat "nothing found".
export const GATE = [
  { car: true, prompt: 'a photo of a car.' },
  { car: true, prompt: 'a picture of a car or truck, any style.' },
  { car: false, prompt: 'a photo of a person.' },
  { car: false, prompt: 'a photo of an animal.' },
  { car: false, prompt: 'a photo of a building or an empty street.' },
  { car: false, prompt: 'a landscape photo of nature.' },
  { car: false, prompt: 'a photo of food.' },
  { car: false, prompt: 'a photo of a room indoors.' },
  { car: false, prompt: 'a screenshot of text or a document.' },
  { car: false, prompt: 'a photo of a motorcycle or a bicycle.' },
];

// Is it a real car at all? Cartoons, toys, drawings and game renders get no price.
export const REALITY = [
  { key: 'real', says: '', prompt: 'a real photo of a car on the road.' },
  { key: 'real', says: '', prompt: 'a photo of a parked car.' },
  { key: 'cartoon', says: 'a cartoon', prompt: 'a cartoon car from an animated movie with eyes and a face.' },
  { key: 'toy', says: 'a toy or model car', prompt: 'a toy car or a small die-cast model car.' },
  { key: 'drawing', says: 'a drawing', prompt: 'a drawing, sketch or illustration of a car.' },
  { key: 'game', says: 'a video game render', prompt: 'a screenshot of a car in a video game.' },
];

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
export const eraPrompt = (c, [a, b]) => `a photo of a ${Math.round((a + b) / 2)} ${carName(c)}.`;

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

// ---------- how sure are we? ----------
// CLIP always picks *something*. This turns its raw scores into an honest answer:
//   exact  – one model clearly wins: name it.
//   make   – the brand is clear but not the model: "Toyota · model unsure".
//   body   – only the shape is clear: "SUV", priced across every SUV we know.
//   unreal – a cartoon, toy, drawing or game render: no price.
export function describe(r) {
  if (r.unreal) return { tier: 'unreal', says: r.unreal };
  const [a, b] = r.guesses;
  const car = CARS[a.i];
  if (a.p >= 0.4 && a.p >= 2 * (b?.p ?? 0)) return { tier: 'exact', car, p: a.p };
  const mk = r.makes[0];
  if (mk && mk.p >= 0.5) {
    const pool = r.guesses.filter((g) => CARS[g.i].make === mk.make);
    return { tier: 'make', make: mk.make, p: mk.p, pool };
  }
  const bi = r.body.indexOf(Math.max(...r.body));
  return { tier: 'body', body: BODIES[bi], p: r.body[bi], pool: CARS.map((c, i) => i).filter((i) => bodyOf(CARS[i]) === bi) };
}

// Price for a group of possible cars: the 20th to 80th percentile of their estimates,
// so one Ferrari among the SUVs can't drag the whole range up.
export function estimateMany(indices, years, grade) {
  const mids = indices.map((i) => {
    const c = CARS[i];
    const span = years && c.from <= years[1] && (c.to ?? NOW) >= years[0] ? years : [Math.max(c.from, NOW - 8), Math.min(c.to ?? NOW, NOW)];
    return estimate(c, span, grade);
  }).sort((x, y) => x.mid - y.mid);
  if (!mids.length) return null;
  const q = (f) => mids[Math.min(mids.length - 1, Math.floor(f * mids.length))];
  const low = q(0.2).low, high = q(0.8).high;
  return { low, high, mid: round(Math.sqrt(low * high)) };
}

// Every sentence group CLIP compares a photo against, in a fixed order. Each group is averaged
// into one vector. Shared by the app and scripts/embed-text.mjs (which precomputes them at build
// time so phones never have to download or run the text half of CLIP).
export function textTargets() {
  return [
    ...CARS.map(carPrompts),
    ...CONDITIONS.map((c) => [c.prompt]),
    ...CARS.flatMap((c) => erasFor(c).map((e) => [eraPrompt(c, e)])),
    ...BODIES.map((b) => [bodyPrompt(b)]),
    ...REALITY.map((r) => [r.prompt]),
    ...GATE.map((g) => [g.prompt]),
  ];
}
