/**
 * cropColors.js
 * One source of truth for crop colour, shared by the map and the results panel.
 *
 * Previously each file kept its own hardcoded table of the ten Rabi crops. That
 * broke the moment a second model was deployed: the United States head knows 25
 * classes, none of which were in the table, so every probability bar fell back
 * to the same accent blue and the chart carried no information at all. The map
 * meanwhile coloured cells by confidence rather than by crop, so the two panels
 * encoded different things using the same visual channel.
 *
 * Known crops keep their curated colour. Anything else gets a stable colour
 * derived from its name, so a class this file has never heard of still reads as
 * distinct and still looks the same on every reload and in both panels.
 */

//: Curated for the crops that appear most often, where a recognisable colour is
//: worth more than an evenly spaced one: wheat golden, mustard yellow, fallow grey.
const CURATED = {
  Wheat: '#f59e0b',
  'Winter Wheat': '#d97706',
  'Spring Wheat': '#fbbf24',
  Mustard: '#fcd34d',
  Sugarcane: '#34d399',
  Potato: '#a78bfa',
  Pea: '#6ee7b7',
  'Green pea': '#5eead4',
  'Pigeon pea': '#60a5fa',
  'Chickpea/Lentil': '#fb923c',
  Lentil: '#f97316',
  Gram: '#fdba74',
  Vegetable: '#f472b6',
  'Mango Orchard': '#22d3ee',
  Orchard: '#06b6d4',
  Fallow: '#94a3b8',
  Corn: '#eab308',
  Maize: '#facc15',
  Soybeans: '#4ade80',
  Alfalfa: '#16a34a',
  'Other Hay/Non Alfalfa': '#65a30d',
  Rice: '#38bdf8',
  Paddy: '#0ea5e9',
  Cotton: '#e2e8f0',
  Sorghum: '#c026d3',
  Barley: '#ca8a04',
  Millet: '#a16207',
  Sunflower: '#fde047',
  Scrub: '#78716c',
  Waterbody: '#3b82f6',
  Wasteland: '#a8a29e',
}

/** Deterministic 32 bit hash. Same name gives the same colour on every reload,
 *  which matters because a colour that changes between requests is worse than
 *  no colour: the legend and the map would disagree. */
function hash(text) {
  let h = 2166136261
  for (let i = 0; i < text.length; i += 1) {
    h ^= text.charCodeAt(i)
    h = Math.imul(h, 16777619)
  }
  return Math.abs(h)
}

/** Colour for a crop name. Never returns undefined. */
export function cropColor(name) {
  if (!name) return '#6b7280'
  if (CURATED[name]) return CURATED[name]
  // Spread hues over the full circle but keep saturation and lightness fixed,
  // so generated colours sit at the same visual weight as the curated ones and
  // stay legible on both the dark panel and satellite imagery.
  const hue = hash(name) % 360
  return `hsl(${hue} 62% 58%)`
}

export default cropColor
