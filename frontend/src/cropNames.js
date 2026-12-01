/**
 * cropNames.js
 * Display names and local synonyms for crop classes.
 *
 * Each training set names crops its own way, and the app serves several at once.
 * The Uttar Pradesh head calls a crop "Pea" while AgriFieldNet calls the same
 * crop "Green pea", so a reviewer who expected green pea read a correct
 * prediction as a wrong one. Showing the alternative names costs nothing and
 * removes that whole class of misunderstanding.
 *
 * These are display aliases only. Nothing here changes a prediction, and two
 * classes are never merged: a model that was trained on separate Gram and Lentil
 * classes keeps them separate.
 */

//: Other names for the same crop, including the common Hindi name where the
//: audience is largely Indian. Deliberately short: this is a hint, not a
//: glossary.
const ALIASES = {
  Pea: 'green pea, matar',
  'Green pea': 'pea, matar',
  Gram: 'chickpea, chana',
  Lentil: 'masoor',
  // A genuinely merged class. Saying so is more honest than implying the model
  // can tell chickpea from lentil, because this one cannot.
  'Chickpea/Lentil': 'chickpea and lentil together, chana and masoor',
  Barseem_Fodder: 'berseem, fodder crop',
  Mustard: 'sarson',
  Wheat: 'gehun',
  'Winter Wheat': 'rabi wheat',
  Maize: 'makka',
  Rice: 'paddy, dhan',
  Paddy: 'rice, dhan',
  'Pigeon pea': 'arhar, tur',
  Sugarcane: 'ganna',
  Potato: 'aloo',
  Garlic: 'lehsun',
  Cauliflower: 'phool gobhi',
  Sorghum: 'jowar',
  Millet: 'bajra',
  Cotton: 'kapas',
  Fallow: 'left unplanted this season',
  Scrub: 'uncultivated scrub',
  'Other Hay/Non Alfalfa': 'hay other than alfalfa',
}

/** Human readable form of a raw class name, e.g. Barseem_Fodder. */
export function cropLabel(name) {
  if (!name) return ''
  return String(name).replace(/_/g, ' ')
}

/** Other names for this crop, or null when there is nothing useful to add. */
export function cropAlias(name) {
  return ALIASES[name] ?? null
}
