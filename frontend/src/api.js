import axios from 'axios'

// Empty by default so requests are relative and the Vite dev proxy handles
// them - that keeps development free of CORS entirely. In production the
// frontend is served from the same origin as the API behind nginx, so relative
// is correct there too. Set VITE_API_URL only to point at a different host.
const BASE = import.meta.env.VITE_API_URL ?? ''

const client = axios.create({
  baseURL: BASE,
  timeout: 120_000,
  headers: { 'Content-Type': 'application/json' },
})

/**
 * Normalise an axios failure into a plain object the UI can render.
 *
 * The backend returns `{ error: { code, message, details } }` for every
 * deliberate failure, and those messages are written to be shown verbatim.
 * Anything else (network down, CORS, a genuine 500) gets a generic message - * we never surface a raw exception string to the user.
 */
function toUiError(e) {
  const payload = e.response?.data?.error
  if (payload) {
    return { code: payload.code, message: payload.message, details: payload.details }
  }
  if (e.code === 'ECONNABORTED') {
    return { code: 'timeout', message: 'The request took too long. Please try again.' }
  }
  if (!e.response) {
    return {
      code: 'network',
      message: 'Cannot reach the server. Check that the backend is running.',
    }
  }
  return { code: 'unknown', message: 'Something went wrong. Please try again.' }
}

/** Classify the crop inside a drawn polygon. */
export async function predictCrop(geometry, { modelId, subdivide = true } = {}) {
  try {
    const { data } = await client.post('/api/v1/predict', {
      geometry,
      ...(modelId ? { model_id: modelId } : {}),
      subdivide,
    })
    return data
  } catch (e) {
    throw toUiError(e)
  }
}

/**
 * Validation limits, fetched rather than hardcoded.
 *
 * Duplicating these as constants in the JS is how the client and server drift
 * apart, and the user ends up blocked by a rule the UI never warned them about.
 */
export async function fetchLimits() {
  const { data } = await client.get('/api/v1/limits')
  return data
}

/**
 * Every region a deployed model covers, as GeoJSON.
 *
 * Coverage is a function of which model bundles are installed on the server, so
 * this is the authoritative answer to "where does this work?" at any moment - * the map shades exactly the areas that will actually answer.
 */
export async function fetchRegions() {
  const { data } = await client.get('/api/v1/regions')
  return data
}

/** The primary model's region. Kept for the single-region case. */
export async function fetchRegion() {
  const { data } = await client.get('/api/v1/region')
  return data
}

/** Which optional services (PostGIS, Qdrant) are wired up. */
export async function fetchServices() {
  const { data } = await client.get('/api/v1/services')
  return data
}

/** Crop classes the model knows, with their training counts. */
export async function fetchClasses(modelId) {
  const { data } = await client.get('/api/v1/classes', {
    params: modelId ? { model_id: modelId } : {},
  })
  return data
}

/**
 * Place search through OpenStreetMap's Nominatim, called straight from the
 * browser. It is free and needs no key, but its usage policy allows at most one
 * request per second and does not allow search as you type, so callers must only
 * call this on submit. The browser sends the Referer the policy asks for.
 *
 * Resolves to [] on any failure. A broken search box must never break the map.
 */
export async function geocode(query) {
  const url = new URL('https://nominatim.openstreetmap.org/search')
  url.search = new URLSearchParams({ q: query, format: 'jsonv2', limit: '6' }).toString()
  try {
    const res = await fetch(url, { headers: { 'Accept-Language': 'en' } })
    if (!res.ok) return []
    const rows = await res.json()
    return rows.map((r) => ({
      label: r.display_name,
      lat: Number(r.lat),
      lon: Number(r.lon),
      // Nominatim orders this [south, north, west, east], as strings.
      bbox: Array.isArray(r.boundingbox) ? r.boundingbox.map(Number) : null,
    }))
  } catch {
    return []
  }
}

/**
 * Every deployed model bundle, with the region and classes each covers.
 *
 * The picker is populated from this rather than a hardcoded list: which models
 * exist is a property of what is installed on the server, and a client-side
 * list goes stale the moment a bundle is added or removed.
 */
export async function fetchModels() {
  const { data } = await client.get('/api/v1/models')
  return data
}

/** Which season the predictions describe. AlphaEarth is annual, never "today". */
export async function fetchSeason() {
  const { data } = await client.get('/api/v1/season')
  return data
}

/** Readiness: is a model loaded, is Earth Engine live or synthetic? */
export async function fetchReady() {
  try {
    const { data } = await client.get('/ready')
    return data
  } catch (e) {
    if (e.response?.data) return e.response.data // 503 still carries the checks
    throw toUiError(e)
  }
}
