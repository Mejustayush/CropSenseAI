import React, { useRef, useState } from 'react'

import { geocode } from './api'

/**
 * SearchBox.jsx
 * Find a place by name, or jump straight to coordinates.
 *
 * Coordinates are parsed locally and never sent anywhere. That path matters more
 * than it looks: people who test the app against a real field, like the geo
 * tagged poppy field near Barabanki, have coordinates rather than a place name.
 *
 * Place names go to OpenStreetMap's Nominatim. It is free and needs no key, but
 * its usage policy caps clients at one request per second and does not allow
 * search as you type, so a request is only made when the user submits, and never
 * twice within a second.
 */

//: "26.93, 81.19" or "26.93 81.19". Read as latitude then longitude, the order
//: used by Google Maps and by most geotagged field records.
const COORDS = /^\s*(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)\s*$/

//: Nominatim allows one request per second; a little margin on top.
const MIN_INTERVAL_MS = 1100

export function parseCoordinates(text) {
  const m = COORDS.exec(text)
  if (!m) return null
  let lat = Number(m[1])
  let lon = Number(m[2])
  // A first number outside latitude's range can only be a longitude, so the
  // pair was typed the other way round. Swap rather than reject.
  if (Math.abs(lat) > 90 && Math.abs(lon) <= 90) [lat, lon] = [lon, lat]
  if (Math.abs(lat) > 90 || Math.abs(lon) > 180) return null
  return { lat, lon }
}

export default function SearchBox({ onSelect }) {
  const [text, setText] = useState('')
  const [results, setResults] = useState(null)
  const [status, setStatus] = useState('idle') // idle | searching | empty
  const lastRequestRef = useRef(0)

  function choose(place) {
    onSelect({ ...place })
    setResults(null)
    setStatus('idle')
  }

  async function submit(e) {
    e.preventDefault()
    const q = text.trim()
    if (!q || status === 'searching') return

    const coords = parseCoordinates(q)
    if (coords) {
      choose({
        ...coords,
        bbox: null,
        label: `${coords.lat.toFixed(5)}, ${coords.lon.toFixed(5)}`,
      })
      return
    }

    const wait = lastRequestRef.current + MIN_INTERVAL_MS - Date.now()
    if (wait > 0) await new Promise((resolve) => setTimeout(resolve, wait))
    lastRequestRef.current = Date.now()

    setStatus('searching')
    setResults(null)
    const rows = await geocode(q)
    if (rows.length === 0) {
      setStatus('empty')
      return
    }
    // One match needs no choosing.
    if (rows.length === 1) {
      choose(rows[0])
      return
    }
    setResults(rows)
    setStatus('idle')
  }

  return (
    <form onSubmit={submit} style={styles.wrap} role="search">
      <input
        type="search"
        value={text}
        onChange={(e) => {
          setText(e.target.value)
          if (status === 'empty') setStatus('idle')
        }}
        onKeyDown={(e) => {
          if (e.key === 'Escape') setResults(null)
        }}
        placeholder="Search a place, or paste coordinates (lat, lon)"
        aria-label="Search for a place or coordinates"
        style={styles.input}
      />
      <button type="submit" style={styles.button} disabled={status === 'searching'}>
        {status === 'searching' ? 'Searching...' : 'Search'}
      </button>

      {status === 'empty' && (
        <div style={styles.message}>
          No places found. Try another name, or paste coordinates like 26.93, 81.19.
        </div>
      )}

      {results && (
        <div style={styles.list} role="listbox">
          {results.map((r, i) => (
            <button
              key={`${r.lat},${r.lon},${i}`}
              type="button"
              onClick={() => choose(r)}
              style={styles.item}
            >
              {r.label}
            </button>
          ))}
          {/* Nominatim's usage policy requires attribution for its results. */}
          <div style={styles.attribution}>Search by OpenStreetMap Nominatim</div>
        </div>
      )}
    </form>
  )
}

const styles = {
  wrap: { position: 'relative', display: 'flex', gap: 6 },
  input: {
    flex: 1,
    minWidth: 0,
    fontSize: 13,
    padding: '9px 12px',
    color: 'var(--text-primary)',
    background: 'var(--bg-surface)',
    border: '1px solid var(--border-subtle)',
    borderRadius: 'var(--radius-md)',
    outline: 'none',
    fontFamily: 'inherit',
  },
  button: {
    fontSize: 13,
    fontWeight: 600,
    padding: '9px 14px',
    color: '#fff',
    background: 'var(--accent)',
    border: 'none',
    borderRadius: 'var(--radius-md)',
    cursor: 'pointer',
    whiteSpace: 'nowrap',
    fontFamily: 'inherit',
  },
  message: {
    position: 'absolute',
    top: 'calc(100% + 6px)',
    left: 0,
    right: 0,
    zIndex: 20,
    padding: '9px 12px',
    fontSize: 12.5,
    color: 'var(--text-secondary)',
    background: 'var(--bg-elevated)',
    border: '1px solid var(--border-subtle)',
    borderRadius: 'var(--radius-md)',
  },
  list: {
    position: 'absolute',
    top: 'calc(100% + 6px)',
    left: 0,
    right: 0,
    zIndex: 20,
    display: 'flex',
    flexDirection: 'column',
    maxHeight: 280,
    overflowY: 'auto',
    background: 'var(--bg-elevated)',
    border: '1px solid var(--border-active)',
    borderRadius: 'var(--radius-md)',
    boxShadow: '0 10px 30px rgba(0,0,0,0.5)',
  },
  item: {
    textAlign: 'left',
    padding: '9px 12px',
    fontSize: 12.5,
    lineHeight: 1.4,
    color: 'var(--text-primary)',
    background: 'transparent',
    border: 'none',
    borderBottom: '1px solid var(--border-subtle)',
    cursor: 'pointer',
    fontFamily: 'inherit',
  },
  attribution: {
    padding: '6px 12px',
    fontSize: 10.5,
    color: 'var(--text-muted)',
  },
}
