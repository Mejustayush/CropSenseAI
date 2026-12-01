import React, { useEffect, useState } from 'react'

import { fetchClasses } from './api'
import { cropColor } from './cropColors'

/**
 * HelpModal.jsx
 * A short, plain guide to using the app, opened from the header and shown once
 * on a first visit.
 *
 * It exists because the most common problems people hit were not bugs: drawing
 * outside the supported regions, reading a Rabi 2023-24 prediction against
 * today's imagery, and expecting a crop the model was never trained on (a poppy
 * field near Barabanki came back as mustard). Each of those is answered here
 * before it happens.
 *
 * Crop lists are fetched from the server per model rather than written here, so
 * the guide cannot drift out of date when a model is retrained or added.
 */
export default function HelpModal({ open, onClose, models, season, limits }) {
  // model id -> list of crop names, or false when the list could not be loaded
  const [crops, setCrops] = useState({})

  useEffect(() => {
    if (!open) return undefined
    function onKey(e) {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])

  useEffect(() => {
    if (!open || !models?.length) return undefined
    let cancelled = false
    models.forEach((m) => {
      if (crops[m.id] !== undefined) return
      fetchClasses(m.id)
        .then((d) => {
          if (!cancelled) {
            setCrops((prev) => ({ ...prev, [m.id]: d.classes.map((c) => c.name) }))
          }
        })
        .catch(() => {
          if (!cancelled) setCrops((prev) => ({ ...prev, [m.id]: false }))
        })
    })
    return () => {
      cancelled = true
    }
    // `crops` is read only to skip lists already fetched, not to trigger a fetch.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, models])

  if (!open) return null

  const maxKm2 = limits ? (limits.max_area_m2 / 1e6).toFixed(1) : '1.0'

  return (
    <div style={styles.backdrop} onClick={onClose} role="presentation">
      <div
        style={styles.dialog}
        role="dialog"
        aria-modal="true"
        aria-labelledby="help-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div style={styles.head}>
          <h2 id="help-title" style={styles.title}>
            How to use CropSense AI
          </h2>
          <button onClick={onClose} style={styles.close} aria-label="Close guide">
            ✕
          </button>
        </div>

        <ol style={styles.steps}>
          <li style={styles.step}>
            <strong>Find your field.</strong> Search a place name or paste coordinates such
            as <code style={styles.code}>26.93, 81.19</code> in the search bar, or zoom in on
            the map. The location button at the top right of the map jumps to where you are.
          </li>
          <li style={styles.step}>
            <strong>Check it is covered.</strong> Click <em>Coverage</em> to see where the
            models work. Fields outside those areas are not classified.
          </li>
          <li style={styles.step}>
            <strong>Draw the field.</strong> Choose <em>Polygon</em> and click each corner,
            then click the first point to close the shape, or choose <em>Rectangle</em>.
            Fields can be up to {maxKm2} km². Use <em>Edit</em> to drag the corners.
          </li>
          <li style={styles.step}>
            <strong>Classify.</strong> Click <em>Classify crop</em>. The first request can
            take up to a minute while the server wakes up.
          </li>
          <li style={styles.step}>
            <strong>Read the result.</strong> You get the most likely crop, how confident the
            model is, and a cell by cell breakdown for fields with more than one crop.
          </li>
        </ol>

        <h3 style={styles.sub}>Good to know</h3>
        <ul style={styles.notes}>
          <li style={styles.note}>
            The map shows today's imagery, but predictions describe{' '}
            <strong>{season?.label ?? 'the training season'}</strong>. A field that has
            changed since then will not match what you see.
          </li>
          <li style={styles.note}>
            Each model can only name the crops it was trained on, listed below. A crop
            outside its list is matched to the closest crop it knows.
          </li>
          <li style={styles.note}>
            <em>Automatic</em> uses the model trained for the region you draw in. Picking a
            model yourself is optional.
          </li>
          <li style={styles.note}>
            Water, forest and built up areas are refused rather than guessed.
          </li>
          <li style={styles.note}>
            This is an early version and has not yet been fully validated against field
            data.
          </li>
        </ul>

        {models?.length > 0 && (
          <>
            <h3 style={styles.sub}>Regions and the crops each model knows</h3>
            {models.map((m) => (
              <div key={m.id} style={styles.model}>
                <div style={styles.modelHead}>
                  <span style={styles.modelName}>{m.region_name}</span>
                  <span style={styles.modelMeta}>
                    {m.n_classes} crops
                    {m.cv_scores?.accuracy
                      ? ` · ${(m.cv_scores.accuracy * 100).toFixed(0)}% validation accuracy`
                      : ''}
                  </span>
                </div>
                <div style={styles.chips}>
                  {crops[m.id] === undefined && (
                    <span style={styles.muted}>Loading crops...</span>
                  )}
                  {crops[m.id] === false && (
                    <span style={styles.muted}>Crop list unavailable right now.</span>
                  )}
                  {Array.isArray(crops[m.id]) &&
                    crops[m.id].map((name) => (
                      <span key={name} style={styles.chip}>
                        <span style={{ ...styles.dot, background: cropColor(name) }} />
                        {name}
                      </span>
                    ))}
                </div>
              </div>
            ))}
          </>
        )}

        <button onClick={onClose} style={styles.primary}>
          Got it
        </button>
      </div>
    </div>
  )
}

const styles = {
  backdrop: {
    position: 'fixed',
    inset: 0,
    zIndex: 1000,
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    padding: 16,
    background: 'rgba(0, 0, 0, 0.62)',
  },
  dialog: {
    width: '100%',
    maxWidth: 720,
    maxHeight: 'calc(100vh - 32px)',
    overflowY: 'auto',
    padding: '20px 22px',
    color: 'var(--text-primary)',
    background: 'var(--bg-surface)',
    border: '1px solid var(--border-active)',
    borderRadius: 'var(--radius-md)',
    boxShadow: '0 20px 60px rgba(0, 0, 0, 0.6)',
  },
  head: { display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12 },
  title: { margin: 0, fontSize: 19, fontWeight: 700 },
  close: {
    fontSize: 15,
    padding: '4px 9px',
    color: 'var(--text-secondary)',
    background: 'transparent',
    border: '1px solid var(--border-subtle)',
    borderRadius: 'var(--radius-sm)',
    cursor: 'pointer',
  },
  steps: { margin: '16px 0 4px', paddingLeft: 20 },
  step: { marginBottom: 10, fontSize: 13.5, lineHeight: 1.55, color: 'var(--text-secondary)' },
  sub: {
    margin: '18px 0 8px',
    fontSize: 12,
    fontWeight: 700,
    letterSpacing: '0.06em',
    textTransform: 'uppercase',
    color: 'var(--text-muted)',
  },
  notes: { margin: 0, paddingLeft: 20 },
  note: { marginBottom: 7, fontSize: 13, lineHeight: 1.5, color: 'var(--text-secondary)' },
  code: {
    fontFamily: 'var(--font-mono)',
    fontSize: 12,
    padding: '1px 5px',
    background: 'var(--bg-elevated)',
    borderRadius: 4,
  },
  model: {
    marginBottom: 10,
    padding: '10px 12px',
    background: 'var(--bg-elevated)',
    border: '1px solid var(--border-subtle)',
    borderRadius: 'var(--radius-md)',
  },
  modelHead: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'baseline',
    justifyContent: 'space-between',
    gap: 8,
    marginBottom: 8,
  },
  modelName: { fontSize: 13.5, fontWeight: 600 },
  modelMeta: { fontSize: 12, color: 'var(--text-muted)' },
  chips: { display: 'flex', flexWrap: 'wrap', gap: 6 },
  chip: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 6,
    padding: '3px 9px',
    fontSize: 12,
    color: 'var(--text-primary)',
    background: 'var(--bg-surface)',
    border: '1px solid var(--border-subtle)',
    borderRadius: 999,
  },
  dot: { width: 8, height: 8, borderRadius: '50%', flexShrink: 0 },
  muted: { fontSize: 12, color: 'var(--text-muted)' },
  primary: {
    display: 'block',
    marginTop: 18,
    marginLeft: 'auto',
    padding: '9px 20px',
    fontSize: 13.5,
    fontWeight: 600,
    color: '#fff',
    background: 'var(--accent)',
    border: 'none',
    borderRadius: 'var(--radius-md)',
    cursor: 'pointer',
  },
}
