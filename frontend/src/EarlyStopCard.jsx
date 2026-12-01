import React from 'react'

/**
 * Shown when the backend refused the area before running any model.
 *
 * This is a 200, not an error: the pipeline worked correctly and the correct
 * outcome was "I will not answer this". The card explains why and what to do
 * instead, because a refusal the user cannot act on is just a dead end.
 */

const REASONS = {
  out_of_region: {
    icon: '🌍',
    title: 'Outside the supported region',
    action:
      'Draw inside the dashed boundary on the map. Use the “Region” button to zoom to it.',
  },
  non_cropland: {
    icon: '🚫',
    title: 'This is not farmland',
    action: 'Draw over a cultivated field - the model only classifies crops.',
  },
  no_data: {
    icon: '🛰',
    title: 'No satellite data here',
    action:
      'No usable satellite coverage was found for this location in the selected season. Try a nearby field.',
  },
}

const pct = (v) => `${(v * 100).toFixed(0)}%`

export default function EarlyStopCard({ result, regions }) {
  const { stop_reason, land_cover, area_m2, centroid, processing_ms } = result
  const reason = REASONS[stop_reason] ?? REASONS.non_cropland

  const fractions = Object.entries(land_cover?.class_fractions ?? {})
    .filter(([, v]) => v > 0.01)
    .sort((a, b) => b[1] - a[1])

  return (
    <div style={styles.stack}>
      <section style={styles.card}>
        <div style={styles.icon}>{reason.icon}</div>
        <h2 style={styles.title}>{reason.title}</h2>

        {/* The server writes this message for the user; render it verbatim. */}
        <p style={styles.message}>{land_cover?.message}</p>

        <div style={styles.actionBox}>
          <strong style={styles.actionLabel}>What to do</strong>
          <p style={styles.actionText}>{reason.action}</p>
        </div>
      </section>

      {/* The land-cover mixture is the evidence behind the refusal. Showing it
          turns "no" into something the user can verify and argue with. */}
      {/* Suppressed when the modal label is not well supported by the pixels.
          A 98% bar next to a label Dynamic World only gave 0.37 probability to
          presents a guess as a measurement, and over a channelized urban river
          that guess is "built-up" with no water at all. The written message
          already explains the uncertainty; a confident bar would contradict it. */}
      {land_cover?.low_support && (
        <section style={styles.card}>
          <h3 style={styles.sectionTitle}>Why no figure is shown</h3>
          <p style={styles.message}>
            The satellite land-cover classifier was not confident here
            {land_cover.dw_support != null
              ? ` (${pct(land_cover.dw_support)} support for its own best guess)`
              : ''}
            , so quoting a percentage would overstate what it actually knows.
            This is common over water with built-up banks and inside dense
            cities.
          </p>
        </section>
      )}

      {fractions.length > 0 && !land_cover?.low_support && (
        <section style={styles.card}>
          <div style={styles.cardLabel}>What was detected here</div>
          <div style={styles.mixBar}>
            {fractions.map(([name, v]) => (
              <div
                key={name}
                title={`${LABELS[name] ?? name}: ${pct(v)}`}
                style={{ width: `${v * 100}%`, background: COLORS[name] ?? '#6b7280' }}
              />
            ))}
          </div>
          <div style={styles.legend}>
            {fractions.slice(0, 5).map(([name, v]) => (
              <div key={name} style={styles.legendRow}>
                <span style={{ ...styles.dot, background: COLORS[name] ?? '#6b7280' }} />
                <span style={styles.legendName}>{LABELS[name] ?? name}</span>
                <span style={styles.legendPct}>{pct(v)}</span>
              </div>
            ))}
          </div>
        </section>
      )}

      {stop_reason === 'out_of_region' && regions?.regions?.length > 0 && (
        <section style={styles.card}>
          <div style={styles.cardLabel}>
            Supported areas · {regions.count}
          </div>
          {regions.regions.map((r) => (
            <p key={r.model_id} style={styles.note}>
              <strong>{r.name}</strong>
              {r.placeholder && <span style={styles.placeholderTag}> placeholder</span>}
              <br />
              {r.bbox[1].toFixed(1)}° to {r.bbox[3].toFixed(1)}° N,{' '}
              {r.bbox[0].toFixed(1)}° to {r.bbox[2].toFixed(1)}° E · {r.classes} crops
            </p>
          ))}
          <p style={styles.noteSub}>
            Each model was trained only on fields inside its own box. Elsewhere it
            would still return a confident-looking answer, which would mislead - so coverage grows by training a model for a new region, not by
            stretching an existing one.
          </p>
        </section>
      )}

      <section style={styles.card}>
        <div style={styles.cardLabel}>Run details</div>
        <dl style={styles.meta}>
          <Row k="Area" v={`${(area_m2 / 1e4).toFixed(2)} ha`} />
          <Row k="Centre" v={`${centroid.lat.toFixed(4)}, ${centroid.lon.toFixed(4)}`} />
          <Row k="Stopped after" v={`${processing_ms} ms`} />
        </dl>
      </section>
    </div>
  )
}

const COLORS = {
  water: '#3b82f6',
  trees: '#16a34a',
  grass: '#84cc16',
  flooded_vegetation: '#06b6d4',
  crops: '#eab308',
  shrub_and_scrub: '#a3a380',
  built: '#ef4444',
  bare: '#a8a29e',
  snow_and_ice: '#e0f2fe',
}

const LABELS = {
  water: 'Water',
  trees: 'Trees',
  grass: 'Grassland',
  flooded_vegetation: 'Wetland',
  crops: 'Cropland',
  shrub_and_scrub: 'Shrub',
  built: 'Built-up',
  bare: 'Bare ground',
  snow_and_ice: 'Snow and ice',
}

function Row({ k, v }) {
  return (
    <div style={styles.metaRow}>
      <dt style={styles.metaKey}>{k}</dt>
      <dd style={styles.metaVal}>{v}</dd>
    </div>
  )
}

const styles = {
  stack: { display: 'flex', flexDirection: 'column', gap: 10 },
  card: {
    padding: 16,
    background: 'var(--bg-surface)',
    border: '1px solid var(--border-subtle)',
    borderRadius: 'var(--radius-md)',
  },
  icon: { fontSize: 30, marginBottom: 8 },
  title: { margin: '0 0 8px', fontSize: 17, fontWeight: 600 },
  message: { margin: '0 0 14px', fontSize: 13, lineHeight: 1.65, color: 'var(--text-secondary)' },
  actionBox: {
    padding: 10,
    background: 'var(--accent-glow)',
    borderRadius: 'var(--radius-sm)',
  },
  actionLabel: { fontSize: 11, color: 'var(--text-accent)' },
  actionText: { margin: '4px 0 0', fontSize: 12, lineHeight: 1.6, color: 'var(--text-secondary)' },
  cardLabel: {
    fontSize: 10,
    fontWeight: 600,
    letterSpacing: '0.07em',
    textTransform: 'uppercase',
    color: 'var(--text-muted)',
    marginBottom: 10,
  },
  mixBar: {
    display: 'flex',
    height: 8,
    borderRadius: 4,
    overflow: 'hidden',
    background: 'var(--bg-elevated)',
    marginBottom: 10,
  },
  legend: { display: 'flex', flexDirection: 'column', gap: 5 },
  legendRow: { display: 'flex', alignItems: 'center', gap: 8, fontSize: 12 },
  dot: { width: 8, height: 8, borderRadius: '50%', flexShrink: 0 },
  legendName: { flex: 1, color: 'var(--text-secondary)' },
  legendPct: { fontFamily: 'var(--font-mono)', color: 'var(--text-primary)' },
  note: { margin: '0 0 8px', fontSize: 13, lineHeight: 1.6, color: 'var(--text-secondary)' },
  noteSub: { margin: '8px 0 0', fontSize: 12, lineHeight: 1.6, color: 'var(--text-muted)' },
  placeholderTag: {
    marginLeft: 6,
    padding: '1px 5px',
    fontSize: 9,
    fontWeight: 700,
    textTransform: 'uppercase',
    color: 'var(--warning)',
    background: 'rgba(251,191,36,0.15)',
    borderRadius: 3,
  },
  meta: { margin: 0 },
  metaRow: { display: 'flex', justifyContent: 'space-between', padding: '4px 0', fontSize: 12 },
  metaKey: { margin: 0, color: 'var(--text-muted)' },
  metaVal: { margin: 0, fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)' },
}
