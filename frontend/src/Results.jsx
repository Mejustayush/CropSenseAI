import React from 'react'
import {
  Bar,
  BarChart,
  Cell as RCell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import { cropColor } from './cropColors'
import { cropAlias, cropLabel } from './cropNames'

/**
 * Prediction dashboard.
 *
 * The design rule here: never present a low-confidence guess as an answer. This
 * head is heavily Wheat-dominated (macro-F1 ~26%), so when it abstains or when
 * uncertainty is high, that fact is the headline rather than a footnote.
 */

const TRUST_STYLE = {
  high: { color: 'var(--success)', bg: 'rgba(52,211,153,0.12)', label: 'High confidence' },
  medium: { color: 'var(--warning)', bg: 'rgba(251,191,36,0.12)', label: 'Moderate confidence' },
  low: { color: 'var(--danger)', bg: 'rgba(248,113,113,0.12)', label: 'Low confidence' },
}


const pct = (v) => `${(v * 100).toFixed(1)}%`

export default function Results({ result }) {
  const {
    prediction,
    probabilities,
    uncertainty,
    land_cover,
    cells,
    model,
    warnings,
    alternatives,
  } =
    result
  const similar = result.similarity

  const trust = TRUST_STYLE[uncertainty?.trust ?? 'medium']

  const bars = Object.entries(probabilities ?? {})
    .map(([name, value]) => ({ name, value }))
    .sort((a, b) => b.value - a.value)
    .slice(0, 6)

  // Cell class tally, so a mixed field is summarised rather than left as 40 dots.
  const cellTally = cells?.reduce((acc, c) => {
    acc[c.class] = (acc[c.class] || 0) + 1
    return acc
  }, {})

  return (
    <div style={styles.stack}>
      {/* ── Headline ────────────────────────────────────────────────────── */}
      <section style={styles.card}>
        {prediction.abstained ? (
          <>
            <div style={{ ...styles.badge, ...styles.badgeAbstain }}>Uncertain</div>
            <h2 style={styles.abstainTitle}>Not confident enough to name a crop</h2>
            <p style={styles.abstainBody}>
              The most likely class is <strong>{prediction.class}</strong> at only{' '}
              {pct(prediction.confidence)}. With ten possible crops that is close to a
              guess, so it is reported as uncertain rather than as an answer.
            </p>
          </>
        ) : (
          <>
            <div style={styles.cardLabel}>Predicted crop</div>
            <div style={styles.cropRow}>
              <span
                style={{
                  ...styles.cropDot,
                  background: cropColor(prediction.class),
                }}
              />
              <h2 style={styles.cropName}>{cropLabel(prediction.class)}</h2>
            {cropAlias(prediction.class) && (
              // Datasets name the same crop differently. A reviewer who expected
              // "green pea" read a correct "Pea" as a wrong answer.
              <div style={styles.cropAlias}>also called {cropAlias(prediction.class)}</div>
            )}
            </div>
            <div style={styles.confBarTrack}>
              <div
                style={{
                  ...styles.confBarFill,
                  width: `${prediction.confidence * 100}%`,
                  background: trust.color,
                }}
              />
            </div>
            <div style={styles.confRow}>
              <span style={{ color: trust.color }}>{pct(prediction.confidence)}</span>
              <span style={{ ...styles.trustPill, color: trust.color, background: trust.bg }}>
                {trust.label}
              </span>
            </div>
          </>
        )}
      </section>

      {/* ── Uncertainty ─────────────────────────────────────────────────── */}
      {uncertainty && (
        <section style={styles.card}>
          <div style={styles.cardLabel}>Uncertainty</div>
          <div style={styles.metricGrid}>
            <Metric
              label="Entropy"
              value={pct(uncertainty.entropy)}
              hint="How spread out the probabilities are. 100% means every crop is equally likely."
              tone={uncertainty.entropy > 0.75 ? 'bad' : uncertainty.entropy > 0.5 ? 'warn' : 'good'}
            />
            <Metric
              label="Margin"
              value={pct(uncertainty.margin)}
              hint="Gap between the top two crops. A small gap means a near-tie."
              tone={uncertainty.margin < 0.1 ? 'bad' : uncertainty.margin < 0.25 ? 'warn' : 'good'}
            />
            {uncertainty.ood_distance != null && (
              <Metric
                label="Novelty"
                value={uncertainty.ood_distance.toFixed(2)}
                hint="Distance from the training data. A high value means this field is unlike anything the model learned from."
                tone={uncertainty.ood_distance > 6 ? 'bad' : uncertainty.ood_distance > 4 ? 'warn' : 'good'}
              />
            )}
          </div>
        </section>
      )}

      {/* ── Probabilities ───────────────────────────────────────────────── */}
      {bars.length > 0 && (
        <section style={styles.card}>
          <div style={styles.cardLabel}>Most likely crops</div>
          <ResponsiveContainer width="100%" height={Math.max(140, bars.length * 30)}>
            <BarChart data={bars} layout="vertical" margin={{ left: 4, right: 20 }}>
              <XAxis type="number" domain={[0, 1]} hide />
              {/* 104px could not hold "Other Hay/Non Alfalfa", so the label
                  wrapped onto the bars and the two overlapped. The US head has
                  several names this long, and truncating hides which crop a bar
                  belongs to, so the axis is widened and the chart given more
                  room instead. */}
              <YAxis
                type="category"
                dataKey="name"
                width={132}
                tick={{ fill: 'var(--text-secondary)', fontSize: 11 }}
                axisLine={false}
                tickLine={false}
              />
              <Tooltip
                formatter={(v) => pct(v)}
                contentStyle={{
                  background: 'var(--bg-elevated)',
                  border: '1px solid var(--border-subtle)',
                  borderRadius: 8,
                  fontSize: 12,
                }}
                cursor={{ fill: 'rgba(255,255,255,0.03)' }}
              />
              <Bar dataKey="value" radius={[0, 4, 4, 0]} barSize={14}>
                {bars.map((b) => (
                  <RCell key={b.name} fill={cropColor(b.name)} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </section>
      )}

      {/* ── Field composition ───────────────────────────────────────────── */}
      {cellTally && Object.keys(cellTally).length > 0 && (
        <section style={styles.card}>
          <div style={styles.cardLabel}>
            Field breakdown · {cells.length} cells
          </div>
          {Object.keys(cellTally).length === 1 ? (
            <p style={styles.note}>
              The whole field classified as a single crop. Hover the map to inspect
              individual cells.
            </p>
          ) : (
            <p style={styles.note}>
              This field is not uniform - {Object.keys(cellTally).length} different crops
              were detected across it. Hover the map to inspect cells.
            </p>
          )}
          <div style={styles.tallyList}>
            {Object.entries(cellTally)
              .sort((a, b) => b[1] - a[1])
              .map(([name, count]) => (
                <div key={name} style={styles.tallyRow}>
                  <span
                    style={{ ...styles.cropDotSm, background: cropColor(name) }}
                  />
                  <span style={styles.tallyName}>{name}</span>
                  <span style={styles.tallyCount}>
                    {((count / cells.length) * 100).toFixed(0)}%
                  </span>
                </div>
              ))}
          </div>
        </section>
      )}

      {/* ── Land cover ──────────────────────────────────────────────────── */}
      {land_cover && (
        <section style={styles.card}>
          <div style={styles.cardLabel}>Land cover screening</div>
          <div style={styles.lcRow}>
            <span style={{ ...styles.cropDotSm, background: land_cover.color }} />
            <span style={styles.lcLabel}>{land_cover.dw_label}</span>
            <span style={styles.lcPct}>{pct(land_cover.crop_fraction)} farmland</span>
          </div>
          {Object.keys(land_cover.class_fractions ?? {}).length > 0 && (
            <div style={styles.mixBar}>
              {Object.entries(land_cover.class_fractions)
                .filter(([, v]) => v > 0.01)
                .sort((a, b) => b[1] - a[1])
                .map(([name, v]) => (
                  <div
                    key={name}
                    title={`${name}: ${pct(v)}`}
                    style={{ width: `${v * 100}%`, background: DW_COLOR[name] ?? '#6b7280' }}
                  />
                ))}
            </div>
          )}
        </section>
      )}

      {/* ── Similar fields ──────────────────────────────────────────────── */}
      {/* A second opinion, drawn from ground truth rather than from the head's
          own decision boundary. With a ~62%-accurate model, five nearest
          labelled fields agreeing is real evidence; disagreeing tells the user
          something the confidence number alone would not. */}
      {similar?.length > 0 && (
        <section style={styles.card}>
          <div style={styles.cardLabel}>Similar real fields</div>
          {(() => {
            const agreeing = similar.filter((s) => s.class === prediction.class).length
            const frac = agreeing / similar.length
            const verdict =
              frac >= 0.6
                ? { text: 'Ground truth supports this', color: 'var(--success)' }
                : frac >= 0.3
                  ? { text: 'Ground truth is mixed', color: 'var(--warning)' }
                  : { text: 'Ground truth disagrees', color: 'var(--danger)' }
            return (
              <p style={{ ...styles.note, color: verdict.color }}>
                {verdict.text} - {agreeing} of {similar.length} nearest labelled
                fields are {prediction.class}.
              </p>
            )
          })()}
          <div style={styles.tallyList}>
            {similar.map((s, i) => (
              <div key={i} style={styles.tallyRow}>
                <span
                  style={{ ...styles.cropDotSm, background: cropColor(s.class) }}
                />
                <span style={styles.tallyName}>{s.class}</span>
                <span style={styles.tallyCount}>{s.score.toFixed(3)}</span>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* ── Warnings ────────────────────────────────────────────────────── */}
      {warnings?.length > 0 && (
        <section style={{ ...styles.card, ...styles.warnCard }}>
          <div style={styles.cardLabel}>Caveats</div>
          <ul style={styles.warnList}>
            {warnings.map((w, i) => (
              <li key={i} style={styles.warnItem}>
                {w}
              </li>
            ))}
          </ul>
        </section>
      )}

      {/* ── Provenance ──────────────────────────────────────────────────── */}
      {alternatives?.length > 0 && (
        <section style={styles.card}>
          <div style={styles.cardLabel}>Other models covering this field</div>
          <p style={styles.note}>
            More than one model is trained for this area. Each answers on its own,
            they are not combined. Agreement between them is a good sign,
            disagreement is worth knowing about.
          </p>
          {alternatives.map((a) => (
            <div key={a.model_id} style={styles.altRow}>
              <span style={styles.altRegion}>{a.region_name}</span>
              <span style={styles.altCrop}>
                <span style={{ ...styles.cropDotSm, background: cropColor(a.class) }} />
                {cropLabel(a.class)}
              </span>
              <span style={styles.altConfidence}>{pct(a.confidence)}</span>
            </div>
          ))}
        </section>
      )}

      <section style={styles.card}>
        <div style={styles.cardLabel}>Run details</div>
        <dl style={styles.meta}>
          <Row k="Model" v={model?.id ?? ' - '} />
          <Row k="Backbone" v={`${model?.backbone ?? ' - '} · ${model?.embed_dim ?? ' - '}d`} />
          <Row k="Area" v={`${(result.area_m2 / 1e4).toFixed(2)} ha`} />
          <Row
            k="Centre"
            v={`${result.centroid.lat.toFixed(4)}, ${result.centroid.lon.toFixed(4)}`}
          />
          <Row k="Time" v={`${result.processing_ms} ms`} />
        </dl>
      </section>
    </div>
  )
}

const DW_COLOR = {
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

const TONE = {
  good: 'var(--success)',
  warn: 'var(--warning)',
  bad: 'var(--danger)',
}

function Metric({ label, value, hint, tone }) {
  return (
    <div style={styles.metric} title={hint}>
      <div style={styles.metricLabel}>{label}</div>
      <div style={{ ...styles.metricValue, color: TONE[tone] }}>{value}</div>
    </div>
  )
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
    padding: 14,
    background: 'var(--bg-surface)',
    border: '1px solid var(--border-subtle)',
    borderRadius: 'var(--radius-md)',
  },
  warnCard: {
    background: 'rgba(251,191,36,0.06)',
    borderColor: 'rgba(251,191,36,0.2)',
  },
  cropAlias: { marginTop: 2, fontSize: 12, color: 'var(--text-muted)' },
  note: { margin: '0 0 10px', fontSize: 12, lineHeight: 1.5, color: 'var(--text-secondary)' },
  altRow: {
    display: 'flex',
    alignItems: 'center',
    gap: 10,
    padding: '7px 0',
    borderTop: '1px solid var(--border-subtle)',
    fontSize: 12.5,
  },
  altRegion: { flex: 1, minWidth: 0, color: 'var(--text-secondary)' },
  altCrop: { display: 'inline-flex', alignItems: 'center', gap: 6, fontWeight: 600 },
  altConfidence: { fontVariantNumeric: 'tabular-nums', color: 'var(--text-secondary)' },
  cardLabel: {
    fontSize: 10,
    fontWeight: 600,
    letterSpacing: '0.07em',
    textTransform: 'uppercase',
    color: 'var(--text-muted)',
    marginBottom: 10,
  },
  badge: {
    display: 'inline-block',
    padding: '3px 8px',
    fontSize: 10,
    fontWeight: 700,
    letterSpacing: '0.06em',
    textTransform: 'uppercase',
    borderRadius: 4,
    marginBottom: 8,
  },
  badgeAbstain: { color: 'var(--warning)', background: 'rgba(251,191,36,0.15)' },
  abstainTitle: { margin: '0 0 8px', fontSize: 16, fontWeight: 600 },
  abstainBody: { margin: 0, fontSize: 13, lineHeight: 1.65, color: 'var(--text-secondary)' },
  cropRow: { display: 'flex', alignItems: 'center', gap: 10, marginBottom: 12 },
  cropDot: { width: 12, height: 12, borderRadius: '50%', flexShrink: 0 },
  cropDotSm: { width: 8, height: 8, borderRadius: '50%', flexShrink: 0 },
  cropName: { margin: 0, fontSize: 24, fontWeight: 700, letterSpacing: '-0.02em' },
  confBarTrack: {
    height: 6,
    background: 'var(--bg-elevated)',
    borderRadius: 3,
    overflow: 'hidden',
  },
  confBarFill: { height: '100%', borderRadius: 3, transition: 'width 0.4s ease' },
  confRow: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginTop: 8,
    fontSize: 13,
    fontWeight: 600,
  },
  trustPill: {
    padding: '3px 8px',
    fontSize: 10,
    fontWeight: 600,
    borderRadius: 999,
    textTransform: 'uppercase',
    letterSpacing: '0.04em',
  },
  metricGrid: { display: 'flex', gap: 8 },
  metric: {
    flex: 1,
    padding: '8px 10px',
    background: 'var(--bg-elevated)',
    borderRadius: 'var(--radius-sm)',
    cursor: 'help',
  },
  metricLabel: { fontSize: 10, color: 'var(--text-muted)', marginBottom: 3 },
  metricValue: { fontSize: 15, fontWeight: 600, fontFamily: 'var(--font-mono)' },
  note: { margin: '0 0 10px', fontSize: 12, lineHeight: 1.6, color: 'var(--text-secondary)' },
  tallyList: { display: 'flex', flexDirection: 'column', gap: 5 },
  tallyRow: { display: 'flex', alignItems: 'center', gap: 8, fontSize: 12 },
  tallyName: { flex: 1, color: 'var(--text-secondary)' },
  tallyCount: { fontFamily: 'var(--font-mono)', color: 'var(--text-primary)' },
  lcRow: { display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, marginBottom: 10 },
  lcLabel: { flex: 1, color: 'var(--text-secondary)' },
  lcPct: { fontFamily: 'var(--font-mono)', fontSize: 12 },
  mixBar: {
    display: 'flex',
    height: 6,
    borderRadius: 3,
    overflow: 'hidden',
    background: 'var(--bg-elevated)',
  },
  warnList: { margin: 0, paddingLeft: 16 },
  warnItem: { fontSize: 12, lineHeight: 1.6, color: 'var(--text-secondary)', marginBottom: 4 },
  meta: { margin: 0 },
  metaRow: { display: 'flex', justifyContent: 'space-between', padding: '4px 0', fontSize: 12 },
  metaKey: { margin: 0, color: 'var(--text-muted)' },
  metaVal: { margin: 0, fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)' },
}
