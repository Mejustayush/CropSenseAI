import React, { useState, useCallback, useEffect } from 'react'
import HelpModal from './HelpModal'
import MapView from './MapView'
import SearchBox from './SearchBox'
import Results from './Results'
import EarlyStopCard from './EarlyStopCard'
import {
  predictCrop,
  fetchLimits,
  fetchRegions,
  fetchReady,
  fetchSeason,
  fetchModels,
} from './api'

// Results-panel width bounds, in px. The minimum is the narrowest the
// probability chart stays readable at; the maximum stops the panel from
// squeezing the map into a strip you cannot draw a field on.
const PANEL_MIN = 320
const PANEL_MAX = 720
const PANEL_DEFAULT = 380

//: Below this width a side by side map and results panel leaves neither usable.
const NARROW_PX = 860

/** True on a narrow viewport. Styles here are inline objects, so a CSS media
 *  query cannot reach them and the breakpoint has to be observed in JS.
 *  matchMedia rather than a resize listener: it fires only when the breakpoint
 *  is actually crossed, not on every pixel of a drag or an address bar sliding
 *  away on a phone. */
function useIsNarrow() {
  const [narrow, setNarrow] = React.useState(
    () => typeof window !== 'undefined'
      && window.matchMedia(`(max-width: ${NARROW_PX}px)`).matches,
  )
  React.useEffect(() => {
    const mq = window.matchMedia(`(max-width: ${NARROW_PX}px)`)
    const onChange = (e) => setNarrow(e.matches)
    mq.addEventListener('change', onChange)
    setNarrow(mq.matches)
    return () => mq.removeEventListener('change', onChange)
  }, [])
  return narrow
}

export default function App() {
  const [polygon, setPolygon] = useState(null)
  const [areaM2, setAreaM2] = useState(null)
  const [areaError, setAreaError] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  // Server-supplied configuration. Fetched rather than hardcoded so the client
  // enforces exactly the limits the server will enforce - duplicating these as
  // JS constants is how the two drift and the user hits a rule the UI never
  // mentioned.
  const [limits, setLimits] = useState(null)
  const [regions, setRegions] = useState(null)
  const [season, setSeason] = useState(null)
  const [ready, setReady] = useState(null)
  const [models, setModels] = useState(null)
  // The API is on a free tier that sleeps after ~15 minutes idle, so the first
  // request of a visit can take up to a minute. Without saying so the page sits
  // on "Connecting…" and reads as broken - which is the worst possible first
  // impression for a link someone was sent to review.
  const [wakingUp, setWakingUp] = useState(false)
  // A place chosen in the search box, for the map to fly to.
  const [flyTarget, setFlyTarget] = useState(null)
  // Short-lived message from the map, such as why the locate button failed.
  const [notice, setNotice] = useState(null)
  // The guide opens by itself on a first visit only. Most people arriving from a
  // shared link have never seen the tool, and the questions it answers (why was
  // my field refused, why is this crop missing) came up before anyone found the
  // relevant controls.
  const [helpOpen, setHelpOpen] = useState(() => {
    try {
      return !localStorage.getItem('cropsense.helpSeen')
    } catch {
      return false
    }
  })
  const closeHelp = useCallback(() => {
    setHelpOpen(false)
    try {
      localStorage.setItem('cropsense.helpSeen', '1')
    } catch {
      /* private window: the guide simply shows again next visit */
    }
  }, [])
  // Area, perimeter and vertex count of the shape currently being drawn, as
  // Google Earth reports them. Knowing the size before committing is the whole
  // point: finding out at the end that a polygon breaks the size limit means
  // drawing the entire thing again.
  const [measure, setMeasure] = useState(null)
  // Set when the model that answered is not the one that was asked for.
  const [substitution, setSubstitution] = useState(null)
  // The exact polygon object a result was computed for. setPolygon replaces the
  // object on every draw, so reference equality is enough to tell "this result
  // describes what is currently on the map" from "this result is left over".
  // A belt and braces guard: showing an answer for a field the user has already
  // replaced is the single most misleading thing this interface could do.
  const [resultFor, setResultFor] = useState(null)
  const isNarrow = useIsNarrow()

  // Placeholder heads are deliberately absent from the picker. rabi_gse_v1 is
  // trained on random vectors and exists only to cover a thin margin that the
  // real Uttar Pradesh head's bounding box misses, so it still answers when
  // nothing else can - but offering it as a choice invites someone to select a
  // model that cannot tell them anything.
  const selectableModels = (models?.detail ?? []).filter((m) => !m.placeholder)
  // null = let the server route by geography, which is the right default.
  const [modelId, setModelId] = useState(null)

  // Width of the results column in px. The map is the working surface - you
  // draw on it - so it takes the remaining space rather than the other way
  // round. Persisted per browser because the right width depends on the
  // monitor, and re-dragging it every session is the kind of small friction
  // that makes a tool feel unfinished.
  const [panelWidth, setPanelWidth] = useState(() => {
    try {
      const saved = Number(localStorage.getItem('cropsense.panelWidth'))
      if (Number.isFinite(saved) && saved >= PANEL_MIN && saved <= PANEL_MAX) return saved
    } catch {
      /* private window, or site data blocked */
    }
    return PANEL_DEFAULT
  })
  const draggingRef = React.useRef(false)

  useEffect(() => {
    let cancelled = false
    // Only after a beat: a warm server answers in well under a second, and
    // flashing "waking up" at someone whose request already succeeded is noise.
    const slow = setTimeout(() => {
      if (!cancelled) setWakingUp(true)
    }, 2500)
    Promise.allSettled([
      fetchLimits(),
      fetchRegions(),
      fetchSeason(),
      fetchReady(),
      fetchModels(),
    ]).then(
      ([l, r, s, rd, m]) => {
        if (cancelled) return
        if (l.status === 'fulfilled') setLimits(l.value)
        if (r.status === 'fulfilled') setRegions(r.value)
        if (s.status === 'fulfilled') setSeason(s.value)
        if (rd.status === 'fulfilled') setReady(rd.value)
        if (m.status === 'fulfilled') setModels(m.value)
        setWakingUp(false)
      },
    )
    return () => {
      cancelled = true
      clearTimeout(slow)
    }
  }, [])

  const handleMeasure = useCallback((m) => setMeasure(m), [])

  useEffect(() => {
    if (!notice) return undefined
    const t = setTimeout(() => setNotice(null), notice.kind === 'error' ? 9000 : 6000)
    return () => clearTimeout(t)
  }, [notice])

  const handlePolygonDrawn = useCallback(
    (geometry, area) => {
      setResult(null)
      setResultFor(null)
      setError(null)
      setPolygon(geometry)
      setAreaM2(area)

      // Mirror the server rules for instant feedback. The server re-checks.
      if (limits && area > limits.max_area_m2) {
        setAreaError(
          `${(area / 1e6).toFixed(3)} km² exceeds the ${(
            limits.max_area_m2 / 1e6
          ).toFixed(1)} km² limit. Draw a smaller field.`,
        )
      } else if (limits && area < limits.min_area_m2) {
        setAreaError(
          `${area.toFixed(0)} m² is below the ${limits.min_area_m2.toFixed(
            0,
          )} m² minimum. Satellite pixels are 10 m across.`,
        )
      } else {
        setAreaError('')
      }
    },
    [limits],
  )

  async function handlePredict() {
    if (!polygon || areaError || loading) return
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const r = await predictCrop(polygon, { modelId })
      setResult(r)
      setResultFor(polygon)

      // A chosen model that does not cover the polygon is substituted rather
      // than refused, and that is now said at the top of the results.
      //
      // The selector then goes back to Automatic. It used to be pinned to the
      // model that answered, which quietly ended automatic routing for the rest
      // of the session: every later field, in any region, was sent to that one
      // model and substituted again. That is what made Automatic look like it
      // never switched to the right model for a new location.
      const used = r?.model?.id
      if (modelId && used && used !== modelId) {
        const askedFor = (models?.detail ?? []).find((m) => m.id === modelId)
        const usedModel = (models?.detail ?? []).find((m) => m.id === used)
        setSubstitution({
          askedName: askedFor?.region_name ?? modelId,
          usedName: usedModel?.region_name ?? used,
        })
        setModelId(null)
      } else {
        setSubstitution(null)
      }
    } catch (e) {
      setError(e)
    } finally {
      setLoading(false)
    }
  }

  function handleClear() {
    setPolygon(null)
    setAreaM2(null)
    setAreaError('')
    setResult(null)
    setResultFor(null)
    setError(null)
    setSubstitution(null)
  }

  // Drag is bound to the window, not the handle: a fast drag outruns the
  // 6 px handle and the pointer leaves it, which would strand the panel
  // mid-resize if the listeners lived on the element.
  useEffect(() => {
    function onMove(e) {
      if (!draggingRef.current) return
      e.preventDefault()
      const next = Math.min(PANEL_MAX, Math.max(PANEL_MIN, window.innerWidth - e.clientX - 12))
      setPanelWidth(next)
    }
    function onUp() {
      if (!draggingRef.current) return
      draggingRef.current = false
      document.body.style.cursor = ''
      document.body.style.userSelect = ''
      setPanelWidth((w) => {
        try {
          localStorage.setItem('cropsense.panelWidth', String(w))
        } catch {
          /* not fatal - the layout simply resets next session */
        }
        return w
      })
    }
    window.addEventListener('mousemove', onMove)
    window.addEventListener('mouseup', onUp)
    return () => {
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('mouseup', onUp)
    }
  }, [])

  function startDrag(e) {
    e.preventDefault()
    draggingRef.current = true
    document.body.style.cursor = 'col-resize'
    document.body.style.userSelect = 'none'
  }

  function snapPanel(px) {
    setPanelWidth(px)
    try {
      localStorage.setItem('cropsense.panelWidth', String(px))
    } catch {
      /* see above */
    }
  }

  const canPredict = polygon && !areaError && !loading
  // Never render a result computed for a different shape.
  const liveResult = result && resultFor === polygon ? result : null
  // Two independent reasons the service can be less than fully live, and they
  // need separate banners. Collapsing them into `status !== 'ready'` told the
  // user "Earth Engine is not enabled" whenever the head was a placeholder -
  // blaming a subsystem that was working perfectly and sending anyone
  // debugging it in exactly the wrong direction.
  const checks = ready?.checks ?? {}
  const eeSynthetic =
    /synthetic/i.test(checks.backbone ?? '') || /^disabled/i.test(checks.earth_engine ?? '')
  // Only when EVERY deployed head is a placeholder. The /ready string lists all
  // installed bundles, so testing it for the word "placeholder" flagged the
  // whole application the moment one placeholder existed alongside three real
  // heads - telling a reviewer the crop name is meaningless while the system
  // was in fact answering from a model with 63% measured accuracy. A prediction
  // that genuinely comes from the placeholder still says so: the response
  // carries its own warning, which is per-answer and therefore always true.
  const deployed = models?.detail ?? []
  const isPlaceholderModel =
    deployed.length > 0
      ? deployed.every((m) => m.placeholder)
      : /placeholder/i.test(checks.models ?? '')
  const isSynthetic = eeSynthetic || isPlaceholderModel

  return (
    <div style={styles.root}>
      <header style={styles.header}>
        <div style={styles.headerLeft}>
          <div style={styles.logoWrap}>
            <span style={styles.logoIcon}>🌾</span>
          </div>
          <div>
            <h1 style={styles.title}>CropSense AI</h1>
            <p style={{ ...styles.subtitle, ...(isNarrow ? styles.hidden : {}) }}>
              Crop classification from satellite embeddings
            </p>
          </div>
        </div>

        <div style={styles.headerRight}>
          <button
            onClick={() => setHelpOpen(true)}
            style={styles.helpButton}
            title="How to use this app"
          >
            ? How to use
          </button>
          {/* Model choice lives in the header, not under the map. It was in the
              status bar and users reported never finding it - a control nobody
              sees is a control that does not exist. "Automatic" stays the
              default and stays first: the server routes by geography, and
              picking a model whose region excludes your polygon earns a
              substitution warning rather than a better answer, so an explicit
              choice is an override for people who know why they want it. */}
          {selectableModels.length > 0 && (
            <div style={styles.modelPicker}>
              <label htmlFor="model" style={styles.modelLabel}>
                Model
              </label>
              <select
                id="model"
                value={modelId ?? ''}
                onChange={(e) => setModelId(e.target.value || null)}
                disabled={loading}
                style={styles.modelSelect}
                title={
                  selectableModels
                    .map((m) => {
                      const cv = m.cv_scores
                      const score = m.placeholder
                        ? 'placeholder - random vectors, carries no information'
                        : cv
                          ? `acc ${(cv.accuracy * 100).toFixed(1)}%  kappa ${cv.kappa}  macro-F1 ${(cv.macro_f1 * 100).toFixed(1)}%`
                          : 'no validation scores recorded'
                      return `${m.id}\n  ${m.region_name} - ${m.n_classes} classes\n  ${score}`
                    })
                    .join('\n\n')
                }
              >
                <option value="">Automatic - use the model for the field's region</option>
                {/* Labelled by what distinguishes the heads - where they
                    work, how many crops they know, and how well they scored -
                    not by an opaque bundle id. Choosing between models is only
                    a real choice if the difference is on screen. */}
                {selectableModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.region_name} · {m.n_classes} crops
                    {m.placeholder
                      ? ' · placeholder'
                      : m.cv_scores?.accuracy
                        ? ` · ${(m.cv_scores.accuracy * 100).toFixed(0)}% acc`
                        : ''}
                  </option>
                ))}
              </select>
            </div>
          )}
          {season && (
            <div style={styles.seasonBadge} title="Predictions describe this season only">
              <span style={styles.seasonDot} />
              {season.label}
            </div>
          )}
          <div
            style={{
              ...styles.statusPill,
              ...(isSynthetic ? styles.statusPillWarn : styles.statusPillOk),
            }}
            title={
              ready
                ? Object.entries(ready.checks)
                    .map(([k, v]) => `${k}: ${v}`)
                    .join('\n')
                : 'Checking backend…'
            }
          >
            {ready
              ? eeSynthetic
                ? 'Demo data'
                : isPlaceholderModel
                  ? 'Live data, placeholder model'
                  : 'Live'
              : 'Connecting…'}
          </div>
        </div>
      </header>

      {/* One strip, not three. The season note and the placeholder/demo notice
          were separate full-width banners stacked above the map, which cost two
          rows of vertical space on every screen for text that never changes
          during a session. Both facts still have to be stated - a Rabi
          prediction read as "today" is a real misreading, and a placeholder head
          must never pass as a result - so they are combined rather than cut. */}
      {wakingUp && !ready && (
        <div style={styles.wakeBar}>
          <span style={styles.wakeSpinner} />
          Waking the analysis server - it sleeps when idle on free hosting, so
          this first load can take up to a minute. Later requests are fast.
        </div>
      )}

      {notice && (
        <div
          role="status"
          aria-live="polite"
          style={{
            ...styles.toast,
            ...(notice.kind === 'error'
              ? styles.toastError
              : notice.kind === 'warn'
                ? styles.toastWarn
                : {}),
          }}
        >
          <span style={{ flex: 1 }}>{notice.text}</span>
          <button onClick={() => setNotice(null)} style={styles.toastClose} aria-label="Dismiss">
            ✕
          </button>
        </div>
      )}

      <HelpModal
        open={helpOpen}
        onClose={closeHelp}
        models={selectableModels}
        season={season}
        limits={limits}
      />

      {(season || eeSynthetic || isPlaceholderModel) && (
        <div style={styles.noticeBar}>
          {season && (
            <span style={styles.noticeItem}>
              <span style={styles.noticeDot} />
              <span>
                Map imagery is current and is only for choosing the location.
                The prediction describes <strong>{season.label}</strong>{' '}
                ({season.start} to {season.end}), so a field that has changed
                since then will not match what you see.
              </span>
            </span>
          )}
          {eeSynthetic && (
            <span style={{ ...styles.noticeItem, color: 'var(--warning)' }}>
              <strong>Demo mode</strong> - Earth Engine off, land cover and embeddings are placeholders
            </span>
          )}
          {isPlaceholderModel && !eeSynthetic && (
            <span style={{ ...styles.noticeItem, color: 'var(--warning)' }}>
              <strong>Placeholder head</strong> - satellite data and uncertainty are real, the crop name is not
            </span>
          )}
        </div>
      )}

      <div style={{ ...styles.main, ...(isNarrow ? styles.mainNarrow : {}) }}>
        <div style={{ ...styles.mapCol, ...(isNarrow ? styles.mapColNarrow : {}) }}>
          <SearchBox onSelect={setFlyTarget} />
          <MapView
            onPolygonDrawn={handlePolygonDrawn}
            onClear={handleClear}
            onMeasure={handleMeasure}
            onNotice={setNotice}
            flyTarget={flyTarget}
            result={liveResult}
            regions={regions}
            limits={limits}
          />

          <div style={styles.statusBar}>
            <div style={styles.statusLeft}>
              {measure && !polygon ? (
                // While a shape is in progress, report it live. `polygon` is
                // only set once the draw finishes, so this cannot mask the
                // committed readout below.
                <span style={styles.measureLive}>
                  <span style={styles.measureItem}>
                    <strong>{(measure.area / 1e4).toFixed(2)}</strong> ha
                  </span>
                  <span style={styles.measureItem}>
                    perimeter <strong>{Math.round(measure.perimeter).toLocaleString()}</strong> m
                  </span>
                  <span style={styles.measureItem}>
                    <strong>{measure.vertices}</strong>{' '}
                    {measure.vertices === 1 ? 'point' : 'points'}
                  </span>
                  {limits && measure.area > limits.max_area_m2 && (
                    <span style={styles.errText}>⚠ over the {(limits.max_area_m2 / 1e6).toFixed(1)} km² limit</span>
                  )}
                  <span style={styles.measureHint}>click the first point to close</span>
                </span>
              ) : areaError ? (
                <span style={styles.errText}>⚠ {areaError}</span>
              ) : areaM2 ? (
                <span style={styles.okText}>
                  ✓ {(areaM2 / 1e4).toFixed(2)} ha ({(areaM2 / 1e6).toFixed(4)} km²) - ready
                </span>
              ) : (
                <span style={styles.hintText}>
                  Draw a field boundary on the map to begin
                  {limits && (
                    <span style={styles.hintLimits}>
                      {' '} - up to {(limits.max_area_m2 / 1e6).toFixed(1)} km² per field
                    </span>
                  )}
                </span>
              )}
            </div>

            <div style={styles.btnRow}>
              <button
                onClick={handlePredict}
                disabled={!canPredict}
                style={{
                  ...styles.btn,
                  ...(canPredict ? styles.btnPrimary : styles.btnDisabled),
                }}
              >
                {loading ? 'Analysing…' : 'Classify crop'}
              </button>
            </div>
          </div>
        </div>

        {/* Drag to rebalance map against results. role/aria make it operable
            from the keyboard too, since a mouse-only splitter locks out anyone
            who cannot drag. */}
        {!isNarrow && (
        <div
          style={styles.splitter}
          onMouseDown={startDrag}
          onDoubleClick={() => snapPanel(PANEL_DEFAULT)}
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize results panel"
          aria-valuenow={panelWidth}
          aria-valuemin={PANEL_MIN}
          aria-valuemax={PANEL_MAX}
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === 'ArrowLeft') snapPanel(Math.min(PANEL_MAX, panelWidth + 24))
            if (e.key === 'ArrowRight') snapPanel(Math.max(PANEL_MIN, panelWidth - 24))
            if (e.key === 'Home') snapPanel(PANEL_DEFAULT)
          }}
          title="Drag to resize - double-click to reset"
        >
          <div style={styles.splitterGrip} />
        </div>
        )}

        <div
          style={
            isNarrow
              ? { ...styles.resultsCol, ...styles.resultsColNarrow }
              : { ...styles.resultsCol, width: panelWidth }
          }
        >
          {loading && (
            <div style={styles.placeholder}>
              <div style={styles.spinner} />
              <p style={styles.placeholderText}>Analysing the field…</p>
              <p style={styles.placeholderSub}>
                Screening land cover, then fetching satellite embeddings
              </p>
            </div>
          )}

          {!loading && error && (
            <div style={styles.errorBox}>
              <strong style={styles.errorTitle}>Could not classify this field</strong>
              <p style={styles.errorMsg}>{error.message}</p>
              {error.code && <code style={styles.errorCode}>{error.code}</code>}
            </div>
          )}

          {!loading && substitution && (
            <div style={styles.substitutionBar}>
              <strong>Different model used.</strong> You chose{' '}
              {substitution.askedName}, but this field is not in that region.
              Answered with <strong>{substitution.usedName}</strong> instead. The
              selector is back on Automatic, which picks the model for the region
              you draw in.
            </div>
          )}

          {!loading && liveResult?.early_stopped && (
            <EarlyStopCard result={liveResult} regions={regions} />
          )}

          {!loading && liveResult && !liveResult.early_stopped && <Results result={liveResult} />}

          {!loading && !liveResult && !error && (
            <div style={styles.placeholder}>
              <div style={styles.emptyIcon}>🛰</div>
              <p style={styles.placeholderText}>No field selected</p>
              <p style={styles.placeholderSub}>
                Draw a polygon over farmland
                {regions?.regions?.length === 1 ? ` in ${regions.regions[0].name}` : ''} and click Classify.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

const styles = {
  modelPicker: { display: 'flex', alignItems: 'center', gap: 8 },
  modelLabel: { fontSize: 12, color: '#64748b', fontWeight: 600 },
  modelSelect: {
    fontSize: 12,
    // appearance:none removes the OS widget, which renders as a light control
    // on this dark header and reads as a foreign element. The arrow is redrawn
    // as an inline SVG so the control still looks like a dropdown.
    appearance: 'none',
    WebkitAppearance: 'none',
    MozAppearance: 'none',
    padding: '7px 30px 7px 11px',
    borderRadius: 'var(--radius-sm)',
    border: '1px solid var(--border-active)',
    background:
      "var(--bg-elevated) url(\"data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 12 12'><path d='M2 4.5L6 8.5L10 4.5' stroke='%238b98b0' stroke-width='1.5' fill='none' stroke-linecap='round'/></svg>\") no-repeat right 10px center",
    color: 'var(--text-primary)',
    maxWidth: 300,
    cursor: 'pointer',
    fontFamily: 'inherit',
  },
  root: {
    display: 'flex',
    flexDirection: 'column',
    height: '100vh',
    // A single non wrapping child was widening the page past the viewport, so
    // the status pill, Clear and Classify were all clipped off the right edge
    // on a phone. Nothing in this layout should ever scroll sideways.
    maxWidth: '100vw',
    overflowX: 'hidden',
    background: 'var(--bg-base)',
    color: 'var(--text-primary)',
    fontFamily: 'var(--font-sans)',
  },
  header: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    // Wrap instead of overflowing: the header carries a title, a model picker,
    // a season badge and a status pill, which cannot sit on one line at phone
    // width without one of them being pushed off screen.
    flexWrap: 'wrap',
    rowGap: 8,
    padding: '12px 20px',
    borderBottom: '1px solid var(--border-subtle)',
    background: 'var(--bg-surface)',
  },
  headerLeft: { display: 'flex', alignItems: 'center', gap: 12 },
  headerRight: { display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 10 },
  logoWrap: {
    width: 38,
    height: 38,
    display: 'grid',
    placeItems: 'center',
    borderRadius: 'var(--radius-md)',
    background: 'var(--accent-glow)',
  },
  logoIcon: { fontSize: 20 },
  title: { margin: 0, fontSize: 17, fontWeight: 600, letterSpacing: '-0.01em' },
  subtitle: { margin: 0, fontSize: 12, color: 'var(--text-secondary)' },
  hidden: { display: 'none' },
  seasonBadge: {
    display: 'flex',
    alignItems: 'center',
    gap: 6,
    padding: '5px 10px',
    fontSize: 12,
    color: 'var(--text-secondary)',
    background: 'var(--bg-elevated)',
    border: '1px solid var(--border-subtle)',
    borderRadius: 999,
  },
  seasonDot: {
    width: 6,
    height: 6,
    borderRadius: '50%',
    background: 'var(--crop-wheat)',
  },
  statusPill: {
    padding: '5px 10px',
    fontSize: 11,
    fontWeight: 600,
    borderRadius: 999,
    textTransform: 'uppercase',
    letterSpacing: '0.04em',
  },
  statusPillOk: { color: 'var(--success)', background: 'rgba(52,211,153,0.12)' },
  statusPillWarn: { color: 'var(--warning)', background: 'rgba(251,191,36,0.12)' },
  seasonBanner: {
    padding: '7px 20px',
    fontSize: 12,
    color: 'var(--text-secondary)',
    background: 'var(--bg-elevated)',
    borderBottom: '1px solid var(--border-subtle)',
  },
  demoBanner: {
    padding: '7px 20px',
    fontSize: 12,
    color: 'var(--warning)',
    background: 'rgba(251,191,36,0.08)',
    borderBottom: '1px solid rgba(251,191,36,0.2)',
  },
  main: { display: 'flex', flex: 1, minHeight: 0, gap: 12, padding: 12 },
  // On a phone the two panes stack and the page scrolls, rather than both
  // fighting over one narrow row where neither is usable. The map takes a fixed
  // slice of the viewport so it is always big enough to draw in, and the
  // results sit underneath where they can be read at full width.
  mainNarrow: { flexDirection: 'column', overflowY: 'auto', gap: 10, padding: 8 },
  mapColNarrow: { flex: 'none', height: '58vh', minHeight: 300 },
  resultsColNarrow: { width: '100%', overflowY: 'visible' },
  mapCol: { display: 'flex', flexDirection: 'column', flex: 1, minWidth: 0, gap: 10 },
  resultsCol: {
    // width is supplied inline from panelWidth
    flexShrink: 0,
    overflowY: 'auto',
    paddingRight: 4,
  },
  noticeBar: {
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 18,
    padding: '7px 20px',
    fontSize: 12.5,
    color: 'var(--text-secondary)',
    background: 'var(--bg-surface)',
    borderBottom: '1px solid var(--border-subtle)',
  },
  noticeItem: { display: 'inline-flex', alignItems: 'center', gap: 7 },
  wakeBar: {
    display: 'flex',
    alignItems: 'center',
    gap: 10,
    padding: '9px 20px',
    fontSize: 12.5,
    color: 'var(--text-primary)',
    background: 'var(--accent-glow)',
    borderBottom: '1px solid var(--border-active)',
  },
  wakeSpinner: {
    width: 12,
    height: 12,
    flexShrink: 0,
    borderRadius: '50%',
    border: '2px solid var(--kgp-cyan)',
    borderTopColor: 'transparent',
    animation: 'spin 0.8s linear infinite',
  },
  hintLimits: { color: 'var(--text-muted)' },
  helpButton: {
    fontSize: 12.5,
    fontWeight: 600,
    padding: '7px 12px',
    color: 'var(--text-primary)',
    background: 'transparent',
    border: '1px solid var(--border-active)',
    borderRadius: 'var(--radius-sm)',
    cursor: 'pointer',
    fontFamily: 'inherit',
    whiteSpace: 'nowrap',
  },
  toast: {
    position: 'fixed',
    left: '50%',
    bottom: 24,
    transform: 'translateX(-50%)',
    zIndex: 900,
    display: 'flex',
    alignItems: 'flex-start',
    gap: 12,
    width: 'min(560px, calc(100vw - 24px))',
    padding: '11px 14px',
    fontSize: 13,
    lineHeight: 1.5,
    color: 'var(--text-primary)',
    background: 'var(--bg-elevated)',
    border: '1px solid var(--border-active)',
    borderRadius: 'var(--radius-md)',
    boxShadow: '0 10px 30px rgba(0, 0, 0, 0.55)',
  },
  toastWarn: { borderColor: 'var(--warning)' },
  toastError: { borderColor: 'var(--danger)' },
  toastClose: {
    fontSize: 13,
    padding: 0,
    color: 'var(--text-secondary)',
    background: 'transparent',
    border: 'none',
    cursor: 'pointer',
  },
  substitutionBar: {
    padding: '10px 14px',
    marginBottom: 10,
    fontSize: 12.5,
    lineHeight: 1.5,
    color: 'var(--text-primary)',
    background: 'var(--accent-glow)',
    border: '1px solid var(--border-active)',
    borderRadius: 'var(--radius-md)',
  },
  measureLive: {
    display: 'inline-flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 16,
    fontVariantNumeric: 'tabular-nums',
  },
  measureItem: { color: 'var(--text-secondary)' },
  measureHint: { color: 'var(--text-muted)', fontStyle: 'italic' },
  noticeDot: {
    width: 6,
    height: 6,
    borderRadius: 999,
    background: 'var(--kgp-cyan)',
    flexShrink: 0,
  },
  // Wide enough to grab without hunting, with a visible grip. A 3 px line is
  // discoverable only by accident.
  splitter: {
    width: 14,
    flexShrink: 0,
    cursor: 'col-resize',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    borderRadius: 999,
    background: 'transparent',
  },
  splitterGrip: {
    width: 4,
    height: 64,
    borderRadius: 999,
    background: 'var(--kgp-blue)',
    opacity: 0.75,
    boxShadow: '0 0 0 1px rgba(0,0,0,0.35)',
  },
  statusBar: {
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    rowGap: 8,
    gap: 12,
    padding: '10px 14px',
    fontSize: 13,
    background: 'var(--bg-surface)',
    border: '1px solid var(--border-subtle)',
    borderRadius: 'var(--radius-md)',
  },
  statusLeft: { flex: '1 1 200px', minWidth: 0 },
  errText: { color: 'var(--danger)' },
  okText: { color: 'var(--success)' },
  hintText: { color: 'var(--text-muted)' },
  btnRow: { display: 'flex', gap: 8 },
  btn: {
    padding: '8px 18px',
    fontSize: 13,
    fontWeight: 600,
    fontFamily: 'var(--font-sans)',
    border: 'none',
    borderRadius: 'var(--radius-md)',
    cursor: 'pointer',
  },
  btnPrimary: { color: '#fff', background: 'var(--accent)' },
  btnDisabled: {
    color: 'var(--text-muted)',
    background: 'var(--bg-elevated)',
    cursor: 'not-allowed',
  },
  placeholder: { padding: '48px 24px', textAlign: 'center' },
  emptyIcon: { fontSize: 34, opacity: 0.4 },
  placeholderText: { margin: '12px 0 4px', fontSize: 14, color: 'var(--text-secondary)' },
  placeholderSub: { margin: 0, fontSize: 12, color: 'var(--text-muted)', lineHeight: 1.6 },
  errorBox: {
    padding: 16,
    background: 'rgba(248,113,113,0.08)',
    border: '1px solid rgba(248,113,113,0.25)',
    borderRadius: 'var(--radius-md)',
  },
  errorTitle: { display: 'block', marginBottom: 6, fontSize: 13, color: 'var(--danger)' },
  errorMsg: { margin: 0, fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.6 },
  errorCode: {
    display: 'inline-block',
    marginTop: 8,
    fontSize: 11,
    fontFamily: 'var(--font-mono)',
    color: 'var(--text-muted)',
  },
  spinner: {
    width: 28,
    height: 28,
    margin: '0 auto',
    border: '2px solid var(--border-subtle)',
    borderTopColor: 'var(--accent)',
    borderRadius: '50%',
    animation: 'spin 0.8s linear infinite',
  },
}
