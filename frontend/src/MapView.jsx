import React, { useEffect, useRef, useState } from 'react'
import maplibregl from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import {
  TerraDraw,
  TerraDrawPolygonMode,
  TerraDrawRectangleMode,
  TerraDrawSelectMode,
} from 'terra-draw'
import { TerraDrawMapLibreGLAdapter } from 'terra-draw-maplibre-gl-adapter'
import * as turf from '@turf/turf'

import { cropColor } from './cropColors'

/**
 * MapLibre GL JS map with polygon drawing.
 *
 * Replaces the earlier Leaflet implementation. Leaflet renders vectors as DOM
 * elements, which is fine for one drawn shape but collapses under the per-cell
 * prediction grid and the ground-truth overlay this project is heading toward.
 * MapLibre renders on the GPU, so those layers cost nothing to add.
 *
 * The basemap is ESRI World Imagery as a raster source, which needs no API key.
 */

// ── Basemap style, defined inline so there is no style-server dependency ─────
const MAP_STYLE = {
  version: 8,
  glyphs: 'https://fonts.openmaptiles.org/{fontstack}/{range}.pbf',
  sources: {
    satellite: {
      type: 'raster',
      tiles: [
        'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
      ],
      tileSize: 256,
      // Esri serves real imagery to zoom 18 over rural India; zoom 19 and beyond
      // return its grey "Map data not yet available" placeholder. Declaring 19
      // here made MapLibre request those tiles, so zooming past field scale
      // replaced the map with placeholders. Declaring 18 makes it upscale the
      // zoom 18 tile instead: softer when zoomed right in, but continuous.
      //
      // Some cities do have imagery at 19, and this gives that up everywhere to
      // avoid the placeholder anywhere. The trade favours the actual use, which
      // is drawing field boundaries over farmland, not inspecting rooftops.
      maxzoom: 18,
      attribution: 'Imagery &copy; Esri',
    },
    labels: {
      type: 'raster',
      tiles: ['https://basemaps.cartocdn.com/dark_only_labels/{z}/{x}/{y}{r}.png'],
      tileSize: 256,
      maxzoom: 19,
      attribution: '&copy; CARTO',
    },
  },
  layers: [
    { id: 'satellite', type: 'raster', source: 'satellite' },
    { id: 'labels', type: 'raster', source: 'labels', paint: { 'raster-opacity': 0.7 } },
  ],
}

const EMPTY_FC = { type: 'FeatureCollection', features: [] }

export default function MapView({
  onPolygonDrawn,
  onClear,
  onMeasure,
  onNotice,
  flyTarget,
  result,
  regions,
  limits,
}) {
  const containerRef = useRef(null)
  const mapRef = useRef(null)
  const drawRef = useRef(null)
  // The map effect runs once on mount, so it closes over the first render's
  // props. Live measurement fires on every click during a draw and must reach
  // the current handler, not the one that existed at mount.
  const onMeasureRef = useRef(onMeasure)
  const onPolygonDrawnRef = useRef(onPolygonDrawn)
  const onClearRef = useRef(onClear)
  const onNoticeRef = useRef(onNotice)
  // Marker dropped on a searched place or coordinate, replaced on each search.
  const markerRef = useRef(null)
  useEffect(() => {
    onMeasureRef.current = onMeasure
    onPolygonDrawnRef.current = onPolygonDrawn
    onClearRef.current = onClear
    onNoticeRef.current = onNotice
  }, [onMeasure, onPolygonDrawn, onClear, onNotice])
  const [mode, setMode] = useState('polygon')
  // The drawing mode to return to. After a shape is finished the map switches
  // to 'select' so its vertices can be dragged, and Clear has to restore a mode
  // that can actually draw. Without this, clearing left the map in 'select',
  // where clicking does nothing, and redrawing was impossible.
  const lastDrawModeRef = useRef('polygon')
  // Whether a shape exists, so Edit can be disabled when there is nothing to
  // edit rather than switching to a mode that does nothing.
  const [hasShape, setHasShape] = useState(false)
  const [ready, setReady] = useState(false)

  // ── Initialise the map once ───────────────────────────────────────────────
  useEffect(() => {
    if (mapRef.current) return

    const map = new maplibregl.Map({
      container: containerRef.current,
      style: MAP_STYLE,
      center: [80.946, 26.846], // Lucknow, Uttar Pradesh
      zoom: 12,
      attributionControl: { compact: true },
    })
    mapRef.current = map

    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-right')
    map.addControl(
      new maplibregl.ScaleControl({ maxWidth: 120, unit: 'metric' }),
      'bottom-left',
    )
    // The locate button used to fail silently. With no error listener, a
    // blocked permission, location services switched off in Windows, or a
    // timeout all looked identical to the button doing nothing. And when it did
    // work on a laptop, the position comes from the network rather than GPS and
    // can be kilometres out, which looks like "it did not put me where I am".
    // Both cases are now said out loud.
    const geolocate = new maplibregl.GeolocateControl({
      positionOptions: { enableHighAccuracy: true, timeout: 15000, maximumAge: 60000 },
      fitBoundsOptions: { maxZoom: 16 },
      trackUserLocation: false,
      // The accuracy circle is not drawn. The control frames the map to fit that
      // circle, so a network derived position accurate to tens of kilometres
      // made the map zoom OUT to show the whole circle. That looks exactly like
      // "it did not go to my location": the point is on screen, just surrounded
      // by half a state. The position is centred explicitly below instead.
      showAccuracyCircle: false,
    })
    geolocate.on('geolocate', (pos) => {
      const accuracy = pos?.coords?.accuracy
      const lon = pos?.coords?.longitude
      const lat = pos?.coords?.latitude
      if (typeof lon === 'number' && typeof lat === 'number') {
        // Overrides the control's own fitBounds, which frames the uncertainty
        // rather than the position. Zoom is chosen from how good the fix is:
        // close enough to draw a field when the fix is real, wider when it is a
        // guess, so the map never implies more precision than it has.
        const zoom = !accuracy || accuracy <= 100 ? 16 : accuracy <= 1000 ? 14 : 11
        map.flyTo({ center: [lon, lat], zoom, duration: 1200 })
      }
      if (accuracy && accuracy > 1000) {
        onNoticeRef.current?.({
          kind: 'warn',
          text:
            `Moved to your approximate location, within about ${Math.round(accuracy / 1000)} km. ` +
            'Computers estimate position from the network, so zoom in or search to find your exact field.',
        })
      } else {
        onNoticeRef.current?.({ kind: 'ok', text: 'Moved to your current location.' })
      }
    })
    geolocate.on('error', (err) => {
      const text =
        err?.code === 1
          ? 'Location access is blocked for this site. Allow it in your browser settings, or search for a place instead.'
          : err?.code === 3
            ? 'Finding your location took too long. Try again, or search for a place instead.'
            : 'Your device could not work out its location. On a laptop, turn on location services in Windows settings, or search for a place instead.'
      onNoticeRef.current?.({ kind: 'error', text })
    })
    map.addControl(geolocate, 'top-right')

    map.on('load', () => {
      // Supported region outline. Drawn first so it sits under everything.
      map.addSource('region', { type: 'geojson', data: EMPTY_FC })
      map.addLayer({
        id: 'region-fill',
        type: 'fill',
        source: 'region',
        paint: { 'fill-color': '#6384ff', 'fill-opacity': 0.05 },
      })
      map.addLayer({
        id: 'region-line',
        type: 'line',
        source: 'region',
        paint: {
          'line-color': '#6384ff',
          'line-width': 1.5,
          'line-dasharray': [3, 3],
          'line-opacity': 0.5,
        },
      })

      // Per-cell prediction grid for heterogeneous fields.
      map.addSource('cells', { type: 'geojson', data: EMPTY_FC })
      map.addLayer({
        id: 'cells-fill',
        type: 'fill',
        source: 'cells',
        paint: {
          'fill-color': ['get', 'color'],
          'fill-opacity': 0.55,
        },
      })
      map.addLayer({
        id: 'cells-line',
        type: 'line',
        source: 'cells',
        paint: { 'line-color': '#0a0e17', 'line-width': 0.5, 'line-opacity': 0.4 },
      })

      // Uncertainty overlay: darker where the model is less sure. Kept as a
      // separate toggleable layer rather than baked into the fill colour, so
      // "which crop" and "how sure" stay readable independently.
      map.addLayer({
        id: 'cells-uncertainty',
        type: 'fill',
        source: 'cells',
        layout: { visibility: 'none' },
        paint: {
          'fill-color': '#000000',
          'fill-opacity': ['*', ['get', 'entropy'], 0.75],
        },
      })

      // Similar fields returned by the vector search.
      map.addSource('similar', { type: 'geojson', data: EMPTY_FC })
      map.addLayer({
        id: 'similar-points',
        type: 'circle',
        source: 'similar',
        paint: {
          'circle-radius': 5,
          'circle-color': '#60a5fa',
          'circle-stroke-width': 1.5,
          'circle-stroke-color': '#0a0e17',
        },
      })

      setReady(true)

      // ── Drawing ───────────────────────────────────────────────────────────
      // Must be inside the `load` handler. TerraDrawMapLibreGLAdapter.start()
      // adds its own sources and layers immediately, and MapLibre throws
      // "Style is not done loading." if the style has not finished parsing.
      // Constructing the map is synchronous but loading its style is not, so
      // calling start() straight after `new maplibregl.Map()` is a race that
      // loses on every cold load - and because the throw happens during render,
      // React unmounts the whole tree and the entire page goes blank rather
      // than just the map failing.
      // Google Earth's interaction, this application's colour. Yellow was a
      // literal copy of Google Earth and sat badly against both the dark UI and
      // the ochre of dry fields; the brand cyan separates cleanly from soil,
      // vegetation and water alike.
      const DRAW_BLUE = '#00aeff'
      const DRAW_STYLE = {
        fillColor: DRAW_BLUE,
        fillOpacity: 0.16,
        outlineColor: DRAW_BLUE,
        outlineWidth: 2,
      }

      const draw = new TerraDraw({
        adapter: new TerraDrawMapLibreGLAdapter({ map, lib: maplibregl }),
        modes: [
          new TerraDrawPolygonMode({
            styles: {
              ...DRAW_STYLE,
              closingPointColor: '#ffffff',
              closingPointWidth: 6,
              closingPointOutlineColor: '#0a0e17',
              closingPointOutlineWidth: 2,
              coordinatePointColor: '#ffffff',
              coordinatePointOutlineColor: '#0a0e17',
              coordinatePointOutlineWidth: 2,
            },
            // Vertices are shown while drawing, as Google Earth does, so the
            // shape being built is legible rather than just an outline.
            showCoordinatePoints: true,
          }),
          new TerraDrawRectangleMode({ styles: DRAW_STYLE }),
          // Editing after the fact is the half people miss most: Google Earth
          // lets you drag any vertex once the shape exists, and without it a
          // slightly-off boundary means starting again from scratch.
          new TerraDrawSelectMode({
            flags: {
              polygon: {
                feature: {
                  // `draggable: false` on the feature itself. With it true, a
                  // drag anywhere inside the polygon moved the whole shape
                  // instead of panning the map, so the field slid off its
                  // location whenever the user tried to look around. Only the
                  // handles should move; the body is part of the map.
                  draggable: false,
                  coordinates: {
                    // `midpoints: true` only *renders* midpoints - the type is
                    // `boolean | { draggable?: boolean }`, and the bare boolean
                    // draws handles that cannot be grabbed. The object form is
                    // what makes them work, which is why they appeared but did
                    // nothing.
                    midpoints: { draggable: true },
                    draggable: true,
                    deletable: true,
                  },
                },
              },
              rectangle: {
                feature: { draggable: false, coordinates: { draggable: true } },
              },
            },
            styles: {
              selectedPolygonColor: DRAW_BLUE,
              selectedPolygonFillOpacity: 0.18,
              selectedPolygonOutlineColor: DRAW_BLUE,
              selectedPolygonOutlineWidth: 2,
              selectionPointColor: '#ffffff',
              selectionPointOutlineColor: '#0a0e17',
              selectionPointOutlineWidth: 2,
              selectionPointWidth: 6,
              // Midpoints deliberately differ from corner handles: filled blue
              // rather than white, so "drag me to add a point" reads as a
              // different affordance from "drag me to move this corner".
              midPointColor: DRAW_BLUE,
              midPointOutlineColor: '#ffffff',
            },
          }),
        ],
      })
      draw.start()
      draw.setMode('polygon')
      drawRef.current = draw

      // Live measurements. Google Earth reports area and perimeter as the
      // shape is built, which is what tells you whether you are inside the
      // size limits before committing - waiting until 'finish' to find out the
      // polygon is too large means drawing the whole thing twice.
      draw.on('change', () => {
        const current = draw.getSnapshot().find((f) => f.geometry?.type === 'Polygon')
        if (!current) {
          onMeasureRef.current?.(null)
          return
        }
        const ring = current.geometry.coordinates?.[0] ?? []
        // A ring under four positions is not yet a closed triangle; turf would
        // return 0 and the readout would flicker to zero on the first clicks.
        if (ring.length < 4) {
          onMeasureRef.current?.(null)
          return
        }
        onMeasureRef.current?.({
          area: turf.area(current),
          perimeter: turf.length(turf.polygonToLine(current), { units: 'meters' }),
          vertices: ring.length - 1,
        })
      })

      draw.on('finish', (id) => {
        const snapshot = draw.getSnapshot()
        const feature = snapshot.find((f) => f.id === id)
        if (!feature) return

        // Only ever one shape on the map: drawing again replaces the previous.
        snapshot.filter((f) => f.id !== id).forEach((f) => draw.removeFeatures([f.id]))

        const area = turf.area(feature)
        onPolygonDrawnRef.current?.(feature.geometry, area)
        setHasShape(true)

        // Hand the finished shape to select mode so its vertices become
        // draggable immediately, rather than requiring a mode switch nobody
        // would think to look for.
        try {
          draw.setMode('select')
          draw.selectFeature(id)
          // Keep React in step with the map. Previously the map moved to
          // 'select' while the toolbar went on highlighting Polygon, so the
          // interface described a mode the map was not in.
          setMode('select')
        } catch {
          /* select mode unavailable; the polygon is still usable as drawn */
        }
      })

      // Dragging a vertex must re-measure and re-validate, or the panel would
      // keep describing the shape as it was before the edit.
      draw.on('change', (ids, type) => {
        if (type !== 'update') return
        const edited = draw.getSnapshot().find((f) => f.geometry?.type === 'Polygon')
        if (!edited) return
        onPolygonDrawnRef.current?.(edited.geometry, turf.area(edited))
      })
    })

    return () => {
      try {
        // Read through the ref: the map may unmount before `load` ever fired,
        // in which case no TerraDraw instance was created.
        drawRef.current?.stop()
      } catch {
        /* adapter already torn down */
      }
      map.remove()
      mapRef.current = null
      drawRef.current = null
    }
    // Mount-only: the callback is read through the ref-stable closure above.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // ── Fly to a searched place or coordinate ──────────────────────────────────
  useEffect(() => {
    const map = mapRef.current
    if (!map || !flyTarget) return

    markerRef.current?.remove()
    markerRef.current = new maplibregl.Marker({ color: '#00aeff' })
      .setLngLat([flyTarget.lon, flyTarget.lat])
      .addTo(map)

    if (flyTarget.bbox) {
      const [south, north, west, east] = flyTarget.bbox
      // Capped at field scale. A district sized box would otherwise land far
      // too zoomed out to draw anything on.
      map.fitBounds(
        [
          [west, south],
          [east, north],
        ],
        { padding: 40, maxZoom: 15, duration: 1200 },
      )
    } else {
      // Bare coordinates are a specific field, so go close enough to trace it.
      map.flyTo({ center: [flyTarget.lon, flyTarget.lat], zoom: 16, duration: 1200 })
    }
  }, [flyTarget])

  // ── Draw every supported region ───────────────────────────────────────────
  // Coverage grows by deploying another model bundle, so this layer is whatever
  // the server currently reports rather than anything hardcoded here.
  useEffect(() => {
    const map = mapRef.current
    if (!ready || !map || !regions?.regions?.length) return
    map.getSource('region')?.setData({
      type: 'FeatureCollection',
      features: regions.regions.map((r) => ({
        type: 'Feature',
        geometry: r.geometry,
        properties: { name: r.name, model_id: r.model_id, classes: r.classes },
      })),
    })
  }, [ready, regions])

  // ── Render the result: cell grid, similar fields, and framing ─────────────
  useEffect(() => {
    const map = mapRef.current
    if (!ready || !map) return

    if (!result || result.early_stopped) {
      map.getSource('cells')?.setData(EMPTY_FC)
      map.getSource('similar')?.setData(EMPTY_FC)
      return
    }

    const cells = result.cells ?? []
    map.getSource('cells')?.setData({
      type: 'FeatureCollection',
      features: cells.map((c) => ({
        type: 'Feature',
        geometry: c.geometry,
        properties: {
          class: c.class,
          confidence: c.confidence,
          entropy: c.entropy,
          // Coloured by crop, matching the probability chart and the field
          // breakdown. It used to be coloured by confidence, so the same
          // visual channel meant "which crop" in the panel and "how sure" on
          // the map, and "4 different crops were detected" was impossible to
          // see spatially. Confidence has its own dedicated overlay on the
          // Uncertainty toggle, which is where it belongs.
          color: cropColor(c.class),
        },
      })),
    })

    const similar = (result.similarity ?? []).filter(
      (s) => s.lon != null && s.lat != null,
    )
    map.getSource('similar')?.setData({
      type: 'FeatureCollection',
      features: similar.map((s) => ({
        type: 'Feature',
        geometry: { type: 'Point', coordinates: [s.lon, s.lat] },
        properties: { class: s.class, score: s.score },
      })),
    })
  }, [ready, result])

  // ── Cell inspection on hover ──────────────────────────────────────────────
  useEffect(() => {
    const map = mapRef.current
    if (!ready || !map) return

    const popup = new maplibregl.Popup({
      closeButton: false,
      closeOnClick: false,
      className: 'cell-popup',
    })

    const onMove = (e) => {
      const f = e.features?.[0]
      if (!f) return
      map.getCanvas().style.cursor = 'pointer'
      popup
        .setLngLat(e.lngLat)
        .setHTML(
          `<strong>${f.properties.class}</strong><br/>` +
            `confidence ${(f.properties.confidence * 100).toFixed(0)}%<br/>` +
            `uncertainty ${(f.properties.entropy * 100).toFixed(0)}%`,
        )
        .addTo(map)
    }
    const onLeave = () => {
      map.getCanvas().style.cursor = ''
      popup.remove()
    }

    map.on('mousemove', 'cells-fill', onMove)
    map.on('mouseleave', 'cells-fill', onLeave)
    return () => {
      map.off('mousemove', 'cells-fill', onMove)
      map.off('mouseleave', 'cells-fill', onLeave)
      popup.remove()
    }
  }, [ready])

  // ── Toolbar actions ───────────────────────────────────────────────────────
  function selectMode(next) {
    const draw = drawRef.current
    if (next === 'polygon' || next === 'rectangle') {
      lastDrawModeRef.current = next
      // Picking a drawing tool means "I want a new field", so the previous
      // shape and its result go now rather than on the next finish.
      //
      // Without this the app looked like it was caching answers. After a
      // prediction the map sits in Edit mode, where clicking does not draw, so
      // a user would click on the map, see nothing happen, press Classify, and
      // get the previous polygon classified all over again - identical result,
      // for a field they thought they had replaced.
      if (hasShape) {
        draw?.clear()
        setHasShape(false)
        mapRef.current?.getSource('cells')?.setData(EMPTY_FC)
        mapRef.current?.getSource('similar')?.setData(EMPTY_FC)
        onMeasureRef.current?.(null)
        onClearRef.current?.()
      }
    }
    setMode(next)
    draw?.setMode(next)
  }

  function clearDrawing() {
    const draw = drawRef.current
    draw?.clear()
    mapRef.current?.getSource('cells')?.setData(EMPTY_FC)
    mapRef.current?.getSource('similar')?.setData(EMPTY_FC)
    // Return to a mode that can draw. clear() removes the features but leaves
    // the mode alone, so after finishing a shape the map was still in 'select'
    // and the next click did nothing at all.
    setHasShape(false)
    const back = lastDrawModeRef.current
    draw?.setMode(back)
    setMode(back)
    onMeasureRef.current?.(null)
    onClearRef.current?.()
  }

  function toggleUncertainty() {
    const map = mapRef.current
    if (!map?.getLayer('cells-uncertainty')) return
    const visible = map.getLayoutProperty('cells-uncertainty', 'visibility') === 'visible'
    map.setLayoutProperty('cells-uncertainty', 'visibility', visible ? 'none' : 'visible')
  }

  function flyToRegion() {
    const list = regions?.regions ?? []
    if (!list.length || !mapRef.current) return
    // Union of every covered region, so the button frames all of them rather
    // than only the first.
    const bounds = list.reduce(
      (acc, r) => [
        Math.min(acc[0], r.bbox[0]),
        Math.min(acc[1], r.bbox[1]),
        Math.max(acc[2], r.bbox[2]),
        Math.max(acc[3], r.bbox[3]),
      ],
      [180, 90, -180, -90],
    )
    mapRef.current.fitBounds(
      [
        [bounds[0], bounds[1]],
        [bounds[2], bounds[3]],
      ],
      { padding: 40, duration: 800 },
    )
  }

  const hasCells = !!result?.cells?.length

  return (
    <div style={styles.wrap}>
      <div ref={containerRef} style={styles.map} />

      <div style={styles.toolbar}>
        <button
          onClick={() => selectMode('polygon')}
          style={{ ...styles.tool, ...(mode === 'polygon' ? styles.toolActive : {}) }}
          title="Draw a freeform field boundary"
        >
          ⬟ Polygon
        </button>
        <button
          onClick={() => selectMode('rectangle')}
          style={{ ...styles.tool, ...(mode === 'rectangle' ? styles.toolActive : {}) }}
          title="Draw a rectangular area"
        >
          ▭ Rectangle
        </button>
        {/* Select mode was reachable only by finishing a shape, which made it
            an invisible state: the map behaved differently with nothing in the
            toolbar to say so. Shown as a real button, and disabled until there
            is something to edit. */}
        <button
          onClick={() => selectMode('select')}
          disabled={mode !== 'select' && !hasShape}
          style={{
            ...styles.tool,
            ...(mode === 'select' ? styles.toolActive : {}),
            ...(mode !== 'select' && !hasShape ? styles.toolDisabled : {}),
          }}
          title="Drag the corner handles to adjust, or the blue midpoints to add a point"
        >
          ✥ Edit
        </button>
        <div style={styles.divider} />
        <button onClick={clearDrawing} style={styles.tool} title="Remove the drawn shape">
          ✕ Clear
        </button>
        {hasCells && (
          <button
            onClick={toggleUncertainty}
            style={styles.tool}
            title="Shade each cell by how uncertain the model is"
          >
            ◐ Uncertainty
          </button>
        )}
        {regions?.count > 0 && !regions.covers_globe && (
          <button
            onClick={flyToRegion}
            style={styles.tool}
            title={`Zoom to the ${regions.count} supported region(s)`}
          >
            ⌖ Coverage
          </button>
        )}
      </div>

      {/* The size limits used to float here as an overlay pinned bottom-right.
          It was clipped by the map container, sat in --text-muted over a glass
          panel at barely-readable contrast, and covered live imagery. The same
          text now lives in the status bar beside the area readout, where it is
          next to the number it constrains. */}
    </div>
  )
}

const styles = {
  wrap: { position: 'relative', flex: 1, minHeight: 0 },
  map: { position: 'absolute', inset: 0, borderRadius: 'var(--radius-lg)' },
  toolbar: {
    position: 'absolute',
    top: 12,
    left: 12,
    zIndex: 2,
    display: 'flex',
    alignItems: 'center',
    gap: 4,
    padding: 4,
    background: 'var(--bg-glass)',
    backdropFilter: 'blur(12px)',
    border: '1px solid var(--border-subtle)',
    borderRadius: 'var(--radius-md)',
    boxShadow: 'var(--shadow-md)',
    flexWrap: 'wrap',
    maxWidth: 'calc(100% - 24px)',
  },
  tool: {
    padding: '6px 10px',
    fontSize: 12,
    fontFamily: 'var(--font-sans)',
    color: 'var(--text-secondary)',
    background: 'transparent',
    border: 'none',
    borderRadius: 'var(--radius-sm)',
    cursor: 'pointer',
    whiteSpace: 'nowrap',
  },
  toolDisabled: { opacity: 0.4, cursor: 'not-allowed' },
  toolActive: {
    color: 'var(--text-primary)',
    background: 'var(--accent-glow)',
    boxShadow: 'inset 0 0 0 1px var(--border-active)',
  },
  divider: { width: 1, height: 18, background: 'var(--border-subtle)', margin: '0 2px' },
  hint: {
    position: 'absolute',
    bottom: 12,
    right: 12,
    zIndex: 2,
    padding: '5px 10px',
    fontSize: 11,
    color: 'var(--text-muted)',
    background: 'var(--bg-glass)',
    backdropFilter: 'blur(12px)',
    border: '1px solid var(--border-subtle)',
    borderRadius: 'var(--radius-sm)',
  },
}
