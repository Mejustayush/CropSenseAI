import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // Pass through unchanged: the backend serves these at /api/v1/* itself.
      // An earlier config rewrote /api → '' which would turn /api/v1/predict
      // into /v1/predict and 404.
      '/api': { target: 'http://localhost:8000', changeOrigin: true },
      '/health': { target: 'http://localhost:8000', changeOrigin: true },
      '/ready': { target: 'http://localhost:8000', changeOrigin: true },
    },
  },
  build: {
    // maplibre-gl and recharts are large and change rarely. Splitting them out
    // keeps the app chunk small enough to re-download cheaply on each deploy.
    rollupOptions: {
      output: {
        manualChunks: {
          maplibre: ['maplibre-gl', 'terra-draw', 'terra-draw-maplibre-gl-adapter'],
          charts: ['recharts'],
        },
      },
    },
  },
})
