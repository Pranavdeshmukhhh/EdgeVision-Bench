import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// A probe distinguishes an unreachable upstream from a responding API with
// missing credentials, models or validation errors.
const target = process.env.EDGEVISION_API || 'http://127.0.0.1:8000'
const proxy = { '/api': target, '/livez': target }
export default defineConfig({ plugins: [react()], server: { proxy }, preview: { proxy } })
