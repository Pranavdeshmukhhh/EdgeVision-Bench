// Bundle the production SPA for opening directly from a downloaded archive.
// Only the two original frames, compiled assets and local fonts are embedded.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { join } from 'node:path'
import assert from 'node:assert/strict'

const read = (path) => readFileSync(join('dist', path))
const uri = (path, type) => 'data:' + type + ';base64,' + read(path).toString('base64')
let html = read('index.html').toString()
const js = html.match(/<script[^>]+src="([^"]+)"[^>]*><\/script>/)
const css = html.match(/<link rel="stylesheet"[^>]+href="([^"]+)"[^>]*>/)
assert(js && css, 'Missing Vite production entry points')
const style = read(css[1])
  .toString()
  .replace(
    /url\(["']?(\/assets\/[^"')]+\.woff2?)["']?\)/g,
    (_, file) => 'url(' + uri(file, file.endsWith('2') ? 'font/woff2' : 'font/woff') + ')',
  )
let source = read(js[1])
  .toString()
  .replaceAll('/astra.svg', uri('astra.svg', 'image/svg+xml'))
  .replace(/<\/script/gi, '<\\/script')
for (const sample of ['city', 'park']) {
  const path = '/' + sample + '.png'
  assert(source.includes(path))
  source = source.replaceAll(path, uri(path, 'image/png'))
}
html = html
  .replace('/astra.svg', uri('astra.svg', 'image/svg+xml'))
  .replace(css[0], () => '<style>' + style + '</style>')
  .replace(js[0], () => '<script type="module">' + source + '</script>')
mkdirSync('portable', { recursive: true })
writeFileSync('portable/Astra.html', html)
