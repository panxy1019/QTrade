import { fileURLToPath } from 'node:url'
import path from 'node:path'

const root = path.dirname(fileURLToPath(import.meta.url))
const dependencies = process.env.QTRADE_PERSONAL_WEB_DEPENDENCIES
if (!dependencies || !path.isAbsolute(dependencies)) throw new Error('Explicit read-only dependency directory required')
export default {
  root, envDir: path.join(root, 'empty-build-env'), cacheDir: path.join(root, '.personal-vite-cache'),
  esbuild: { jsx: 'automatic' },
  resolve: { alias: ['react', 'react-dom', 'antd', 'echarts', 'echarts-for-react', '@ant-design/icons'].map(name => ({ find: name, replacement: path.join(dependencies, name) })) },
  build: { outDir: path.join(root, 'dist-personal'), emptyOutDir: false, sourcemap: false,
    rollupOptions: { input: path.join(root, 'personal.html') } },
}
