/**
 * scripts/audit-assets.mjs — Standalone CLI Asset & Performance Budget Auditor for APEX INFINITE.
 * Scans public/models/asset-manifest.json and all GLB binaries inside public/models,
 * parses GLB JSON chunks (triangles, file sizes, textures, forwardAxis), and validates limits.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const MANIFEST_PATH = path.join(ROOT, 'public', 'models', 'asset-manifest.json');

const MAX_FILE_BYTES = 3 * 1024 * 1024; // 3 MB limit
const MAX_TRIS = 40_000;

function parseGlbJson(filePath) {
  const buf = fs.readFileSync(filePath);
  if (buf.length < 20 || buf.readUInt32LE(0) !== 0x46546c67) {
    throw new Error(`Invalid GLB header: ${filePath}`);
  }
  const chunkLen = buf.readUInt32LE(12);
  const chunkType = buf.readUInt32LE(16);
  if (chunkType !== 0x4e4f534a) {
    throw new Error(`First GLB chunk is not JSON: ${filePath}`);
  }
  const gltf = JSON.parse(buf.toString('utf8', 20, 20 + chunkLen));
  const accessors = gltf.accessors || [];
  let tris = 0;
  for (const mesh of gltf.meshes || []) {
    for (const prim of mesh.primitives || []) {
      const mode = prim.mode ?? 4;
      if (mode !== 4) continue;
      if (prim.indices !== undefined) {
        tris += (accessors[prim.indices]?.count || 0) / 3;
      } else if (prim.attributes?.POSITION !== undefined) {
        tris += (accessors[prim.attributes.POSITION]?.count || 0) / 3;
      }
    }
  }
  let texBytes = 0;
  const bufferViews = gltf.bufferViews || [];
  for (const img of gltf.images || []) {
    if (img.bufferView !== undefined && bufferViews[img.bufferView]) {
      texBytes += bufferViews[img.bufferView].byteLength || 0;
    }
  }
  return {
    byteLength: buf.length,
    tris: Math.round(tris),
    textures: (gltf.textures || []).length,
    texBytes,
    nodes: (gltf.nodes || []).length,
  };
}

function collectGlbs(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...collectGlbs(full));
    else if (entry.name.endsWith('.glb')) out.push(full);
  }
  return out;
}

function main() {
  if (!fs.existsSync(MANIFEST_PATH)) {
    console.error(`Missing manifest at ${MANIFEST_PATH}`);
    process.exit(1);
  }
  const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
  const entries = manifest.assets || [];
  const manifestByPath = new Map();

  let failures = 0;
  let warnings = 0;
  let totalBytes = 0;
  let maxTrisSeen = 0;
  let maxBytesSeen = 0;

  for (const item of entries) {
    const rel = item.glbWebPath.replace(/^\//, '');
    const fullPath = path.join(ROOT, 'public', rel);
    manifestByPath.set(path.resolve(fullPath), item);
    if (!fs.existsSync(fullPath)) {
      console.error(`[ERROR] Missing GLB for manifest entry ${item.name}: ${fullPath}`);
      failures++;
      continue;
    }
    const stats = parseGlbJson(fullPath);
    totalBytes += stats.byteLength;
    maxTrisSeen = Math.max(maxTrisSeen, stats.tris);
    maxBytesSeen = Math.max(maxBytesSeen, stats.byteLength);

    if (stats.byteLength > MAX_FILE_BYTES) {
      console.error(`[ERROR] ${item.name} exceeds 3MB (${(stats.byteLength / 1024 / 1024).toFixed(2)} MB)`);
      failures++;
    }
    if (stats.tris > MAX_TRIS) {
      console.error(`[ERROR] ${item.name} exceeds 40k tris (${stats.tris})`);
      failures++;
    }
    if (item.forwardAxis !== '-Z') {
      console.warn(`[WARN] ${item.name} forwardAxis=${item.forwardAxis} (expected -Z)`);
      warnings++;
    }
  }

  const allGlbs = collectGlbs(path.join(ROOT, 'public', 'models'));
  for (const glb of allGlbs) {
    if (!manifestByPath.has(path.resolve(glb))) {
      console.warn(`[WARN] Unlisted GLB not in asset-manifest.json: ${path.relative(ROOT, glb)}`);
      warnings++;
    }
  }

  const dracoDir = path.join(ROOT, 'public', 'draco');
  if (!fs.existsSync(dracoDir)) {
    console.error(`[ERROR] Local Draco decoder directory missing at ${dracoDir}`);
    failures++;
  }

  console.log(
    `[APEX Asset Audit] Manifest entries: ${entries.length} | GLBs on disk: ${allGlbs.length} | Total size: ${(totalBytes / 1024 / 1024).toFixed(2)} MB | Peak size: ${(maxBytesSeen / 1024).toFixed(1)} KB | Peak tris: ${maxTrisSeen} | Warnings: ${warnings} | Errors: ${failures}`
  );

  if (failures > 0) process.exit(1);
}

main();
