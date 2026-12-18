# APEX INFINITE — Phase 0 Performance, Model & Photorealism Diagnosis

## 1. Baseline Runtime Metrics (Desktop `1440x900`, `Tier: ultra`)
Captured from `?debug=1&perf=1` during Phase 0 baseline audit (`82b4037d`):
- **FPS:** `30–64 FPS` (frequent spikes down to `30 FPS` under PMREM stalls and dense terrain/foliage draws)
- **Frame Time (`frameMs`):** `15.7ms – 39.5ms`
- **GL Draw Calls (`renderer.info.render.calls`):** `379 – 844` (Target: `<= 120` desktop / `<= 60` mobile)
- **Triangles / Frame (`renderer.info.render.triangles`):** `6,636,975 – 13,436,725` (**20.6x over** `650,000` desktop budget!)
- **World Draw Calls:** `106 – 117`
- **Memory Counts:** `254 – 310` Geometries, `99 – 169` Textures
- **Console / WebGL Errors:** `GL: 0`, `0` console errors

## 2. GLB Asset Audit (`public/models/` & `asset-manifest.json`)
- **Total GLBs:** `41` files (`12 KB – 264 KB` each; `276 – 22,138` tris; `0–6` WebP textures; zero files > 3 MB or > 40k tris).
- **Forward Axis:** Every single asset in `asset-manifest.json` uses `forwardAxis: "-Z"`.
- **Player Supercar (`player-apex-supercar.glb`):**
  - `boundsMin.y = 0`, `boundsMax.y = 1.1487`
  - `wheelCenters`: `fl: [-0.85, 0.3464, -1.3601]`, `fr: [0.85, 0.3464, -1.3601]`, `rl: [-0.87, 0.3614, 1.3399]`, `rr: [0.87, 0.3614, 1.3399]`
  - `wheelRadius: 0.345`, `rearWheelRadius: 0.36`
  - Named nodes: `Wheel_FL/FR/RL/RR`, `Rotor_FL/FR/RL/RR`, `Caliper_FL/FR/RL/RR`, `Active_Spoiler`, `Steering_Wheel`.
- **Ground Offset Outliers in `asset-manifest.json`:**
  - `rock-granite-boulder-a`: `originGroundOffset = 0.6018`
  - `rock-granite-boulder-b`: `originGroundOffset = 0.6528`
  - `rock-red-sandstone-mesa`: `originGroundOffset = 1.9723`
  - `rock-coastal-sea-stack`: `originGroundOffset = 3.8543`
  - Garage display wheels: `0.33`
  - Vehicles / trees / props / most landmarks: `0`

## 3. Top 5 FPS & GPU Killers
1. **Un-culled 13.4M Triangle Explosion (`20.6x` over budget):**
   - `TreeSystem` streams `640m` ahead with up to `650` instances per species using high-poly Blender trees (e.g., `8,726`-tri `tree-alpine-pine`) without frustum culling or LOD/distance cutoff.
   - `GrassSystem` allocates `6 * 20,000 = 120,000` tufts (`~1.8M` tris) + `15,000` flora props across huge radius.
   - `GeologySystem` spawns up to `320` un-decimated `5,120`-tri boulders with `castShadow = true`.
   - `RoadsidePropsSystem` & `LandmarksSystem` render un-culled `7,340`-tri overhead gantries, `3,324`-tri utility poles, and `876`-tri guardrail segments with wide shadow flags.
   - `NPCTrafficSystem` renders `24–28` full-detail `~10k`-tri cars + 4-part wheel assemblies with `frustumCulled = false` and `castShadow = true` across chassis, trim, chrome, tires, and rims simultaneously.
2. **Periodic `PMREMGenerator` Stall (`0.4s` interval):**
   - `CloudEnvironmentProbe` (`GameEngine.ts:271`, `CloudWorldCoupling.ts`) runs `CubeCamera.update()` + `pmrem.fromCubemap()` every `0.4s` inside the live driving loop, causing recurring `~39.5ms` frame spikes.
3. **Expensive Stacked Post-Processing + `PlanarReflectionPass` + `4096px` Shadows:**
   - `PlanarReflectionPass` re-renders the entire heavy scene whenever `roadWetness > 0.02`.
   - `FilmicOpticalPipeline` executes 7 passes (`renderPass`, `dofPass`, `speedRainPass`, `anamorphicPass`, `chromaticPass`, `hdrPass`, `smaaPass` HIGH) at `1.5x` render scale on `ultra`, alongside `4096x4096` shadow maps.
4. **CPU Physics Overhead (`cannon-es`):**
   - `CannonRoadColliders` keeps ~`264` static `CANNON.Box` segments (`44 * 6`) active plus `28` kinematic traffic boxes within `190m` with `allowSleep: false` stepped at `1/120` (`maxSubSteps = 5`).
5. **High-Frequency React Re-renders & Non-Pooled Terrain Allocations:**
   - `GameEngine.ts` emits `onTelemetry` at `30 Hz` directly into `App.tsx` `setTelemetry(snap)`, reconciling the UI tree every `33ms`.
   - `TerrainChunkSystem` (`1100m` ahead, `1.5m` step within `74m`) allocates/disposes `Float32Array` & `BufferGeometry` per row rather than pooling.

## 4. Model Alignment, Grounding & PBR Material Bugs
- **Player Supercar (`player-apex-supercar.glb`):**
  - `Glass_Tinted_Mat` renders nearly pitch-black opaque (`depthWrite` true), hiding cabin interior.
  - `Carbon_Aero_Mat` (`roughnessFactor: 0.28`, `metalness: 0.20`) turns chalky/tan under low-angle Golden Hour sun on front splitter/skirts; bumper develops blown-out white specular glare hotspot.
  - `Rotor_*` and `Caliper_*` pivots are not cleanly bound inside `Wheel_FL/FR/RL/RR` hierarchy in `CannonCarVisualSync` (`Caliper_*` should steer without spinning; `Rotor_*` + `Wheel_*` should spin cleanly around axle center).
  - `ModularKitSystem` overlays procedural parts onto `proceduralBodyGroup` instead of hiding/adapting cleanly to `player-apex-supercar.glb`.
  - Interior/glass/emblem parts still trigger shadow casting; under-car contact shadow AO needs tighter tire-patch grounding.
- **NPC Traffic Fleet:**
  - Excessive `castShadow` across sub-parts (`trimInst`, `chromeInst`, `rimInst`), `frustumCulled = false`, and missing distance LODs; glass translucency/contrast and muted factory clearcoats need normalization to `PerfAndLookSpec`.
- **Geology & Landmarks:**
  - `GeologySystem.normalizeRock()` runs `geo.translate(-center.x, -center.y, -center.z)`, erasing Blender `originGroundOffset` (`0.60–3.85m`) and causing boulders to perch on top of hills instead of embedding ~30% into slopes.
  - `LandmarksSystem` coastal cliff overlook (`final_step_87.png`) shows an unskirted dark base box and slope-edge shacks/trees partially hovering without foundation skirts.

## 5. Lighting, Atmospheric & Shader Flaws
- **Muddy Brown/Orange Golden Hour Soup:** `ProceduralSkySystem` (`11°` sun, `#DFA67C` dense fog `0.00122`, exposure `0.52–0.54`) washes out contrast and hides the crisp sky-blue zenith. Needs `14°` sun `#FFD09A`, clear sky hemisphere (`#6E94C4` sky / `#4A433B` ground), lower fog density, and calibrated `~0.98` exposure + `>= 1.15` bloom threshold.
- **Foliage Overdraw & Cardboard Trees:** `TreeSystem` forces `alphaTest: 0.08` and `color * 1.35`, causing heavy fragment overdraw and dark harsh silhouettes; needs `alphaTest: 0.45`, outward spherical vertex normals, and warm backlit leaf translucency.
- **Washed/Flat Asphalt:** `HighwayRoadSystem` (`roughness: 0.94`, `normalScale: 0.9`) looks rough/brownish rather than rich `#22252A` weathered tarmac with glossy `#0.52` tire-worn wheel tracks.
- **Volumetric Clouds FBO Bug:** `VolumetricCloudSystem.ts:313` ignores `this.fboScale` and forces `0.5` resolution with high `40` steps; fixing `fboScale` (`0.35–0.45`) and capping `18–24` jittered steps cuts cloud GPU cost sharply.
