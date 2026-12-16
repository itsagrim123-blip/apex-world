import React, { useRef, useState } from 'react';
import {
  ArrowLeft,
  Camera,
  Check,
  Disc,
  FolderOpen,
  Layers,
  Palette,
  Pencil,
  Save,
  SlidersHorizontal,
  Sparkles,
  Upload,
  X,
} from 'lucide-react';
import {
  MAX_CAMBER_DEG,
  MAX_RIDE_HEIGHT_OFFSET,
  MAX_WINDOW_TINT,
  MIN_CAMBER_DEG,
  MIN_RIDE_HEIGHT_OFFSET,
  MIN_WINDOW_TINT,
} from '../../engine/customization/ModularKitSystem';
import type {
  BodyKitId,
  CustomizationConfig,
  DrivetrainMode,
  GraphicsPreset,
  PaintFinish,
  RearWingId,
  SavedCarBuild,
  ShowroomCameraPreset,
  TimeOfDayPreset,
  TransmissionMode,
  TuningConfig,
  WheelStyleId,
  WorldSettings,
} from '../../types/sim';

export interface ShowroomGarageOverlayProps {
  open: boolean;
  customization: CustomizationConfig;
  tuning: TuningConfig;
  world: WorldSettings;
  activePreset: ShowroomCameraPreset;
  savedBuilds: SavedCarBuild[];
  activeBuildSlot: 0 | 1 | 2;
  customModelName: string | null;
  onExitGarage: () => void;
  onOpenGraphics?: () => void;
  onSelectPreset: (preset: ShowroomCameraPreset) => void;
  onChangeCustomization: (partial: Partial<CustomizationConfig>) => void;
  onChangeTuning: (partial: Partial<TuningConfig>) => void;
  onChangeWorld: (partial: Partial<WorldSettings>) => void;
  onSaveBuildSlot: (slot: 0 | 1 | 2, name?: string) => void;
  onLoadBuildSlot: (slot: 0 | 1 | 2) => void;
  onRenameBuildSlot: (slot: 0 | 1 | 2, name: string) => void;
  onLoadGlb: (file: File) => Promise<void>;
  onRestoreDefaultCar: () => void;
}

type StudioTabId = 'aero' | 'wheels' | 'paint' | 'builds';

const PAINT_SWATCHES = [
  '#c8102e',
  '#f59e0b',
  '#0ea5e9',
  '#10b981',
  '#8b5cf6',
  '#f8fafc',
  '#18181b',
  '#334155',
];

const CALIPER_SWATCHES = ['#e11d48', '#f59e0b', '#22d3ee', '#10b981', '#f8fafc', '#18181b'];
const UNDERGLOW_SWATCHES = ['#22d3ee', '#ff4d2e', '#a855f7', '#10b981', '#f59e0b', '#f8fafc'];

const CAMERA_PRESETS: Array<{ id: ShowroomCameraPreset; label: string }> = [
  { id: 'hero', label: 'Hero 3/4' },
  { id: 'rear_diffuser', label: 'Diffuser' },
  { id: 'wheel_brake', label: 'Wheels' },
  { id: 'cockpit', label: 'Cockpit' },
];

const BODY_KIT_OPTIONS: Array<{ id: BodyKitId; title: string; desc: string }> = [
  { id: 'factory', title: 'Factory Sleek', desc: 'Clean sculpted factory aero silhouette' },
  {
    id: 'gt3_widebody',
    title: 'GT3 Widebody',
    desc: 'Flared fenders, front dive planes, side blades & multi-fin diffuser',
  },
  { id: 'street_aero', title: 'Street Aero', desc: 'Carbon front lip extension, rocker blades & rear spats' },
];

const REAR_WING_OPTIONS: Array<{ id: RearWingId; title: string; desc: string }> = [
  { id: 'active_flush', title: 'Active Flush', desc: 'Retains adaptive airbrake & DRS actuation' },
  { id: 'swan_neck_gt', title: 'Swan-Neck GT', desc: 'Top-mount aluminum pylons & dual-element airfoil' },
  { id: 'ducktail', title: 'Ducktail', desc: 'Low-drag sculpted spoiler flush to rear deck' },
];

const WHEEL_STYLE_OPTIONS: Array<{ id: WheelStyleId; title: string; desc: string }> = [
  { id: 'five_spoke', title: '5-Spoke Forged', desc: 'Deep concave twin-spoke billet' },
  { id: 'multi_mesh', title: 'Motorsport Mesh', desc: 'Factory 10-spoke Y-mesh forged' },
  { id: 'turbofan', title: 'Aero Turbofan', desc: 'Matte carbon cover + radial vanes' },
  { id: 'deep_dish', title: 'Deep-Dish Split', desc: 'Stepped polished lip + split star' },
];

const PAINT_FINISH_OPTIONS: Array<{ id: PaintFinish; label: string }> = [
  { id: 'metallic', label: 'Gloss Metallic' },
  { id: 'satin', label: 'Satin Matte' },
  { id: 'matte', label: 'Flat Matte' },
  { id: 'iridescent', label: 'Pearlescent' },
];

export const ShowroomGarageOverlay: React.FC<ShowroomGarageOverlayProps> = ({
  open,
  customization,
  tuning,
  world,
  activePreset,
  savedBuilds,
  activeBuildSlot,
  customModelName,
  onExitGarage,
  onOpenGraphics,
  onSelectPreset,
  onChangeCustomization,
  onChangeTuning,
  onChangeWorld,
  onSaveBuildSlot,
  onLoadBuildSlot,
  onRenameBuildSlot,
  onLoadGlb,
  onRestoreDefaultCar,
}) => {
  const [activeTab, setActiveTab] = useState<StudioTabId>('aero');
  const [dragOver, setDragOver] = useState(false);
  const [glbError, setGlbError] = useState<string | null>(null);
  const [editingSlot, setEditingSlot] = useState<0 | 1 | 2 | null>(null);
  const [draftName, setDraftName] = useState('');
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  if (!open) return null;

  const handleFile = async (file: File | undefined) => {
    if (!file) return;
    setGlbError(null);
    try {
      await onLoadGlb(file);
    } catch (err) {
      setGlbError(err instanceof Error ? err.message : 'Invalid .glb/.gltf model');
    }
  };

  const handlePaintColor = (hex: string) => {
    onChangeCustomization({ paintColor: hex });
    onChangeTuning({ paintColor: hex });
  };

  const handlePaintFinish = (finish: PaintFinish) => {
    onChangeCustomization({ paintFinish: finish });
    onChangeTuning({ paintFinish: finish });
  };

  const startRename = (build: SavedCarBuild) => {
    setEditingSlot(build.slot);
    setDraftName(build.name);
  };

  const commitRename = (slot: 0 | 1 | 2) => {
    const clean = draftName.trim();
    if (clean) {
      onRenameBuildSlot(slot, clean);
    }
    setEditingSlot(null);
  };

  const activeBuild = savedBuilds.find((b) => b.slot === activeBuildSlot);

  const cardStyle = (selected: boolean): React.CSSProperties => ({
    textAlign: 'left',
    padding: '10px 12px',
    borderRadius: 12,
    border: selected ? '1px solid rgba(255, 87, 51, 0.72)' : '1px solid rgba(255,255,255,0.10)',
    background: selected ? 'rgba(255, 77, 46, 0.16)' : 'rgba(255,255,255,0.035)',
    cursor: 'pointer',
    transition: 'all 0.15s ease',
    display: 'flex',
    flexDirection: 'column',
    gap: 3,
  });

  const sectionTitleStyle: React.CSSProperties = {
    fontSize: 10,
    letterSpacing: '0.14em',
    color: '#94a3b8',
    fontWeight: 700,
  };

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        pointerEvents: 'none',
        zIndex: 30,
      }}
    >
      {/* Top-Left Studio Header & Prominent Back to Road CTA (stacked cleanly so never clips drawer) */}
      <div
        style={{
          position: 'fixed',
          top: 18,
          left: 20,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'flex-start',
          gap: 6,
          pointerEvents: 'auto',
        }}
      >
        <button
          className="hud-pill active"
          onClick={onExitGarage}
          style={{
            padding: '8px 14px',
            fontWeight: 800,
            fontSize: 11.5,
            letterSpacing: '0.1em',
            boxShadow: '0 10px 26px rgba(255, 77, 46, 0.25)',
          }}
        >
          <ArrowLeft size={14} /> BACK TO ROAD [G]
        </button>

        <div
          className="glass-panel"
          style={{
            borderRadius: 999,
            padding: '5px 12px',
            display: 'flex',
            alignItems: 'center',
            gap: 8,
          }}
        >
          <span
            style={{
              width: 8,
              height: 8,
              borderRadius: '50%',
              background: customization.paintColor,
              border: '1px solid rgba(255,255,255,0.6)',
            }}
          />
          <span style={{ fontSize: 10.5, fontWeight: 800, letterSpacing: '0.12em' }}>
            APEX <span style={{ color: '#ff5733' }}>STUDIO</span>
          </span>
          {activeBuild && (
            <span style={{ fontSize: 10.5, color: '#cbd5e1', borderLeft: '1px solid rgba(255,255,255,0.14)', paddingLeft: 8 }}>
              Slot {activeBuild.slot + 1}: <strong>{activeBuild.name}</strong>
            </span>
          )}
        </div>
      </div>

      {/* Bottom-Left Compact Camera Preset Bar & Orbit Hint */}
      <div
        style={{
          position: 'fixed',
          left: 20,
          bottom: 18,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'flex-start',
          gap: 7,
          pointerEvents: 'auto',
          maxWidth: 'calc(100vw - 400px)',
        }}
      >
        <div
          className="glass-panel"
          style={{
            borderRadius: 12,
            padding: 6,
            display: 'flex',
            flexWrap: 'nowrap',
            alignItems: 'center',
            gap: 5,
            width: 'fit-content',
          }}
        >
          <div
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 4,
              padding: '0 6px',
              fontSize: 9.5,
              fontWeight: 700,
              letterSpacing: '0.12em',
              color: '#94a3b8',
              whiteSpace: 'nowrap',
            }}
          >
            <Camera size={12} /> CAM
          </div>
          {CAMERA_PRESETS.map((preset) => (
            <button
              key={preset.id}
              className={`hud-pill ${activePreset === preset.id ? 'active' : ''}`}
              onClick={() => onSelectPreset(preset.id)}
              style={{
                padding: '5px 9px',
                fontSize: 10.5,
                whiteSpace: 'nowrap',
              }}
            >
              {preset.label}
            </button>
          ))}
        </div>
        <div
          style={{
            fontSize: 10.5,
            color: 'rgba(226, 232, 240, 0.65)',
            letterSpacing: '0.06em',
            paddingLeft: 4,
            textShadow: '0 1px 4px rgba(0,0,0,0.8)',
          }}
        >
          Drag to orbit 360° · Scroll to zoom
        </div>
      </div>

      {/* Right Glassmorphic Studio Drawer */}
      <aside
        className="glass-panel custom-scroll"
        style={{
          position: 'fixed',
          top: 18,
          right: 20,
          bottom: 20,
          width: 'min(368px, 34vw)',
          minWidth: 310,
          borderRadius: 18,
          padding: 16,
          pointerEvents: 'auto',
          display: 'flex',
          flexDirection: 'column',
          gap: 14,
          overflow: 'hidden',
        }}
      >
        {/* Drawer Header */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <div>
            <div style={{ fontSize: 13, fontWeight: 800, letterSpacing: '0.14em' }}>
              3D SHOWROOM STUDIO
            </div>
            <div style={{ fontSize: 11, color: '#94a3b8' }}>
              Modular Aero, Stance & Build Calibration
            </div>
          </div>
          <button
            className="hud-pill"
            onClick={onExitGarage}
            style={{ padding: '6px 9px' }}
            title="Exit Garage [G]"
          >
            <X size={14} />
          </button>
        </div>

        {/* Studio Navigation Tabs */}
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(4, 1fr)',
            gap: 6,
            padding: 4,
            borderRadius: 12,
            background: 'rgba(0,0,0,0.28)',
            border: '1px solid rgba(255,255,255,0.08)',
          }}
        >
          {(
            [
              ['aero', 'Aero & Kit', Layers],
              ['wheels', 'Wheels', Disc],
              ['paint', 'Paint', Palette],
              ['builds', 'Builds', SlidersHorizontal],
            ] as const
          ).map(([tabId, label, Icon]) => {
            const active = activeTab === tabId;
            return (
              <button
                key={tabId}
                onClick={() => setActiveTab(tabId)}
                style={{
                  border: active ? '1px solid rgba(255,87,51,0.65)' : '1px solid transparent',
                  background: active ? 'rgba(255,77,46,0.22)' : 'transparent',
                  color: active ? '#fff' : '#cbd5e1',
                  borderRadius: 9,
                  padding: '7px 4px',
                  fontSize: 10,
                  fontWeight: 700,
                  letterSpacing: '0.06em',
                  textTransform: 'uppercase',
                  cursor: 'pointer',
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  gap: 3,
                }}
              >
                <Icon size={13} />
                {label}
              </button>
            );
          })}
        </div>

        {/* Scrollable Tab Content */}
        <div
          className="custom-scroll"
          style={{
            flex: 1,
            overflowY: 'auto',
            paddingRight: 4,
            display: 'flex',
            flexDirection: 'column',
            gap: 16,
          }}
        >
          {/* TAB 1: AERO & KIT */}
          {activeTab === 'aero' && (
            <>
              <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div style={sectionTitleStyle}>MODULAR BODY KIT</div>
                {BODY_KIT_OPTIONS.map((kit) => (
                  <button
                    key={kit.id}
                    style={cardStyle(customization.bodyKit === kit.id)}
                    onClick={() => onChangeCustomization({ bodyKit: kit.id })}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <span style={{ fontSize: 12, fontWeight: 700, color: '#f8fafc' }}>{kit.title}</span>
                      {customization.bodyKit === kit.id && (
                        <Check size={13} color="#ff5733" />
                      )}
                    </div>
                    <span style={{ fontSize: 11, color: '#94a3b8', lineHeight: 1.3 }}>{kit.desc}</span>
                  </button>
                ))}
              </section>

              <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div style={sectionTitleStyle}>REAR WING & SPOILER</div>
                {REAR_WING_OPTIONS.map((wing) => (
                  <button
                    key={wing.id}
                    style={cardStyle(customization.rearWing === wing.id)}
                    onClick={() => onChangeCustomization({ rearWing: wing.id })}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <span style={{ fontSize: 12, fontWeight: 700, color: '#f8fafc' }}>{wing.title}</span>
                      {customization.rearWing === wing.id && (
                        <Check size={13} color="#ff5733" />
                      )}
                    </div>
                    <span style={{ fontSize: 11, color: '#94a3b8', lineHeight: 1.3 }}>{wing.desc}</span>
                  </button>
                ))}
              </section>

              <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div style={sectionTitleStyle}>GROUND-BOUNCE UNDERGLOW</div>
                <button
                  className={`hud-pill ${customization.underglowEnabled ? 'active' : ''}`}
                  style={{ justifyContent: 'space-between', padding: '9px 14px' }}
                  onClick={() =>
                    onChangeCustomization({ underglowEnabled: !customization.underglowEnabled })
                  }
                >
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                    <Sparkles size={13} /> Underglow Illumination
                  </span>
                  <span>{customization.underglowEnabled ? 'ON' : 'OFF'}</span>
                </button>
                {customization.underglowEnabled && (
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, paddingTop: 2 }}>
                    {UNDERGLOW_SWATCHES.map((hex) => (
                      <button
                        key={hex}
                        onClick={() => onChangeCustomization({ underglowColor: hex })}
                        style={{
                          width: 22,
                          height: 22,
                          borderRadius: '50%',
                          background: hex,
                          border:
                            customization.underglowColor.toLowerCase() === hex
                              ? '2px solid #fff'
                              : '1px solid rgba(255,255,255,0.25)',
                          cursor: 'pointer',
                        }}
                      />
                    ))}
                    <input
                      type="color"
                      value={customization.underglowColor}
                      onChange={(e) => onChangeCustomization({ underglowColor: e.target.value })}
                      style={{
                        width: 24,
                        height: 24,
                        border: 'none',
                        background: 'transparent',
                        cursor: 'pointer',
                      }}
                      title="Custom Underglow Color"
                    />
                  </div>
                )}
              </section>
            </>
          )}

          {/* TAB 2: WHEELS & STANCE */}
          {activeTab === 'wheels' && (
            <>
              <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div style={sectionTitleStyle}>FORGED RIM STYLES</div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                  {WHEEL_STYLE_OPTIONS.map((w) => (
                    <button
                      key={w.id}
                      style={cardStyle(customization.wheelStyle === w.id)}
                      onClick={() => onChangeCustomization({ wheelStyle: w.id })}
                    >
                      <span style={{ fontSize: 11.5, fontWeight: 700, color: '#f8fafc' }}>{w.title}</span>
                      <span style={{ fontSize: 10.5, color: '#94a3b8', lineHeight: 1.25 }}>{w.desc}</span>
                    </button>
                  ))}
                </div>
              </section>

              <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div style={sectionTitleStyle}>6-PISTON CALIPER FINISH</div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  {CALIPER_SWATCHES.map((hex) => (
                    <button
                      key={hex}
                      onClick={() => onChangeCustomization({ caliperColor: hex })}
                      style={{
                        width: 24,
                        height: 24,
                        borderRadius: '50%',
                        background: hex,
                        border:
                          customization.caliperColor.toLowerCase() === hex
                            ? '2px solid #fff'
                            : '1px solid rgba(255,255,255,0.25)',
                        cursor: 'pointer',
                      }}
                    />
                  ))}
                  <input
                    type="color"
                    value={customization.caliperColor}
                    onChange={(e) => onChangeCustomization({ caliperColor: e.target.value })}
                    style={{
                      width: 26,
                      height: 26,
                      border: 'none',
                      background: 'transparent',
                      cursor: 'pointer',
                    }}
                    title="Custom Caliper Hex"
                  />
                </div>
              </section>

              <section style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                <div style={sectionTitleStyle}>STANCE & GEOMETRY (CLAMPED)</div>

                <label style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 11 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                    <span>Ride Height Offset</span>
                    <span className="tabular" style={{ fontWeight: 700 }}>
                      {tuning.rideHeightOffset >= 0 ? '+' : ''}
                      {Math.round(tuning.rideHeightOffset * 1000)} mm
                    </span>
                  </div>
                  <input
                    type="range"
                    className="apex-slider"
                    min={MIN_RIDE_HEIGHT_OFFSET}
                    max={MAX_RIDE_HEIGHT_OFFSET}
                    step={0.002}
                    value={Math.min(MAX_RIDE_HEIGHT_OFFSET, Math.max(MIN_RIDE_HEIGHT_OFFSET, tuning.rideHeightOffset))}
                    onChange={(e) =>
                      onChangeTuning({ rideHeightOffset: parseFloat(e.target.value) })
                    }
                  />
                </label>

                <label style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 11 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                    <span>Wheel Camber</span>
                    <span className="tabular" style={{ fontWeight: 700 }}>
                      {customization.camberDeg.toFixed(1)}°
                    </span>
                  </div>
                  <input
                    type="range"
                    className="apex-slider"
                    min={MIN_CAMBER_DEG}
                    max={MAX_CAMBER_DEG}
                    step={0.1}
                    value={Math.min(MAX_CAMBER_DEG, Math.max(MIN_CAMBER_DEG, customization.camberDeg))}
                    onChange={(e) =>
                      onChangeCustomization({ camberDeg: parseFloat(e.target.value) })
                    }
                  />
                </label>

                <div
                  style={{
                    fontSize: 10.5,
                    color: '#94a3b8',
                    background: 'rgba(255,255,255,0.03)',
                    border: '1px solid rgba(255,255,255,0.08)',
                    borderRadius: 10,
                    padding: '8px 10px',
                    lineHeight: 1.35,
                  }}
                >
                  Auto-compensated hub clearance keeps tires tangent to studio floor and clear of
                  fender liners down to {Math.round(MIN_RIDE_HEIGHT_OFFSET * 1000)} mm & {MIN_CAMBER_DEG.toFixed(1)}° camber.
                </div>
              </section>
            </>
          )}

          {/* TAB 3: PAINT & FINISH */}
          {activeTab === 'paint' && (
            <>
              <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div style={sectionTitleStyle}>CHASSIS PAINT & COATING</div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 7, flexWrap: 'wrap' }}>
                  {PAINT_SWATCHES.map((hex) => (
                    <button
                      key={hex}
                      onClick={() => handlePaintColor(hex)}
                      style={{
                        width: 24,
                        height: 24,
                        borderRadius: '50%',
                        background: hex,
                        border:
                          customization.paintColor.toLowerCase() === hex
                            ? '2px solid #fff'
                            : '1px solid rgba(255,255,255,0.25)',
                        cursor: 'pointer',
                      }}
                    />
                  ))}
                  <input
                    type="color"
                    value={customization.paintColor}
                    onChange={(e) => handlePaintColor(e.target.value)}
                    style={{
                      width: 26,
                      height: 26,
                      border: 'none',
                      background: 'transparent',
                      cursor: 'pointer',
                    }}
                    title="Custom Paint Hex"
                  />
                </div>

                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6, marginTop: 4 }}>
                  {PAINT_FINISH_OPTIONS.map((fin) => (
                    <button
                      key={fin.id}
                      className={`hud-pill ${customization.paintFinish === fin.id ? 'active' : ''}`}
                      style={{ justifyContent: 'center' }}
                      onClick={() => handlePaintFinish(fin.id)}
                    >
                      {fin.label}
                    </button>
                  ))}
                </div>
              </section>

              <section style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div style={sectionTitleStyle}>CARBON & GLAZING</div>
                <button
                  className={`hud-pill ${customization.carbonHood ? 'active' : ''}`}
                  style={{ justifyContent: 'space-between', padding: '9px 14px' }}
                  onClick={() => onChangeCustomization({ carbonHood: !customization.carbonHood })}
                >
                  <span>Exposed Carbon Hood</span>
                  <span>{customization.carbonHood ? 'ON' : 'OFF'}</span>
                </button>

                <label style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 11 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                    <span>Window Tint Opacity</span>
                    <span className="tabular" style={{ fontWeight: 700 }}>
                      {Math.round(customization.windowTint * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    className="apex-slider"
                    min={MIN_WINDOW_TINT}
                    max={MAX_WINDOW_TINT}
                    step={0.01}
                    value={Math.min(MAX_WINDOW_TINT, Math.max(MIN_WINDOW_TINT, customization.windowTint))}
                    onChange={(e) =>
                      onChangeCustomization({ windowTint: parseFloat(e.target.value) })
                    }
                  />
                </label>
              </section>

              <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div style={sectionTitleStyle}>CUSTOM .GLB CHASSIS LOADER</div>
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragOver(true);
                  }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragOver(false);
                    void handleFile(e.dataTransfer.files[0]);
                  }}
                  onClick={() => fileInputRef.current?.click()}
                  style={{
                    padding: '14px 12px',
                    borderRadius: 12,
                    border: `1px dashed ${dragOver ? '#ff5733' : 'rgba(255,255,255,0.24)'}`,
                    background: dragOver ? 'rgba(255,87,51,0.14)' : 'rgba(255,255,255,0.04)',
                    textAlign: 'center',
                    fontSize: 11,
                    cursor: 'pointer',
                  }}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".glb,.gltf"
                    style={{ display: 'none' }}
                    onChange={(e) => void handleFile(e.target.files?.[0])}
                  />
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      gap: 6,
                      fontWeight: 600,
                    }}
                  >
                    <Upload size={14} />{' '}
                    {customModelName ? `Loaded: ${customModelName}` : 'Drop custom .GLB car here'}
                  </div>
                  {glbError && <div style={{ color: '#f87171', marginTop: 5 }}>{glbError}</div>}
                </div>
                {customModelName && (
                  <button
                    className="hud-pill"
                    style={{ justifyContent: 'center' }}
                    onClick={onRestoreDefaultCar}
                  >
                    Restore Procedural Supercar
                  </button>
                )}
              </section>
            </>
          )}

          {/* TAB 4: BUILDS & TUNE */}
          {activeTab === 'builds' && (
            <>
              {/* 3 Saved Car Build Slots */}
              <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div style={sectionTitleStyle}>SAVED CAR BUILD SLOTS (3)</div>
                {savedBuilds.map((build) => {
                  const isActive = build.slot === activeBuildSlot;
                  const isEditing = editingSlot === build.slot;
                  return (
                    <div
                      key={build.slot}
                      style={{
                        borderRadius: 12,
                        padding: '10px 11px',
                        border: isActive
                          ? '1px solid rgba(255, 87, 51, 0.7)'
                          : '1px solid rgba(255,255,255,0.10)',
                        background: isActive ? 'rgba(255, 77, 46, 0.12)' : 'rgba(255,255,255,0.03)',
                        display: 'flex',
                        flexDirection: 'column',
                        gap: 8,
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flex: 1, minWidth: 0 }}>
                          <span
                            style={{
                              width: 11,
                              height: 11,
                              borderRadius: '50%',
                              background: build.customization.paintColor,
                              border: '1px solid rgba(255,255,255,0.55)',
                              flexShrink: 0,
                            }}
                          />
                          {isEditing ? (
                            <input
                              type="text"
                              value={draftName}
                              autoFocus
                              maxLength={28}
                              onChange={(e) => setDraftName(e.target.value)}
                              onBlur={() => commitRename(build.slot)}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter') commitRename(build.slot);
                                if (e.key === 'Escape') setEditingSlot(null);
                              }}
                              style={{
                                flex: 1,
                                minWidth: 0,
                                background: 'rgba(0,0,0,0.45)',
                                border: '1px solid rgba(255,255,255,0.28)',
                                borderRadius: 6,
                                color: '#fff',
                                fontSize: 12,
                                padding: '2px 6px',
                                outline: 'none',
                              }}
                            />
                          ) : (
                            <span
                              style={{
                                fontSize: 12,
                                fontWeight: 700,
                                whiteSpace: 'nowrap',
                                overflow: 'hidden',
                                textOverflow: 'ellipsis',
                              }}
                            >
                              {build.slot + 1}. {build.name}
                            </span>
                          )}
                        </div>
                        <button
                          className="hud-pill"
                          style={{ padding: '4px 7px' }}
                          onClick={() => startRename(build)}
                          title="Rename Build Slot"
                        >
                          <Pencil size={11} />
                        </button>
                      </div>

                      <div style={{ fontSize: 10.5, color: '#94a3b8' }}>
                        {build.customization.bodyKit.replace('_', ' ')} ·{' '}
                        {build.customization.rearWing.replace('_', ' ')} ·{' '}
                        {build.customization.wheelStyle.replace('_', ' ')} ·{' '}
                        {build.customization.camberDeg.toFixed(1)}°
                      </div>

                      <div style={{ display: 'flex', gap: 6 }}>
                        <button
                          className={`hud-pill ${isActive ? 'active' : ''}`}
                          style={{ flex: 1, justifyContent: 'center', padding: '5px 8px', fontSize: 10 }}
                          onClick={() => onLoadBuildSlot(build.slot)}
                        >
                          <FolderOpen size={11} /> Load
                        </button>
                        <button
                          className="hud-pill"
                          style={{ flex: 1, justifyContent: 'center', padding: '5px 8px', fontSize: 10 }}
                          onClick={() => onSaveBuildSlot(build.slot)}
                        >
                          <Save size={11} /> Save Current
                        </button>
                      </div>
                    </div>
                  );
                })}
              </section>

              {/* Drivetrain & Gearbox */}
              <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div style={sectionTitleStyle}>POWERTRAIN & TRANSMISSION</div>
                <div style={{ display: 'flex', gap: 6 }}>
                  {(['RWD', 'AWD', 'FWD'] as DrivetrainMode[]).map((dt) => (
                    <button
                      key={dt}
                      className={`hud-pill ${tuning.drivetrain === dt ? 'active' : ''}`}
                      style={{ flex: 1, justifyContent: 'center' }}
                      onClick={() => onChangeTuning({ drivetrain: dt })}
                    >
                      {dt}
                    </button>
                  ))}
                </div>
                <div style={{ display: 'flex', gap: 6 }}>
                  {(['AUTO', 'MANUAL'] as TransmissionMode[]).map((tr) => (
                    <button
                      key={tr}
                      className={`hud-pill ${tuning.transmission === tr ? 'active' : ''}`}
                      style={{ flex: 1, justifyContent: 'center' }}
                      onClick={() => onChangeTuning({ transmission: tr })}
                    >
                      {tr}
                    </button>
                  ))}
                </div>
              </section>

              {/* Physics Calibration */}
              <section style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div style={sectionTitleStyle}>SUSPENSION, AERO & BRAKE TUNING</div>

                <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                    <span>Suspension Stiffness</span>
                    <span className="tabular">{Math.round(tuning.suspensionStiffness * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    className="apex-slider"
                    min={0.65}
                    max={1.55}
                    step={0.05}
                    value={tuning.suspensionStiffness}
                    onChange={(e) =>
                      onChangeTuning({ suspensionStiffness: parseFloat(e.target.value) })
                    }
                  />
                </label>

                <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                    <span>Aero Downforce</span>
                    <span className="tabular">{Math.round(tuning.downforceMultiplier * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    className="apex-slider"
                    min={0.5}
                    max={1.8}
                    step={0.05}
                    value={tuning.downforceMultiplier}
                    onChange={(e) =>
                      onChangeTuning({ downforceMultiplier: parseFloat(e.target.value) })
                    }
                  />
                </label>

                <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                    <span>Brake Bias (Front / Rear)</span>
                    <span className="tabular">
                      {Math.round(tuning.brakeBias * 100)}% /{' '}
                      {Math.round((1 - tuning.brakeBias) * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    className="apex-slider"
                    min={0.48}
                    max={0.78}
                    step={0.01}
                    value={tuning.brakeBias}
                    onChange={(e) => onChangeTuning({ brakeBias: parseFloat(e.target.value) })}
                  />
                </label>
              </section>

              {/* Electronic Assists */}
              <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div style={sectionTitleStyle}>ELECTRONICS & SIMULATION</div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                  {(
                    [
                      ['abs', 'ABS'],
                      ['tcs', 'TCS'],
                      ['esc', 'ESC'],
                      ['driftAssist', 'Drift Assist'],
                      ['mechanicalWear', 'Mech Wear'],
                    ] as const
                  ).map(([key, label]) => (
                    <button
                      key={key}
                      className={`hud-pill ${tuning[key] ? 'active' : ''}`}
                      style={{ justifyContent: 'center' }}
                      onClick={() => onChangeTuning({ [key]: !tuning[key] })}
                    >
                      {label}: {tuning[key] ? 'ON' : 'OFF'}
                    </button>
                  ))}
                </div>
              </section>

              {/* World Time, Weather & Graphics */}
              <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div style={sectionTitleStyle}>WORLD TIME, WEATHER & GRAPHICS</div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                  {(
                    [
                      ['golden_hour', 'Golden Hour'],
                      ['high_noon', 'High Noon'],
                      ['retro_sunset', '80s Sunset'],
                      ['overcast_mist', 'Coastal Mist'],
                      ['deep_dusk', 'Deep Dusk'],
                      ['midnight_neon', 'Midnight Neon'],
                    ] as Array<[TimeOfDayPreset, string]>
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      className={`hud-pill ${world.timeOfDay === id ? 'active' : ''}`}
                      style={{ justifyContent: 'center' }}
                      onClick={() => onChangeWorld({ timeOfDay: id })}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                <div style={{ display: 'flex', gap: 6 }}>
                  <button
                    className={`hud-pill ${world.weather === 'clear' ? 'active' : ''}`}
                    style={{ flex: 1, justifyContent: 'center' }}
                    onClick={() => onChangeWorld({ weather: 'clear' })}
                  >
                    Dry Clear
                  </button>
                  <button
                    className={`hud-pill ${world.weather === 'rain' ? 'active' : ''}`}
                    style={{ flex: 1, justifyContent: 'center' }}
                    onClick={() => onChangeWorld({ weather: 'rain' })}
                  >
                    Dynamic Rain
                  </button>
                </div>

                <div style={{ display: 'flex', gap: 6 }}>
                  {(['ultra', 'high', 'balanced', 'performance'] as GraphicsPreset[]).map((q) => (
                    <button
                      key={q}
                      className={`hud-pill ${world.graphics === q ? 'active' : ''}`}
                      style={{ flex: 1, justifyContent: 'center', fontSize: 10 }}
                      onClick={() => onChangeWorld({ graphics: q })}
                    >
                      {q}
                    </button>
                  ))}
                </div>
                {onOpenGraphics && (
                  <button
                    className="hud-pill"
                    style={{ width: '100%', justifyContent: 'center' }}
                    onClick={onOpenGraphics}
                  >
                    <Sparkles size={13} /> Optical & Shader Settings...
                  </button>
                )}
              </section>
            </>
          )}
        </div>
      </aside>
    </div>
  );
};
