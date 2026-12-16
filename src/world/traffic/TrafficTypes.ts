import * as THREE from 'three';
import type { RimDesignStyle } from './AutoLoftBuilder';

export type NPCVehicleClassId =
  | 'retro_coupe'
  | 'sports_fastback'
  | 'compact_hatch'
  | 'family_suv'
  | 'box_truck'
  | 'semi_trailer';

export const NPC_CLASS_ORDER: readonly NPCVehicleClassId[] = [
  'retro_coupe',
  'sports_fastback',
  'compact_hatch',
  'family_suv',
  'box_truck',
  'semi_trailer',
];

export interface WheelMountSpec {
  x: number;
  y: number;
  z: number;
  radius: number;
  width: number;
  isFront: boolean;
  isLeft: boolean;
  rimStyle: RimDesignStyle;
  caliperColorHex: number;
}

export interface HeadlightProjectorMount {
  x: number;
  y: number;
  z: number;
  w: number;
  h: number;
  ry?: number;
}

export interface LightBladeMount {
  x: number;
  y: number;
  z: number;
  w: number;
  h: number;
  d?: number;
  ry?: number;
  rz?: number;
}

export interface TurnSignalMount {
  x: number;
  y: number;
  z: number;
  w: number;
  h: number;
  d: number;
  side: -1 | 1;
}

export interface ClearanceMarkerMount {
  x: number;
  y: number;
  z: number;
  radius: number;
  isRed: boolean;
}

export interface NPCVehicleModelSpec {
  id: NPCVehicleClassId;
  halfLength: number;
  halfWidth: number;
  height: number;
  wheelbase: number;
  meanWheelRadius: number;
  shadowWidth: number;
  shadowLength: number;
  bodyPaintGeo: THREE.BufferGeometry;
  trimMatGeo: THREE.BufferGeometry;
  glassGeo: THREE.BufferGeometry;
  chromeGeo: THREE.BufferGeometry;
  lensCoverGeo: THREE.BufferGeometry;
  wheels: WheelMountSpec[];
  headlightProjectors: HeadlightProjectorMount[];
  drlStrips: LightBladeMount[];
  taillightBlades: LightBladeMount[];
  thirdBrakeLight: LightBladeMount;
  turnSignals: TurnSignalMount[];
  clearanceMarkers?: ClearanceMarkerMount[];
  dispose: () => void;
}
