import * as THREE from 'three';

export interface HeadlightConeMaterialHandle {
  material: THREE.ShaderMaterial;
  setState: (intensity: number, nightFactor: number, rainFactor: number) => void;
}

/**
 * Creates an open-ended tapered beam cone geometry extending from z = 0 toward -Z.
 * Narrow aperture at z = 0, expanding gently over `length` meters.
 */
export function createHeadlightConeGeometry(
  nearRadius = 0.095,
  farRadius = 2.35,
  length = 28.0
): THREE.BufferGeometry {
  const geo = new THREE.CylinderGeometry(nearRadius, farRadius, length, 32, 8, true);
  // Move narrow end (originally at +length/2) to origin, wide end to -length along Y
  geo.translate(0, -length * 0.5, 0);
  // Rotate +X by +90 deg so -Y maps to -Z forward
  geo.rotateX(Math.PI * 0.5);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Volumetric headlight cone ShaderMaterial with Fresnel silhouette edge fade,
 * soft axial ramp-in ahead of the lens (preventing nose white-blobs),
 * and view-axis optical attenuation so Chase Cam behind the car never sees
 * milky opaque cones.
 */
export function createHeadlightConeMaterial(): HeadlightConeMaterialHandle {
  const material = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.FrontSide,
    uniforms: {
      uIntensity: { value: 0.0 },
      uNightFactor: { value: 0.0 },
      uRainFactor: { value: 0.0 },
      uColor: { value: new THREE.Color(0xdbeeff) },
    },
    vertexShader: /* glsl */ `
      varying vec3 vViewPos;
      varying vec3 vViewNormal;
      varying vec3 vBeamDirView;
      varying float vAxial;

      void main() {
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vViewPos = mvPos.xyz;
        vViewNormal = normalize(normalMatrix * normal);
        vBeamDirView = normalize((modelViewMatrix * vec4(0.0, 0.0, -1.0, 0.0)).xyz);
        // CylinderGeometry uv.y = 1 at narrow lens end (z=0), 0 at far end (z=-length)
        vAxial = clamp(1.0 - uv.y, 0.0, 1.0);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uIntensity;
      uniform float uNightFactor;
      uniform float uRainFactor;
      uniform vec3 uColor;

      varying vec3 vViewPos;
      varying vec3 vViewNormal;
      varying vec3 vBeamDirView;
      varying float vAxial;

      void main() {
        if (uIntensity <= 0.001) discard;

        vec3 N = normalize(vViewNormal);
        vec3 V = normalize(-vViewPos);
        vec3 B = normalize(vBeamDirView);

        // Smooth Fresnel fade at cone silhouette edges
        float ndotv = abs(dot(N, V));
        float edgeFade = pow(ndotv, 2.1);

        // Soft entry just in front of lens + smooth atmospheric dissipation over beam length
        float nearFade = smoothstep(0.0, 0.15, vAxial);
        float farFade = pow(clamp(1.0 - vAxial, 0.0, 1.0), 2.15);

        // Attenuate when camera looks nearly straight down the beam from behind (Chase Cam)
        // so beams frame the road ahead without forming a white blob behind the lens.
        float align = abs(dot(V, B));
        float angleAtten = mix(1.0, 0.38, pow(align, 2.2));

        // Subtle atmospheric mist scattering boost in night/tunnel/rain
        float mistBoost = mix(0.24, 1.0, clamp(uNightFactor * 0.85 + uRainFactor * 0.55, 0.0, 1.0));
        float alpha = edgeFade * nearFade * farFade * angleAtten * mistBoost * uIntensity * 0.14;

        if (alpha <= 0.001) discard;

        vec3 col = uColor * (0.75 + 0.45 * (1.0 - vAxial)) * alpha;
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });

  return {
    material,
    setState: (intensity: number, nightFactor: number, rainFactor: number) => {
      material.uniforms.uIntensity.value = intensity;
      material.uniforms.uNightFactor.value = nightFactor;
      material.uniforms.uRainFactor.value = rainFactor;
    },
  };
}
