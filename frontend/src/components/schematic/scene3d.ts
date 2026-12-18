import {
  AdditiveBlending,
  AmbientLight,
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  CanvasTexture,
  Color,
  CylinderGeometry,
  DirectionalLight,
  Group,
  HemisphereLight,
  IcosahedronGeometry,
  InterleavedBufferAttribute,
  Line,
  LineBasicMaterial,
  LineDashedMaterial,
  LineSegments,
  Material,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  MeshLambertMaterial,
  MeshStandardMaterial,
  Object3D,
  OctahedronGeometry,
  PCFShadowMap,
  PerspectiveCamera,
  Points,
  QuadraticBezierCurve3,
  Scene,
  ShaderMaterial,
  SphereGeometry,
  SRGBColorSpace,
  Texture,
  TorusGeometry,
  Vector3,
  WebGLRenderer,
  WireframeGeometry,
} from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { CSS2DObject, CSS2DRenderer } from "three/addons/renderers/CSS2DRenderer.js";
import { clamp01, easeInOut, easeOut, fract, lerp } from "./easing";
import { D2R, TRACK_LIMIT_DEG, trackingAngle } from "./solar";

/* ------------------------------------------------------------------ */
/* Public contract                                                      */
/* ------------------------------------------------------------------ */

export interface SceneFrame {
  hour: number;
  front: number;
  rear: number;
}

export interface SceneOptions {
  getFrame: () => SceneFrame;
  dayOfYear: number;
  reducedMotion: boolean;
  outage: boolean;
  onInteract?: () => void;
}

/* ------------------------------------------------------------------ */
/* Constants: geometry is in metres, roughly to scale                   */
/* ------------------------------------------------------------------ */

const PIVOT_Y = 1.55; // torque-tube height
const ROW_HALF = 3.1; // half length of the module string along the axis
const ARM_Z = 3.36; // sensor arm at the north end of the torque tube
const TRACK_LIMIT = TRACK_LIMIT_DEG * D2R;

const SUN_CENTER = new Vector3(0, 0.5, -4.4);
const SUN_RADIUS = 4.0;

const C = {
  sky: 0x0b1222,
  slab: 0x18253f,
  slabTop: 0x24344f,
  grid: 0x3a4d70,
  gravel: 0x2c3d5c,
  steel: 0x7d8ca3,
  post: 0x56657c,
  frame: 0xa9b6c8,
  white: 0xe2e8f0,
  sun: 0xfbbf24,
  direct: 0xfbbf24,
  reflected: 0xcbd5e1,
  online: 0x60a5fa,
  offline: 0xf87171,
  virtual: 0x2dd4bf,
  met: 0x94a3b8,
  cloud: 0x64748b,
} as const;

const ONLINE = new Color(C.online);
const OFFLINE = new Color(C.offline);
const VIRTUAL = new Color(C.virtual);

/* Camera on the east-north-east side, low enough to see under the modules. */
const DEFAULT_TARGET = new Vector3(0, 1.2, 0);
const DEFAULT_POLAR = 1.27; // radians from vertical
const DEFAULT_AZIMUTH = -0.85; // radians from +z toward +x
const BASE_RADIUS = 14.2;

/* ------------------------------------------------------------------ */
/* Sun geometry                                                         */
/* ------------------------------------------------------------------ */

/** Where the sun is drawn: on an arc behind the row, in the plane the tracker rotates in. */
function sunDisplayPosition(angle: number, out: Vector3) {
  return out.set(
    SUN_CENTER.x - Math.sin(angle) * SUN_RADIUS,
    SUN_CENTER.y + Math.cos(angle) * SUN_RADIUS,
    SUN_CENTER.z,
  );
}

/* ------------------------------------------------------------------ */
/* Textures (drawn on canvas with solid fills only)                     */
/* ------------------------------------------------------------------ */

function cellTexture(kind: "front" | "rear", anisotropy: number): CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 256;
  const g = canvas.getContext("2d");
  if (!g) throw new Error("2D canvas unavailable");

  const cols = 10;
  const rows = 6;
  const pad = 9;
  const gap = 4;
  const cw = (canvas.width - pad * 2 - gap * (cols - 1)) / cols;
  const ch = (canvas.height - pad * 2 - gap * (rows - 1)) / rows;

  g.fillStyle = kind === "front" ? "#0d1a36" : "#41587f";
  g.fillRect(0, 0, canvas.width, canvas.height);

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const x = pad + c * (cw + gap);
      const y = pad + r * (ch + gap);
      g.fillStyle = kind === "front" ? "#2452a8" : "#2b4170";
      g.fillRect(x, y, cw, ch);
      g.fillStyle = kind === "front" ? "rgba(147, 176, 222, 0.55)" : "rgba(120, 140, 178, 0.45)";
      for (let b = 1; b <= 3; b++) {
        g.fillRect(x, y + (ch * b) / 4 - 0.75, cw, 1.5);
      }
    }
  }

  const tex = new CanvasTexture(canvas);
  tex.colorSpace = SRGBColorSpace;
  tex.anisotropy = anisotropy;
  return tex;
}

/* ------------------------------------------------------------------ */
/* Light particles: one draw call per stream, solid discs               */
/* ------------------------------------------------------------------ */

const PARTICLE_VERT = /* glsl */ `
  attribute float aAlpha;
  uniform float uSize;
  uniform float uScale;
  varying float vAlpha;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    gl_PointSize = max(1.5, uSize * uScale / -mv.z);
    vAlpha = aAlpha;
  }
`;

const STREAK_VERT = /* glsl */ `
  attribute float aAlpha;
  varying float vAlpha;
  void main() {
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    vAlpha = aAlpha;
  }
`;

const STREAK_FRAG = /* glsl */ `
  uniform vec3 uColor;
  uniform float uOpacity;
  varying float vAlpha;
  void main() {
    gl_FragColor = vec4(uColor, vAlpha * uOpacity);
  }
`;

const PARTICLE_FRAG = /* glsl */ `
  uniform vec3 uColor;
  uniform float uOpacity;
  varying float vAlpha;
  void main() {
    vec2 c = gl_PointCoord - 0.5;
    if (dot(c, c) > 0.25) discard;
    gl_FragColor = vec4(uColor, vAlpha * uOpacity);
  }
`;

type PathFn = (i: number, t: number, out: Vector3) => void;

class ParticleStream {
  readonly group = new Group();
  readonly material: ShaderMaterial;
  private readonly geom: BufferGeometry;
  private readonly pos: Float32Array;
  private readonly alpha: Float32Array;
  /* Each particle also draws a short solid tail along its path, so light reads as rays. */
  private readonly tailGeom: BufferGeometry;
  private readonly tailPos: Float32Array;
  private readonly tailAlpha: Float32Array;
  private readonly phase: Float32Array;
  private readonly rate: Float32Array;
  /** Per-particle random parameters, three per particle, read by the path function. */
  readonly rand: Float32Array;
  private readonly tmp = new Vector3();

  constructor(
    readonly max: number,
    color: number,
    size: number,
    opacity: number,
    private readonly speed: number,
    private readonly tail: number,
  ) {
    this.pos = new Float32Array(max * 3);
    this.tailPos = new Float32Array(max * 6);
    this.tailAlpha = new Float32Array(max * 2);
    this.alpha = new Float32Array(max);
    this.phase = new Float32Array(max);
    this.rate = new Float32Array(max);
    this.rand = new Float32Array(max * 3);
    for (let i = 0; i < max; i++) {
      this.phase[i] = Math.random();
      this.rate[i] = 0.8 + Math.random() * 0.4;
      this.rand[i * 3] = Math.random();
      this.rand[i * 3 + 1] = Math.random();
      this.rand[i * 3 + 2] = Math.random();
    }
    this.geom = new BufferGeometry();
    this.geom.setAttribute("position", new BufferAttribute(this.pos, 3));
    this.geom.setAttribute("aAlpha", new BufferAttribute(this.alpha, 1));
    this.geom.setDrawRange(0, 0);
    this.material = new ShaderMaterial({
      vertexShader: PARTICLE_VERT,
      fragmentShader: PARTICLE_FRAG,
      transparent: true,
      depthWrite: false,
      blending: AdditiveBlending,
      uniforms: {
        uColor: { value: new Color(color) },
        uOpacity: { value: opacity },
        uSize: { value: size },
        uScale: { value: 600 },
      },
    });
    const points = new Points(this.geom, this.material);
    points.frustumCulled = false;

    this.tailGeom = new BufferGeometry();
    this.tailGeom.setAttribute("position", new BufferAttribute(this.tailPos, 3));
    this.tailGeom.setAttribute("aAlpha", new BufferAttribute(this.tailAlpha, 1));
    this.tailGeom.setDrawRange(0, 0);
    const tails = new LineSegments(
      this.tailGeom,
      new ShaderMaterial({
        vertexShader: STREAK_VERT,
        fragmentShader: STREAK_FRAG,
        transparent: true,
        depthWrite: false,
        blending: AdditiveBlending,
        uniforms: { uColor: { value: new Color(color) }, uOpacity: { value: opacity * 0.55 } },
      }),
    );
    tails.frustumCulled = false;
    this.group.add(tails, points);
  }

  setScale(scale: number) {
    this.material.uniforms.uScale.value = scale;
  }

  update(time: number, active: number, path: PathFn) {
    const n = Math.max(0, Math.min(this.max, Math.round(active)));
    for (let i = 0; i < n; i++) {
      const t = fract(time * this.speed * this.rate[i] + this.phase[i]);
      path(i, t, this.tmp);
      const x = this.tmp.x;
      const y = this.tmp.y;
      const z = this.tmp.z;
      this.pos[i * 3] = x;
      this.pos[i * 3 + 1] = y;
      this.pos[i * 3 + 2] = z;
      const a = Math.min(1, t / 0.16) * Math.min(1, (1 - t) / 0.1);
      this.alpha[i] = a;

      path(i, Math.max(0, t - this.tail), this.tmp);
      const o = i * 6;
      this.tailPos[o] = this.tmp.x;
      this.tailPos[o + 1] = this.tmp.y;
      this.tailPos[o + 2] = this.tmp.z;
      this.tailPos[o + 3] = x;
      this.tailPos[o + 4] = y;
      this.tailPos[o + 5] = z;
      this.tailAlpha[i * 2] = a;
      this.tailAlpha[i * 2 + 1] = a;
    }
    this.geom.setDrawRange(0, n);
    this.tailGeom.setDrawRange(0, n * 2);
    (this.geom.getAttribute("position") as BufferAttribute).needsUpdate = true;
    (this.geom.getAttribute("aAlpha") as BufferAttribute).needsUpdate = true;
    (this.tailGeom.getAttribute("position") as BufferAttribute).needsUpdate = true;
    (this.tailGeom.getAttribute("aAlpha") as BufferAttribute).needsUpdate = true;
  }
}

/* ------------------------------------------------------------------ */
/* Data links: a curved line plus packets travelling along it           */
/* ------------------------------------------------------------------ */

interface LinkSpec {
  from: (out: Vector3) => Vector3;
  to: (out: Vector3) => Vector3;
  lift: number;
  color: number;
  /** Opacity in normal mode and in outage mode; the scene cross-fades between them. */
  normal: number;
  outage: number;
  packets: number;
  broken?: boolean;
}

const LINK_SEGMENTS = 36;

class DataLink {
  readonly group = new Group();
  private readonly geom = new LineSegmentsGeometry();
  private readonly pos = new Float32Array(LINK_SEGMENTS * 2 * 3);
  private readonly line: LineSegments2;
  private readonly lineMaterial: LineMaterial;
  private distancesReady = false;
  private readonly packetMaterial: MeshBasicMaterial;
  private readonly packets: Mesh[] = [];
  private readonly curve = new QuadraticBezierCurve3(new Vector3(), new Vector3(), new Vector3());
  private readonly a = new Vector3();
  private readonly b = new Vector3();
  readonly midpoint = new Vector3();

  constructor(readonly spec: LinkSpec, packetGeometry: BufferGeometry) {
    // Fat lines (px width). setPositions keeps a reference to `pos`, so frames update it in place.
    this.geom.setPositions(this.pos);
    this.lineMaterial = new LineMaterial({
      color: spec.color,
      linewidth: spec.broken ? 1.75 : 2,
      transparent: true,
      depthWrite: false,
      dashed: !!spec.broken,
      dashSize: 0.13,
      gapSize: 0.09,
    });
    this.line = new LineSegments2(this.geom, this.lineMaterial);
    this.line.frustumCulled = false;
    this.group.add(this.line);

    this.packetMaterial = new MeshBasicMaterial({ color: spec.color, transparent: true });
    for (let i = 0; i < spec.packets; i++) {
      const m = new Mesh(packetGeometry, this.packetMaterial);
      this.packets.push(m);
      this.group.add(m);
    }
  }

  update(time: number, mix: number, speed: number) {
    const opacity = lerp(this.spec.normal, this.spec.outage, mix);
    this.group.visible = opacity > 0.01;
    if (!this.group.visible) return;

    this.spec.from(this.a);
    this.spec.to(this.b);
    const dist = this.a.distanceTo(this.b);
    this.curve.v0.copy(this.a);
    this.curve.v2.copy(this.b);
    this.curve.v1.copy(this.a).add(this.b).multiplyScalar(0.5);
    this.curve.v1.y += this.spec.lift + dist * 0.12;
    this.curve.getPoint(0.5, this.midpoint);

    const p = this.a;
    const q = this.b;
    for (let i = 0; i < LINK_SEGMENTS; i++) {
      const t0 = i / LINK_SEGMENTS;
      const t1 = (i + 1) / LINK_SEGMENTS;
      this.curve.getPoint(t0, p);
      this.curve.getPoint(t1, q);
      // A broken link leaves a visible gap in the middle.
      if (this.spec.broken && t1 > 0.42 && t0 < 0.58) q.copy(p);
      const o = i * 6;
      this.pos[o] = p.x;
      this.pos[o + 1] = p.y;
      this.pos[o + 2] = p.z;
      this.pos[o + 3] = q.x;
      this.pos[o + 4] = q.y;
      this.pos[o + 5] = q.z;
    }
    (this.geom.getAttribute("instanceStart") as InterleavedBufferAttribute).data.needsUpdate = true;
    if (this.spec.broken && !this.distancesReady) {
      // Dash phase only needs approximate distances; computing once avoids reallocating each frame.
      this.line.computeLineDistances();
      this.distancesReady = true;
    }

    this.lineMaterial.opacity = opacity * 0.9;
    this.packetMaterial.opacity = opacity;
    const n = this.packets.length;
    for (let k = 0; k < n; k++) {
      this.curve.getPoint(fract(time * speed + k / n), this.packets[k].position);
    }
  }
}

/* ------------------------------------------------------------------ */
/* Labels (HTML, rendered by CSS2DRenderer)                             */
/* ------------------------------------------------------------------ */

function makeLabel(
  kind: string,
  text: string,
  tone: string,
): { obj: CSS2DObject; el: HTMLDivElement; text: HTMLSpanElement } {
  const el = document.createElement("div");
  el.className = "s3d-label";
  el.dataset.kind = kind;
  el.dataset.tone = tone;
  const dot = document.createElement("span");
  dot.className = "s3d-dot";
  dot.setAttribute("aria-hidden", "true");
  const span = document.createElement("span");
  span.textContent = text;
  el.append(dot, span);
  const obj = new CSS2DObject(el);
  return { obj, el, text: span };
}

/* ------------------------------------------------------------------ */
/* The scene                                                            */
/* ------------------------------------------------------------------ */

export class BifacialScene {
  private readonly renderer: WebGLRenderer;
  private readonly labelRenderer: CSS2DRenderer;
  private readonly scene = new Scene();
  private readonly camera = new PerspectiveCamera(34, 1.5, 0.1, 100);
  private readonly controls: OrbitControls;

  private readonly tracker = new Group();
  private readonly frontSensor = new Group();
  private readonly rearSensor = new Group();
  private readonly virtualSensor = new Group();
  private readonly sun = new Group();
  private readonly cloud = new Group();
  private readonly anemometer = new Group();
  private readonly sunLight: DirectionalLight;
  private readonly hemi: HemisphereLight;

  private readonly rearDomeMat: MeshStandardMaterial;
  private readonly rearRingMat: MeshBasicMaterial;
  private readonly rearPulse: Mesh;
  private readonly rearPulseMat: MeshBasicMaterial;
  private readonly virtualWireMat: LineBasicMaterial;
  private readonly virtualCoreMat: MeshBasicMaterial;
  private readonly virtualCore: Mesh;
  private readonly screenMat: MeshBasicMaterial;
  private readonly rearFaceMat: MeshStandardMaterial;
  private readonly sunHaloMats: MeshBasicMaterial[] = [];
  private readonly cloudMat: MeshLambertMaterial;
  private readonly breakMark = new Group();
  private readonly breakMat: MeshBasicMaterial;

  private readonly direct: ParticleStream;
  private readonly ground: ParticleStream;
  private readonly reflected: ParticleStream;
  private readonly links: DataLink[] = [];
  private brokenLink: DataLink | null = null;

  private readonly labels: {
    front: ReturnType<typeof makeLabel>;
    rear: ReturnType<typeof makeLabel>;
    virtual: ReturnType<typeof makeLabel>;
    met: ReturnType<typeof makeLabel>;
    logger: ReturnType<typeof makeLabel>;
  };
  private readonly labelAnchors: Record<"front" | "rear" | "virtual", Object3D>;

  private readonly getFrame: () => SceneFrame;
  private dayOfYear: number;
  private reducedMotion: boolean;
  private onInteract?: () => void;

  private mixFrom = 0;
  private mixTo = 0;
  private mixStart = 0;
  private mixDuration = 1;
  private outage = false;

  private resetFrom: Vector3 | null = null;
  private resetStart = 0;

  private time = 0;
  private lastNow = performance.now();
  private running = false;
  private inView = true;
  private pageVisible = true;
  private disposed = false;

  private readonly resizeObserver: ResizeObserver;
  private readonly intersectionObserver: IntersectionObserver;
  private readonly sunDir = new Vector3();
  private readonly sunPos = new Vector3();
  private readonly trackerMatrix = new Matrix4();
  private readonly v1 = new Vector3();
  private readonly v2 = new Vector3();

  private readonly metPoint = new Vector3(-3.6, 1.38, -2.2);
  private readonly loggerPoint = new Vector3(-3.7, 1.12, 2.6);

  constructor(private readonly container: HTMLElement, opts: SceneOptions) {
    this.getFrame = opts.getFrame;
    this.dayOfYear = opts.dayOfYear;
    this.reducedMotion = opts.reducedMotion;
    this.onInteract = opts.onInteract;
    this.outage = opts.outage;
    this.mixFrom = this.mixTo = opts.outage ? 1 : 0;

    /* Renderer ------------------------------------------------------ */
    this.renderer = new WebGLRenderer({ antialias: true, powerPreference: "default" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(C.sky, 1);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = PCFShadowMap;
    const canvas = this.renderer.domElement;
    canvas.setAttribute("aria-hidden", "true");
    canvas.className = "s3d-canvas";
    container.appendChild(canvas);

    this.labelRenderer = new CSS2DRenderer();
    this.labelRenderer.domElement.className = "s3d-labels";
    container.appendChild(this.labelRenderer.domElement);

    const anisotropy = Math.min(4, this.renderer.capabilities.getMaxAnisotropy());

    /* Camera + controls --------------------------------------------- */
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.copy(DEFAULT_TARGET);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.enableZoom = false;
    this.controls.enablePan = false;
    this.controls.rotateSpeed = 0.55;
    this.controls.minPolarAngle = 0.7;
    this.controls.maxPolarAngle = 1.45;
    this.controls.minAzimuthAngle = -2.3;
    this.controls.maxAzimuthAngle = 1.2;
    // Vertical swipes keep scrolling the page on touch screens; horizontal drags rotate.
    canvas.style.touchAction = "pan-y";
    this.controls.addEventListener("start", this.handleInteract);
    this.placeCamera(this.camera.position);

    /* Lights -------------------------------------------------------- */
    this.hemi = new HemisphereLight(0xdbe3ef, 0x24344f, 1.6);
    this.scene.add(this.hemi);
    this.scene.add(new AmbientLight(0xffffff, 0.18));
    this.sunLight = new DirectionalLight(0xfff1d6, 2);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(1024, 1024);
    const sc = this.sunLight.shadow.camera;
    sc.left = -6.5;
    sc.right = 6.5;
    sc.top = 6.5;
    sc.bottom = -6.5;
    sc.near = 0.5;
    sc.far = 30;
    this.sunLight.shadow.bias = -0.0006;
    this.scene.add(this.sunLight, this.sunLight.target);
    this.sunLight.target.position.set(0, 0.6, 0);

    /* Ground: a finite slab, so the scene reads as a model on a table -- */
    const slab = new Mesh(
      new BoxGeometry(10.4, 0.3, 8.6),
      [
        new MeshStandardMaterial({ color: C.slab, roughness: 1 }),
        new MeshStandardMaterial({ color: C.slab, roughness: 1 }),
        new MeshStandardMaterial({ color: C.slabTop, roughness: 0.95 }),
        new MeshStandardMaterial({ color: C.slab, roughness: 1 }),
        new MeshStandardMaterial({ color: C.slab, roughness: 1 }),
        new MeshStandardMaterial({ color: C.slab, roughness: 1 }),
      ],
    );
    slab.position.y = -0.15;
    slab.receiveShadow = true;
    this.scene.add(slab);

    const gravel = new Mesh(
      new BoxGeometry(3.2, 0.01, 7.2),
      new MeshStandardMaterial({ color: C.gravel, roughness: 1 }),
    );
    gravel.position.set(0, 0.006, 0);
    gravel.receiveShadow = true;
    this.scene.add(gravel);

    this.scene.add(this.buildGrid(10.4, 8.6, 0.5));

    /* Sun, its path, and a cloud that thickens when POA drops ---------- */
    this.buildSun();
    this.buildSunPath();
    this.cloudMat = new MeshLambertMaterial({ color: C.cloud, transparent: true, opacity: 0, flatShading: true });
    const puffs: [number, number, number, number][] = [
      [0, 0, 0, 0.55],
      [0.55, -0.08, 0.1, 0.42],
      [-0.55, -0.1, 0.05, 0.45],
      [0.2, 0.28, -0.05, 0.4],
      [-0.25, 0.22, 0.1, 0.36],
    ];
    for (const [x, y, z, r] of puffs) {
      const m = new Mesh(new IcosahedronGeometry(r, 1), this.cloudMat);
      m.position.set(x, y, z);
      this.cloud.add(m);
    }
    this.cloud.visible = false;
    this.scene.add(this.cloud);

    /* Tracker row --------------------------------------------------- */
    this.tracker.position.set(0, PIVOT_Y, 0);
    this.scene.add(this.tracker);

    const steel = new MeshStandardMaterial({ color: C.steel, metalness: 0.55, roughness: 0.45 });
    const frameMat = new MeshStandardMaterial({ color: C.frame, metalness: 0.6, roughness: 0.35 });
    const tube = new Mesh(new CylinderGeometry(0.075, 0.075, ROW_HALF * 2 + 0.6, 18), steel);
    tube.rotation.x = Math.PI / 2;
    tube.castShadow = true;
    this.tracker.add(tube);

    for (const x of [-0.55, 0.55]) {
      const rail = new Mesh(new BoxGeometry(0.06, 0.05, ROW_HALF * 2), steel);
      rail.position.set(x, 0.07, 0);
      rail.castShadow = true;
      this.tracker.add(rail);
    }

    const frontTex = cellTexture("front", anisotropy);
    const rearTex = cellTexture("rear", anisotropy);
    const frontFaceMat = new MeshStandardMaterial({ map: frontTex, roughness: 0.32, metalness: 0.18 });
    this.rearFaceMat = new MeshStandardMaterial({
      map: rearTex,
      roughness: 0.6,
      metalness: 0.05,
      emissive: new Color(0xdbe7f5),
      emissiveIntensity: 0,
    });
    const moduleGeom = new BoxGeometry(2.0, 0.045, 1.0);
    const moduleMats: Material[] = [frameMat, frameMat, frontFaceMat, this.rearFaceMat, frameMat, frameMat];
    for (let i = 0; i < 6; i++) {
      const m = new Mesh(moduleGeom, moduleMats);
      m.position.set(0, 0.118, -ROW_HALF + 0.5 + i * 1.04);
      m.castShadow = true;
      m.receiveShadow = true;
      this.tracker.add(m);
    }

    // Sensor arm at the north end: POA sensor on top, rear pyranometer underneath.
    const arm = new Mesh(new BoxGeometry(1.7, 0.035, 0.07), steel);
    arm.position.set(0, 0.11, ARM_Z);
    this.tracker.add(arm);

    const baseGeom = new CylinderGeometry(0.13, 0.13, 0.06, 24);
    const domeGeom = new SphereGeometry(0.08, 20, 10, 0, Math.PI * 2, 0, Math.PI / 2);
    const whiteMat = new MeshStandardMaterial({ color: C.white, roughness: 0.4 });

    this.frontSensor.position.set(0.62, 0.16, ARM_Z);
    const fBase = new Mesh(baseGeom, whiteMat);
    const fDome = new Mesh(
      domeGeom,
      new MeshStandardMaterial({ color: 0xfef3c7, roughness: 0.1, emissive: new Color(C.sun), emissiveIntensity: 0.35 }),
    );
    fDome.position.y = 0.03;
    this.frontSensor.add(fBase, fDome);
    this.tracker.add(this.frontSensor);

    this.rearSensor.position.set(-0.62, 0.06, ARM_Z);
    this.rearSensor.rotation.x = Math.PI; // faces the ground
    const rBase = new Mesh(baseGeom, whiteMat);
    this.rearDomeMat = new MeshStandardMaterial({
      color: 0xdbeafe,
      roughness: 0.1,
      emissive: new Color(C.online),
      emissiveIntensity: 0.5,
    });
    const rDome = new Mesh(domeGeom, this.rearDomeMat);
    rDome.position.y = 0.03;
    const ringGeom = new TorusGeometry(0.2, 0.016, 8, 48);
    this.rearRingMat = new MeshBasicMaterial({ color: C.online, transparent: true });
    const ring = new Mesh(ringGeom, this.rearRingMat);
    ring.rotation.x = Math.PI / 2;
    this.rearPulseMat = new MeshBasicMaterial({ color: C.online, transparent: true, depthWrite: false });
    this.rearPulse = new Mesh(ringGeom, this.rearPulseMat);
    this.rearPulse.rotation.x = Math.PI / 2;
    this.rearSensor.add(rBase, rDome, ring, this.rearPulse);
    this.tracker.add(this.rearSensor);

    // Virtual sensor: a holographic stand-in that occupies the dead sensor's place.
    this.virtualSensor.position.copy(this.rearSensor.position);
    this.virtualSensor.position.y -= 0.1;
    this.virtualWireMat = new LineBasicMaterial({ color: C.virtual, transparent: true, opacity: 0 });
    const shell = new LineSegments(new WireframeGeometry(new IcosahedronGeometry(0.34, 1)), this.virtualWireMat);
    this.virtualCoreMat = new MeshBasicMaterial({ color: C.virtual, transparent: true, opacity: 0 });
    this.virtualCore = new Mesh(new OctahedronGeometry(0.12), this.virtualCoreMat);
    this.virtualSensor.add(shell, this.virtualCore);
    this.tracker.add(this.virtualSensor);

    // Posts and bearings (static).
    const postMat = new MeshStandardMaterial({ color: C.post, metalness: 0.4, roughness: 0.6 });
    for (const z of [-2.35, 0, 2.35]) {
      const post = new Mesh(new BoxGeometry(0.13, PIVOT_Y, 0.13), postMat);
      post.position.set(0, PIVOT_Y / 2, z);
      post.castShadow = true;
      const bearing = new Mesh(new BoxGeometry(0.24, 0.2, 0.2), steel);
      bearing.position.set(0, PIVOT_Y, z);
      this.scene.add(post, bearing);
    }

    this.buildMetStation(whiteMat, steel);
    this.screenMat = new MeshBasicMaterial({ color: C.online });
    this.buildLogger(steel);

    /* Particles ----------------------------------------------------- */
    this.direct = new ParticleStream(110, C.direct, 0.1, 0.95, 0.5, 0.14);
    this.ground = new ParticleStream(44, C.direct, 0.08, 0.45, 0.5, 0.14);
    this.reflected = new ParticleStream(80, C.reflected, 0.09, 0.9, 0.65, 0.2);
    this.scene.add(this.direct.group, this.ground.group, this.reflected.group);

    /* Data links ---------------------------------------------------- */
    const frontPos = (out: Vector3) => this.frontSensor.getWorldPosition(out);
    const rearPos = (out: Vector3) => this.rearSensor.getWorldPosition(out);
    const virtualPos = (out: Vector3) => this.virtualSensor.getWorldPosition(out);
    const metPos = (out: Vector3) => out.copy(this.metPoint);
    const loggerPos = (out: Vector3) => out.copy(this.loggerPoint);

    const specs: LinkSpec[] = [
      { from: frontPos, to: loggerPos, lift: 1.0, color: C.direct, normal: 1, outage: 1, packets: 3 },
      { from: metPos, to: loggerPos, lift: 1.55, color: C.met, normal: 0.85, outage: 0.85, packets: 3 },
      { from: rearPos, to: loggerPos, lift: 0.35, color: C.online, normal: 1, outage: 0, packets: 3 },
      { from: rearPos, to: loggerPos, lift: 0.35, color: C.offline, normal: 0, outage: 0.95, packets: 0, broken: true },
      { from: frontPos, to: virtualPos, lift: 0.25, color: C.direct, normal: 0, outage: 0.9, packets: 2 },
      { from: metPos, to: virtualPos, lift: 0.7, color: C.met, normal: 0, outage: 0.85, packets: 3 },
      { from: virtualPos, to: loggerPos, lift: -0.25, color: C.virtual, normal: 0, outage: 1, packets: 3 },
    ];
    const packetGeometry = new SphereGeometry(0.06, 12, 8);
    for (const s of specs) {
      const link = new DataLink(s, packetGeometry);
      if (s.broken) this.brokenLink = link;
      this.links.push(link);
      this.scene.add(link.group);
    }

    this.breakMat = new MeshBasicMaterial({ color: C.offline, transparent: true, opacity: 0 });
    const barGeom = new BoxGeometry(0.26, 0.045, 0.02);
    for (const r of [Math.PI / 4, -Math.PI / 4]) {
      const bar = new Mesh(barGeom, this.breakMat);
      bar.rotation.z = r;
      this.breakMark.add(bar);
    }
    this.scene.add(this.breakMark);

    /* Labels -------------------------------------------------------- */
    this.labels = {
      front: makeLabel("front", "Front POA sensor", "front"),
      rear: makeLabel("rear", "Rear pyranometer · online", "online"),
      virtual: makeLabel("virtual", "Virtual rear sensor · RF", "virtual"),
      met: makeLabel("met", "Met station", "met"),
      logger: makeLabel("logger", "Logger → Model B", "online"),
    };
    this.labelAnchors = { front: new Object3D(), rear: new Object3D(), virtual: new Object3D() };
    this.labelAnchors.front.add(this.labels.front.obj);
    this.labelAnchors.rear.add(this.labels.rear.obj);
    this.labelAnchors.virtual.add(this.labels.virtual.obj);
    this.scene.add(this.labelAnchors.front, this.labelAnchors.rear, this.labelAnchors.virtual);
    // Offsets are in label-heights (CSS2DObject.center), so stacking holds at any canvas size.
    this.labels.front.obj.center.set(0.5, 1.2);
    this.labels.rear.obj.center.set(0.5, -0.3);
    this.labels.virtual.obj.center.set(0.5, -1.55);
    this.labels.met.obj.center.set(0.5, 1.2);
    this.labels.logger.obj.center.set(0.5, -0.4);
    this.labels.met.obj.position.set(this.metPoint.x, 2.75, this.metPoint.z);
    this.labels.logger.obj.position.set(this.loggerPoint.x, 0.25, this.loggerPoint.z + 0.2);
    this.scene.add(this.labels.met.obj, this.labels.logger.obj);
    this.applyModeLabels();

    /* Lifecycle ----------------------------------------------------- */
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.intersectionObserver = new IntersectionObserver(
      (entries) => {
        this.inView = entries.some((e) => e.isIntersecting);
        this.syncRunning();
      },
      { rootMargin: "120px" },
    );
    this.intersectionObserver.observe(container);
    document.addEventListener("visibilitychange", this.handleVisibility);
    canvas.addEventListener("webglcontextlost", this.handleContextLost);

    this.resize();
    this.renderFrame(performance.now());
    this.syncRunning();
  }

  /* ---------------------------------------------------------------- */
  /* Public API                                                         */
  /* ---------------------------------------------------------------- */

  setMode(outage: boolean) {
    if (outage === this.outage) return;
    this.outage = outage;
    const now = performance.now();
    const current = this.currentMix(now);
    this.mixFrom = current;
    this.mixTo = outage ? 1 : 0;
    this.mixStart = now;
    // Retargeting mid-transition only covers the remaining distance.
    const full = this.reducedMotion ? 200 : 420;
    this.mixDuration = Math.max(1, full * Math.abs(this.mixTo - current));
    this.applyModeLabels();
    if (!this.running) this.renderFrame(now);
  }

  setDayOfYear(day: number) {
    this.dayOfYear = day;
  }

  setReducedMotion(reduced: boolean) {
    this.reducedMotion = reduced;
  }

  resetView() {
    if (this.reducedMotion) {
      this.placeCamera(this.camera.position);
      this.controls.update();
      return;
    }
    this.resetFrom = this.camera.position.clone();
    this.resetStart = performance.now();
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.renderer.setAnimationLoop(null);
    this.resizeObserver.disconnect();
    this.intersectionObserver.disconnect();
    document.removeEventListener("visibilitychange", this.handleVisibility);
    this.renderer.domElement.removeEventListener("webglcontextlost", this.handleContextLost);
    this.controls.removeEventListener("start", this.handleInteract);
    this.controls.dispose();

    const textures = new Set<Texture>();
    const materials = new Set<Material>();
    this.scene.traverse((obj) => {
      const o = obj as Mesh;
      if (o.geometry) o.geometry.dispose();
      const mat = o.material as Material | Material[] | undefined;
      if (mat) (Array.isArray(mat) ? mat : [mat]).forEach((m) => materials.add(m));
    });
    materials.forEach((m) => {
      const map = (m as MeshStandardMaterial).map;
      if (map) textures.add(map);
      m.dispose();
    });
    textures.forEach((t) => t.dispose());

    this.renderer.dispose();
    this.renderer.domElement.remove();
    this.labelRenderer.domElement.remove();
  }

  /* ---------------------------------------------------------------- */
  /* Builders                                                           */
  /* ---------------------------------------------------------------- */

  private buildGrid(w: number, d: number, step: number) {
    const pts: number[] = [];
    for (let x = -w / 2; x <= w / 2 + 1e-6; x += step) pts.push(x, 0.012, -d / 2, x, 0.012, d / 2);
    for (let z = -d / 2; z <= d / 2 + 1e-6; z += step) pts.push(-w / 2, 0.012, z, w / 2, 0.012, z);
    const g = new BufferGeometry();
    g.setAttribute("position", new BufferAttribute(new Float32Array(pts), 3));
    return new LineSegments(g, new LineBasicMaterial({ color: C.grid, transparent: true, opacity: 0.55 }));
  }

  private buildSun() {
    const core = new Mesh(new SphereGeometry(0.36, 28, 18), new MeshBasicMaterial({ color: C.sun }));
    this.sun.add(core);
    // Stepped halo: two flat translucent shells, no gradient.
    for (const [r, o] of [
      [0.6, 0.16],
      [0.92, 0.07],
    ] as const) {
      const mat = new MeshBasicMaterial({ color: C.sun, transparent: true, opacity: o, depthWrite: false });
      this.sunHaloMats.push(mat);
      this.sun.add(new Mesh(new SphereGeometry(r, 28, 18), mat));
    }
    this.scene.add(this.sun);
  }

  private buildSunPath() {
    const pts: Vector3[] = [];
    for (let h = 4.4; h <= 19.8; h += 0.1) {
      const { angle, up } = trackingAngle(h, this.dayOfYear);
      if (up < 0) continue;
      pts.push(sunDisplayPosition(angle, new Vector3()));
    }
    const g = new BufferGeometry().setFromPoints(pts);
    const line = new Line(
      g,
      new LineDashedMaterial({ color: C.sun, dashSize: 0.16, gapSize: 0.14, transparent: true, opacity: 0.32 }),
    );
    line.computeLineDistances();
    this.scene.add(line);
  }

  private buildMetStation(whiteMat: MeshStandardMaterial, steel: MeshStandardMaterial) {
    const g = new Group();
    g.position.set(this.metPoint.x, 0, this.metPoint.z);
    const mast = new Mesh(new CylinderGeometry(0.035, 0.045, 2.6, 12), steel);
    mast.position.y = 1.3;
    mast.castShadow = true;
    g.add(mast);
    // Radiation shield for the air-temperature probe.
    for (let i = 0; i < 6; i++) {
      const disc = new Mesh(new CylinderGeometry(0.13, 0.13, 0.02, 20), whiteMat);
      disc.position.set(0.16, 1.28 + i * 0.04, 0);
      g.add(disc);
    }
    const crossArm = new Mesh(new BoxGeometry(0.9, 0.03, 0.03), steel);
    crossArm.position.y = 2.5;
    g.add(crossArm);

    // Cup anemometer.
    this.anemometer.position.set(0.4, 2.62, 0);
    const hub = new Mesh(new CylinderGeometry(0.025, 0.025, 0.14, 10), steel);
    this.anemometer.add(hub);
    const cupGeom = new SphereGeometry(0.06, 12, 8, 0, Math.PI * 2, 0, Math.PI / 2);
    for (let i = 0; i < 3; i++) {
      const a = (i / 3) * Math.PI * 2;
      const spoke = new Mesh(new BoxGeometry(0.22, 0.012, 0.012), steel);
      spoke.position.set(Math.cos(a) * 0.11, 0.05, Math.sin(a) * 0.11);
      spoke.rotation.y = -a;
      const cup = new Mesh(cupGeom, whiteMat);
      cup.position.set(Math.cos(a) * 0.22, 0.05, Math.sin(a) * 0.22);
      cup.rotation.set(0, -a, Math.PI / 2);
      this.anemometer.add(spoke, cup);
    }
    const anemoMast = new Mesh(new CylinderGeometry(0.015, 0.015, 0.12, 8), steel);
    anemoMast.position.set(0.4, 2.56, 0);
    g.add(anemoMast, this.anemometer);

    // Wind vane.
    const vane = new Mesh(new BoxGeometry(0.3, 0.12, 0.012), whiteMat);
    vane.position.set(-0.45, 2.62, 0);
    g.add(vane);
    this.scene.add(g);
  }

  private buildLogger(steel: MeshStandardMaterial) {
    const g = new Group();
    g.position.set(this.loggerPoint.x, 0, this.loggerPoint.z);
    for (const x of [-0.2, 0.2]) {
      const leg = new Mesh(new CylinderGeometry(0.03, 0.03, 0.6, 8), steel);
      leg.position.set(x, 0.3, 0);
      g.add(leg);
    }
    const box = new Mesh(
      new BoxGeometry(0.62, 0.62, 0.32),
      new MeshStandardMaterial({ color: 0xd5dde8, roughness: 0.55, metalness: 0.1 }),
    );
    box.position.y = 0.9;
    box.castShadow = true;
    g.add(box);
    const screen = new Mesh(new BoxGeometry(0.4, 0.22, 0.01), this.screenMat);
    screen.position.set(0, 0.96, 0.165);
    g.add(screen);
    const antenna = new Mesh(new CylinderGeometry(0.01, 0.01, 0.4, 6), steel);
    antenna.position.set(0.22, 1.4, 0);
    g.add(antenna);
    this.scene.add(g);
  }

  /* ---------------------------------------------------------------- */
  /* Per-frame                                                          */
  /* ---------------------------------------------------------------- */

  private placeCamera(out: Vector3) {
    const aspect = this.camera.aspect || 1.52;
    // Narrower canvases pull back just enough to keep the sun path and props in frame.
    const radius = BASE_RADIUS * Math.pow(Math.max(1, 1.52 / aspect), 0.7);
    out.set(
      DEFAULT_TARGET.x + radius * Math.sin(DEFAULT_POLAR) * Math.sin(DEFAULT_AZIMUTH),
      DEFAULT_TARGET.y + radius * Math.cos(DEFAULT_POLAR),
      DEFAULT_TARGET.z + radius * Math.sin(DEFAULT_POLAR) * Math.cos(DEFAULT_AZIMUTH),
    );
    return out;
  }

  private currentMix(now: number) {
    const t = clamp01((now - this.mixStart) / this.mixDuration);
    return lerp(this.mixFrom, this.mixTo, easeInOut(t));
  }

  private applyModeLabels() {
    const o = this.outage;
    this.labels.rear.text.textContent = o ? "Rear pyranometer · offline" : "Rear pyranometer · online";
    this.labels.rear.el.dataset.tone = o ? "offline" : "online";
    this.labels.logger.text.textContent = o ? "Logger → Model C" : "Logger → Model B";
    this.labels.logger.el.dataset.tone = o ? "virtual" : "online";
  }

  private renderFrame(now: number) {
    const dt = Math.min(0.05, (now - this.lastNow) / 1000);
    this.lastNow = now;
    this.time += dt * (this.reducedMotion ? 0.35 : 1);
    const time = this.time;
    const frame = this.getFrame();
    const mix = this.currentMix(now);
    const front01 = clamp01(frame.front / 1050);
    const rear01 = clamp01(frame.rear / 160);

    /* Sun + tracker ------------------------------------------------- */
    const { angle, up } = trackingAngle(frame.hour, this.dayOfYear);
    sunDisplayPosition(angle, this.sunPos);
    this.sun.position.copy(this.sunPos);
    this.sunLight.position.copy(this.sunPos);
    this.sunLight.intensity = 0.6 + 2.6 * front01;
    this.hemi.intensity = 1.35 + 0.5 * front01;
    this.sunHaloMats[0].opacity = 0.05 + 0.13 * front01;
    this.sunHaloMats[1].opacity = 0.02 + 0.06 * front01;
    this.tracker.rotation.z = Math.max(-TRACK_LIMIT, Math.min(TRACK_LIMIT, angle));
    this.tracker.updateMatrixWorld(true);
    this.trackerMatrix.copy(this.tracker.matrixWorld);
    this.sunDir.copy(this.sunPos).sub(this.tracker.position).normalize();

    // Cloud: how far measured POA sits below a rough clear-sky expectation.
    const elevationDeg = Math.asin(Math.max(-1, Math.min(1, up))) / D2R;
    const clearPoa = 1020 * (1 - Math.exp(-Math.max(0, elevationDeg) / 7));
    const cloudiness = clamp01(((clearPoa - frame.front) / Math.max(1, clearPoa)) * 1.4 - 0.2);
    this.cloud.visible = cloudiness > 0.02;
    this.cloudMat.opacity = 0.9 * cloudiness;
    // Sit on the sun-to-camera line, a little off-centre, so it covers the sun from any view.
    if (this.cloud.visible) {
      const toCam = this.v2.copy(this.camera.position).sub(this.sunPos).normalize();
      this.cloud.position.copy(this.sunPos).addScaledVector(toCam, 1.3);
      this.cloud.position.y -= 0.12;
      this.cloud.quaternion.copy(this.camera.quaternion);
      this.cloud.translateX(0.28);
    }

    /* Light particles ----------------------------------------------- */
    const dir = this.sunDir;
    const tm = this.trackerMatrix;
    const v = this.v1;
    this.direct.update(time, this.direct.max * front01, (i, t, out) => {
      const r = this.direct.rand;
      v.set((r[i * 3] * 2 - 1) * 0.95, 0.15, (r[i * 3 + 1] * 2 - 1) * 3.0).applyMatrix4(tm);
      const len = 2.6 + r[i * 3 + 2] * 2.2;
      out.copy(dir).multiplyScalar(len * (1 - t)).add(v);
    });
    this.ground.update(time, this.ground.max * front01, (i, t, out) => {
      const r = this.ground.rand;
      const side = r[i * 3] < 0.5 ? -1 : 1;
      v.set(side * (1.35 + fract(r[i * 3] * 2) * 2.5), 0.02, (r[i * 3 + 1] * 2 - 1) * 3.3);
      const len = 3.0 + r[i * 3 + 2] * 2.4;
      out.copy(dir).multiplyScalar(len * (1 - t)).add(v);
    });
    this.reflected.update(time, this.reflected.max * rear01, (i, t, out) => {
      const r = this.reflected.rand;
      const side = r[i * 3] < 0.5 ? -1 : 1;
      const start = this.v2.set(side * (0.6 + Math.abs(r[i * 3] * 2 - 1) * 2.6), 0.03, (r[i * 3 + 1] * 2 - 1) * 3.1);
      v.set((r[i * 3 + 2] * 2 - 1) * 0.92, 0.085, (r[i * 3 + 1] * 2 - 1) * 2.95).applyMatrix4(tm);
      out.copy(start).lerp(v, t);
    });
    this.rearFaceMat.emissiveIntensity = 0.04 + 0.16 * rear01;

    /* Sensors ------------------------------------------------------- */
    const status = this.rearRingMat.color.lerpColors(ONLINE, OFFLINE, mix);
    this.rearPulseMat.color.copy(status);
    this.rearDomeMat.emissive.copy(status);

    if (this.reducedMotion) {
      this.rearPulse.visible = false;
      this.rearRingMat.opacity = 1;
      this.rearDomeMat.emissiveIntensity = lerp(0.5, 0.25, mix);
    } else {
      // Online: an expanding "heartbeat" ring. Offline: a slow blink (< 1 Hz), no ring.
      const beat = fract(time / 1.7);
      this.rearPulse.visible = mix < 0.98;
      this.rearPulse.scale.setScalar(1 + beat * 1.3);
      this.rearPulseMat.opacity = (1 - beat) * 0.75 * (1 - mix);
      const blink = 0.55 + 0.45 * Math.cos(time * Math.PI * 2 * 0.8);
      this.rearRingMat.opacity = lerp(1, blink, mix);
      this.rearDomeMat.emissiveIntensity = lerp(0.5, 0.15 + 0.3 * blink, mix);
    }

    this.virtualWireMat.opacity = 0.85 * mix;
    this.virtualCoreMat.opacity = 0.95 * mix;
    this.virtualSensor.visible = mix > 0.01;
    const vScale = this.reducedMotion ? 1 : 0.86 + 0.14 * easeOut(mix);
    this.virtualSensor.scale.setScalar(vScale);
    if (!this.reducedMotion) {
      this.virtualSensor.rotation.y = time * 0.6;
      this.virtualCore.rotation.x = time * 1.1;
    }
    this.screenMat.color.lerpColors(ONLINE, VIRTUAL, mix);

    if (!this.reducedMotion) this.anemometer.rotation.y = time * 5.5;

    /* Links --------------------------------------------------------- */
    const packetSpeed = this.reducedMotion ? 0.14 : 0.42;
    for (const link of this.links) link.update(time, mix, packetSpeed);
    if (this.brokenLink) {
      this.breakMark.position.copy(this.brokenLink.midpoint);
      this.breakMark.quaternion.copy(this.camera.quaternion);
      this.breakMat.opacity = mix;
      this.breakMark.visible = mix > 0.01;
    }

    /* Labels -------------------------------------------------------- */
    this.frontSensor.getWorldPosition(v);
    this.labelAnchors.front.position.set(v.x, v.y + 0.22, v.z);
    this.rearSensor.getWorldPosition(v);
    this.labelAnchors.rear.position.set(v.x, v.y - 0.36, v.z);
    this.labelAnchors.virtual.position.copy(this.labelAnchors.rear.position);
    this.labels.virtual.el.style.opacity = String(mix);
    this.labels.virtual.obj.visible = mix > 0.02;

    /* Camera reset tween ------------------------------------------- */
    if (this.resetFrom) {
      const t = clamp01((now - this.resetStart) / 520);
      const to = this.placeCamera(this.v2);
      this.camera.position.lerpVectors(this.resetFrom, to, easeOut(t));
      if (t >= 1) this.resetFrom = null;
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.labelRenderer.render(this.scene, this.camera);
  }

  private loop = () => {
    if (this.disposed) return;
    this.renderFrame(performance.now());
  };

  private syncRunning() {
    const shouldRun = this.inView && this.pageVisible && !this.disposed;
    if (shouldRun === this.running) return;
    this.running = shouldRun;
    if (shouldRun) this.lastNow = performance.now();
    this.renderer.setAnimationLoop(shouldRun ? this.loop : null);
  }

  private resize() {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.renderer.setSize(w, h);
    this.labelRenderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    if (!this.resetFrom) {
      // Keep the user's viewing angle, but refit the distance to the new aspect.
      const dir = this.v1.copy(this.camera.position).sub(this.controls.target).normalize();
      const radius = this.placeCamera(this.v2).distanceTo(DEFAULT_TARGET);
      this.camera.position.copy(this.controls.target).addScaledVector(dir, radius);
    }
    const scale = (h * this.renderer.getPixelRatio()) / (2 * Math.tan((this.camera.fov * D2R) / 2));
    this.direct.setScale(scale);
    this.ground.setScale(scale);
    this.reflected.setScale(scale);
    this.controls.update();
    if (!this.running) this.renderFrame(performance.now());
  }

  private handleInteract = () => {
    this.resetFrom = null;
    this.onInteract?.();
  };

  private handleVisibility = () => {
    this.pageVisible = document.visibilityState !== "hidden";
    this.syncRunning();
  };

  private handleContextLost = (e: Event) => {
    e.preventDefault();
    this.renderer.setAnimationLoop(null);
    this.running = false;
  };
}
