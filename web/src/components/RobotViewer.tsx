import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";
import URDFLoader, { type URDFRobot } from "urdf-loader";

import { jpeg } from "@/lib/format";
import { armJoints, useRobot } from "@/lib/robot";

const DEG = Math.PI / 180;

/** Interactive Three.js viewport rendering the active robot's URDF + STL meshes. */
export function RobotViewer({
  joints,
  photo,
}: {
  joints?: Record<string, number>;
  photo?: string | null;
}) {
  const spec = useRobot();
  const hostRef = useRef<HTMLDivElement>(null);
  const jointsRef = useRef<Record<string, number> | undefined>(joints);
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");

  useEffect(() => {
    jointsRef.current = joints;
  }, [joints]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host || !spec) return;
    setStatus("loading");
    const arm = armJoints(spec);
    const [shut, open] = spec.gripper_urdf_rad;
    const setGripper = (r: URDFRobot, percent: number) => r.setJointValue("gripper", shut + (percent / 100) * (open - shut));

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      38,
      Math.max(1, host.clientWidth) / Math.max(1, host.clientHeight),
      0.01,
      10,
    );
    camera.position.set(0.38, 0.30, 0.42);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(host.clientWidth, host.clientHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    host.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.enablePan = false;
    controls.enableZoom = false; // ponytail: keep page scroll smooth when wheeling over the hero card
    controls.autoRotate = true;
    controls.autoRotateSpeed = 1.1;
    controls.target.set(0, 0.14, 0);
    controls.minPolarAngle = 0.35;
    controls.maxPolarAngle = Math.PI / 2 - 0.05;

    // Navbe studio lighting: soft white key, cyan rim, cobalt fill
    scene.add(new THREE.HemisphereLight(0xdbe8ff, 0x161a24, 1.15));

    const key = new THREE.DirectionalLight(0xffffff, 1.7);
    key.position.set(1.2, 2.0, 1.5);
    scene.add(key);

    const rim = new THREE.DirectionalLight(0x7ec3e6, 1.25);
    rim.position.set(-1.5, 1.0, -1.2);
    scene.add(rim);

    const fill = new THREE.PointLight(0x5b7cfa, 0.85, 3);
    fill.position.set(0.6, 0.3, -0.7);
    scene.add(fill);

    // Sleek holographic pedestal disc underneath the arm
    const baseRing = new THREE.Mesh(
      new THREE.RingGeometry(0.145, 0.152, 64),
      new THREE.MeshBasicMaterial({ color: 0x7ec3e6, transparent: true, opacity: 0.45, side: THREE.DoubleSide }),
    );
    baseRing.rotation.x = -Math.PI / 2;
    baseRing.position.y = 0.001;
    scene.add(baseRing);

    const baseDisc = new THREE.Mesh(
      new THREE.CircleGeometry(0.145, 64),
      new THREE.MeshStandardMaterial({ color: 0x0c0e13, roughness: 0.7, metalness: 0.2, transparent: true, opacity: 0.75 }),
    );
    baseDisc.rotation.x = -Math.PI / 2;
    scene.add(baseDisc);

    // Load real SO-101 URDF + STL meshes
    let robot: URDFRobot | null = null;
    let disposed = false;

    const manager = new THREE.LoadingManager();
    manager.onLoad = () => {
      if (disposed || !robot) return;
      robot.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(robot);
      if (!box.isEmpty()) {
        const center = box.getCenter(new THREE.Vector3());
        robot.position.set(-center.x, -box.min.y + 0.002, -center.z);
      }
      setStatus("ready");
    };
    manager.onError = () => {
      if (!disposed) setStatus("error");
    };

    const stlLoader = new STLLoader(manager);
    const urdfLoader = new URDFLoader(manager);

    urdfLoader.loadMeshCb = (meshPath, _mgr, _material, onComplete) => {
      stlLoader.load(
        meshPath,
        (geometry) => {
          geometry.computeVertexNormals();
          const isServo = meshPath.toLowerCase().includes("sts3215");
          const material = new THREE.MeshStandardMaterial({
            color: isServo ? 0x181c24 : 0xf0b429,
            roughness: isServo ? 0.55 : 0.38,
            metalness: isServo ? 0.35 : 0.08,
          });
          onComplete(new THREE.Mesh(geometry, material));
        },
        undefined,
        (err) => onComplete(null, err),
      );
    };

    urdfLoader.load(
      // Vite serves the repo's Simulation/ folder under /models.
      `/models/${spec.urdf.replace(/^Simulation\//, "")}`,
      (loaded) => {
        if (disposed) return;
        // URDF is Z-up; rotate into Three.js Y-up
        loaded.rotation.x = -Math.PI / 2;
        scene.add(loaded);
        robot = loaded;
      },
      undefined,
      () => {
        if (!disposed) setStatus("error");
      },
    );

    const resize = new ResizeObserver(() => {
      if (!host) return;
      const w = Math.max(1, host.clientWidth);
      const h = Math.max(1, host.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resize.observe(host);

    const startTime = performance.now();
    let raf = 0;

    const animate = (now: number) => {
      raf = requestAnimationFrame(animate);
      if (robot) {
        const live = jointsRef.current;
        if (live) {
          for (const name of arm) {
            const deg = live[`${name}.pos`];
            if (typeof deg === "number") robot.setJointValue(name, deg * DEG);
          }
          const grip = live["gripper.pos"];
          if (typeof grip === "number") setGripper(robot, grip);
        } else {
          // Gentle idle motion around a half-folded rest pose when nothing is streaming
          const t = (now - startTime) * 0.001;
          arm.forEach((name, i) => robot?.setJointValue(name, spec.rest[name] * 0.35 * DEG + Math.sin(t * 0.8 + i) * 0.15));
          setGripper(robot, 40 + Math.sin(t * 1.3) * 25);
        }
      }
      controls.update();
      renderer.render(scene, camera);
    };
    raf = requestAnimationFrame(animate);

    return () => {
      disposed = true;
      cancelAnimationFrame(raf);
      resize.disconnect();
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === host) {
        host.removeChild(renderer.domElement);
      }
    };
  }, [spec]);

  return (
    <div className="relative flex h-[280px] w-full flex-col overflow-hidden rounded-xl border border-callline bg-secondary/80 sm:h-[320px]">
      <div ref={hostRef} className="h-full w-full cursor-grab active:cursor-grabbing" />

      <div className="pointer-events-none absolute top-2.5 left-3 flex items-center gap-2 rounded-md border border-border bg-card/85 px-2.5 py-1 font-mono text-[11px] text-soft backdrop-blur-sm">
        <span className="inline-block h-1.5 w-1.5 rounded-full bg-cyan" />
        <span>3D · {spec?.name ?? "sin servidor"}</span>
      </div>

      {photo ? (
        <div className="pointer-events-none absolute bottom-2.5 left-3 w-[148px] overflow-hidden rounded-md border border-border shadow-sm">
          <img src={jpeg(photo) ?? undefined} alt="cámara en vivo" className="aspect-[4/3] w-full object-cover" />
          <span className="absolute bottom-1 left-1.5 rounded bg-card/80 px-1 font-mono text-[9px] text-muted-foreground backdrop-blur-sm">
            cámara
          </span>
        </div>
      ) : null}

      <div className="pointer-events-none absolute right-3 bottom-2.5 rounded-md bg-card/75 px-2 py-0.5 font-mono text-[10px] text-muted-foreground backdrop-blur-sm">
        {joints ? "telemetría en vivo" : "arrastra para rotar"}
      </div>

      {status === "loading" && (
        <div className="pointer-events-none absolute inset-0 grid place-items-center bg-secondary/70 font-mono text-xs text-muted-foreground">
          {spec ? `Cargando modelo 3D ${spec.name}…` : "Enciende el servidor para ver el robot"}
        </div>
      )}
      {status === "error" && (
        <div className="pointer-events-none absolute inset-0 grid place-items-center bg-secondary/80 px-4 text-center font-mono text-xs text-warn">
          No se pudo cargar el modelo 3D de {spec?.name}.
        </div>
      )}
    </div>
  );
}
