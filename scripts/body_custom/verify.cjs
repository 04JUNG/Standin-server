// Check the delivered bytes with the desktop parser and evaluator, without a backend.
// Usage: node scripts/body_custom/verify.cjs <Standin-client> <output directory>
const fs = require("node:fs");
const path = require("node:path");
const { createHash } = require("node:crypto");
const assert = require("node:assert/strict");
const { createRequire } = require("node:module");
const client = path.resolve(process.argv[2]);
const root = path.resolve(process.argv[3]);
const app = createRequire(path.join(client, "package.json"));
const read = (file) => JSON.parse(fs.readFileSync(path.join(root, file), "utf8"));
const entry = path.join(root, "work/evaluator.cjs");
app("esbuild").buildSync({
  stdin: {
    contents: 'export * from "./format"; export * from "./evaluate";',
    resolveDir: path.join(client, "src/features/body-selection/shapeRuntime"),
  },
  platform: "node", bundle: true, outfile: entry,
});
const { parseShapeRuntime, evaluateShape, resolveControls } = require(entry);
const report = {};

function displacement(a, b) {
  let largest = 0;
  for (let i = 0; i < a.length; i += 3) {
    const dx = a[i] - b[i], dy = a[i+1] - b[i+1], dz = a[i+2] - b[i+2];
    largest = Math.max(largest, dx*dx + dy*dy + dz*dz);
  }
  return 1000 * Math.sqrt(largest);
}

function normals(points, faces, out) {
  for (let i = 0; i < faces.length; i += 3) {
    const a = faces[i]*3, b = faces[i+1]*3, c = faces[i+2]*3;
    const x = points[b]-points[a], y = points[b+1]-points[a+1], z = points[b+2]-points[a+2];
    const u = points[c]-points[a], v = points[c+1]-points[a+1], w = points[c+2]-points[a+2];
    out[i] = y*w-z*v;
    out[i+1] = z*u-x*w;
    out[i+2] = x*v-y*u;
  }
  return out;
}

for (const { gender, shape, shapeSource, shapeRuntime: ref } of read("bff/body-models.json").assets) {
  const buf = fs.readFileSync(ref.path);
  assert.equal(buf.length, ref.bytes);
  assert.equal(createHash("sha256").update(buf).digest("hex"), ref.sha256);
  const rt = parseShapeRuntime(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
  assert.equal(rt.header.rules, ref.rules);
  assert.deepEqual({rules: ref.rules, ...rt.header.source}, shapeSource);
  assert.equal(rt.header.guardFolds, true);
  const rest = normals(rt.mean, rt.faces, new Float64Array(rt.faces.length));
  const n = new Float64Array(rest.length);
  let cases = 0;
  function run(values) {
    const controls = resolveControls(rt, ref.preset, values);
    const points = evaluateShape(rt, controls, undefined, ref.preset);
    normals(points, rt.faces, n);
    for (let i = 0; i < n.length; i += 3) {
      if (!(n[i]*rest[i] + n[i+1]*rest[i+1] + n[i+2]*rest[i+2] > 0))
        throw Error(gender + " invalid face " + i/3 + " " + JSON.stringify(values));
    }
    cases++;
    return points;
  }
  const original = run({});
  const axes = {};
  for (const {key, min, max, default: center} of shape.controls) {
    const values = [min, (min+center)/2, center, (center+max)/2, max];
    const changes = values.map(value => displacement(run({[key]:value}), original));
    if (min < center) assert(changes[0] > changes[1] && changes[1] > .01, key);
    if (center < max) assert(changes[4] > changes[3] && changes[3] > .01, key);
    assert(changes[2] < .001, key);
    axes[key] = changes;
  }
  if (gender === "female") {
    let previous, last = -Infinity;
    for (let i = -100; i <= 100; i++) {
      const p = run({breast_size: i/100});
      let depth = -Infinity;
      for (let j = 0; j < p.length; j += 3) {
        if (Math.abs(p[j]) < .14 && p[j+2] > 1.20 && p[j+2] < 1.33)
          depth = Math.max(depth, -p[j+1]);
      }
      assert(depth > last, "non-monotone chest at " + i);
      if (previous) assert(displacement(p, previous) < .4, "abrupt size step at " + i);
      previous = p;
      last = depth;
    }
  }
  const checks = read("work/" + gender + "-checks.json");
  const order = Object.keys(checks);
  const buffers = order.map(name => Buffer.from(run(checks[name].controls).buffer));
  fs.writeFileSync(path.join(root, "work", gender + ".bin"), Buffer.concat(buffers));
  assert.equal(displacement(run({}), original), 0);
  report[gender] = { cases, axes, order };
  console.log(gender, Object.keys(axes).length, "sliders,", cases, "meshes");
}
fs.writeFileSync(path.join(root, "work/client.json"), JSON.stringify(report, null, 2));
