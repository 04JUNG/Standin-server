// Run the actual desktop parser and evaluator on the packaged preset bytes.
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const { createRequire } = require("node:module");
const { createHash } = require("node:crypto");
const client = path.resolve(process.argv[2]);
const out = path.resolve(process.argv[3]);
const release = path.join(out, "male/release");
const app = createRequire(path.join(client, "package.json"));
const dest = path.join(out, "evaluator.cjs");
app("esbuild").buildSync({
  stdin: {
    contents: 'export * from "./format"; export * from "./evaluate";',
    resolveDir: path.join(client, "src/features/body-selection/shapeRuntime"),
  },
  platform: "node", bundle: true, outfile: dest,
});
const { parseShapeRuntime, evaluateShape, resolveControls } = require(dest);
const { assets } = JSON.parse(fs.readFileSync(path.join(release, "body-models.json")));
const bytes = fs.readFileSync(path.join(out, "male.ssr"));
const digest = createHash("sha256").update(bytes).digest("hex");
const runtime = parseShapeRuntime(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length));
const { header, mean, faces } = runtime;
assert.equal(header.guardFolds, true);
assert.deepEqual(Object.keys(header.presets).sort(), ["FAT_MAX", "SOFT"]);
assert.equal(assets.length, 2);

function normals(p, result) {
  for (let i = 0; i < faces.length; i += 3) {
    const a = faces[i]*3, b = faces[i+1]*3, c = faces[i+2]*3;
    const x = p[b]-p[a], y = p[b+1]-p[a+1], z = p[b+2]-p[a+2];
    const u = p[c]-p[a], v = p[c+1]-p[a+1], w = p[c+2]-p[a+2];
    result[i] = y*w-z*v;
    result[i+1] = z*u-x*w;
    result[i+2] = x*v-y*u;
  }
  return result;
}

const original = normals(mean, new Float64Array(faces.length));
const n = new Float64Array(faces.length);
for (const { characterId, shape, shapeSource, shapeRuntime: ref } of assets) {
  assert.equal(ref.sha256, digest);
  assert.equal(ref.rules, header.rules);
  assert.deepEqual(shapeSource, { rules: ref.rules, ...header.source });
  let cases = 0;
  function run(edits = {}) {
    const c = resolveControls(runtime, ref.preset, edits);
    const p = evaluateShape(runtime, c, undefined, ref.preset);
    normals(p, n);
    for (let i = 0; i < n.length; i += 3) {
      if (!(n[i]*original[i]+n[i+1]*original[i+1]+n[i+2]*original[i+2] > 0))
        throw Error(characterId + " face " + i/3 + " " + JSON.stringify(edits));
    }
    cases++;
    return p;
  }
  const base = run();
  fs.writeFileSync(path.join(release, "qa", characterId + "-desktop.bin"), Buffer.from(base.buffer));
  for (const { key, min, max, default: value } of shape.controls) {
    assert.deepEqual(run({[key]: value}), base);
    for (const v of [min, max]) {
      if (v === value) continue;
      const p = run({[key]: v});
      assert(p.some((x, i) => Math.abs(x-base[i]) > .0001), key);
    }
  }
  const fat = shape.controls.find(c => c.key === "physique");
  for (let i = 0; i <= 50; ++i) run({physique: fat.min + (fat.max-fat.min)*i/50});
  for (const end of ["min","max"]) run(Object.fromEntries(shape.controls.map(c => [c.key,c[end]])));
  assert.deepEqual(run(), base);
  console.log(characterId, cases, "cases passed");
}
