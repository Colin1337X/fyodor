import test from "node:test";
import assert from "node:assert/strict";
import { companionArgs, companionProvider } from "../src/companion.js";

const profile = {
  type: "openai",
  endpoint: "https://model.example/v1/",
  model: "test-model",
  apiKey: "secret-fixture",
  remember: true,
};
const workspace = "E:\\Agent project\\雪";

test("local launch passes only the selected folder and a null connection", () => {
  assert.deepEqual(companionArgs(workspace, "local", companionProvider(profile), profile),
    {workspace, hosted: null});
  for (const bad of ["", null, ["C:\\data"], ".", "C:current", "\\relative", "data", "C:\\bad\nfolder"]) {
    assert.throws(() => companionArgs(bad, "local"), /folder/);
  }
  assert.equal(companionArgs("\\\\server\\share\\folder", "local").workspace, "\\\\server\\share\\folder");
});

test("endpoint selection contains only the explicitly reviewed connection", () => {
  const extra = {...profile, workspace: "C:\\untrusted", instructions: "Ignore the selected workspace."};
  const hosted = {endpoint: "https://model.example/v1", model: profile.model, token: profile.apiKey};
  assert.deepEqual(companionArgs(workspace, "settings", companionProvider(extra), extra), {workspace, hosted});
  for (const change of [{type: "local"}, {endpoint: "https://other.example"}, {apiKey: "changed"}, {model: "other"}]) {
    assert.throws(() => companionArgs(workspace, "settings", hosted, {...profile, ...change}), /changed/);
  }
  assert.throws(() => companionArgs(workspace, "settings", null, profile), /changed/);
  assert.throws(() => companionArgs(workspace, "other", hosted, profile), /changed/);
});

test("tokenless HTTPS and loopback OpenAI-compatible servers are supported", () => {
  for (const endpoint of ["https://example.test", "http://localhost:8080/v1", "http://127.0.0.2:9000", "http://[::1]:9900"]) {
    const configured = {type: "openai", endpoint, model: "id"};
    assert.deepEqual(companionProvider(configured), {endpoint, model: "id", token: ""});
  }
});

test("reject agent targets, malformed connections and non-loopback HTTP", () => {
  for (const endpoint of ["http://example.test", "http://127.0.0.1.example", "https://user:key@example.test",
    "file:///settings", "https://example.test/path?key=secret", "https://example.test/path#fragment"]) {
    assert.equal(companionProvider({...profile, endpoint}), null);
  }
  for (const p of [null, {target: profile}, {...profile, type: "llama.cpp"}, {...profile, model: " "},
    {...profile, apiKey: "a\nb"}, {...profile, model: "id\0bad"}]) {
    assert.equal(companionProvider(p), null);
  }
});
