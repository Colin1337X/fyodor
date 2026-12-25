import test from "node:test";
import assert from "node:assert/strict";
import {
  writingProjectUri,
  writingProjectPage,
  writingFolderPath,
  writingProjectHead,
  writingFolderChoices,
  writingFolderOptions,
  writingFolderControls,
} from "../src/writing-folders.js";
const uri = (index) =>
  "fyodor://writing/projects/" +
  index.toString(16).padStart(8, "0") +
  "-2222-4333-8444-555555555555";
const row = (index) => ({
  uri: uri(index),
  title: "Folder " + index,
  revision: "9007199254740993",
});
const head = (index, parent) => ({
  revision: row(index).revision,
  deleted: false,
  resource: {
    schema: 1,
    ...row(index),
    content: "folder prose",
    metadata: parent ? { writing_parent: uri(parent) } : {},
    provenance: {},
  },
});
test("Folder picker reads only one ordered native page and preserves exact continuation/revisions", async () => {
  let reads = 0;
  const api = {
    resources: async (space, after, scope) => {
      reads++;
      assert.equal(space, "space");
      assert.equal(scope, "projects");
      const start = after === uri(20) ? 21 : 1;
      return {
        ok: true,
        resources: Array.from({ length: 20 }, (_, i) => row(start + i)),
        next: uri(start + 19),
      };
    },
  };
  const first = await writingProjectPage(api, "space");
  assert.equal(reads, 1);
  assert.equal(first.next, uri(20));
  assert.equal(first.resources[0].revision, "9007199254740993");
  const next = await writingProjectPage(api, "space", first.next);
  assert.equal(reads, 2);
  assert.equal(next.resources[0].uri, uri(21));
  assert.equal(next.next, uri(40));
  for (const page of [
    { ok: true, resources: [], next: uri(1) },
    { ok: true, resources: [row(2), row(1)], next: "" },
    { ok: true, resources: [row(1), row(1)], next: "" },
    { ok: true, resources: [row(1)], next: uri(2) },
    { ok: true, resources: [{ ...row(1), revision: 1 }], next: "" },
  ])
    await assert.rejects(
      writingProjectPage({ resources: async () => page }, "space"),
    );
  assert.equal(
    writingProjectUri(
      "fyodor://writing/projects/00000000-0000-0000-0000-000000000000",
    ),
    false,
  );
});
test("Live native parent links resolve root-to-leaf, retain only summaries and never become Context reads", async () => {
  const reads = [],
    api = {
      resource: async (space, id) => {
        assert.equal(space, "space");
        reads.push(id);
        return id === uri(3)
          ? head(3, 2)
          : id === uri(2)
            ? head(2, 1)
            : head(1);
      },
      contextPermissions: () =>
        assert.fail("Navigation must not grant model access"),
    };
  assert.deepEqual(await writingFolderPath(api, "space", uri(3)), [
    row(1),
    row(2),
    row(3),
  ]);
  assert.deepEqual(reads, [uri(3), uri(2), uri(1)]);
  assert.equal((await writingProjectHead(api, "space", uri(2))).parent, uri(1));
});
test("Cycles, deep paths, mismatched/deleted heads and malformed reserved parents fail explicitly", async () => {
  await assert.rejects(
    writingFolderPath({ resource: async () => head(1, 1) }, "space", uri(1)),
    /cycle/,
  );
  let reads = 0;
  await assert.rejects(
    writingFolderPath(
      {
        resource: async (space, id) => {
          reads++;
          const index = parseInt(id.split("/").at(-1).slice(0, 8), 16);
          return head(index, index + 1);
        },
      },
      "space",
      uri(1),
    ),
    /32-level/,
  );
  assert.equal(reads, 32);
  for (const value of [
    { ...head(1), deleted: true },
    head(2),
    {
      ...head(1),
      resource: {
        ...head(1).resource,
        metadata: { writing_parent: "file:///private" },
      },
    },
    {
      ...head(1),
      resource: { ...head(1).resource, metadata: { writing_parent: null } },
    },
  ])
    await assert.rejects(
      writingFolderPath({ resource: async () => value }, "space", uri(1)),
    );
  let called = false;
  await assert.rejects(
    writingFolderPath(
      {
        resource: async () => {
          called = true;
        },
      },
      "space",
      "file:///private",
    ),
  );
  assert.equal(called, false);
});
test("Paged choices preserve reviewed current location/parent without silently selecting Unfiled or dropping identity", () => {
  const state = {
    projects: [row(1)],
    folderPath: [row(2), row(3)],
    parentProject: row(4),
    folder: uri(3),
    projectNext: uri(1),
  };
  assert.deepEqual(
    writingFolderChoices(state).map((item) => item.uri),
    [uri(1), uri(2), uri(3), uri(4)],
  );
  const options = writingFolderOptions(state, uri(4), uri(1));
  assert.ok(options.includes(`value="${uri(4)}" selected`));
  assert.ok(!options.includes(uri(1)));
  assert.ok(
    writingFolderOptions(state, uri(5)).includes(`value="${uri(5)}" selected`),
  );
  const all = writingFolderControls({ ...state, folder: null, folderPath: [] });
  assert.equal((all.match(/ selected/g) || []).length, 1);
  assert.ok(all.includes('value="*" selected'));
  const html = writingFolderControls({
    ...state,
    folderPath: [{ ...row(3), title: "<script>folder</script>" }],
  });
  assert.ok(html.includes("&lt;script&gt;"));
  assert.ok(!html.includes("<script>"));
  assert.ok(html.includes('aria-current="location"'));
  assert.ok(html.includes("Up one folder"));
  const newer = {
    ...row(4),
    title: "New parent name",
    revision: "9007199254740994",
  };
  assert.equal(
    writingFolderChoices({ ...state, projects: [newer] }).find(
      (item) => item.uri === uri(4),
    ).title,
    "New parent name",
  );
});
