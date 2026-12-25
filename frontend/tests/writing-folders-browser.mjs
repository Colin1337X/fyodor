import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import path from "node:path";
export async function writingFoldersBrowser({
  evaluate,
  waitFor,
  call,
  sessionId,
  output,
  rootUri,
}) {
  const before = await evaluate(
    'document.querySelector("#resource-content").value',
  );
  await evaluate(
    'Array.from(document.querySelectorAll("[data-writing-folder]")).find(n=>n.dataset.writingFolder==="*").click()',
  );
  await waitFor(
    'document.querySelector("#writing-folder").value==="*" && !document.querySelector("[data-resource=refresh]").disabled',
  );
  // Populate actual native pages in the private store, not a mocked catalog.
  await evaluate(
    `(async()=>{const {backend}=await import('/src/api.js');for(let i=1;i<=25;i++)await backend.saveResource('workspace',{schema:1,uri:'fyodor://writing/projects/'+i.toString(16).padStart(8,'0')+'-2222-4333-8444-555555555555',title:'Paged folder '+i,content:'',metadata:{},provenance:{}},'0');document.querySelector('[data-resource=refresh]').click();})()`,
  );
  await waitFor(
    '!!document.querySelector("[data-resource=folders-next]:not(:disabled)") && !document.querySelector("[data-resource=refresh]").disabled',
  );
  assert.equal(
    await evaluate('document.querySelector("#writing-parent").value'),
    rootUri,
  );
  assert.equal(
    await evaluate('document.querySelector("#writing-folder").value'),
    "*",
  );
  assert.equal(
    await evaluate('document.querySelector("#resource-content").value'),
    before,
  );
  await evaluate(
    'document.querySelector("[data-resource=folders-next]").click()',
  );
  await waitFor(
    'document.querySelector(".writing-folder-picker p").textContent.startsWith("6 folders") && !document.querySelector("[data-resource=refresh]").disabled',
  );
  assert.equal(
    await evaluate('document.querySelector("#writing-parent").value'),
    rootUri,
  );
  await evaluate(
    'document.querySelector("[data-resource=folders-first]").click()',
  );
  await waitFor(
    'document.querySelector(".writing-folder-picker p").textContent.startsWith("20 folders") && !document.querySelector("[data-resource=refresh]").disabled',
  );
  const browse = async (uri) => {
    if (
      uri &&
      uri !== "*" &&
      !(await evaluate(
        `Array.from(document.querySelector('#writing-folder').options).some(n=>n.value===${JSON.stringify(uri)})`,
      ))
    ) {
      await evaluate(
        'document.querySelector("[data-resource=folders-next]").click()',
      );
      await waitFor(
        `Array.from(document.querySelector('#writing-folder').options).some(n=>n.value===${JSON.stringify(uri)}) && !document.querySelector('[data-resource=refresh]').disabled`,
      );
    }
    await evaluate(
      `(()=>{const n=document.querySelector('#writing-folder');n.value=${JSON.stringify(uri)};n.dispatchEvent(new Event('change'));})()`,
    );
    await waitFor(
      `document.querySelector('#writing-folder').value===${JSON.stringify(uri)} && !document.querySelector('[data-resource=refresh]').disabled`,
    );
  };
  await browse(rootUri);
  const create = async (action, title, content = "") => {
    await evaluate(
      `document.querySelector('[data-resource=${action}]').click()`,
    );
    await evaluate(
      `(()=>{for(const [id,value] of [['resource-title',${JSON.stringify(title)}],['resource-content',${JSON.stringify(content)}]]){const n=document.querySelector('#'+id);n.value=value;n.dispatchEvent(new Event('input',{bubbles:true}));}document.querySelector('[data-resource=save]').click();})()`,
    );
    await waitFor(
      'document.querySelector("[role=status]").textContent.includes("Saved to the local workspace") && !document.querySelector("[data-resource=save]").disabled',
    );
    return evaluate(
      `Array.from(document.querySelectorAll('[data-resource-uri]')).find(n=>n.querySelector('b').textContent===${JSON.stringify(title)}).dataset.resourceUri`,
    );
  };
  const child = await create("new-project", "<script>North arc</script>");
  await evaluate(
    `document.querySelector('[data-writing-folder="'+${JSON.stringify(child)}+'"]').click()`,
  );
  await waitFor(
    'document.querySelectorAll(".writing-folder-path ol li").length===2 && !document.querySelector("[data-resource=save]").disabled',
  );
  const grand = await create("new-project", "Harbor chapter");
  await evaluate(
    `document.querySelector('[data-writing-folder="'+${JSON.stringify(grand)}+'"]').click()`,
  );
  await waitFor(
    'document.querySelectorAll(".writing-folder-path ol li").length===3 && !document.querySelector("[data-resource=save]").disabled',
  );
  assert.equal(
    await evaluate('document.querySelector(".writing-folder-path script")'),
    null,
  );
  assert.equal(
    await evaluate(
      'document.querySelector(".writing-folder-path ol").textContent.includes("<script>North arc</script>")',
    ),
    true,
  );
  const note = await create("new-note", "Chapter notes", "Native nested note.");
  await evaluate(
    "(()=>{const n=document.querySelector('#resource-content');n.focus();n.setSelectionRange(n.value.length,n.value.length);})()",
  );
  await call("Input.insertText", { text: " Draft kept." }, sessionId);
  await evaluate(
    'document.querySelector(".writing-folder-path [data-writing-folder]:not([aria-current])").click()',
  );
  await waitFor(
    'document.querySelector("#writing-folder").value==="*" && !document.querySelector("[data-resource=save]").disabled',
  );
  assert.equal(
    await evaluate('document.querySelector("#resource-content").value'),
    "Native nested note. Draft kept.",
  );
  // Current editor parent survives chooser paging and unrelated library browsing.
  assert.equal(
    await evaluate('document.querySelector("#writing-parent").value'),
    grand,
  );
  await browse(rootUri);
  await waitFor(
    'document.querySelectorAll(".writing-folder-path ol li").length===1 && !document.querySelector("[data-resource=save]").disabled',
  );
  await evaluate(
    'document.querySelector("[data-resource=folder-edit]").click()',
  );
  await waitFor(
    'document.querySelector("[role=status]").textContent.includes("Save or discard")',
  );
  assert.equal(
    await evaluate('document.querySelector("#resource-title").value'),
    "Chapter notes",
  );
  await evaluate('document.querySelector("[data-resource=save]").click()');
  await waitFor(
    'document.querySelector("[role=status]").textContent.includes("Saved to the local workspace") && !document.querySelector("[data-resource=save]").disabled',
  );
  // Resolve reviewed path entries to make a deeper folder available in the jump
  // picker without enumerating its descendants or granting model access.
  await browse(rootUri);
  await evaluate(
    `document.querySelector('[data-writing-folder="'+${JSON.stringify(child)}+'"]').click()`,
  );
  await waitFor(
    'document.querySelectorAll(".writing-folder-path ol li").length===2 && !document.querySelector("[data-resource=save]").disabled',
  );
  await evaluate(
    `document.querySelector('[data-writing-folder="'+${JSON.stringify(grand)}+'"]').click()`,
  );
  await waitFor(
    'document.querySelectorAll(".writing-folder-path ol li").length===3 && !document.querySelector("[data-resource=save]").disabled',
  );
  for (const [theme, width, label] of [
    ["fyodor", 1280, "writing-folders-navigation"],
    ["fyodor-dark", 1280, "writing-folders-navigation-dark"],
    ["fyodor", 390, "writing-folders-navigation-mobile"],
  ]) {
    await evaluate(
      `window.fyodorAppearance.set({theme:${JSON.stringify(theme)}});document.querySelector('.writing-library').scrollIntoView({block:'start'});document.querySelector('.writing-folder-picker').open=true`,
    );
    await call(
      "Emulation.setDeviceMetricsOverride",
      { width, height: 900, deviceScaleFactor: 1, mobile: false },
      sessionId,
    );
    await new Promise((resolve) => setTimeout(resolve, 250));
    assert.equal(
      await evaluate(
        'document.documentElement.scrollWidth>innerWidth || document.querySelector(".stage>main").scrollWidth>document.querySelector(".stage>main").clientWidth',
      ),
      false,
    );
    await writeFile(
      path.join(output, label + ".png"),
      Buffer.from(
        (await call("Page.captureScreenshot", { format: "png" }, sessionId))
          .data,
        "base64",
      ),
    );
  }
  await call(
    "Emulation.setDeviceMetricsOverride",
    { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false },
    sessionId,
  );
  await evaluate('window.fyodorAppearance.set({theme:"fyodor"})');
  // An independent native move/rename changes the ancestry; refresh must reread
  // heads rather than retaining a synthetic title path or dropping to All Writing.
  await evaluate(
    `(async()=>{const {backend}=await import('/src/api.js');await backend.moveWriting('workspace',${JSON.stringify(child)},'1','');await backend.updateResource('workspace',{uri:${JSON.stringify(child)},title:'Renamed arc',content:''},'2');document.querySelector('[data-resource=refresh]').click();})()`,
  );
  await waitFor(
    'document.querySelectorAll(".writing-folder-path ol li").length===2 && document.querySelector(".writing-folder-path ol").textContent.includes("Renamed arc") && !document.querySelector("[data-resource=refresh]").disabled',
  );
  assert.equal(
    await evaluate('document.querySelector("#writing-folder").value'),
    grand,
  );
  assert.equal(
    await evaluate('document.querySelector("#resource-content").value'),
    "Native nested note. Draft kept.",
  );
  await evaluate(
    `document.querySelector('[data-writing-folder="'+${JSON.stringify(child)}+'"]').click()`,
  );
  await waitFor(
    'document.querySelectorAll(".writing-folder-path ol li").length===1 && !document.querySelector("[data-resource=refresh]").disabled',
  );
  await evaluate(
    'document.querySelector("[data-resource=folder-edit]").click()',
  );
  await waitFor(
    'document.querySelector("#resource-title").value==="Renamed arc" && !document.querySelector("[data-resource=save]").disabled',
  );
  await evaluate(
    'document.querySelector("[data-resource=folders-next]").click()',
  );
  await waitFor(
    `Array.from(document.querySelector('#writing-parent').options).some(n=>n.value===${JSON.stringify(grand)}) && !document.querySelector('[data-resource=save]').disabled`,
  );
  await evaluate(
    `document.querySelector('#writing-parent').value=${JSON.stringify(grand)};document.querySelector('[data-resource=move]').click()`,
  );
  await waitFor(
    '!!document.querySelector(".danger-action[role=status]")?.textContent && !document.querySelector("[data-resource=save]").disabled',
  );
  assert.equal(
    await evaluate('document.querySelector("#resource-title").value'),
    "Renamed arc",
  );
  assert.equal(
    await evaluate(
      'document.querySelector(".resource-editor .fine-print").textContent',
    ),
    "Revision 3",
  );
  await evaluate(
    'Array.from(document.querySelectorAll("[data-writing-folder]")).find(n=>n.dataset.writingFolder==="").click()',
  );
  await waitFor(
    'document.querySelector("#writing-folder").value==="" && !document.querySelector("[data-resource=refresh]").disabled',
  );
  if (
    !(await evaluate(
      `!!document.querySelector('[data-writing-folder="'+${JSON.stringify(child)}+'"]')`,
    ))
  ) {
    await evaluate('document.querySelector("[data-resource=next]").click()');
    await waitFor(
      `!!document.querySelector('[data-writing-folder="'+${JSON.stringify(child)}+'"]') && !document.querySelector('[data-resource=refresh]').disabled`,
    );
  }
  assert.ok(
    await evaluate(
      `!!document.querySelector('[data-writing-folder="'+${JSON.stringify(child)}+'"]')`,
    ),
  );
  await evaluate(
    'Array.from(document.querySelectorAll("[data-writing-folder]")).find(n=>n.dataset.writingFolder==="*").click()',
  );
  await waitFor(
    'document.querySelector("#writing-folder").value==="*" && !document.querySelector("[data-resource=refresh]").disabled',
  );
  return {
    folder_child_uri: child,
    folder_grand_uri: grand,
    folder_note_uri: note,
  };
}
