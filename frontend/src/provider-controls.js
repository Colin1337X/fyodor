import {escapeHtml as esc} from './message.js';
import {LLAMA, endpointBase, llamaBase, selectedModels, serverModels} from './providers.js';
import {redact} from './activity.js';

export function llamaOptions(models, current) {
  if (!models.length) return '<option value="">Find models in Settings</option>';
  return models.map(id=>`<option value="${esc(id)}" ${id===current?'selected':''}>${esc(id)}</option>`).join('');
}

export function connectionSettings(dialog, state, profiles, api, onSave) {
  const remote=profiles.openai, server=profiles[LLAMA];
  let ids=selectedModels(server), checkedEndpoint=server.endpoint, checkedKey=server.apiKey;
  dialog.innerHTML=`<form method="dialog" class="settings-card">
    <header><div><span class="eyebrow">CONFIGURATION</span><h2>Settings</h2></div><button value="close" aria-label="Close settings">×</button></header>
    <section class="settings-grid">
      <label class="field">Chat and Playground provider
        <select id="provider-type">
          <option value="local">Fyodor · local C runtime</option>
          <option value="${LLAMA}">llama.cpp · local server</option>
          <option value="openai">OpenAI-compatible endpoint</option>
        </select>
      </label>
      <div data-connection="local">
        <p class="fine-print">${state.nativeStreaming?'This engine streams text and supports Stop.':'Local streaming is unavailable on the connected engine.'} Choose a GGUF and execution engine in Models.</p>
      </div>
      <div data-connection="${LLAMA}">
        <p class="fine-print">Run llama-server on this computer with a loaded model. Chat streams directly from the loopback server. Stop closes the request.</p>
        <div class="connection-fields">
          <label class="field">Server URL<input id="llama-endpoint" value="${esc(server.endpoint)}" placeholder="${llamaBase}" spellcheck="false"></label>
          <label class="field">Server key · optional<input id="llama-key" type="password" autocomplete="off" placeholder="Only if configured"></label>
        </div>
        <div class="server-models">
          <label class="field">Server model<select id="llama-model">${llamaOptions(ids,server.model)}</select></label>
          <button type="button" id="llama-discover">Find models</button>
        </div>
        <label class="check"><input id="llama-remember" type="checkbox" ${server.remember?'checked':''}>Remember this server key in local storage</label>
      </div>
      <div data-connection="openai">
        <div class="connection-fields">
          <label class="field">Base URL<input id="provider-endpoint" value="${esc(remote.endpoint)}" placeholder="https://api.openai.com/v1" spellcheck="false"></label>
          <label class="field">API key<input id="provider-key" type="password" autocomplete="off"></label>
        </div>
        <div class="server-models">
          <label class="field">Model ID<input id="provider-model" value="${esc(remote.model)}" maxlength="512" placeholder="Model ID"></label>
          <button type="button" id="test-provider">Test connection</button>
        </div>
        <label class="check"><input id="remember-key" type="checkbox" ${remote.remember?'checked':''}>Remember this API key in local storage</label>
        <label class="check"><input id="remote-stream" type="checkbox" ${remote.stream?'checked':''}>Stream responses</label>
        <hr>
        <label class="check"><input id="agent-enabled" type="checkbox" ${state.agent.enabled?'checked':''}>Enable Agent mode</label>
        <label class="field">Maximum agent turns<input id="agent-turns" type="number" min="1" max="24" value="${state.agent.maxTurns}"></label>
        <p class="fine-print">Agent tools use complete responses and can read model status and local time.</p>
      </div>
      <p id="connection-status" role="status" aria-live="polite"></p>
    </section>
    <footer><button value="close">Cancel</button><button type="button" id="save-settings" class="blue-action">Save configuration</button></footer>
  </form>`;
  const el = id=>dialog.querySelector('#'+id);
  const type = el('provider-type'), status = el('connection-status'), model = el('llama-model');
  const save = el('save-settings'), test = el('test-provider'), discover = el('llama-discover');
  const localKey = el('llama-key'), remoteKey = el('provider-key');
  localKey.value=server.apiKey;
  remoteKey.value=remote.apiKey;
  type.value=state.provider.type;
  function note(message='', error=false) {
    status.textContent=message;
    status.classList.toggle('connection-error',error);
  }
  let pending;
  function reset() {
    pending?.abort();
    pending=null;
    save.disabled=state.busy;
    test.disabled=discover.disabled=false;
    model.disabled=!ids.length;
    note();
  }
  function show() {
    reset();
    for (const pane of dialog.querySelectorAll('[data-connection]')) pane.hidden=pane.dataset.connection!==type.value;
    if (type.value===LLAMA && ids.length===0) note('Choose Find models to check /v1/models.');
  }
  type.oninput=type.onchange=show;
  show();
  function invalidate() {
    ids=[];
    model.innerHTML=llamaOptions(ids,'');
    reset();
    note('Find models again to check this connection.');
  }
  localKey.oninput=invalidate;
  el('llama-endpoint').oninput=()=>{ localKey.value=''; invalidate(); };
  remoteKey.oninput=reset;
  el('provider-endpoint').oninput=()=>{ remoteKey.value=''; reset(); };
  dialog.onclose=()=>{
    if (dialog.open) return;
    reset();
    localKey.value=remoteKey.value='';
    dialog.replaceChildren();
    dialog.onclose=null;
  };
  function connection() {
    const kind=type.value;
    if (kind==='local') return profiles.local;
    const llama=kind===LLAMA;
    const endpoint=endpointBase({type:kind, endpoint:el(llama?'llama-endpoint':'provider-endpoint').value.trim()});
    const apiKey=(llama?localKey:remoteKey).value.trim();
    return {type:kind, endpoint, apiKey, stream:llama || el('remote-stream').checked,
      model:llama ? model.value : el('provider-model').value.trim(),
      remember:el(llama?'llama-remember':'remember-key').checked};
  }
  async function check() {
    reset();
    const task=pending=new AbortController();
    const timer=setTimeout(()=>task.abort(),10000);
    test.disabled=discover.disabled=save.disabled=model.disabled=true;
    note('Checking the connection…');
    try {
      const config=connection();
      const result=await api.openaiModels(config,{signal:task.signal});
      task.signal.throwIfAborted();
      if (config.type===LLAMA) {
        ids=serverModels(result);
        model.innerHTML=llamaOptions(ids,ids.includes(config.model)?config.model:ids[0]);
        checkedEndpoint=config.endpoint;
        checkedKey=config.apiKey;
        note(`Connected to llama-server · ${ids.length} ${ids.length===1?'model':'models'} available.`);
      } else note(`Connected · ${result?.data?.length||0} models.`);
    } catch(error) {
      if (pending!==task) return;
      if (type.value===LLAMA) {
        ids=[];
        model.innerHTML=llamaOptions(ids,'');
      }
      note(task.signal.aborted ? 'Connection timed out. Check the server and port.' :
        redact(error.message,[remoteKey.value.trim(),localKey.value.trim()]),true);
    } finally {
      clearTimeout(timer);
      if (pending===task) {
        pending=null;
        save.disabled=state.busy;
        test.disabled=discover.disabled=false;
        model.disabled=!ids.length;
      }
    }
  }
  test.onclick=discover.onclick=check;
  save.onclick=()=>{
    if (state.busy || pending) return;
    try {
      const config=connection();
      if (config.type===LLAMA) {
        if (config.endpoint!==checkedEndpoint || config.apiKey!==checkedKey || !ids.includes(config.model)) {
          note('Find and select a model from this llama-server connection before saving.',true);
          discover.focus();
          return;
        }
        config.models=ids;
      }
      if (config.type==='openai') {
        state.agent.enabled=el('agent-enabled').checked;
        state.agent.maxTurns=Math.max(1,Math.min(24,Math.trunc(+el('agent-turns').value)||6));
      }
      state.provider=profiles[config.type]=config;
      dialog.close();
      onSave();
    } catch(error) { note(error.message,true); }
  };
}
