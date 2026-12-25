import"./styles.css";
import './typography.css';
import './inference.css';
import {tavernWorkspace} from './tavern.js';
import {inferenceFields, localGenerationOptions, planOptions, runEncoder, candidates, taffyRoute, taffyHint, draftToMove} from './inference.js';
import logoUrl from '../app-icon.svg?url';
import './clay.css';
import './execution.css';
import {previewModel,recentModels} from './placement.js';
import {engineLabel,fallbackNote,legacyTaffy,restoreEngine,taffyStatus} from './engines.js';
import {installJobs,redact} from './activity.js';
import './benchmark.css';
import {benchmarkView, getBenchmarkJob, importEvidence as parseBenchmark} from './benchmark-runner.js';
import {resourceWorkspace,queueResourceInspection} from './resources.js';
import {exploreWorkspace} from './explore-workspace.js';
import {datasetWorkspace} from './dataset-workspace.js';
import {evaluationWorkspace} from './evaluation-workspace.js';
import {agentWorkspace} from './agent-workspace.js';
import {workflowWorkspace} from './workflow-workspace.js';
import {contextWorkspace,contextIdentity} from './context-workspace.js';
import {appearanceControls,syncAppearanceColors} from './appearance-controls.js';
import {icon, navigationMarkup,navigationGroups} from './icons.js';
import {installSwitcher} from './switcher.js';
import {installAdvancedOptions,openFunctionAtlas} from './function-atlas.js';
import {installUpdates} from './updates.js';
import {version as desktopVersion} from '../package.json' with {type:'json'};
import {switcherItems} from './switcher-data.js';
import {installModelInspector} from './model-inspector.js';
import {messageBody} from './message.js';
import {parseTrainingMetric, parseTrainingDeviceMetric, parseEvaluationMetric, currentTrainingLines} from './training-metrics.js';
import{backend}from"./api.js";
import {formatConversation, normalizeChat} from "./session.js";
import {workspaceMarkup, apiMarkup, engineControl, generationIssue} from "./workspace.js";
import{chooseCheckpoint,chooseDataset,chooseMetrics,chooseModel,chooseOutput,getBackendConnection,invokeDesktop}from"./platform.js";
import {savedTraining, normalizeTraining, setQLoRA, supportsQLoRA, trainingArgs} from './training-backends.js';
import {LLAMA,endpointRequest,restoreProviders,savedProviders,selectedModels} from './providers.js';
import {connectionSettings,llamaOptions} from './provider-controls.js';

// Accumulation processes one sequence (or DPO pair) at a time; validation
// uses a fixed prefix at configured intervals and never updates weights.
// Storage and imported chats are untrusted. A corrupt value must not blank the app.
let persisted={};
try { persisted=JSON.parse(localStorage.getItem("fyodor-state")||"{}")||{}; } catch {}
if(typeof persisted!=="object"||Array.isArray(persisted))persisted={};
if(!["workspace","resources","writing","explore","datasets","evaluations","agents","workflows","context","models","chat","tavern","playground","training","logs","api","benchmark"].includes(persisted.view))persisted.view="workspace";
const restored=[];
for(const entry of Array.isArray(persisted.chats)?persisted.chats.slice(0,300):[]) {
  try { const c=normalizeChat(entry,crypto.randomUUID());if(entry.id===persisted.active)persisted.active=c.id;restored.push(c); } catch {}
}
persisted.chats=restored;
const defaults={temperature:.8,top_p:.95,top_k:40,max_tokens:256,seed:"",system:"",frequency_penalty:0,presence_penalty:0,stop:"",localStop:"",draft_model_id:"",speculative_tokens:4,kv_type:"",gpu_ffn_layers:"",taffy_threads:"",taffy_batch:""};
const trainingDefaults={backend:'native',mode:"pretrain",data:"",output:"",base:"",checkpoint:"",resume:"",metrics:"",steps:100,accumulate:1,threads:0,evalData:"",evalEvery:10,evalRecords:0,learningRate:.001,rank:0,beta:.1,context:256,dimension:64,feedForward:128,layers:2,heads:4,kvHeads:2,seed:42,memoryMib:256,compute:"cpu",deviceMemoryMib:1024,qlora:false,qloraRecompute:'auto',qloraGpuMib:7168,qloraCpuMib:12288};
// Restore only known primitive settings. Imported storage cannot introduce
// arbitrary attribute strings where a numeric control is expected.
function restoreSettings(defaults, value){
  const result={...defaults};
  if(!value||typeof value!=="object"||Array.isArray(value))return result;
  for(const [key,base] of Object.entries(defaults)){
    const v=value[key];
    if(typeof base==="number"){
      const n=typeof v==="string"&&v.trim()!==""?Number(v):v;
      if(typeof n==="number"&&Number.isFinite(n))result[key]=n;
    }else if(typeof v===typeof base)result[key]=v;
  }
  return result;
}
const {profiles,active:activeProvider}=restoreProviders(persisted);
const s={
  view:persisted.view||"workspace",engine:restoreEngine(persisted.engine),taffy:taffyStatus(),health:null,runtime:null,baseUrl:"",actionBusy:false,models:[],selected:persisted.selected||null,
  recents:recentModels(persisted.recents),hideHistory:persisted.hideHistory===true,
  chats:persisted.chats||[],active:persisted.active||null,params:restoreSettings(defaults,persisted.params),
  provider:activeProvider,
  agent:restoreSettings({enabled:false,maxTurns:6},persisted.agent),training:normalizeTraining(restoreSettings(trainingDefaults,savedTraining(persisted))),
  trainStatus:{running:false,exitCode:null},logs:[],appLogs:[],busy:false,query:"",lastPrompt:"",labAnswer:null,
};
s.agent.maxTurns=Math.max(1,Math.min(24,Math.trunc(s.agent.maxTurns)));
// Window-only state never enters session storage or backend payloads.
const ui={benchmarks:[],logPaused:false,error:'',messageLimit:80,trainingDevices:null,trainingDevicesPending:false,trainingDevicesChecked:false,trainingDevicesError:''};
// Numeric registry IDs are valid only for the lifetime of this backend.
s.params.draft_model_id='';
const meta={tavern:['Tavern','characters, worlds and roleplay'],workflows:["Workflows","steps, checks and saved results"],agents:["Agents","profiles, tools and run history"],evaluations:["Evaluations","saved tests and model quality"],datasets:["Datasets","prepare training data"],explore:["Explore","worlds and lore"],writing:["Writing","local text, characters and revisions"],context:["Context","permission-checked generation and receipts"],resources:["Resources","local documents and notes"],models:["Models","local registry and compute"],benchmark:["Benchmarks","measured runtime results"],api:["API access","local REST interfaces"],workspace:["Overview","models and activity"],chat:["Chat","conversation"],playground:["Playground","generation controls"],training:["Training","train with your data"],logs:["Logs","engine and trainer"]};
const esc=value=>String(value??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const id=()=>crypto.randomUUID?.()||Date.now()+Math.random()+"";
const mid=m=>m.id??m.model_id;
const mname=m=>m.name||m.path?.split(/[\\/]/).pop()||`model ${mid(m)}`;
const root=document.querySelector("#app");
function save(){try{localStorage.setItem("fyodor-state",JSON.stringify({view:s.view,engine:s.engine,recents:s.recents,hideHistory:s.hideHistory,selected:s.selected,chats:s.chats,active:s.active,params:s.params,...savedProviders(s.provider,profiles),agent:s.agent,training:s.training}))}catch{toast("Session storage is full; export chats to keep a copy.","error")}}
const sanitize=text=>redact(text,[profiles.openai.apiKey,profiles[LLAMA].apiKey,ui.localToken]);
function log(message,source="ui"){message=sanitize(message);s.appLogs.push(`[${new Date().toLocaleTimeString()}] [${source}] ${message}`);if(s.appLogs.length>400)s.appLogs.shift()}
function toast(text,kind=""){const node=document.querySelector("#toast");if(!node)return;node.textContent=text;node.className="show "+kind;clearTimeout(toast.timer);toast.timer=setTimeout(()=>node.className="",2600)}
function newChat(open=true){const c={id:id(),title:"New chat",created:Date.now(),messages:[],draft:""};s.chats.unshift(c);s.active=c.id;if(open)s.view="chat";save();return c}
if(!s.chats.length)newChat(false);
if(!s.chats.some(c=>c.id===s.active))s.active=s.chats[0].id;
const chat=()=>s.chats.find(c=>c.id===s.active)||s.chats[0];

const brandMark=`<img class="brand-mark" src="${logoUrl}" alt="" draggable="false">`;
root.innerHTML=`<div class="app-shell"><aside class="rail"><button class="wordmark" data-view="workspace" aria-label="Fyodor overview">${brandMark}<b>fyodor</b></button><nav aria-label="Workspaces">${navigationMarkup()}</nav><div class="rail-bottom"><button id="collapse-sidebar" aria-label="Toggle sidebar" title="Toggle sidebar">${icon('sidebar')}<span>Collapse sidebar</span></button><div class="rail-status"><i></i><span id="engine-state">starting</span></div></div></aside>
<aside class="history-panel" id="sessions" aria-label="Conversation history"><div class="history-head"><b>Chats</b><button id="new-chat" aria-label="New conversation">+</button></div><label class="search">⌕<input id="chat-search" placeholder="Search chats"></label><div id="history"></div><div class="history-tools"><button id="import-chat">import</button><button id="export-chat">export</button><input type="file" id="import-file" accept=".json" hidden></div></aside>
<section class="stage"><header><button class="mobile-menu" aria-label="Open navigation">${icon('menu')}</button><div><b id="view-title"></b><span id="view-meta"></span></div><span class="provider-pill" id="provider-pill"></span><select id="global-model" aria-label="Active model"></select><button class="load-model">Load model</button><button class="settings-button" id="open-switcher" aria-label="Quick switcher" title="Quick switcher (Ctrl/Cmd+K)">${icon('search')}</button><button class="settings-button" id="open-settings" aria-label="Settings">${icon('settings')}</button></header><main id="workspace" aria-label="Workspace"></main><footer><span><i class="dot"></i><b id="footer-engine">backend</b></span><span id="footer-stat">0 models</span><button id="open-jobs" aria-haspopup="dialog">${icon("workflows")}<span>Jobs</span></button></footer></section></div><div class="scrim"></div><dialog id="settings" aria-label="Settings"></dialog><div id="toast" role="status" aria-live="polite"></div><span id="generation-status" aria-live="polite"></span>`;
const viewRoot=document.querySelector("#workspace");
const modelInspector=installModelInspector({api:backend,getState:()=>s});
const jobs=installJobs({trigger:document.querySelector('#open-jobs'),getState:()=>s,getRequest:()=>ui.request,getBenchmarkJob,stop:stopGeneration,navigate});
const narrowNavigation=matchMedia('(max-width:940px)');
function syncNavigation(){
  const open=narrowNavigation.matches&&document.body.classList.contains('menu-open');
  document.querySelector('.rail').inert=narrowNavigation.matches&&!open;
  document.querySelector('.history-panel').inert=narrowNavigation.matches&&!open;
  document.querySelector('.stage').inert=open;
  document.querySelector('.mobile-menu').setAttribute('aria-expanded',String(open));
}
new MutationObserver(syncNavigation).observe(document.body,{attributes:true,attributeFilter:['class']});
narrowNavigation.addEventListener('change',syncNavigation);syncNavigation();
function navigate(view){
  if(!Object.hasOwn(meta,view))throw Error('Choose an available workspace.');
  s.view=view;document.body.classList.remove('menu-open');syncNavigation();render();if(view==='logs')refreshLogs();
}
installSwitcher({button:document.querySelector('#open-switcher'),api:backend,getItems:()=>switcherItems(navigationGroups,s.chats),
  onOpen:()=>{document.body.classList.remove('menu-open');syncNavigation();},
  openResource:reference=>{queueResourceInspection(reference);navigate('resources');},
  execute:item=>{
    if(item.kind==='view')navigate(item.id);
    else if(item.kind==='chat'){if(!s.chats.some(chat=>chat.id===item.id))throw Error('This conversation is no longer available.');s.active=item.id;navigate('chat');}
    else if(item.kind==='action'){
      if(item.id==='new-chat'){newChat();render();}
      else if(item.id==='settings')openSettings();
      else if(item.id==='atlas')openFunctionAtlas();
      else if(item.id==='jobs')jobs.show();
      else if(item.id==='memory')inspectMemory();
      else if(item.id==='load')void load();
      else if(item.id==='sidebar')document.querySelector('#collapse-sidebar').click();
    }
  }
});

function history(){const q=s.query.toLowerCase(),list=s.chats.filter(c=>!q||c.title.toLowerCase().includes(q));document.querySelector("#history").innerHTML=list.map(c=>`<button class="history-item ${c.id===s.active?"active":""}" data-chat="${c.id}"><span>${esc(c.title)}</span><small>${c.messages.length} messages</small></button>`).join("")||'<p class="no-results">No matching chats.</p>'}
function modelOptions(){
  if(s.provider.type===LLAMA)return llamaOptions(selectedModels(s.provider),s.provider.model);
  if(s.provider.type==="openai")return `<option value="remote">${esc(s.provider.model||"Set endpoint model")}</option>`;
  return '<option value="">No model</option>'+s.models.filter(m=>m.generation_supported).map(m=>`<option value="${mid(m)}" ${mid(m)===s.selected?"selected":""}>${esc(mname(m))}</option>`).join("");
}
function syncHeader(){
  document.body.dataset.view=s.view;
  document.body.classList.toggle('hide-history',s.hideHistory);
  jobs.update();
  document.querySelectorAll("[data-view]").forEach(n=>n.classList.toggle("active",n.dataset.view===s.view));
  document.querySelector("#view-title").textContent=meta[s.view][0];document.querySelector("#view-meta").textContent=meta[s.view][1];
  document.querySelector("#global-model").innerHTML=modelOptions();
  const server=s.provider.type===LLAMA;
  document.querySelector("#provider-pill").textContent=server?'llama.cpp':s.provider.type==="local"?(s.engine==='taffy'?'Taffy':'NYA'):"OpenAI API";
  const endpointView=s.provider.type!=='local'&&['chat','playground','tavern'].includes(s.view);
  document.querySelector('#footer-engine').textContent=endpointView ? (server?'llama.cpp · local server':'OpenAI-compatible endpoint') :
    !s.health?'disconnected':s.engine==='nya'?'nya · C runtime':'Taffy';
  document.querySelector(".stage>header .load-model").hidden=s.provider.type!=="local"||s.view==='workspace'||s.view==='models';
  document.querySelectorAll('.rail [data-view]').forEach(n=>n.setAttribute('aria-current',n.dataset.view===s.view?'page':'false'));
  syncFooterStats(endpointView);
  document.querySelector('#global-model').disabled=s.busy||s.actionBusy;
  document.querySelectorAll('.stage>header .load-model').forEach(n=>n.disabled=s.actionBusy||s.busy);
  history();
}
function syncFooterStats(endpointView) {
  const activeRuntime=s.runtime?.models?.find(m=>m.model_id===s.selected);
  const split=s.taffy.splitActive || (s.taffy.controls && s.taffy.split && Number(s.params.gpu_ffn_layers)>0);
  const activeDevice=activeRuntime?.compute==='cpu' && s.engine==='taffy' && split && !taffyRoute(s)
    ?'CPU + CUDA':activeRuntime?.compute?.toUpperCase()||'no active compute';
  const activity=s.busy?' · generating':s.actionBusy?' · loading':s.trainStatus.running?' · training':'';
  document.querySelector('#footer-stat').textContent=endpointView ? (s.provider.model?'Endpoint model selected':'Choose a model in Settings')+activity :
    `${s.models.length} ${s.models.length===1?'model':'models'} · ${activeDevice}${activity}`;
}
function render(){
  syncHeader();({workspace,resources:()=>resourceWorkspace(viewRoot),writing:()=>resourceWorkspace(viewRoot,'writing',s.selected),explore:()=>exploreWorkspace(viewRoot),datasets:()=>datasetWorkspace(viewRoot,prepareDatasetTraining,()=>s.chats,contextIdentity),evaluations:()=>evaluationWorkspace(viewRoot,s.selected),agents:()=>agentWorkspace(viewRoot,()=>s.provider),workflows:()=>workflowWorkspace(viewRoot,()=>s.provider,s.selected),context:()=>contextWorkspace(viewRoot,s.selected),models:()=>{viewRoot.innerHTML=workspaceMarkup(s,true)},benchmark:()=>benchmarkView(viewRoot,s,ui.benchmarks,backend,render,download),chat:chatView,tavern:tavernView,playground,training:trainingView,logs:logsView,api:()=>viewRoot.innerHTML=apiMarkup(s)}[s.view]||workspace)();save();paintRanges();
}
function prepareDatasetTraining({mode}){
  // Until the native service materializes a resource revision as a training
  // file, export and require explicit path selection. Clear stale format/path
  // combinations so the handoff cannot launch against a previous dataset.
  s.training.mode=mode;s.training.data='';s.training.evalData='';s.training.resume='';s.view='training';
  render();toast('Choose your exported file in Training’s dataset field.');
}

function workspace(){viewRoot.innerHTML=workspaceMarkup(s);}

function messageMarkup(m,index){
  const disabled=s.busy||s.actionBusy?'disabled':'';
  const action=m.role==='assistant'
    ? `<button data-regen="${index}" title="Regenerate in a new conversation" ${disabled}>Regenerate</button>`
    : `<button data-edit="${index}" ${disabled}>Edit in new chat</button>`;
  const details=[m.stopped?'Stopped':'',m.tokens?m.tokens+' tokens':'',m.seconds?m.seconds.toFixed(2)+'s':''].filter(Boolean);
  return `<article class="message ${m.role}">${m.role==='assistant'?brandMark:`<i aria-hidden="true">${m.role==='tool'?'T':'YOU'}</i>`}<div>
    <header><b>${m.role==='assistant'?'Fyodor':m.role==='tool'?'Tool':'You'}</b><span>${details.join(' · ')}</span></header>
    ${messageBody(m.text)}<footer><button data-copy="${index}">Copy</button>${action}</footer></div></article>`;
}
function branchChat(index){
  const original=chat();
  const branch=newChat();
  branch.messages=original.messages.slice(0,index);
  branch.title='Branch · '+original.title.slice(0,150);
  branch.draft=original.messages[index].text;
  return branch;
}
function chatView(){
  const c=chat(), local=s.provider.type==='local', server=s.provider.type===LLAMA, active=ui.request?.chatId===c.id;
  const previous=viewRoot.querySelector('.message-list');
  const anchored=previous?.dataset.session===c.id && previous.scrollHeight-previous.scrollTop-previous.clientHeight>=80;
  const top=anchored?previous.scrollTop:null;
  const offset=Math.max(0,c.messages.length-ui.messageLimit);
  const messages=(offset?'<button id="older-messages">Show earlier messages</button>':'')+c.messages.slice(offset).map((m,i)=>messageMarkup(m,i+offset)).join('');
  const model=local?s.models.find(m=>mid(m)===s.selected):null;
  const modelLabel=local ? model?mname(model):'No model selected' : (server?'llama.cpp · ':'')+(s.provider.model||'Configure endpoint');
  const empty=`<div class="chat-empty">${brandMark}<h2>Start a conversation</h2>
    ${local&&!model?'<p>Open a local GGUF to start chatting.</p><button class="load-model primary">Choose a model</button>':
    server&&!s.provider.model?'<p>Find a model on your local llama-server.</p><button class="primary" data-provider-settings>Connect llama.cpp</button>':
    '<p>Ask a question or start with a prompt.</p><div><button data-prompt="Explain this clearly: ">Explain</button><button data-prompt="Help me write: ">Write</button><button data-prompt="Review this code: ">Review code</button></div>'}</div>`;
  viewRoot.innerHTML=`<div class="chat-view"><header class="chat-toolbar">
    <button id="toggle-sessions" class="icon-button" aria-label="Toggle conversation history" title="Toggle conversation history" aria-controls="sessions" aria-expanded="${!s.hideHistory}">${icon('sidebar')}</button>
    <div class="conversation-title"><label for="chat-title">CONVERSATION</label><input id="chat-title" maxlength="160" value="${esc(c.title)}"></div>
    <div class="toolbar-actions">
      ${local?`<button data-memory aria-haspopup="dialog" ${model?'':'disabled'}>${icon('models')} Memory</button>`:
      server?'<button data-provider-settings aria-haspopup="dialog">llama.cpp</button>':`<button id="agent-toggle" aria-pressed="${s.agent.enabled}">Agent ${s.agent.enabled?'on':'off'}</button>`}
      <button id="clear-active" ${s.busy?'disabled':''}>Clear</button><button id="download-active">Export</button>
    </div></header>
    <section class="message-list" data-session="${c.id}" tabindex="0" aria-label="Conversation">${messages||empty}<div id="typing" aria-busy="${active}"></div></section>
    <form class="composer"><div><textarea id="prompt" name="prompt" aria-label="Message" rows="2" placeholder="${s.provider.type==='openai'&&s.agent.enabled?'Give the agent a goal…':'Message Fyodor…'}" ${active?'disabled':''}>${esc(c.draft||'')}</textarea>
      ${active&&ui.request.controller?'<button type="button" id="stop-generation" class="danger-action">Stop</button>':
      `<button class="send" aria-label="Send message" ${s.busy||s.actionBusy?'disabled':''}>↑</button>`}
    </div><footer><button type="button" id="system-toggle">System prompt</button><span>${esc(modelLabel)}</span>
      <small>${active?'Generating…':'Enter to send'}</small></footer>
    <textarea id="system-prompt" aria-label="System prompt" placeholder="System prompt…" ${s.params.system?'':'hidden'}>${esc(s.params.system)}</textarea></form></div>`;
  if(ui.error&&ui.errorChat===c.id){
    const n=document.createElement('div');n.className='error-banner';n.textContent=ui.error;viewRoot.querySelector('.message-list').append(n);
  }
  const composer=viewRoot.querySelector('.composer');
  const controls=[['temperature','Temperature',0,5,.01],['top_p','Top P',.01,1,.01],['top_k','Top K',0,1000000,1],['max_tokens','Max tokens',1,4096,1]];
  if(local&&s.taffy.controls)controls.push(['seed','Seed',0,Number.MAX_SAFE_INTEGER,1],
    ['frequency_penalty','Frequency penalty',-2,2,.05],['presence_penalty','Presence penalty',-2,2,.05]);
  composer.insertAdjacentHTML('beforeend',`<details class="generation-controls"><summary>Generation settings · ${local?esc(engineLabel(s.engine)):server?'llama.cpp':'Endpoint'}</summary>${local?engineControl(s)+inferenceFields(s):''}<div class="config-grid">${controls.map(([key,label,min,max,step])=>`<label>${label}<input data-param="${key}" type="number" min="${min}" max="${max}" step="${step}" value="${esc(s.params[key])}" ${key==='seed'?'placeholder="Random"':''}></label>`).join('')}</div></details>`);
  if(active)viewRoot.querySelector('#typing').textContent=ui.request.partial||'Generating response…';
  const list=viewRoot.querySelector('.message-list');
  list.scrollTop=top??list.scrollHeight;
}

function range(id,label,min,max,step,value=s.params[id]){const pct=(value-min)/(max-min)*100;return `<label class="range"><span>${label}<output id="${id}-out">${value}</output></span><input id="${id}" data-param="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${value}" style="--pct:${pct}%"></label>`}
function labOutput(){if(s.busy&&ui.request&&!ui.request.chatId)return `${ui.request.controller?'<button id="stop-generation" class="danger-action">Stop</button>':''}<p class="thinking">${esc(ui.request.partial||'Generating response…')}</p>`;const a=s.labAnswer;return a?`<header><span>${esc(a.tokens)} tokens · ${a.seconds.toFixed(2)}s · seed ${esc(a.seed??"—")}</span><button data-copy-lab>Copy</button></header><pre>${esc(a.text)}</pre>`:`<p>${esc(ui.error||'Output appears here.')}</p>`}
function playground(){viewRoot.innerHTML=`<div class="playground-view"><section class="prompt-lab"><header><div><label>PLAYGROUND</label><h1>Prompt lab</h1></div><button id="reset-params">reset</button></header><textarea id="lab-prompt" placeholder="Write a prompt to test against the selected model…">${esc(s.lastPrompt)}</textarea><div class="lab-actions"><span id="lab-count">${s.lastPrompt.length} chars</span><button id="run-lab" class="orange-action">run inference ↗</button></div><section id="lab-output">${labOutput()}</section></section><aside class="controls"><header><div><label>GENERATION</label><h2>Controls</h2></div></header>${s.provider.type==='local'?engineControl(s):''}
  ${range("temperature","temperature",0,2,.01)}${range("top_p","top p",.01,1,.01)}${range("top_k","top k",0,200,1)}${range("max_tokens","max tokens",1,4096,1)}${s.provider.type!=="local"||s.taffy.controls?range("frequency_penalty","frequency penalty",-2,2,.05)+range("presence_penalty","presence penalty",-2,2,.05):""}
  <label class="field">seed<input id="seed" data-param="seed" type="number" value="${esc(s.params.seed)}" placeholder="random"></label>${s.provider.type!=="local"?`<label class="field">stop sequences<input id="stop" data-param="stop" value="${esc(s.params.stop)}" placeholder="comma separated"></label>`:`<label class="field">Stop sequences<input id="localStop" data-param="localStop" value="${esc(s.params.localStop)}" placeholder="Up to 4, comma separated" ${!s.nativeStreaming&&!s.params.localStop?'disabled':''}></label>${inferenceFields(s)}`}<label class="field">system prompt<textarea id="lab-system" data-param="system" rows="5">${esc(s.params.system)}</textarea></label><div class="presets"><label>PRESETS</label><button data-preset="precise">precise</button><button data-preset="balanced">balanced</button><button data-preset="creative">creative</button></div></aside></div>`}

function trainingInput(id,label){
  return `<div class="field"><label for="train-${id}">${label}</label><div class="path-field">
    <input id="train-${id}" data-train="${id}" type="text" value="${esc(s.training[id])}">
    <button type="button" data-pick="${id}" aria-label="Browse for ${label}">Browse</button></div></div>`;
}
function trainingView(){
  const {mode,compute,qlora}=s.training;
  const about=qlora?'Train a separate LoRA adapter while keeping the quantized base in VRAM and system memory.':
    mode==='pretrain'?'Train a new model from UTF-8 text and export a GGUF file.':
    'Continue from a GGUF model. Use rank 0 for full training or a positive rank for LoRA.';
  const datasetLabel=mode==='sft'?'SFT dataset · prompt and response (TSV)':
    mode==='dpo'?'DPO dataset · prompt, chosen and rejected (TSV)':'Training text · UTF-8';
  viewRoot.innerHTML=`<div class="training-view"><section class="training-head"><div><label>TRAINING</label><h1>Training workspace</h1>
    <p>${about}</p></div><span class="train-state ${s.trainStatus.running?"running":""}">${s.trainStatus.running?(s.trainStatus.stopping?"SAVING / STOPPING":"RUNNING"):s.trainStatus.exitCode==null?"IDLE":"EXIT "+s.trainStatus.exitCode}</span></section>
    <form id="training-form">
      <section class="panel training-engine" aria-label="Training engine">
        <strong>Native Fyodor</strong>
        <p class="muted" id="training-backend-note" role="status"></p>
        <button type="button" id="refresh-training">Check devices</button>
      </section>
      <section class="panel training-files"><header><div><label>RUN</label><h2>Inputs</h2></div></header>
        <label class="field">Training mode<select id="train-mode" data-train="mode">
          <option value="pretrain">Pretrain · random weights</option>
          <option value="cpt">CPT · continued pretraining</option>
          <option value="sft">SFT · supervised</option>
          <option value="dpo">DPO · preference</option>
        </select></label>
        ${trainingInput("data",datasetLabel)}
        ${trainingInput("evalData","Validation dataset (optional)")}
        ${mode!=='pretrain'?trainingInput("base","Base model"):""}
        ${trainingInput("output",qlora?"Output adapter · .gguf":"Output model · .gguf")}
        ${trainingInput("checkpoint","Save new checkpoint · .ckpt (optional)")}
        ${trainingInput("resume","Resume native checkpoint · .ckpt (optional)")}
        ${qlora?'<p class="fine-print">Use the adapter with the original base. Resume with that base and its QLoRA checkpoint.</p>':''}
        ${trainingInput("metrics","Metrics CSV (optional)")}
        <div class="run-actions"><button class="blue-action" id="start-training" type="submit">Start training</button><button class="danger-action" id="stop-training" type="button" ${s.trainStatus.running&&!s.trainStatus.stopping?"":"disabled"}>Stop &amp; save</button></div>
        <p class="fine-print">Choose a new path for each saved file. Stop finishes the current update and saves the ${qlora?'adapter':'model'} and optional checkpoint. Closing the app waits for saving.</p>
      </section>
      <section class="panel training-config"><header><div><label>CONFIGURATION</label><h2>Optimizer and model</h2></div></header>
        <div class="config-grid">
          <label class="field">Training device<select id="train-compute" data-train="compute"><option value="cpu">CPU</option><option value="cuda">CUDA</option></select></label>
          <p id="training-device-note" class="fine-print"></p>
          ${mode!=='pretrain'?`<label class="field">Base weights<select id="train-qlora">
            <option value="dense">Full precision</option><option value="packed" ${qlora?'selected':''}>QLoRA · quantized GGUF</option>
          </select></label><p class="fine-print">${qlora?'The frozen GPU cache counts toward the total GPU budget. Remaining blocks stay in RAM.':'QLoRA uses CUDA to train an adapter on a frozen quantized GGUF.'}</p>`:''}
          ${compute==="cuda"?trainingNumber("deviceMemoryMib","GPU training budget (MiB)",1):""}
          ${qlora?trainingNumber('qloraGpuMib','Frozen weights in VRAM (MiB)',1)+trainingNumber('qloraCpuMib','Frozen weights in RAM (MiB)',0):''}
          ${qlora?`<label class="field">Activations<select id="train-recompute" data-train="qloraRecompute">
            <option value="auto">Auto · use model default</option>
            <option value="off" ${s.training.qloraRecompute==='off'?'selected':''}>Keep for backward</option>
            <option value="on" ${s.training.qloraRecompute==='on'?'selected':''}>Recompute · Gemma 4 only</option>
          </select></label>`:''}
          ${trainingNumber("steps","Optimizer updates",1)}
          ${trainingNumber("learningRate","Learning rate",.000001,'step="any"')}
          ${trainingNumber("evalEvery","Evaluate every N updates",1)}
          ${trainingNumber("evalRecords","Validation records (0 = all)",0)}
          ${trainingNumber("threads","CPU threads (0 = auto)",0,'max="64" step="1"')}
          ${trainingNumber("accumulate","Sequences per update",1,'max="1024" step="1"')}
          ${mode!=='pretrain'?trainingNumber("rank","LoRA rank",qlora?1:0,'max="256"'):''}
          ${mode==='dpo'?trainingNumber("beta","DPO beta",.0001,'step="any"'):''}
          ${trainingNumber("context","Context",1)}${trainingNumber("memoryMib","Memory budget (MiB)",1)}
          ${mode==='pretrain'?`${trainingNumber("dimension","Dimension",1)}${trainingNumber("feedForward","Feed-forward",1)}
          ${trainingNumber("layers","Layers",1)}${trainingNumber("heads","Heads",1)}
          ${trainingNumber("kvHeads","KV heads",1)}`:'<p class="fine-print">The base model supplies the decoder dimensions and attention heads.</p>'}
          ${trainingNumber("seed","Seed",0)}
        </div>
      </section>
    </form>
    <section class="panel training-live" id="training-live" aria-label="Training telemetry"></section>
  </div>`;
  viewRoot.querySelector('#refresh-training').onclick=refreshTrainingDevices;
  document.querySelector("#train-mode").value=mode;
  document.querySelector("#train-compute").value=compute;
  const packed=viewRoot.querySelector('#train-qlora');
  if(packed) packed.onchange=()=>{
    collectTraining();
    setQLoRA(s.training,packed.value==='packed');
    save();trainingView();
    viewRoot.querySelector('#train-qlora').focus();
  };
  updateTrainingDevices();
  if((import.meta.env.DEV && window.fyodorTestHost)&&!ui.trainingDevicesChecked)refreshTrainingDevices();
  updateTrainingLive();
}
function trainingNumber(id,label,min,extra=""){return `<label>${label}<input data-train="${id}" type="number" min="${min}" value="${esc(s.training[id])}" ${extra}></label>`}

function logsView(){
  const lines=[...s.appLogs,...s.logs],filter=(s.logFilter||"all");
  const shown=filter==="all"?lines:lines.filter(line=>line.includes(`[${filter}]`));
  viewRoot.innerHTML=`<div class="logs-view"><header><div><label>LOGS</label><h1>Runtime stream</h1></div><div><select id="log-filter"><option value="all">all sources</option><option value="engine">engine</option><option value="trainer">trainer</option><option value="ui">ui</option></select><button id="refresh-logs">refresh</button><button id="copy-logs">copy</button><button id="clear-logs">clear</button></div></header><pre id="log-output">${esc(shown.join("\n")||"No log entries.")}</pre></div>`;
  document.querySelector("#log-filter").value=filter;
  document.querySelector('#refresh-logs').insertAdjacentHTML('beforebegin',`<button id="pause-logs" aria-pressed="${ui.logPaused}">${ui.logPaused?'Resume scrolling':'Pause scrolling'}</button>`);
  updateLogOutput();
}

function updateLogOutput(){
  const n=document.querySelector('#log-output');if(!n)return;
  const scroll=n.scrollTop,filter=s.logFilter||'all';
  const lines=[...s.appLogs,...s.logs].slice(-2000).filter(line=>filter==='all'||line.includes(`[${filter}]`));
  const text=lines.join('\n')||'No log entries.';
  if(n.textContent!==text)n.textContent=text;
  n.scrollTop=ui.logPaused?scroll:n.scrollHeight;
}

// Both the header and quick switcher use the same Settings initialization path.
function openSettings(){
  const a=window.fyodorAppearance.get(),d=document.querySelector('#settings');
  connectionSettings(d,s,profiles,backend,render);
  d.querySelector('.settings-grid').insertAdjacentHTML('afterend',`<section class="settings-section"><h3>Appearance</h3><div class="theme-grid">${window.fyodorAppearance.themes.map(t=>`<button type="button" data-theme-choice="${t}" aria-pressed="${a.theme===t}">${window.fyodorAppearance.label(t)}</button>`).join('')}</div><label class="check"><input id="compact-density" type="checkbox" ${a.compact?'checked':''}>Compact spacing</label><p class="fine-print">Appearance changes apply immediately and persist on this device. <a href="/theme-licenses.txt" target="_blank" rel="noopener">Theme licenses</a> · <a href="/font-licenses.txt" target="_blank" rel="noopener">Font licenses</a></p>${appearanceControls(a)}</section>`);
  installAdvancedOptions(d);
  installUpdates(d,desktopVersion);
  syncAppearanceColors(a);
  d.showModal();
  d.scrollTop=0;
}
function paintRanges(){
  if(s.provider.type==='local'&&legacyTaffy(s)){
    viewRoot.querySelectorAll('[data-param=temperature],[data-param=top_p],[data-param=top_k],[data-param=draft_model_id],[data-param=speculative_tokens],[data-preset]').forEach(n=>n.disabled=true);
  }
  const hint=viewRoot.querySelector('[data-taffy-route]');
  if(hint){
    const route=taffyRoute(s);
    hint.textContent=taffyHint(s,route);
    hint.hidden=!hint.textContent;
    viewRoot.querySelectorAll('[data-taffy-direct]').forEach(label=>label.hidden=!!route);
    syncFooterStats(false);
  }
  const move=viewRoot.querySelector('[data-draft-cpu]');
  if(move){
    const draft=draftToMove(s);
    move.hidden=!draft;
    move.dataset.id=draft??'';
  }
  document.querySelectorAll('input[type="range"]').forEach(n=>{n.style.setProperty("--pct",(n.value-n.min)/(n.max-n.min)*100+"%")})}
// Runtime data is read from the engine, including compiled capabilities and
// the actual provider attached to each model. Never label an offline model CPU.
async function loadSplitPreference(){
  if(!(import.meta.env.DEV && window.fyodorTestHost))return;
  try {
    const choice=await invokeDesktop('taffy_split_preference');
    if(typeof choice?.enabled!=='boolean'||typeof choice.overridden!=='boolean')return;
    s.taffyPreference=choice;
    if(s.view==='models')render();
  } catch {
    log('Could not read the Taffy CUDA preference.','ui');
  }
}
async function saveSplitPreference(input){
  const choice=s.taffyPreference,enabled=input.checked;
  if(!choice||choice.saving||(enabled&&!s.taffy.split))return;
  input.disabled=true;
  choice.saving=true;
  try {
    await invokeDesktop('set_taffy_split_preference',{enabled});
    choice.enabled=enabled;
    toast(choice.overridden?'Saved. FYODOR_SPLIT takes priority.':'Taffy preference saved for the next launch.');
  } catch {
    toast('Could not save the Taffy CUDA preference.','error');
  } finally {
    choice.saving=false;
    if(s.view==='models'){
      render();
      document.querySelector('[data-taffy-split]')?.focus();
    }
  }
}
async function refresh(){
  try {
    const [h,m,r,c,caps]=await Promise.all([backend.health(),backend.models(),backend.runtime(),getBackendConnection(),backend.capabilities().catch(()=>null)]);
    if (ui.localToken && ui.localToken!==c.token) s.params.draft_model_id='';
    ui.localToken=c.token;
    s.encoder=caps?.embeddings ? (await backend.encoder().catch(()=>null))?.model : null;
    s.nativeStreaming=caps?.native_streaming===true;
    s.nativeCancel=caps?.native_cancel===true;
    s.taffy=taffyStatus(caps);
    s.taffy.reason=sanitize(s.taffy.reason);
    s.health=h;s.models=m.models||[];s.runtime=r;s.baseUrl=c.baseUrl;
    for(const model of s.models) if(model.generation_error)model.generation_error=sanitize(model.generation_error);
    if(!s.models.some(m=>mid(m)===s.selected&&m.generation_supported))s.selected=s.models.find(m=>m.generation_supported)?.id||null;
    reconcileDraft();
    document.body.classList.add("connected");document.querySelector("#engine-state").textContent="engine online";
    document.querySelector("#footer-engine").textContent="nya · C runtime";document.querySelector("#footer-stat").textContent=s.models.length+" models";
  } catch(error) {
    s.health=null;s.runtime=null;s.nativeStreaming=false;s.nativeCancel=false;s.taffy={...taffyStatus(),reason:'Local engine offline.'};s.models=[];s.selected=null;s.encoder=null;document.body.classList.remove("connected");
    document.querySelector("#engine-state").textContent="engine offline";document.querySelector("#footer-engine").textContent="disconnected";log(error.message,"engine");
  }
  render();
}
function reconcileDraft(){
  if (!candidates(s).some(m=>mid(m)===Number(s.params.draft_model_id))) s.params.draft_model_id='';
}

async function changeAuxiliary(role){
  if (s.actionBusy || s.busy) return;
  try {
    const path=role==='unload' ? '' : (import.meta.env.DEV && window.fyodorTestHost) ? await chooseModel() : window.prompt('Local GGUF path')?.trim();
    if(role!=='unload'&&!path)return;
    if(s.actionBusy||s.busy)return;
    s.actionBusy=true;
    render();
    try{
      if(role==='unload') await backend.unloadEncoder();
      else if(role==='encoder') await backend.loadEncoder(path);
      else {
        const {model}=await backend.loadModel(path);
        if (model.id===s.selected || !(model.generation_supported||model.draft_supported))
          throw Error(generationIssue(model)||'Choose a different compatible text model or MTP assistant.');
        s.params.draft_model_id=String(model.id);
      }
    }finally{s.actionBusy=false;await refresh();}
  }catch(error){toast(sanitize(error.message),'error');}
}

function recordDecode(modelId,result) {
  if (Number.isSafeInteger(result.prompt_tokens)) {
    ui.usage??=new Map();
    ui.usage.set(modelId,{prompt:result.prompt_tokens,output:result.generated_tokens??result.tokens??0,
      metrics:result.metrics,stop:result.stop_reason,draft:result.draft_tokens,accepted:result.accepted_draft_tokens});
  }
  const m=result.metrics;
  if(!m) return;
  const note=sanitize(fallbackNote(m));
  if(note)toast(note);
  const fields=[engineLabel(m.engine),m.kv_type?.toUpperCase(),m.execution,note];
  if(m.gpu_ffn_layers)fields.push(m.gpu_ffn_calls+' CUDA FFN calls');
  if(result.draft_tokens)fields.push(result.accepted_draft_tokens+' of '+result.draft_tokens+' draft tokens accepted');
  s.lastDecode={id:modelId,text:fields.filter(Boolean).join(' · ')};
}

function tavernView(){
  const remote=s.provider.type!=='local', model=s.models.find(m=>mid(m)===s.selected);
  tavernWorkspace(viewRoot,{generate:tavernGeneration,stop:stopGeneration,remote,
    model:remote?s.provider.model||'':model?mname(model):''});
}

async function tavernGeneration(messages,settings,onUpdate){
  if(s.busy||s.actionBusy||getBenchmarkJob().running)throw Error('Wait for the current job to finish.');
  const params={...s.params,...settings};
  const local=s.provider.type==='local';
  const controller=new AbortController();
  const req={modelId:local?s.selected:null,controller,partial:'',generationId:local&&s.nativeStreaming&&s.nativeCancel?id():null};
  ui.request=req;s.busy=true;syncHeader();
  try{
    const update=text=>{req.partial=text;onUpdate(text);};
    const result=local
      ? await localCompletion(formatConversation(messages,s.models.find(m=>mid(m)===s.selected)?.architecture),update,params)
      : await externalCompletion(messages,false,update,params);
    controller.signal.throwIfAborted();
    if(local)recordDecode(req.modelId,result);
    if(typeof result.text==='string')return result;
    const text=result.choices?.[0]?.message?.content;
    if(typeof text!=='string')throw Error('The endpoint returned no text.');
    return {text,tokens:result.usage?.completion_tokens||0};
  }finally{
    s.busy=false;ui.request=null;syncHeader();
    if(s.view!=='tavern')render();
  }
}

function memoryPreview(settings){
  previewModel({...settings,api:backend,taffy:s.taffy,
    getOptions:target=>planOptions(s,target,settings.current),
    onDisableFfn:!legacyTaffy(s)&&s.params.gpu_ffn_layers!=='0'?()=>{
      s.params.gpu_ffn_layers='0';
      document.querySelectorAll('[data-param="gpu_ffn_layers"]').forEach(input=>input.value='0');
      save();
    }:null});
}
function inspectMemory(){
  const model=s.models.find(m=>mid(m)===s.selected);
  if(!model?.path){toast('Choose a local model to inspect memory.');return;}
  const compute=s.engine==='taffy'?s.engine:s.runtime?.models?.find(m=>m.model_id===s.selected)?.compute;
  try {
    memoryPreview({path:model.path,current:true,compute,usage:ui.usage?.get(model.id)});
  } catch(error) {toast(sanitize(error.message),'error');}
}
async function load(recent){
  if(s.actionBusy||s.busy)return;
  try {
    const path=recent||((import.meta.env.DEV && window.fyodorTestHost)?await chooseModel():window.prompt("Local model path (for example D:/Models/model.gguf)")?.trim());
    if(!path)return;
    if(/\.gguf$/i.test(path))memoryPreview({path,onLoad:()=>registerModel(path),
      compute:s.engine==='taffy'?s.engine:undefined});
    else await registerModel(path);
  } catch(error){toast(sanitize(error.message),'error');}
}
async function registerModel(path){
  if(s.actionBusy||s.busy)return;
  const origin=s.view;
  s.actionBusy=true;
  render();
  try {
    const {model}=await backend.loadModel(path);
    s.recents=recentModels([path,...s.recents]);
    if(model?.generation_supported){
      s.selected=model.id;
      if(s.view===origin&&origin==='workspace'&&s.provider.type==='local')s.view='chat';
    } else {
      if(s.view===origin) s.view='models';
      const issue=generationIssue(model);
      if(issue) toast(sanitize(issue),'error');
    }
    log('Registered model '+model?.id,'engine');
  }
  catch(error){toast(sanitize(error.message),"error");}
  finally{s.actionBusy=false;await refresh();}
}
async function setCompute(modelId,compute){
  if(s.actionBusy||s.busy)return;s.actionBusy=true;render();
  try{await backend.setCompute(modelId,compute);log(`model ${modelId}: ${compute.toUpperCase()}`,"engine");toast(`${compute.toUpperCase()} active`,"success");}
  catch(error){toast(error.message,"error");}
  finally{s.actionBusy=false;await refresh();}
}

function download(data){const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(data,(_key,value)=>typeof value==="string"?sanitize(value):value,2)],{type:"application/json"}));a.download=sanitize(data.title||"fyodor-chat").replace(/\W+/g,"-").toLowerCase()+".json";a.click();URL.revokeObjectURL(a.href)}

async function externalCompletion(messages,withTools=false,onUpdate,params=s.params){
  const stream=!!onUpdate&&!withTools&&s.provider.stream;
  const body=endpointRequest(s.provider,params,messages,{stream,tools:withTools?agentTools:null});
  return backend.openaiChat(s.provider,body,{onUpdate:stream?onUpdate:undefined,signal:ui.request?.controller?.signal});
}
const agentTools=[
  {type:"function",function:{name:"runtime_status",description:"Read the current Fyodor runtime status",parameters:{type:"object",properties:{}}}},
  {type:"function",function:{name:"list_loaded_models",description:"List models loaded into the local C runtime",parameters:{type:"object",properties:{}}}},
  {type:"function",function:{name:"local_time",description:"Read the user's current local date and time",parameters:{type:"object",properties:{}}}},
];
async function runTool(name){if(name==="runtime_status")return JSON.stringify(s.health||{online:false});if(name==="list_loaded_models")return JSON.stringify(s.models.map(m=>({id:mid(m),name:mname(m),architecture:m.architecture})));if(name==="local_time")return new Date().toString();return JSON.stringify({error:"Unknown tool"})}
async function agentCompletion(messages){
  const work=[...messages];
  for(let turn=0;turn<s.agent.maxTurns;turn++){
    const result=await externalCompletion(work,true),choice=result.choices?.[0]?.message;if(!choice)throw new Error("Endpoint returned no assistant message");
    work.push(choice);if(!choice.tool_calls?.length)return{text:choice.content||"",tokens:result.usage?.completion_tokens||0};
    for(const call of choice.tool_calls){const output=await runTool(call.function?.name);log(`${call.function?.name} → ${output}`,"agent");work.push({role:"tool",tool_call_id:call.id,content:output})}
  }
  throw new Error("Agent reached its turn limit");
}
async function localCompletion(prompt,onUpdate,params=s.params){
  if(!s.models.find(m=>mid(m)===s.selected)?.generation_supported)throw new Error("Select a local text model first");
  const payload={model_id:s.selected,prompt,...localGenerationOptions(s,params)};
  if(!s.nativeStreaming){
    if(s.params.localStop.trim())throw Error('This engine cannot apply your saved stop sequences. Clear them in Playground or connect an updated backend.');
    return backend.generate(payload,{signal:ui.request?.controller?.signal});
  }
  const stop=s.params.localStop.split(',').map(x=>x.trim()).filter(Boolean);
  if(stop.length>4)throw Error('Use up to four comma-separated stop sequences.');
  if(stop.length)payload.stop=stop;
  payload.stream=true;
  if(ui.request.generationId)payload.generation_id=ui.request.generationId;
  return backend.generate(payload,{onUpdate,signal:ui.request.controller.signal});
}
async function complete(messages,raw=false,onUpdate){
  if(s.agent.enabled&&s.provider.type==="openai")return agentCompletion(messages);
  if(s.provider.type!=="local"){const result=await externalCompletion(messages,false,onUpdate);if(typeof result.text==='string')return result;const choice=result.choices?.[0]?.message;if(!choice)throw new Error("Endpoint returned no assistant message");return{text:choice.content||"",tokens:result.usage?.completion_tokens||0};}
  return localCompletion(raw?messages.at(-1).content:formatConversation(messages,s.models.find(m=>mid(m)===s.selected)?.architecture),onUpdate);
}

function stopGeneration(){
  const request=ui.request;
  if(!request?.controller||request.controller.signal.aborted)return;
  if(request.generationId)backend.cancelGeneration(request.generationId).catch(()=>log('Cancellation could not be confirmed by the engine.','engine'));
  request.controller.abort();
}
async function generate(prompt,source="chat"){
  if(s.busy||s.actionBusy)return;
  if(s.provider.type==='local'&&getBenchmarkJob().running){toast('Wait for the local benchmark or cancel it in Benchmarks.');return;}
  s.busy=true;s.lastPrompt=prompt;ui.error='';
  const target=source==='chat'?chat():null,started=performance.now();
  const local=s.provider.type==='local', streaming=local?s.nativeStreaming:s.provider.type===LLAMA||s.provider.stream&&!s.agent.enabled;
  const request={chatId:target?.id,partial:'',frame:0,modelId:local?s.selected:null,
    controller:streaming?new AbortController():null,generationId:local&&streaming&&s.nativeCancel?id():null};
  ui.errorChat=target?.id;
  if(!target)s.labAnswer=null;
  ui.request=request;
  document.querySelector('#generation-status').textContent='Generating response.';
  if(target){target.draft='';target.messages.push({role:'user',text:prompt});if(target.title==='New chat')target.title=prompt.slice(0,42)}
  render();
  const update=text=>{
    request.partial=text;
    if(request.frame)return;
    // Streaming updates touch only one text node and preserve manual scrolling.
    // Navigation and theme changes do not restart or redirect the request.
    request.frame=requestAnimationFrame(()=>{
      request.frame=0;
      if(ui.request!==request)return;
      const n=target&&s.view==='chat'&&chat().id===target.id?document.querySelector('#typing'):!target&&s.view==='playground'?document.querySelector('#lab-output .thinking'):null;
      if(!n)return;
      const list=n.closest('.message-list'),follow=list&&list.scrollHeight-list.scrollTop-list.clientHeight<80;
      // The same node receives only new committed text. A remount after
      // navigation starts with a fresh node and the complete partial answer.
      if(n.firstChild===request.node&&request.node)request.node.appendData(request.partial.slice(request.painted));
      else{n.textContent=request.partial;request.node=n.firstChild;}
      request.painted=request.partial.length;
      if(follow)list.scrollTop=list.scrollHeight;
    });
  };
  try{
    const messages=target?[{role:'system',content:s.params.system||'You are Fyodor.'},...target.messages.map(m=>({role:m.role==='tool'?'user':m.role,content:m.text}))]:[{role:'system',content:s.params.system||'You are Fyodor.'},{role:'user',content:prompt}];
    const result=await complete(messages,!target,update);
    request.controller?.signal.throwIfAborted();
    const answer={role:'assistant',text:result.text||'',tokens:result.generated_tokens||result.tokens||0,seconds:(performance.now()-started)/1000,seed:Number.isSafeInteger(result.seed)?result.seed:undefined};
    if(local)recordDecode(request.modelId,result);
    if(local&&Number.isSafeInteger(result.prompt_tokens)){
      if(result.stop_reason==='context'){
        ui.error='The model reached its context limit. Continue in a shorter conversation.';
        toast(ui.error);
      }
    }
    if(target)target.messages.push(answer);else s.labAnswer=answer;
    document.querySelector('#generation-status').textContent='Response ready'+(answer.tokens?' · '+answer.tokens+' tokens':'')+'.';
    log(`Completion finished in ${answer.seconds.toFixed(2)}s`);
  }catch(error){
    const stopped=request.controller?.signal.aborted||error.name==='AbortError';
    ui.error=stopped?'Generation stopped.':sanitize(error.message);
    document.querySelector('#generation-status').textContent='';
    log(ui.error);toast(ui.error,stopped?'':'error');
    if(request.partial){const answer={role:'assistant',text:request.partial,seconds:(performance.now()-started)/1000,tokens:0,stopped};if(target)target.messages.push(answer);else s.labAnswer=answer;}
    else if(target){target.messages.pop();target.draft=prompt;}
  }finally{
    cancelAnimationFrame(request.frame);ui.request=null;s.busy=false;
    // A background completion must not remount an unrelated editor or trainer.
    syncHeader();
    if(s.view==='benchmark')render();
    else if(s.view==='chat'){
      if(!target||target.id!==chat().id){
        // Keep the cursor and unsent draft intact in another conversation.
        viewRoot.querySelectorAll('.send,[data-edit],[data-regen],#clear-active,[data-engine]').forEach(n=>n.disabled=false);
      }else{
        const wasGenerating=document.activeElement===document.body||document.activeElement.id==='stop-generation';
        chatView();
        if(wasGenerating&&!document.querySelector('dialog[open]'))document.querySelector('#prompt').focus({preventScroll:true});
      }
    }
    else if(s.view==='playground')playground();
    else if(['models','workspace'].includes(s.view))viewRoot.innerHTML=workspaceMarkup(s,s.view==='models');
    if(s.view==='chat'||s.view==='playground')paintRanges();
    save();
  }
}

function updateTrainingDevices(){
  const note=document.querySelector('#training-backend-note');
  if(!note)return;
  const desktop=!!(import.meta.env.DEV && window.fyodorTestHost), pending=ui.trainingDevicesPending;
  const busy=s.trainStatus.running || ui.launchingTraining;
  const cuda=ui.trainingDevices?.cuda===true && !pending;
  const qloraReady=!pending && supportsQLoRA(ui.trainingDevices);
  note.textContent=!desktop?'Run fyodor train in a terminal to start training.':
    pending?'Checking available devices…':ui.trainingDevicesError ||
    (cuda?'CPU and CUDA available.':'CPU available. CUDA requires a compatible GPU and trainer build.');
  document.querySelector('#refresh-training').disabled=!desktop || pending || busy;
  const option=document.querySelector('#train-compute option[value="cuda"]');
  option.disabled=!cuda;
  option.textContent=cuda?'CUDA':pending?'CUDA (checking…)':'CUDA (unavailable)';
  const packed=document.querySelector('#train-qlora option[value="packed"]');
  if(packed)packed.disabled=!qloraReady;
  document.querySelector('#training-device-note').textContent=packed && cuda && !qloraReady ?
    'QLoRA requires an SM 80 or newer CUDA GPU and cuBLAS. Full precision is available.' :
    s.training.compute==='cuda' ?
    (cuda?'The run stays on CUDA.':'Check CUDA availability or select CPU to continue without QLoRA.') :
    'Set CPU threads to 0 to use the available host cores.';
  document.querySelector('#start-training').disabled=!desktop || pending || busy ||
    ui.trainingDevices?.[s.training.compute]!==true || (s.training.qlora && !qloraReady);
}
async function refreshTrainingDevices(){
  if(ui.trainingDevicesPending || !(import.meta.env.DEV && window.fyodorTestHost))return;
  ui.trainingDevicesPending=true;ui.trainingDevicesChecked=true;updateTrainingDevices();
  try {
    ui.trainingDevices=await invokeDesktop('training_capabilities');
    ui.trainingDevicesError='';
  } catch(error){
    ui.trainingDevices=null;
    ui.trainingDevicesError=sanitize(error?.message||error||'Cannot check the native trainer. Check devices again.');
    log(ui.trainingDevicesError,'trainer');
  } finally {
    ui.trainingDevicesPending=false;updateTrainingDevices();
  }
}
async function refreshTraining(){
  if(!(import.meta.env.DEV && window.fyodorTestHost))return;
  try {
    s.trainStatus=await invokeDesktop('training_status');
    jobs.update();
    if(s.view!=='training')return;
    const t=s.trainStatus, banner=document.querySelector('.train-state');
    if(banner){
      banner.textContent=t.running?(t.stopping?'SAVING / STOPPING':'RUNNING'):t.exitCode==null?'IDLE':'EXIT '+t.exitCode;
      banner.classList.toggle('running',t.running);
    }
    const stop=document.querySelector('#stop-training');
    if(stop)stop.disabled=!t.running||t.stopping;
    updateTrainingDevices();
    await refreshLogs();
    updateTrainingLive();
  } catch(error){log(error.message,'trainer')}
}
async function refreshLogs(){if((import.meta.env.DEV && window.fyodorTestHost))try{s.logs=(await invokeDesktop("runtime_logs")).slice(-2000).map(sanitize)}catch(error){log(error.message,"ui")}if(s.view==="logs")updateLogOutput()}
function updateTrainingLive(){
  const n=document.querySelector('#training-live');if(!n)return;
  const lines=currentTrainingLines(s.logs),points=[];
  for(const line of lines){const metric=parseTrainingMetric(line);if(metric)points.push({...metric,...parseTrainingDeviceMetric(line)})}
  const latest=points.at(-1),evaluation=lines.map(parseEvaluationMetric).filter(Boolean).at(-1);let chart='';
  if(points.length>1){const lo=Math.min(...points.map(p=>p.loss)),hi=Math.max(...points.map(p=>p.loss));const coords=points.map((p,i)=>`${(i/(points.length-1)*580+10).toFixed(2)},${(110-(p.loss-lo)/(hi-lo||1)*100).toFixed(2)}`).join(' ');chart=`<svg class="loss-chart" viewBox="0 0 600 120" role="img" aria-label="Training loss over recent logged steps"><polyline points="${coords}" fill="none" stroke="currentColor" stroke-width="2"/></svg>`}
  const throughput=latest?.tokensPerSecond==null?'':` · ${latest.tokensPerSecond.toFixed(1)} tokens/s`;
  const threads=latest?.cpuThreads==null?'':` · ${latest.cpuThreads} CPU threads`;
  const memory=latest?.graphBytes==null?'':` · graph ${(latest.graphBytes/1048576).toFixed(1)} MiB`;
  const device=latest?.compute?` · ${latest.compute.toUpperCase()}`:'';
  const resident=latest?.devicePeakBytes==null?'':` · GPU training peak ${(latest.devicePeakBytes/1048576).toFixed(1)} MiB`;
  const norm=latest?.gradientNorm==null?'':` · gradient norm ${latest.gradientNorm.toPrecision(4)}`;
  n.innerHTML=`<h2>${latest?`Step ${latest.step} · loss ${latest.loss.toFixed(6)}${throughput}${device}${memory}${resident}${norm}${threads}`:'Run telemetry'}</h2>${chart}${evaluation?`<p>Validation loss ${evaluation.loss.toFixed(6)} · step ${evaluation.step}${evaluation.records==null?'':` · ${evaluation.records} records`}</p>`:''}<pre>${esc(lines.join('\n')||'Trainer output appears here during a desktop run.')}</pre>`;
}
function collectTraining(){document.querySelectorAll("[data-train]").forEach(n=>{s.training[n.dataset.train]=n.type==="number"?+n.value:n.value});save()}

document.addEventListener("click",async event=>{
  const clearAppearance=event.target.closest('[data-appearance-clear]');
  if(clearAppearance){window.fyodorAppearance.set({[clearAppearance.dataset.appearanceClear]:''});syncAppearanceColors(window.fyodorAppearance.get());return;}
  if(event.target.closest('#appearance-reset')){
    window.fyodorAppearance.reset();const a=window.fyodorAppearance.get();
    document.querySelectorAll('[data-appearance]').forEach(n=>{if(n.type==='checkbox')n.checked=a[n.dataset.appearance];else n.value=a[n.dataset.appearance]||'#215ea8';});
    document.querySelectorAll('[data-theme-choice]').forEach(n=>n.setAttribute('aria-pressed',n.dataset.themeChoice===a.theme));
    document.querySelector('#compact-density').checked=a.compact;syncAppearanceColors(a);return;
  }
  if(event.target.closest('#stop-generation')){stopGeneration();return;}
  if(event.target.closest('#collapse-sidebar')){const a=window.fyodorAppearance.get();window.fyodorAppearance.set({collapsed:!a.collapsed});return;}
  const theme=event.target.closest('[data-theme-choice]');if(theme){window.fyodorAppearance.set({theme:theme.dataset.themeChoice});document.querySelectorAll('[data-theme-choice]').forEach(n=>n.setAttribute('aria-pressed',n===theme));syncAppearanceColors(window.fyodorAppearance.get());return;}
  if(event.target.closest('#pause-logs')){ui.logPaused=!ui.logPaused;const n=event.target.closest('#pause-logs');n.textContent=ui.logPaused?'Resume scrolling':'Pause scrolling';n.setAttribute('aria-pressed',ui.logPaused);updateLogOutput();return;}
  if(event.target.closest('#older-messages')){ui.messageLimit+=80;const list=document.querySelector('.message-list'),height=list.scrollHeight;chatView();requestAnimationFrame(()=>{const n=document.querySelector('.message-list');if(n)n.scrollTop=n.scrollHeight-height});return;}
  const code=event.target.closest('[data-copy-code]');if(code){await navigator.clipboard.writeText(code.closest('.code-block').querySelector('code').textContent);toast('Code copied');return;}
  const edit=event.target.closest('[data-edit]');if(edit&&!s.busy&&!s.actionBusy){branchChat(+edit.dataset.edit);render();document.querySelector('#prompt').focus();return;}
  if(event.target.closest("[data-refresh]")){await refresh();return;}
  const inspect=event.target.closest('[data-inspect]');if(inspect){try{await modelInspector.open(Number(inspect.dataset.inspect),inspect)}catch(error){toast(error.message,'error')}return;}
  const compute=event.target.closest("[data-compute]");if(compute&&!compute.disabled){await setCompute(+compute.dataset.id,compute.dataset.compute);return;}
  const url=event.target.closest("[data-copy-url]");if(url){await navigator.clipboard.writeText(s.baseUrl+url.dataset.copyUrl);toast("URL copied");return;}
  if(event.target.closest("[data-copy-token]")){const c=await getBackendConnection();if(c.token){await navigator.clipboard.writeText(c.token);toast("Local token copied");}return;}
  // The body also has data-view for CSS. Match navigation buttons only, or
  // every click would find the body, rerender, and discard its actual action.
  const view=event.target.closest("button[data-view]")?.dataset.view;if(view){s.view=view;document.body.classList.remove("menu-open");render();if(view==="logs")refreshLogs();return}
  const selectedChat=event.target.closest("[data-chat]")?.dataset.chat;if(selectedChat){s.active=selectedChat;navigate('chat');return}
  if(event.target.closest("#new-chat,[data-new-chat]")){newChat();navigate("chat");return;}
  if(event.target.closest('[data-embed-run]')){void runEncoder(viewRoot,backend);return;}
  if(event.target.closest('[data-load-draft]')){void changeAuxiliary('draft');return;}
  if(event.target.closest('[data-encoder-load]')){void changeAuxiliary('encoder');return;}
  if(event.target.closest('[data-encoder-unload]')){void changeAuxiliary('unload');return;}
  if(event.target.closest(".load-model")){void load();return;}
  const recent=event.target.closest('[data-recent]');
  if(recent){void load(s.recents[Number(recent.dataset.recent)]);return;}
  if(event.target.closest('[data-forget]')){s.recents=[];render();return;}
  if(event.target.closest('[data-memory]')){inspectMemory();return;}
  const sessions=event.target.closest('#toggle-sessions');
  if(sessions){
    s.hideHistory=!s.hideHistory;document.body.classList.toggle('hide-history',s.hideHistory);
    sessions.setAttribute('aria-expanded',String(!s.hideHistory));save();return;
  }
  const model=event.target.closest("[data-model]");if(model){s.selected=+model.dataset.model;reconcileDraft();render()}
  const unload=event.target.closest("[data-unload]");if(unload)try{await backend.unloadModel(+unload.dataset.unload);ui.usage?.delete(+unload.dataset.unload);await refresh()}catch(error){toast(error.message,"error")}
  if(event.target.closest("#clear-chats")&&!s.busy){s.chats=[];newChat(false);render()}
  if(event.target.closest("#clear-active")&&!s.busy){chat().messages=[];ui.error='';render()}
  if(event.target.closest("#download-active,#export-chat"))download(chat());
  if(event.target.closest("#import-chat"))document.querySelector("#import-file").click();
  const prompt=event.target.closest("[data-prompt]")?.dataset.prompt;if(prompt){chat().draft=prompt;save();document.querySelector("#prompt").value=prompt;document.querySelector("#prompt").focus()}
  const copy=event.target.closest("[data-copy]");if(copy){await navigator.clipboard.writeText(chat().messages[+copy.dataset.copy].text);toast("copied","success")}
  const regenerate=event.target.closest("[data-regen]");if(regenerate&&!s.busy&&!s.actionBusy){const i=+regenerate.dataset.regen;let index=i-1;while(index>=0&&chat().messages[index].role!=='user')index--;if(index>=0){generate(branchChat(index).draft)}}
  if(event.target.closest("#system-toggle"))document.querySelector("#system-prompt").toggleAttribute("hidden");
  if(event.target.closest("#agent-toggle")){if(s.provider.type!=="openai"){toast("Agent tools require an OpenAI-compatible endpoint.");return}s.agent.enabled=!s.agent.enabled;render()}
  if(event.target.closest("#reset-params")){s.params={...defaults};render()}
  const preset=event.target.closest("[data-preset]")?.dataset.preset;if(preset){Object.assign(s.params,{precise:{temperature:.2,top_p:.8,top_k:20},balanced:{temperature:.8,top_p:.95,top_k:40},creative:{temperature:1.25,top_p:1,top_k:80}}[preset]);render()}
  if(event.target.closest("#run-lab")){const p=document.querySelector("#lab-prompt").value.trim();if(p)generate(p,"lab")}
  if(event.target.closest("[data-copy-lab]"))navigator.clipboard.writeText(s.labAnswer?.text||"");
  if(event.target.closest(".mobile-menu")){document.body.classList.toggle("menu-open");syncNavigation();if(document.body.classList.contains('menu-open'))document.querySelector('.rail nav button').focus();}if(event.target.closest(".scrim")){document.body.classList.remove("menu-open");syncNavigation();document.querySelector('.mobile-menu').focus();}
  if(event.target.closest("#open-settings,[data-provider-settings]"))openSettings();
  const pick=event.target.closest("[data-pick]")?.dataset.pick;
  if(pick){
    let path;
    if(pick==="data"||pick==="evalData")path=await chooseDataset();
    else if(pick==="output")path=await chooseOutput();
    else if(pick==="metrics")path=await chooseMetrics();
    else if(pick==="checkpoint"||pick==="resume")path=await chooseCheckpoint(pick==="checkpoint");
    else path=await chooseModel();
    if(path){s.training[pick]=path;save();trainingView()}
  }
  if(event.target.closest("#stop-training"))try{await invokeDesktop("stop_training");await refreshTraining()}catch(error){toast(error.message,"error")}
  if(event.target.closest("#refresh-logs"))refreshLogs();if(event.target.closest("#copy-logs")){await navigator.clipboard.writeText([...s.appLogs,...s.logs].join("\n"));toast("logs copied","success")}
  if(event.target.closest("#clear-logs")){s.appLogs=[];if((import.meta.env.DEV && window.fyodorTestHost))await invokeDesktop("clear_runtime_logs");s.logs=[];logsView()}
});
document.addEventListener("input",event=>{
  if(event.target.id==="prompt"){chat().draft=event.target.value;save()}
  if(event.target.id==="chat-search"){s.query=event.target.value;history()}
  if(event.target.id==="lab-prompt"){s.lastPrompt=event.target.value;document.querySelector("#lab-count").textContent=event.target.value.length+" chars";}
  if(event.target.matches("[data-param]")){s.params[event.target.dataset.param]=event.target.type==="range"?+event.target.value:event.target.value;const out=document.querySelector("#"+event.target.dataset.param+"-out");if(out)out.value=event.target.value;paintRanges();save()}
  if(event.target.matches("[data-train]")){
    if(event.target.id==='train-mode' && s.training.mode!==event.target.value)
      document.querySelector('#train-resume').value='';
    collectTraining();
    if(s.training.qlora && (s.training.mode==='pretrain' || s.training.compute!=='cuda')){
      setQLoRA(s.training,false); save();
    }
    if(["train-mode","train-compute"].includes(event.target.id))trainingView()
  }
  if(event.target.id==="log-filter"){s.logFilter=event.target.value;logsView()}
});
document.addEventListener("change",event=>{
  if(event.target.matches('[data-appearance]')){
    const n=event.target,value=n.type==='checkbox'?n.checked:n.type==='number'?Number(n.value):n.value;
    window.fyodorAppearance.set({[n.dataset.appearance]:value});
    if(n.type==='color')syncAppearanceColors(window.fyodorAppearance.get());
    if(n.type==='number')n.value=window.fyodorAppearance.get()[n.dataset.appearance];
    return;
  }
  if(event.target.id==='compact-density')window.fyodorAppearance.set({compact:event.target.checked});
  if(event.target.id==='benchmark-file'&&event.target.files[0]){const file=event.target.files[0];if(file.size>1024*1024){toast('Benchmark files are limited to 1 MiB.','error');return}file.text().then(text=>{ui.benchmarks.unshift(parseBenchmark(text));ui.benchmarks=ui.benchmarks.slice(0,12);if(s.view==='benchmark')render()}).catch(error=>toast(error.message,'error'));}
  if(event.target.matches('[data-taffy-split]')){void saveSplitPreference(event.target);return;}
  if(event.target.matches('[data-engine]')){
    const engine=event.target.value;
    if(s.busy||s.actionBusy||getBenchmarkJob().running){event.target.value=s.engine;toast('Wait for the current job to finish.');return;}
    if(engine==='nya'||(engine==='taffy'&&s.taffy.available))s.engine=engine;
    render();
    const controls=document.querySelector('.generation-controls');
    if(controls)controls.open=true;
    document.querySelector('[data-engine]')?.focus();
    return;
  }
  if(event.target.id==="global-model"&&s.provider.type==="local"){s.selected=+event.target.value||null;reconcileDraft();render()}
  if(event.target.id==="global-model"&&s.provider.type===LLAMA&&!s.busy){
    const id=event.target.value;
    if(selectedModels(s.provider).includes(id)){s.provider.model=id;render()}
  }
  if(event.target.id==="chat-title"){chat().title=event.target.value.trim()||"New chat";event.target.value=chat().title;history();save()}
  if(event.target.id==="system-prompt"){s.params.system=event.target.value;save()}
  if(event.target.id==="import-file"&&event.target.files[0]){if(event.target.files[0].size>4*1024*1024){toast("Chat imports are limited to 4 MiB.","error");return;}const reader=new FileReader();reader.onload=()=>{try{const c=normalizeChat(JSON.parse(reader.result),id());s.chats.unshift(c);s.active=c.id;s.view="chat";render()}catch{toast("invalid chat file","error")}};reader.readAsText(event.target.files[0])}
});
document.addEventListener("keydown",event=>{if(event.defaultPrevented||document.querySelector('dialog[open]'))return;if(event.key==='Escape'){document.body.classList.remove('menu-open');syncNavigation();if(narrowNavigation.matches)document.querySelector('.mobile-menu').focus();}if(event.key==='Tab'&&narrowNavigation.matches&&document.body.classList.contains('menu-open')){const nodes=[...document.querySelectorAll('.rail button,.history-panel button,.history-panel input')].filter(n=>!n.disabled&&n.offsetParent!==null),first=nodes[0],last=nodes.at(-1);if(event.shiftKey&&document.activeElement===first){event.preventDefault();last.focus()}else if(!event.shiftKey&&document.activeElement===last){event.preventDefault();first.focus()}}if((event.ctrlKey||event.metaKey)&&event.key==='\\'){event.preventDefault();document.querySelector('#collapse-sidebar').click()}if(event.target.id==="prompt"&&event.key==="Enter"&&!event.shiftKey&&!event.isComposing){event.preventDefault();event.target.form.requestSubmit()}});
document.addEventListener("submit",async event=>{
  if(event.target.matches(".composer")){event.preventDefault();const p=event.target.prompt.value.trim();if(p&&!s.busy)generate(p);return}
  if(event.target.id==="training-form"){
    event.preventDefault();
    if(document.querySelector('#start-training').disabled)return;
    collectTraining();ui.launchingTraining=true;updateTrainingDevices();
    try {
      const args=trainingArgs(s.training,ui.trainingDevices);
      await invokeDesktop('start_training',{args});
      log('Native Fyodor training started','trainer');toast('Training started','success');
      await refreshTraining();
    } catch(error){
      const message=sanitize(error.message||error);
      toast(message,'error');log(message,'trainer');
    } finally {ui.launchingTraining=false;updateTrainingDevices();}
  }
});

render();loadSplitPreference();refresh();refreshTraining();setInterval(()=>{if(s.view==="training"||s.trainStatus.running||document.querySelector("#jobs").open)refreshTraining();if(s.view==="logs")refreshLogs()},1500);
