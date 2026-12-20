import './tavern.css';
import {escapeHtml as esc} from './message.js';
import {writingDownloadName} from './writing-files.js';
import {readBook, cardJSON, decodeCard, encodeCardPNG, message, selectedText, expand,
  readChat, exportChat, buildPrompt, activeLore, presets} from './tavern-data.js';
import {key, id, themes, library, restore, newCharacter, newChat, makeBranch, portrait, cardCanvas} from './tavern-library.js';

const paths = {
  cards:'M9 4h11v15H9zM5 7H3v14h11M12 15c0-4 5-4 5 0M14.5 8a1.5 1.5 0 1 0 0 3a1.5 1.5 0 1 0 0-3',
  persona:'M4 21v-2a8 6 0 0 1 16 0v2M12 3a4 4 0 1 0 0 8a4 4 0 1 0 0-8',
  lore:'M12 6q-4-4-10-2v14q6-2 10 2 4-4 10-2V4q-6-2-10 2v14',
  note:'m3 17 13-13q2-2 4 0t0 4L7 21H3zM14 6l4 4M12 21h9',
  history:'M3 4v6h6M3 10a9 9 0 1 1 2 8M12 7v6l4 2',
  tune:'M3 6h9m4 0h5M3 12h3m4 0h11M3 18h11m4 0h3M14 4v4M8 10v4M16 16v4',
  scene:'M3 4h18v16H3zM3 16l5-5 5 6 3-4 5 4M15 8h1',
  add:'M5 12h14M12 5v14',close:'M5 5l14 14M5 19 19 5',left:'m15 5-7 7 7 7',right:'m9 5 7 7-7 7',
  send:'M3 3l18 9-18 9 4-9-4-9Zm4 9h14',stop:'M5 5h14v14H5z',branch:'M6 3v12m0 1c1-7 12-1 12-9M6 16a2 2 0 1 0 0 4a2 2 0 1 0 0-4M18 3a2 2 0 1 0 0 4a2 2 0 1 0 0-4',
  remove:'M4 6h16M9 3h6M6 6l1 15h10l1-15M10 10v7m4-7v7',copy:'M9 9h12v12H9zM15 6V3H3v12h3',
  reset:'M19 3v6h-6m6 0A8 8 0 1 0 20 16',
};
const icon = name=>`<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[name]}"/></svg>`;
const tabs = {cards:'Characters', persona:'Personas', lore:'World info', note:'Author’s note', history:'Chats', tune:'Generation', scene:'Backdrop'};
const ids = (items,key) => items.find(item=>item.id===key);
const action = (op,label,mark='',value='',onlyIcon=false,cls='') =>
  `<button type="button" data-tv="${op}" data-value="${esc(value)}" aria-label="${esc(label)}" title="${esc(label)}" class="${cls}">${mark?icon(mark):''}${onlyIcon?'':`<span>${esc(label)}</span>`}</button>`;
const tiny = (op,label,mark,value='')=>action(op,label,mark,value,true,'tv-quiet');
const field = (path,label,value,rows=0,placeholder='') => `<label>${esc(label)}${rows?
  `<textarea data-field="${path}" rows="${rows}" placeholder="${esc(placeholder)}">${esc(value)}</textarea>`:
  `<input data-field="${path}" maxlength="${path.endsWith('.name')?120:1024}" placeholder="${esc(placeholder)}" value="${esc(value)}">`}</label>`;
const number = (path,label,value,min,max,step=1)=>`<label>${label}<input type="number" data-field="${path}" value="${value}" min="${min}" max="${max}" step="${step}"></label>`;
const toggle = (path,label,on)=>`<label class="tv-check"><input type="checkbox" data-field="${path}" ${on?'checked':''}>${label}</label>`;
const initials = name=>[...name.trim().split(/\s+/)].slice(0,2).map(w=>Array.from(w)[0]).join('').toUpperCase();
function avatar(actor) {
  const tone = (actor.name.codePointAt(0)||0)%5;
  return `<span class="tv-avatar tv-tone-${tone}" aria-hidden="true">${actor.portrait?`<img alt="" src="${esc(actor.portrait)}">`:esc(initials(actor.name))}</span>`;
}
function prose(text) {
  // Keep roleplay formatting deliberately small. Markup and URLs stay inert.
  return esc(text).replace(/\*\*([^*\n]+)\*\*|\*([^*\n]+)\*|“([^”\n]+)”|&quot;([^&\n]+)&quot;/g,
    (full,bold,italics)=>bold?`<strong>${bold}</strong>`:italics?`<em>${italics}</em>`:`<q>${full}</q>`);
}
function download(name,content,type='application/json') {
  const url=URL.createObjectURL(new Blob([content],{type}));
  const a=document.createElement('a');
  a.href=url;
  a.download=writingDownloadName(name,'txt').slice(0,-4)+
    (type==='image/png'?'.png':type==='application/json'?'.json':'.jsonl');
  a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}

let data, host, hooks, pending, edit, confirmAction, error='', storageError='', timer, allowSave=true;
let tab = typeof window!=='undefined' && window.innerWidth>=1080 ? 'cards' : '';
let search='', shown=80;
const current = ()=> {
  const chat=ids(data.chats,data.active);
  const card=ids(data.cards,chat.speaker);
  return {chat,card,persona:ids(data.personas,chat.persona),book:card.character_book,
    others:chat.cast.filter(k=>k!==chat.speaker).map(k=>ids(data.cards,k)),sampling:data.sampling};
};
function load() {
  try {
    const raw=localStorage.getItem(key);
    data=raw?restore(JSON.parse(raw)):library();
  } catch {
    allowSave=false;
    storageError='Saved Tavern data could not be opened. This temporary session will not overwrite it.';
    data=library();
  }
}
function save() {
  clearTimeout(timer);
  if (!allowSave) return;
  try { localStorage.setItem(key,JSON.stringify(data)); storageError=''; }
  catch { storageError='Storage is full. Export your chats and characters before leaving.'; }
  if (host?.isConnected) host.querySelector('[data-storage]').textContent=storageError;
}
function switchChat(chat) {
  data.active=chat.id;
  shown=80;
  edit=null;
  search='';
  if (host.clientWidth<800) tab='';
}
function addChat(chat) {
  data.chats.unshift(chat);
  switchChat(chat);
}
function pickCard(actor) {
  const found=data.chats.find(c=>c.cast.length===1 && c.speaker===actor.id);
  if (found) switchChat(found);
  else addChat(newChat(actor,current().persona));
}

function characters({card,chat}) {
  return `<div class="tv-row">${action('create','New','add')}${action('upload','Import card','','card')}</div>
    <input type="search" aria-label="Find a character" data-find placeholder="Search names or tags" value="${esc(search)}">
    <div class="tv-items">${data.cards.map(actor=>`<div data-actor="${actor.id}" class="tv-choice ${actor===card?'tv-selected':''}">
      <button data-tv="choose" data-value="${actor.id}">${avatar(actor)}<span>${esc(actor.name)}<small>${esc(actor.tags.join(' · ')||'Character')}</small></span></button>
      ${actor===card?tiny('editor','Edit card','note'):tiny('cast',chat.cast.includes(actor.id)?'Remove from group':'Add to group',chat.cast.includes(actor.id)?'close':'add',actor.id)}
    </div>`).join('')}</div>
    <p class="tv-help">Open a card to chat. Use + beside a character to add them to this scene.</p>
    <div class="tv-caption">Current character</div>
    <strong>${esc(card.name)}</strong><p>${esc(card.description)}</p>
    ${card.scenario?`<div class="tv-caption">Scenario</div><p>${esc(card.scenario)}</p>`:''}
    <div class="tv-row">${action('editor','Edit card','note')}${action('new','New chat','add')}</div>
    <p class="tv-help">Import JSON or PNG cards. Review their instructions before sending messages.</p>`;
}
function characterEditor({card}) {
  return `<div class="tv-row">${avatar(card)}${action('upload','Portrait','','portrait')}${action('panel','All cards','left','cards')}</div>
    <div class="tv-row">${action('start','Start new chat','add','',false,'tv-selected')}<small>Edits save locally</small></div>
    ${field('card.name','Name',card.name)}
    ${field('card.description','Description',card.description,4)}
    ${field('card.personality','Personality',card.personality,3)}
    ${field('card.scenario','Scenario',card.scenario,3)}
    ${field('card.first_mes','Opening message',card.first_mes,4)}
    <p class="tv-help">Openings apply to new chats. Use {{char}} and {{user}} for the names.</p>
    ${card.alternate_greetings.map((g,i)=>`<div>${field('greeting.'+i,'Alternate opening '+(i+1),g,3)}${action('drop-greeting','Remove opening','remove',i)}</div>`).join('')}
    ${action('greeting','Add opening','add')}
    ${field('card.mes_example','Example dialogue',card.mes_example,4)}
    ${field('card.system_prompt','System prompt',card.system_prompt,3,'{{original}}')}
    ${field('card.post_history_instructions','Post-history instructions',card.post_history_instructions,3)}
    ${field('card.tags','Tags, comma separated',card.tags.join(', '))}
    ${field('card.creator_notes','Creator notes',card.creator_notes,2)}
    <div class="tv-row">${action('export-card','Save JSON')}${action('png','Save PNG')}${action('duplicate','Duplicate','copy')}</div>
    ${action('delete-card','Delete character','remove')}`;
}
function personas({persona}) {
  return `<p class="tv-help">Choose who you play in this chat. Edits to a persona apply everywhere you use it.</p>
  <div class="tv-items">${data.personas.map(p=>`<button class="tv-person ${p===persona?'tv-selected':''}" data-tv="persona" data-value="${p.id}">${avatar(p)}${esc(p.name)}</button>`).join('')}</div>
  <div class="tv-row">${action('add-persona','New persona','add')}${action('upload','Portrait','','persona')}</div>
  ${field('persona.name','Name',persona.name)}
  ${field('persona.description','Description',persona.description,6,'How should the characters know you?')}
  ${action('delete-persona','Delete persona','remove')}`;
}
function world({card,book,chat}) {
  const active=activeLore(book,chat.messages);
  return `<p class="tv-help">${esc(card.name)}’s lorebook. Matching entries join the next prompt. ${active.length} active now.</p>
    <div class="tv-row">${action('add-lore','Entry','add')}${action('upload','Import','','lore')}${action('export-lore','Export')}</div>
    <div class="tv-grid">${number('book.scan_depth','Recent messages',book.scan_depth,1,100)}${number('book.token_budget','Token budget ≈',Number.isFinite(book.token_budget)?book.token_budget:1024,1,8192)}</div>
    ${toggle('book.recursive_scanning','Scan matched entries too',book.recursive_scanning)}
    ${book.entries.map((e,i)=>`<details class="tv-entry" ${active.includes(e)?'open':''}>
      <summary>${esc(e.comment || e.keys.join(', ') || 'New entry')}${active.includes(e)?' · Active':''}</summary>
      ${field('entry.'+i+'.comment','Title',e.comment)}
      ${field('entry.'+i+'.keys','Keys, comma separated',e.keys.join(', '))}
      ${field('entry.'+i+'.content','Content',e.content,4)}
      ${toggle('entry.'+i+'.enabled','Enabled',e.enabled)}${toggle('entry.'+i+'.constant','Always include',e.constant)}
      ${toggle('entry.'+i+'.case_sensitive','Match case',e.case_sensitive)}
      ${toggle('entry.'+i+'.selective','Also require a secondary key',e.selective)}
      ${field('entry.'+i+'.secondary_keys','Secondary keys',e.secondary_keys.join(', '))}
      ${action('drop-lore','Remove entry','remove',i)}
    </details>`).join('')}`;
}
function notes({chat}) {
  return `${field('chat.note','Author’s note',chat.note,6,'Mood, continuity, or a detail to remember')}
    ${number('chat.depth','Messages after the note',chat.depth,0,100)}
    ${number('chat.interval','Insert every N user turns',chat.interval,1,100)}
    <p class="tv-help">The note belongs to this chat. Depth zero places it after the latest message.</p>
    ${action('panel','Preview prompt','search','preview')}`;
}
function chats({chat}) {
  return `${field('chat.title','Conversation title',chat.title)}
    <div class="tv-row">${action('new','New chat','add')}${action('upload','Import JSONL','','chat')}${action('export-chat','Export JSONL')}</div>
    ${data.chats.map(c=>`<div class="tv-choice ${c===chat?'tv-selected':''}"><button data-tv="chat" data-value="${c.id}"><span>${esc(c.title)}<small>${esc(c.cast.map(k=>ids(data.cards,k).name).join(', '))} · ${c.messages.length} messages</small></span></button>${tiny('delete-chat','Delete chat','remove',c.id)}</div>`).join('')}`;
}
function settings({chat,sampling:s}) {
  return `<div class="tv-caption">Reply style</div>
    <div class="tv-row">${Object.entries({...presets,...(data.custom?{Custom:data.custom}:{})}).map(([name,p])=>action('preset',name,'',name,false,Object.keys(p).every(k=>p[k]===s[k])?'tv-selected':'')).join('')}</div>
    <div class="tv-grid">${number('sampling.temperature','Temperature',s.temperature,0,5,.01)}${number('sampling.top_p','Top P',s.top_p,.001,1,.001)}
    ${number('sampling.top_k','Top K',s.top_k,0,1000000)}${number('sampling.max_tokens','Reply tokens',s.max_tokens,1,4096)}</div>
    ${action('save-preset','Save custom preset')}
    ${number('chat.history','History limit in messages',chat.history,1,200)}
    ${action('panel','Preview prompt','search','preview')}`;
}
function scene() {
  return `<div class="tv-grid">${themes.map(t=>action('theme',t,'scene',t,false,!data.background && t===data.theme?'tv-selected':'')).join('')}</div>
    ${action('upload','Choose background image','','background')}
    ${number('data.size','Message text size',data.size,12,26)}`;
}
function preview(ctx) {
  const {messages}=buildPrompt(ctx);
  return `<p class="tv-help">Current conversation, excluding your unsent draft.</p>${messages.map(m=>`<div class="tv-caption">${m.role}</div><p>${esc(m.content)}</p>`).join('')}`;
}
const panels={cards:characters,editor:characterEditor,persona:personas,lore:world,note:notes,history:chats,tune:settings,scene,preview};

function turn(m,i,{chat,persona,card}) {
  const who=m.role==='user'?persona:m.role==='system'?{name:'Narrator'}:
    ids(data.cards,m.speaker)||data.cards.find(c=>c.name===m.name)||card;
  const last=i===chat.messages.length-1;
  const editing=edit?.index===i;
  const canSwipe=m.role==='assistant' && (m.choices.length>1 || last);
  return `<article class="tv-turn tv-${m.role}" data-turn="${i}">${avatar(who)}<div>
    <div class="tv-row"><strong>${esc(m.name||who.name)}</strong><small>${new Date(m.time).toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'})}</small>
      <div class="tv-turn-actions">${tiny('edit','Edit message','note',i)}${tiny('copy','Copy message','copy',i)}${tiny('branch','Branch here','branch',i)}${tiny('delete','Delete message','remove',i)}</div>
    </div>
    ${editing ? `<textarea aria-label="Edit message" data-tv-edit rows="4">${esc(edit.text)}</textarea><div class="tv-row">${action('apply-edit','Save edit')}${action('cancel-edit','Cancel')}</div>` :
      `<div class="tv-prose" dir="auto">${prose(selectedText(m))}</div>`}
    ${canSwipe && !editing?`<div class="tv-swipes">${m.choices.length>1?tiny('previous','Previous swipe','left',i):''}
      <small>${m.index+1} / ${m.choices.length}</small>
      ${last && m.index===m.choices.length-1 ? tiny('regenerate','Generate another swipe','right'):tiny('next','Next swipe','right',i)}
    </div>`:''}
    </div></article>`;
}
function conversation(ctx) {
  const {card,persona,chat}=ctx;
  const start=Math.max(0,chat.messages.length-shown);
  const reply=chat.messages.at(-1)?.role==='assistant';
  return `<div class="tv-heading">
    ${avatar(card)}<div><b>${esc(card.name)}</b><small>${esc(chat.title)} · ${chat.messages.length} ${chat.messages.length===1?'message':'messages'}</small></div>
    ${chat.cast.length>1?`<select data-field="chat.speaker" aria-label="Next speaker">${chat.cast.map(k=>`<option value="${k}" ${k===chat.speaker?'selected':''}>${esc(ids(data.cards,k).name)}</option>`).join('')}</select>`:''}
    ${tiny('new','New chat','add')}${tiny('editor','Edit character','note')}</div>
  <div class="tv-feed" aria-label="Roleplay chat">
    ${start?action('older','Show earlier messages'):''}
    ${chat.messages.slice(start).map((m,i)=>turn(m,i+start,ctx)).join('')}
    ${!chat.messages.length?`<p class="tv-empty">Start a conversation with ${esc(card.name)}.</p>`:''}
    ${pending?`<article class="tv-turn">${avatar(pending.actor)}<div><strong>${esc(pending.actor.name)}</strong><div class="tv-prose" data-stream>${esc(pending.text||'Writing…')}</div></div></article>`:''}
  </div>
  <div class="tv-compose">
    ${confirmAction ? `<div class="tv-row tv-warning" role="alert">${esc(confirmAction.label)} ${action('confirm','Delete')}${action('dismiss','Cancel')}</div>`:''}
    <div data-storage role="alert">${esc(storageError)}</div>
    ${error ? `<div class="tv-row tv-warning" role="alert">${esc(error)}${tiny('dismiss','Dismiss','close')}</div>`:''}
    ${hooks.remote?`<small class="tv-remote">Sends character, lore and chat to the selected endpoint</small>`:''}
    <div class="tv-row tv-shortcuts">
      ${reply?action('regenerate','Regenerate','reset')+action('continue','Continue','right'):action('retry','Reply','right')}
      ${action('impersonate','Impersonate','persona')}
      <small title="${esc(hooks.model)}">${esc(hooks.model||'Choose a model')}</small>
    </div>
    <div class="tv-box">
      <textarea aria-label="Message as ${esc(persona.name)}" rows="2" data-compose placeholder="${esc(persona.name)}  ·  Write a reply or type /help" dir="auto">${esc(chat.draft)}</textarea>
      ${pending?tiny('stop','Stop generating','stop'):tiny('send','Send message','send')}
    </div>
  </div>`;
}
function paint(bottom=false,resetPanel=false) {
  if (!host?.isConnected) return;
  const old=host.querySelector('.tv-feed');
  const nearBottom=!old || old.scrollHeight-old.scrollTop-old.clientHeight<80;
  const panel=host.querySelector('.tv-panel-body');
  const ctx=current();
  host.dataset.themeName=data.theme;
  host.style.setProperty('--tv-size',data.size+'px');
  host.style.backgroundImage=data.background?`url("${data.background}")`:'';
  host.innerHTML=`<div class="tv-nav" role="toolbar" aria-label="Tavern">
    ${Object.entries(tabs).map(([k,v])=>`<button data-tv="panel" data-value="${k}" title="${v}" aria-label="${v}" aria-pressed="${tab===k || tab==='editor'&&k==='cards'}">${icon(k)}<span>${v}</span></button>`).join('')}
    </div><div class="tv-stage"><section class="tv-conversation">${conversation(ctx)}</section>
    ${tab?`<button class="tv-dimmer" type="button" aria-label="Dismiss panel" data-tv="close" tabindex="-1"></button><aside class="tv-panel"><div class="tv-row"><h2>${tabs[tab]|| (tab==='editor'?'Character card':'Prompt preview')}</h2>${tiny('close','Close panel','close')}</div>
      <div class="tv-panel-body">${panels[tab](ctx)}</div></aside>`:''}</div>
    <input type="file" hidden data-upload>`;
  const feed=host.querySelector('.tv-feed');
  feed.scrollTop=bottom || nearBottom?feed.scrollHeight:old.scrollTop;
  if (panel && tab && !resetPanel) host.querySelector('.tv-panel-body').scrollTop=panel.scrollTop;
  if (search) filter();
  if (pending) host.querySelectorAll('button:not([data-tv="stop"]):not([data-tv="close"]),[data-field]').forEach(n=>n.disabled=true);
}
function filter() {
  for (const n of host.querySelectorAll('[data-actor]')) n.hidden=!n.textContent.toLowerCase().includes(search.toLowerCase());
}

async function generate(mode) {
  const ctx=current();
  const {chat,card,persona}=ctx;
  const last=chat.messages.at(-1);
  if (mode==='regenerate' || mode==='continue') {
    if (last?.role!=='assistant') throw Error('Choose a chat ending in a character reply.');
    const speaker=ids(data.cards,last.speaker);
    if (speaker && ctx.others.includes(speaker)) {
      ctx.others=ctx.others.filter(c=>c!==speaker).concat(card);
      ctx.card=speaker;
    }
  }
  if (mode==='impersonate' && chat.draft.trim()) throw Error('Send or clear the draft before impersonating.');
  const {messages}=buildPrompt({...ctx,mode});
  const actor=mode==='impersonate'?persona:ctx.card;
  const run={actor,text:''};
  pending=run;
  paint(true);
  const commit = output => {
    if (mode==='impersonate') chat.draft=output;
    else if (mode==='continue' || mode==='regenerate') {
      const answer=mode==='continue'?selectedText(last)+(output.startsWith('\n')?'':' ')+output:output;
      last.index=last.choices.push(answer)-1;
    } else chat.messages.push(message('assistant',output,actor.name,[],actor.id));
  };
  try {
    const result=await hooks.generate(messages,{...data.sampling},text=>{
      run.text=text;
      if (pending!==run || !host.isConnected) return;
      const feed=host.querySelector('.tv-feed');
      const follow=feed.scrollHeight-feed.scrollTop-feed.clientHeight<80;
      host.querySelector('[data-stream]').textContent=text;
      if (follow) feed.scrollTop=feed.scrollHeight;
    });
    const answer=result?.text || run.text;
    if (!answer?.trim()) throw Error('The model returned no text. Try again with a different preset.');
    commit(answer);
  } catch (e) {
    if (run.text.trim()) commit(run.text);
    if (e.name!=='AbortError') error=e.message;
  } finally {
    pending=null;
    save();
    paint();
  }
}
function addMessage(ctx,role,value) {
  const {chat,card,persona}=ctx;
  const speaker=role==='assistant'?card:role==='user'?persona:{name:'Narrator'};
  if (!value.trim()) throw Error('Add text after the command.');
  const content=expand(value.trim(),card,persona);
  chat.messages.push(message(role,content,speaker.name,[],speaker.id));
  chat.draft='';
  if (chat.title==='New chat') chat.title=content.slice(0,48);
}
async function send() {
  const ctx=current(), value=ctx.chat.draft.trim();
  if (!value) return;
  const command=value.split(/\s/)[0];
  const argument=value.slice(command.length).trim();
  if (['/help','/note','/sys','/as','/send','/new','/continue','/regenerate','/impersonate'].includes(command)) {
    if (command==='/help') error='/sys narrates · /as speaks as the character · /send adds your line without a reply · /note sets the author’s note · /continue · /regenerate · /impersonate · /new';
    else if (command==='/note') {ctx.chat.note=argument;tab='note';}
    else if (['/sys','/as','/send'].includes(command)) addMessage(ctx,{'/sys':'system','/as':'assistant','/send':'user'}[command],argument);
    else {ctx.chat.draft='';return perform(command.slice(1));}
    ctx.chat.draft='';
    return;
  }
  addMessage(ctx,'user',value);
  save();
  return generate('reply');
}

const uploads={card:'.json,.png',lore:'.json',chat:'.jsonl',background:'.png,.webp,.jpg,.jpeg',portrait:'.png,.webp,.jpg,.jpeg',persona:'.png,.webp,.jpg,.jpeg'};
async function upload(type,file) {
  const {card,persona}=current();
  if (file.size>12*1024*1024) throw Error('Choose a file under 12 MiB.');
  if (type==='card') {
    const bytes=new Uint8Array(await file.arrayBuffer());
    const raw=decodeCard(bytes);
    const actor=newCharacter(raw,bytes[0]===137?await portrait(file):'');
    data.cards.unshift(actor);
    addChat(newChat(actor,persona));
    tab='editor';
  } else if (type==='chat') {
    const chat=newChat(card,persona,file.name.replace(/\.jsonl$/i,''));
    chat.messages=readChat(await file.text());
    addChat(chat);
  } else if (type==='lore') {
    const raw=JSON.parse(await file.text());
    if (!raw?.entries) throw Error('Choose a world info file with entries.');
    const entries=readBook(raw).entries;
    if (entries.length+card.character_book.entries.length>1000) throw Error('This would exceed 1,000 world entries.');
    card.character_book.entries.push(...entries);
  } else if (type==='background') data.background=await portrait(file,1600);
  else (type==='persona'?persona:card).portrait=await portrait(file);
}

const warnings = {'delete':'Delete this message and all of its swipes?', 'delete-chat':'Delete this chat?',
  'delete-card':'Delete this character and their solo chats?', 'delete-persona':'Delete this persona?',
  'drop-greeting':'Delete this opening?', 'drop-lore':'Delete this lore entry?'};
async function perform(op,value='',confirmed=false) {
  if (pending) {
    if (op==='stop') hooks.stop();
    if (op==='close') {tab='';paint();}
    return;
  }
  const {card,chat,book,persona}=current();
  const i=Number(value), m=chat.messages[i];
  const before=tab;
  error='';
  if (op==='confirm' && confirmAction) {
    const target=confirmAction;
    confirmAction=null;
    return perform(target.op,target.value,true);
  }
  confirmAction=null;
  if (warnings[op] && !confirmed) {
    confirmAction={op,value,label:warnings[op]};
    if (host.clientWidth<800) tab='';
    paint();
    return;
  }
  switch(op) {
    case 'panel': tab=tab===value?'':value;search='';break;
    case 'close': tab='';break;
    case 'older': shown+=80;break;
    case 'send': await send();break;
    case 'retry': return generate('reply');
    case 'regenerate':case 'continue':case 'impersonate':return generate(op);
    case 'editor':tab='editor';break;
    case 'create':case 'duplicate': {
      const actor=op==='create'?newCharacter({name:'New character'}):newCharacter({...structuredClone(card),name:card.name.slice(0,110)+' copy'},card.portrait);
      data.cards.unshift(actor);
      addChat(newChat(actor,persona));
      tab='editor';
      break;
    }
    case 'choose': pickCard(ids(data.cards,value));break;
    case 'cast':
      if (chat.cast.includes(value)) chat.cast=chat.cast.filter(k=>k!==value);
      else chat.cast.push(value);
      break;
    case 'delete-card':
      if (data.cards.length===1) throw Error('Keep at least one character.');
      data.cards=data.cards.filter(c=>c!==card);
      for (const c of data.chats) {
        c.cast=c.cast.filter(k=>k!==card.id);
        if (c.speaker===card.id) c.speaker=c.cast[0];
      }
      data.chats=data.chats.filter(c=>c.cast.length);
      if (data.chats.length) switchChat(ids(data.chats,data.active)||data.chats[0]);
      else addChat(newChat(data.cards[0],persona));
      tab='cards';
      break;
    case 'greeting':card.alternate_greetings.push('');break;
    case 'drop-greeting':card.alternate_greetings.splice(i,1);break;
    case 'add-persona': {
      const p={id:id(),name:'New persona',description:'',portrait:''};
      data.personas.push(p);
      chat.persona=p.id;
      break;
    }
    case 'persona':chat.persona=value;break;
    case 'delete-persona':
      if (data.personas.length===1) throw Error('Keep at least one persona.');
      data.personas=data.personas.filter(p=>p!==persona);
      for (const c of data.chats) if (c.persona===persona.id) c.persona=data.personas[0].id;
      break;
    case 'add-lore':
      if (book.entries.length>=1000) throw Error('This book is full.');
      book.entries.unshift(readBook({entries:[{}]}).entries[0]);
      break;
    case 'drop-lore':book.entries.splice(i,1);break;
    case 'start':case 'new': {
      const next=newChat(card,persona);
      next.cast=[...chat.cast];
      if (op==='start') tab='';
      if (!chat.messages.length && !chat.draft && !chat.note && chat.title==='New chat')
        data.chats=data.chats.filter(c=>c!==chat);
      addChat(next);
      break;
    }
    case 'chat':switchChat(ids(data.chats,value));break;
    case 'delete-chat':
      data.chats=data.chats.filter(c=>c.id!==value);
      if (value===data.active) {
        if (data.chats.length) switchChat(data.chats[0]);
        else addChat(newChat(card,persona));
      }
      break;
    case 'branch':addChat(makeBranch(chat,i));break;
    case 'edit':edit={index:i,text:selectedText(m)};break;
    case 'cancel-edit':edit=null;break;
    case 'apply-edit': {
      if (!edit.text.trim()) throw Error('A message cannot be empty.');
      const target=chat.messages[edit.index];
      target.choices[target.index]=edit.text;
      edit=null;
      break;
    }
    case 'delete':chat.messages.splice(i,1);edit=null;break;
    case 'copy':await navigator.clipboard.writeText(selectedText(m));return;
    case 'next':case 'previous':
      m.index=(m.index+(op==='next'?1:-1)+m.choices.length)%m.choices.length;
      edit=null;
      break;
    case 'preset':data.sampling={...(value==='Custom'?data.custom:presets[value])};break;
    case 'save-preset':data.custom={...data.sampling};break;
    case 'theme':data.theme=value;data.background='';break;
    case 'upload': {
      const input=host.querySelector('[data-upload]');
      input.accept=uploads[value];
      input.dataset.upload=value;
      input.click();
      return;
    }
    case 'export-card':download(card.name,cardJSON(card));return;
    case 'png':download(card.name,encodeCardPNG(await cardCanvas(card),card),'image/png');return;
    case 'export-lore':download(card.name+' lore',JSON.stringify(book,null,2));return;
    case 'export-chat':download(chat.title,exportChat(chat,card,persona),'application/x-ndjson');return;
  }
  save();
  paint(['new','choose','chat','send','branch'].includes(op),before!==tab);
  if (op==='add-lore') {
    const entry=host.querySelector('.tv-entry');
    entry.open=true;
    entry.querySelector('input').focus();
  }
  if (op==='create' || op==='add-persona') host.querySelector(`[data-field="${op==='create'?'card':'persona'}.name"]`).select();
  if (op==='send') host.querySelector('[data-compose]').focus();
  if (op==='edit') host.querySelector('[data-tv-edit]').focus();
}
function report(e) {
  error=e.message||'Could not complete this action.';
  if (host.clientWidth<800) tab='';
  paint();
}
function change(n,commit) {
  const ctx=current();
  if (n.matches('[data-compose]')) ctx.chat.draft=n.value;
  else if (n.matches('[data-tv-edit]')) {edit.text=n.value;return;}
  else if (n.matches('[data-find]')) {search=n.value;filter();return;}
  else if (n.dataset.field) {
    const [group,k,attr]=n.dataset.field.split('.');
    const target=group==='entry'?ctx.book.entries[Number(k)]:group==='greeting'?ctx.card.alternate_greetings:group==='data'?data:ctx[group];
    const prop=attr||k;
    if (n.type==='number' && (!n.value || !n.validity.valid)) {
      if (commit) n.value=target[prop]??1024;
      return;
    }
    let value=n.type==='checkbox'?n.checked:n.type==='number'?n.valueAsNumber:n.value;
    if (['keys','secondary_keys','tags'].includes(prop)) value=value.split(',').map(s=>s.trim()).filter(Boolean);
    if (prop==='name' || prop==='title') {
      if (!value.trim()) {if (commit) n.value=target[prop];return;}
      value=value.trim();
    }
    target[prop]=value;
    if (prop==='speaker' && commit) paint();
    if (prop==='size') host.style.setProperty('--tv-size',value+'px');
  } else return;
  clearTimeout(timer);
  timer=setTimeout(save,250);
}
export function tavernWorkspace(root,options) {
  hooks=options;
  if (!data) {
    load();
    window.addEventListener('pagehide',save);
    document.addEventListener('visibilitychange',()=>{if (document.hidden) save();});
  }
  if (!host?.isConnected || host.parentNode!==root) {
    host=document.createElement('div');
    host.className='tavern';
    root.replaceChildren(host);
    host.addEventListener('click',e=>{
      const button=e.target.closest('[data-tv]');
      if (button) perform(button.dataset.tv,button.dataset.value).catch(report);
    });
    let touch;
    host.addEventListener('touchstart',e=>{
      touch=null;
      if (e.touches.length!==1 || pending || edit) return;
      const turn=e.target.closest('[data-turn]');
      if (turn?.querySelector('.tv-swipes')) touch={turn,x:e.touches[0].clientX,y:e.touches[0].clientY};
    },{passive:true});
    host.addEventListener('touchend',e=>{
      if (!touch) return;
      const {turn,x,y}=touch;
      touch=null;
      if (!turn.isConnected || e.changedTouches.length!==1 || window.getSelection()?.toString()) return;
      const dx=e.changedTouches[0].clientX-x,dy=e.changedTouches[0].clientY-y;
      if (Math.abs(dx)>65 && Math.abs(dx)>2.5*Math.abs(dy)) {
        const arrows=turn.querySelectorAll('.tv-swipes button');
        const next=dx<0?arrows[arrows.length-1]:turn.querySelector('[data-tv="previous"]');
        next?.click();
      }
    },{passive:true});
    host.addEventListener('keydown',e=>{
      if (e.isComposing) return;
      if (e.key==='Escape') {
        e.preventDefault();
        if (edit) edit=null;
        else if (confirmAction) confirmAction=null;
        else tab='';
        paint();
      } else if (e.key==='Enter' && !e.shiftKey && e.target.matches('[data-compose]')) {
        e.preventDefault();perform('send').catch(report);
      }
    });
    host.addEventListener('input',e=>change(e.target,false));
    host.addEventListener('change',e=>{
      const n=e.target;
      if (n.hasAttribute('data-upload') && n.files[0]) {
        const file=n.files[0];
        n.value='';
        upload(n.dataset.upload,file).then(()=>{save();paint(true,true);}).catch(report);
      } else change(n,true);
    });
  }
  paint();
}
