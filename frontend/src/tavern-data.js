// The card format is data only. No script, template expression or remote image
// in a card, imported chat or generated answer is ever evaluated by Tavern.
const text = value => typeof value === 'string' ? value : '';
const strings = value => Array.isArray(value) ? value.filter(s => typeof s === 'string' && s.trim()) : [];
const record = value => value && typeof value === 'object' && !Array.isArray(value) ? value : {};
const clamp = (n, min, max, fallback) => Number.isFinite(n) ? Math.min(max, Math.max(min, n)) : fallback;
const fields = ['description', 'personality', 'scenario', 'first_mes', 'mes_example', 'creator_notes',
  'system_prompt', 'post_history_instructions', 'creator', 'character_version'];
const decoder = new TextDecoder('utf-8', {fatal:true});
const encoder = new TextEncoder();
const pngMagic = [137,80,78,71,13,10,26,10];

export function readBook(raw) {
  const book = record(raw);
  const entries = Array.isArray(book.entries) ? book.entries : Object.values(record(book.entries));
  if (entries.length > 1000) throw Error('Choose a lorebook with 1,000 entries or fewer.');
  return {...book, extensions:record(book.extensions), scan_depth:Math.round(clamp(book.scan_depth,1,100,6)),
    entries: entries.map((v,i) => {
      const e = record(v);
      return {...e, comment:text(e.comment) || text(e.name), keys:strings(e.keys ?? e.key),
        secondary_keys:strings(e.secondary_keys ?? e.keysecondary), content:text(e.content),
        enabled:typeof e.enabled === 'boolean' ? e.enabled : !e.disable, constant:!!e.constant, selective:!!e.selective,
        insertion_order:clamp(e.insertion_order ?? e.order,0,100000,i), extensions:record(e.extensions)};
    })};
}

export function readCard(raw) {
  const data = record(raw?.data ?? raw);
  const name = text(data.name).trim();
  if (!name || name.length > 120) throw Error('A character needs a name of 1 to 120 characters.');
  const card = {name, extensions:record(data.extensions), alternate_greetings:strings(data.alternate_greetings), tags:strings(data.tags)};
  for (const key of fields) card[key] = text(data[key]);
  card.character_book = readBook(data.character_book);
  return card;
}

export function cardJSON(card) {
  return JSON.stringify({spec:'chara_card_v2',spec_version:'2.0',data:readCard(card)},null,2);
}

// Character Card PNGs use a base64 UTF-8 JSON payload under a tEXt keyword.
// Bound each chunk before taking a view, even for files the browser can decode.
function* chunks(bytes) {
  if (!pngMagic.every((v,i) => bytes[i] === v)) throw Error('Choose a PNG character card.');
  const view = new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  for (let offset = 8; offset + 12 <= bytes.length;) {
    const size = view.getUint32(offset);
    if (size > bytes.length - offset - 12) throw Error('Truncated PNG card.');
    const kind = String.fromCharCode(...bytes.subarray(offset+4,offset+8));
    yield {kind,offset,data:bytes.subarray(offset+8,offset+8+size)};
    if (kind === 'IEND') return;
    offset += 12 + size;
  }
  throw Error('Missing PNG end marker.');
}

export function decodeCard(bytes) {
  if (bytes.length > 12 * 1024 * 1024) throw Error('Card files must be 12 MiB or smaller.');
  if (bytes[0] !== 137) return readCard(JSON.parse(decoder.decode(bytes)));
  let payload;
  for (const {kind,data} of chunks(bytes)) {
    if (kind !== 'tEXt') continue;
    const keyword = String.fromCharCode(...data.subarray(0,5));
    if (keyword === 'ccv3\0' && !payload) payload = data.subarray(5);
    if (keyword === 'chara' && data[5] === 0) payload = data.subarray(6);
  }
  if (!payload) throw Error('This PNG has no character data. Use it as a portrait instead.');
  const decoded = Uint8Array.from(atob(decoder.decode(payload)), c=>c.charCodeAt(0));
  return readCard(JSON.parse(decoder.decode(decoded)));
}

// Accept only a fresh canvas PNG here. This avoids copying private image metadata.
export function encodeCardPNG(png, card) {
  const end = [...chunks(png)].at(-1).offset;
  const bytes = encoder.encode(cardJSON(card));
  let binary = '';
  for (let i=0; i<bytes.length; i+=8192) binary += String.fromCharCode(...bytes.subarray(i,i+8192));
  const data = encoder.encode('tEXtchara\0' + btoa(binary));
  const out = new Uint8Array(png.length + data.length + 8);
  const view = new DataView(out.buffer);
  out.set(png.subarray(0,end));
  view.setUint32(end,data.length-4);
  out.set(data,end+4);
  let crc = -1;
  for (const byte of data) {
    crc ^= byte;
    for (let i=0; i<8; i++) crc = (crc>>>1) ^ (crc&1 ? 0xedb88320 : 0);
  }
  view.setUint32(end+4+data.length,~crc);
  out.set(png.subarray(end),end+8+data.length);
  return out;
}

export function expand(source, card, persona, original='') {
  const replacements = {char:card.name,user:persona.name,persona:persona.description,scenario:card.scenario,
    description:card.description,personality:card.personality,original};
  return text(source).replace(/\{\{\s*(char|user|persona|scenario|description|personality|original)\s*\}\}/gi,
    (_,key) => replacements[key.toLowerCase()] || '');
}

export function message(role, body, name, alternatives=[], speaker='') {
  return {role,name:text(name),speaker:text(speaker),choices:[text(body), ...strings(alternatives)],index:0,time:Date.now()};
}
export const selectedText = m => m.choices[m.index];

export function greeting(card, persona, speaker) {
  const greetings = [card.first_mes,...card.alternate_greetings].filter(s=>s.trim()).map(s=>expand(s,card,persona));
  return greetings.length ? [message('assistant',greetings[0],card.name,greetings.slice(1),speaker)] : [];
}

export function readMessage(value) {
  const m = record(value);
  const choices = m.choices ?? m.swipes;
  const body = text(m.mes ?? m.content);
  const options = Array.isArray(choices) && choices.length && choices.every(s=>typeof s === 'string') ? choices : [body];
  const index = m.index ?? m.swipe_id ?? 0;
  if (!Number.isInteger(index) || index < 0 || index >= options.length || !options[index].trim()) throw Error('Invalid message or swipe.');
  const role = m.role ?? (m.is_user ? 'user' : m.is_system ? 'system' : 'assistant');
  if (!['user','system','assistant'].includes(role)) throw Error('Unknown message role.');
  return {...message(role,body,m.name,[],m.speaker),choices:options,index,
    time:clamp(m.time ?? Date.parse(m.send_date),0,8640000000000000,Date.now())};
}

export function readChat(source) {
  const lines = source.trim().split(/\r?\n/).filter(line=>line.trim()).map(line=>JSON.parse(line));
  if (lines[0]?.chat_metadata || lines[0]?.user_name != null || lines[0]?.character_name != null) lines.shift();
  if (!lines.length) throw Error('No messages in this JSONL chat.');
  return lines.map(readMessage);
}

export function exportChat(chat, card, persona) {
  const rows = [{user_name:persona.name,character_name:card.name,chat_metadata:{},create_date:new Date().toISOString()}];
  for (const m of chat.messages) rows.push({name:m.name, is_user:m.role==='user',is_system:m.role==='system',
    send_date:new Date(m.time).toISOString(),mes:selectedText(m),swipes:m.choices,swipe_id:m.index});
  return rows.map(row=>JSON.stringify(row)).join('\n');
}

export function activeLore(book, messages) {
  const selected = new Set();
  let context = messages.slice(-book.scan_depth).map(selectedText).join('\n');
  const maxChars = Math.round(clamp(book.token_budget,1,8192,1024) * 4);
  let used = 0;
  // Limit recursive scanning even when a card contains a cycle.
  for (let pass=0; pass<(book.recursive_scanning ? 4 : 1); pass++) {
    const before = selected.size;
    const lower = context.toLowerCase();
    for (const e of book.entries) {
      if (!e.enabled || !e.content || selected.has(e) || used + e.content.length > maxChars) continue;
      const match = key => e.case_sensitive ? context.includes(key) : lower.includes(key.toLowerCase());
      if (!e.constant && !(e.keys.some(match) && (!e.selective || !e.secondary_keys.length || e.secondary_keys.some(match)))) continue;
      selected.add(e);
      used += e.content.length;
    }
    if (selected.size === before) break;
    context = [...selected].map(e=>e.content).join('\n');
  }
  return [...selected].sort((a,b)=>a.insertion_order-b.insertion_order);
}

export const presets = {
  Balanced: {temperature:.85,top_p:.94,top_k:40,max_tokens:256},
  Creative: {temperature:1.1,top_p:.98,top_k:80,max_tokens:256},
  Focused: {temperature:.45,top_p:.88,top_k:30,max_tokens:192},
};

// Use a single system block for the role, world and persona. Example dialogue
// stays separate from real history, and only the active swipe enters context.
export function buildPrompt({card,persona,chat,mode='reply',others=[]}) {
  const history = mode==='regenerate' ? chat.messages.slice(0,-1) : chat.messages;
  const recent = history.slice(-chat.history);
  const lore = activeLore(card.character_book, recent);
  const original = 'Write the next reply as {{char}} in a roleplay with {{user}}. Stay in character, put actions between asterisks, and leave {{user}}’s choices and words to them.';
  const instructions = expand(card.system_prompt || original,card,persona,expand(original,card,persona));
  const world = before => lore.filter(e=>(e.position==='before_char')===before).map(e=>e.content);
  const sections = [
    ...world(true),card.description,card.personality,card.scenario,...world(false),
    persona.description && 'About {{user}}\n' + persona.description,
    card.mes_example && 'Example dialogue\n' + card.mes_example,
  ].filter(Boolean).map(s=>expand(s,card,persona));
  for (const actor of others) sections.push('Also present — ' + actor.name + '\n' + expand(actor.description,actor,persona));
  const messages = [{role:'system',content:[instructions,...sections].join('\n\n')}];
  const turns = recent.map(m=>({role:m.role,content:(others.length && m.name ? m.name + ': ' : '') + selectedText(m)}));
  const count = history.filter(m=>m.role==='user').length;
  if (chat.note.trim() && count % chat.interval === 0) {
    turns.splice(Math.max(0,turns.length-chat.depth),0,{role:'system',content:expand(chat.note,card,persona)});
  }
  messages.push(...turns);
  if (card.post_history_instructions.trim()) messages.push({role:'system',content:expand(card.post_history_instructions,card,persona)});
  const follow = mode==='continue' ? 'Continue the last reply from where it ended. Write only the continuation.'
    : mode==='impersonate' ? 'For this turn only, draft the next message as {{user}}, not {{char}}. Return only the draft.'
    : messages.at(-1).role!=='user' ? 'Write the next reply as {{char}}.' : '';
  if (follow) messages.push({role:'user',content:expand(follow,card,persona)});
  return {messages,lore};
}
