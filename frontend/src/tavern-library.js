import {readCard, readMessage, greeting, presets} from './tavern-data.js';

export const key = 'fyodor-tavern-v1';
export const id = () => crypto.randomUUID();
export const themes = ['Alpine','Midnight','Rose','Plain'];
const image = s => typeof s==='string' && /^data:image\/jpeg;base64,[a-zA-Z0-9+/]+=*$/.test(s) ? s : '';
const str = v => typeof v==='string' ? v : '';
const number = (v,min,max,def) => Number.isFinite(v) && v>=min && v<=max ? v : def;
const validId = v => /^[a-z0-9-]{1,64}$/i.test(str(v)) ? v : id();

export function newChat(card, persona, title='') {
  return {id:id(),title:title||'New chat', cast:[card.id], speaker:card.id,persona:persona.id,
    note:'',depth:4,interval:1,history:48,draft:'',messages:greeting(card,persona,card.id)};
}

export function newCharacter(data, portrait='') {
  return {...readCard(data),portrait:image(portrait),id:id()};
}

const starters = [
  {name:'Mira Vale',tags:['Mystery','Mountains'],description:'Mira keeps the last telegraph station on the north pass. She knows every call sign in the valley.',
    scenario:'A signal has arrived from a train that disappeared twenty years ago. The mountain pass is closed by snow.',
    personality:'Alert and dryly funny. She speaks in short sentences and counts quietly as she listens.',
    first_mes:'*Mira turns down the oil lamp. Somewhere beneath the hiss of the blizzard, a brass key taps out three slow notes.*\n\n“Did you hear that, {{user}}? That’s the call sign of the Nightjar.”\n\n*She slides a strip of paper across the desk. Your name is on it.*',
    alternate_greetings:['*A red lantern swings outside the telegraph office.*\n\n“Come in, {{user}}. We have until dawn to get that train off the mountain.”'],
    character_book:{entries:[{comment:'The missing train',keys:['Nightjar','train'],content:'The Nightjar vanished at mile 41. Its final passenger manifest is sealed in a blue dispatch box.'}]}},
  {name:'Orin',tags:['Adventure','Airships'],description:'A retired sky captain who trades impossible maps for good stories.',
    first_mes:'*Orin holds the map up to the window. An island of gold leaf drifts east across the page.*\n\n“Quick, {{user}}. Hold this corner before we lose the coast again.”'},
  {name:'June Park',tags:['Slice of life','Music'],description:'The owner of a tiny record shop by the sea. She knows the stories behind every secondhand album.',
    first_mes:'*The needle skips. June smiles and lifts it off the record.*\n\n“Perfect timing. I found something in this sleeve that I think belongs to you.”'},
];

export function library() {
  const cards = starters.map(data=>newCharacter(data));
  const personas = [{id:id(),name:'Traveler',description:'',portrait:''}];
  const chat = newChat(cards[0],personas[0],'The last signal');
  return {cards,personas,chats:[chat],active:chat.id,theme:'Alpine',background:'',size:16,
    sampling:{...presets.Balanced},custom:null};
}

function sampling(raw) {
  return {temperature:number(raw?.temperature,0,5,.85),top_p:number(raw?.top_p,.001,1,.94),
    top_k:Math.round(number(raw?.top_k,0,1000000,40)),max_tokens:Math.round(number(raw?.max_tokens,1,4096,256))};
}

export function restore(raw) {
  const cards = raw.cards.map(v=>({...newCharacter(v,v.portrait),id:validId(v.id)}));
  const personas = raw.personas.map(v=>({id:validId(v.id),name:str(v.name).trim() || 'Traveler',
    description:str(v.description),portrait:image(v.portrait)}));
  if (!cards.length || !personas.length || !raw.chats.length) throw Error('Incomplete library');
  const chats = raw.chats.map(v=>{
    const cast = [...new Set(v.cast.filter(k=>cards.some(c=>c.id===k)))];
    if (!cast.length) throw Error('Missing character');
    return {id:validId(v.id),title:str(v.title)||'New chat',cast, speaker:cast.includes(v.speaker)?v.speaker:cast[0],
      persona:personas.some(p=>p.id===v.persona)?v.persona:personas[0].id, note:str(v.note),
      depth:Math.round(number(v.depth,0,100,4)),interval:Math.round(number(v.interval,1,100,1)),
      history:Math.round(number(v.history,1,200,48)),draft:str(v.draft),messages:v.messages.map(readMessage)};
  });
  for (const items of [chats,cards,personas]) {
    if (new Set(items.map(v=>v.id)).size !== items.length) throw Error('Duplicate library entry');
  }
  return {cards,personas,chats,active:chats.some(c=>c.id===raw.active)?raw.active:chats[0].id,
    theme:themes.includes(raw.theme)?raw.theme:themes[0],background:image(raw.background),size:number(raw.size,12,26,16),
    sampling:sampling(raw.sampling),custom:raw.custom ? sampling(raw.custom) : null};
}

export function makeBranch(chat,index) {
  return {...structuredClone(chat),id:id(),title:chat.title + ' · Branch',draft:'',
    messages:structuredClone(chat.messages.slice(0,index+1))};
}

// Restrict locally displayed imagery to raster pixels. The canvas drops
// metadata (including character prompts) and bounds persistent storage use.
export async function portrait(file, max=384) {
  if (file.size>12*1024*1024 || !['image/png','image/jpeg','image/webp'].includes(file.type))
    throw Error('Choose a PNG, JPEG or WebP image under 12 MiB.');
  const source = await createImageBitmap(file);
  try {
    const canvas = document.createElement('canvas');
    const scale = Math.min(1,max / Math.max(source.width,source.height));
    canvas.width = Math.max(1,Math.round(source.width*scale));
    canvas.height = Math.max(1,Math.round(source.height*scale));
    canvas.getContext('2d').drawImage(source,0,0,canvas.width,canvas.height);
    return canvas.toDataURL('image/jpeg',.84);
  } finally { source.close(); }
}

export async function cardCanvas(card) {
  const canvas = document.createElement('canvas');
  if (card.portrait) {
    const img = new Image();
    img.src = card.portrait;
    await img.decode();
    canvas.width=img.naturalWidth;
    canvas.height=img.naturalHeight;
    canvas.getContext('2d').drawImage(img,0,0);
  } else {
    canvas.width=384;
    canvas.height=480;
    const ctx=canvas.getContext('2d');
    ctx.fillStyle='#213d53';
    ctx.fillRect(0,0,384,480);
    ctx.fillStyle='#f6d6a3';
    ctx.textAlign='center';
    ctx.font='bold 136px Georgia';
    ctx.fillText(Array.from(card.name)[0],192,284);
  }
  const png = await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
  if (!png) throw Error('Unable to create a PNG.');
  return new Uint8Array(await png.arrayBuffer());
}
