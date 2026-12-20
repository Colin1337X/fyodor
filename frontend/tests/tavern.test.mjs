import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readBook, readCard, cardJSON, encodeCardPNG, decodeCard, expand, message, selectedText,
  greeting, exportChat, readChat, activeLore, buildPrompt} from '../src/tavern-data.js';
import {library, restore, makeBranch} from '../src/tavern-library.js';

const persona={name:'April',description:'A clockmaker.'};
const raw={name:'明', description:'A pilot', first_mes:'Hello {{user}}!',alternate_greetings:['*{{char}} waves.*'],
  creator_notes:'Do not include in prompts', extensions:{extra:{custom:true}}, tags:['Travel'],
  character_book:{entries:[{keys:['Clock'],content:'A secret',extensions:{x:'✓'}}]}};
const card=readCard(raw);

test('card JSON and PNG round trips preserve UTF-8, extensions, alternate greetings and lore',()=>{
  const v2=JSON.parse(cardJSON(card));
  assert.equal(v2.spec,'chara_card_v2');
  assert.deepEqual(readCard(v2),card);
  assert.deepEqual(decodeCard(new TextEncoder().encode(JSON.stringify(raw))),card);
  const png=Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=','base64');
  const encoded=encodeCardPNG(png,card);
  assert.deepEqual(decodeCard(encoded),card);
  assert.throws(()=>decodeCard(encoded.subarray(0,-4)),/end marker/);
  assert.throws(()=>decodeCard(png),/no character data/);
  assert.throws(()=>readCard({data:{name:' '}}));
});

test('no code execution in macros, no creator notes in model context, only selected swipes',()=>{
  assert.equal(expand('{{char}} & {{USER}} / {{constructor}}',card,persona),'明 & April / {{constructor}}');
  const messages=greeting(card,persona,'abc');
  assert.equal(selectedText(messages[0]),'Hello April!');
  messages[0].index=1;
  messages.push(message('user','Where is the clock?','April'));
  const chat={messages,note:'Cold rain',interval:1,depth:1,history:5};
  const prompt=buildPrompt({card,persona,chat});
  assert.equal(prompt.lore.length,1);
  assert.match(prompt.messages[0].content,/A secret/);
  assert.doesNotMatch(prompt.messages[0].content,/Do not include/);
  assert.deepEqual(prompt.messages.slice(1).map(m=>m.content),['*明 waves.*','Cold rain','Where is the clock?']);
  chat.interval=2;
  assert.ok(!buildPrompt({card,persona,chat}).messages.some(m=>m.content==='Cold rain'));
  messages.push(message('assistant','Rejected draft'));
  assert.doesNotMatch(JSON.stringify(buildPrompt({card,persona,chat,mode:'regenerate'})),/Rejected draft/);
  assert.match(buildPrompt({card,persona,chat,mode:'impersonate'}).messages.at(-1).content,/as April/);
  assert.match(buildPrompt({card,persona,chat,mode:'continue'}).messages.at(-1).content,/Continue/);
});

test('world entries honor scan depth, constants, selective keys, case, order and recursive limits',()=>{
  const book=readBook({scan_depth:1,recursive_scanning:true,entries:[
    {constant:true,content:'Moor',insertion_order:30},
    {keys:['moor'],content:'Deep fog',insertion_order:20},
    {keys:['pier'],secondary_keys:['ship'],selective:true,content:'Wharf',insertion_order:10},
    {keys:['ship'],case_sensitive:true,content:'Case'},
    {key:['ship'],disable:true,content:'Skip'},
    {keys:['fog'],content:'Moor',insertion_order:40},
  ]});
  const history=[message('user','ship'),message('user','Pier SHIP')];
  assert.deepEqual(activeLore(book,history).map(e=>e.content),['Wharf','Deep fog','Moor','Moor']);
  book.recursive_scanning=false;
  assert.deepEqual(activeLore(book,history).map(e=>e.content),['Wharf','Moor']);
  book.token_budget=1;
  assert.deepEqual(activeLore(book,history).map(e=>e.content),['Moor']);
});

test('JSONL preserves names, swipe selection, dates, system and user messages',()=>{
  const chat={messages:[...greeting(card,persona),message('user','hey','April'),message('system','Noon','Narrator')]};
  chat.messages[0].index=1;
  const read=readChat(exportChat(chat,card,persona));
  assert.deepEqual(read,chat.messages);
  assert.throws(()=>readChat('{"mes":"test","swipe_id":2}'));
});

test('branch changes cannot overwrite the source and storage restoration bounds untrusted fields',()=>{
  const data=library();
  const chat=data.chats[0];
  chat.messages.push(message('user','Once'));
  const branch=makeBranch(chat,0);
  assert.notEqual(branch.id,chat.id);
  assert.equal(branch.messages.length,1);
  branch.messages[0].choices[0]='Different';
  assert.notEqual(selectedText(chat.messages[0]),'Different');
  data.chats.push(branch);
  assert.deepEqual(restore(JSON.parse(JSON.stringify(data))),data);
  data.background='https://example.invalid/pixel.png';
  data.cards[0].portrait='data:image/svg+xml;base64,aaaa';
  data.sampling.temperature=-2;
  const restored=restore(data);
  assert.equal(restored.background,'');
  assert.equal(restored.cards[0].portrait,'');
  assert.equal(restored.sampling.temperature,.85);
});
