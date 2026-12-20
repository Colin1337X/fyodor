import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import {appearanceControls} from '../src/appearance-controls.js';

const file = name=>readFileSync(new URL('../'+name,import.meta.url),'utf8');
function boot(raw='{}') {
  const style={setProperty(key,value){this[key]=value;},removeProperty(key){delete this[key];}};
  const ctx={window:{fyodorThemes:[]},document:{documentElement:{dataset:{},style}},
    matchMedia:()=>({addEventListener(){}}),localStorage:{getItem:()=>raw,setItem:(_,value)=>{raw=value;}}};
  vm.runInNewContext(file('public/appearance.js'),ctx);
  return {api:ctx.window.fyodorAppearance,style,saved:()=>raw};
}
test('every text and code face in Settings applies and survives reload',()=>{
  const app=boot();
  const html=appearanceControls(app.api.get());
  assert.match(html,/aria-label="Font preview"/);
  for (const [key,variable] of [['font','--ui-font'],['mono','--mono']]) {
    const options=html.split(`data-appearance="${key}"`)[1].split('</select>')[0];
    const choices=[...options.matchAll(/<option value="([^"]+)"/g)].map(m=>m[1]);
    assert.ok(choices.length>=7);
    for (const value of choices) {
      app.api.set({[key]:value});
      const restored=boot(app.saved());
      assert.equal(restored.api.get()[key],value);
      assert.equal(restored.style[variable],app.style[variable]);
      assert.ok(restored.style[variable]);
    }
    const last=app.style[variable];
    app.api.set({[key]:'url(https://example.invalid/)'});
    assert.equal(app.style[variable],last);
  }
});
test('local Latin variable fonts have matching license notices and CSS rules',()=>{
  const css=file('src/typography.css'),notices=file('public/font-licenses.txt');
  const app=boot();
  for(const font of ['inter','atkinson','nunito','lora','jetbrains','fira']){
    app.api.set({font});
    assert.ok(css.includes('font-family: '+app.style['--ui-font'].split(',')[0]+';'));
  }
  assert.doesNotMatch(css,/url\(\s*["']?https?:/);
  for (const pkg of ['atkinson-hyperlegible-next','fira-code','inter','jetbrains-mono','lora','nunito']) {
    assert.ok(css.includes(`@fontsource-variable/${pkg}/files/${pkg}-latin-wght-normal.woff2`));
    assert.ok(notices.includes(`@fontsource-variable/${pkg} `));
  }
});
