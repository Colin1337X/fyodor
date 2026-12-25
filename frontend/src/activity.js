import {icon} from './icons.js';

export function redact(text, secrets=[]) {
  let safe=String(text??'');
  for (const secret of secrets) if (typeof secret==='string' && secret) safe=safe.replaceAll(secret,'[redacted]');
  return safe
    .replace(/\b(Bearer\s+)[^\s"']+/gi,'$1[redacted]')
    .replace(/((?:api[_-]?key|access[_-]?token|auth[_-]?token|password)["']?\s*[:=]\s*["']?)[^\s"',}]+/gi,'$1[redacted]')
    .replace(/(FYODOR_READY\s+\S+\s+\S+\s+)\S+/g,'$1[redacted]');
}

export function installJobs({trigger, getState, getRequest, getBenchmarkJob, stop, navigate}) {
  const dialog=document.createElement('dialog');
  dialog.id='jobs';
  dialog.setAttribute('aria-labelledby','jobs-title');
  dialog.innerHTML=`<header class="drawer-heading"><div><span class="eyebrow">THIS WINDOW</span><h2 id="jobs-title">Jobs</h2></div><button class="icon-button" aria-label="Close jobs" autofocus>×</button></header>
    <section aria-label="Activity">${[['generation','Generation','chat'],['benchmark','Benchmark','benchmark'],['training','Training','training']].map(([key,label,name])=>`<div class="job-row">${icon(name)}<div><strong>${label}</strong><span role="status" id="job-${key}"></span></div>
      ${key==='generation'?'<button id="job-abort" class="danger-action" hidden>Stop</button>':''}
      <button data-job="${key}" aria-label="Open ${label}">Open</button></div>`).join('')}</section>`;
  document.body.append(dialog);
  function update(){
    const {busy,trainStatus:t}=getState(), request=getRequest(), bench=getBenchmarkJob();
    const count=Number(busy)+Number(!!t.running)+Number(!!bench.running);
    trigger.querySelector('span').textContent=count ? `Jobs · ${count}` : 'Jobs';
    trigger.setAttribute('aria-label',`Jobs, ${count} active`);
    if (!dialog.open) return;
    const status=(name,text)=>{
      const out=dialog.querySelector('#job-'+name);
      if (out.textContent!==text) out.textContent=text;
    };
    status('generation',busy ? request?.controller?.signal.aborted ? 'Stopping…' : request?.chatId ? 'Chat running' : 'Playground running' : 'Idle');
    status('benchmark',bench.progress || (bench.running?'Running':'Idle'));
    status('training',t.running ? t.stopping ? 'Saving and stopping…' : 'Running · Open for Stop & save' :
      t.exitCode!=null ? 'Exited with code '+t.exitCode : (import.meta.env.DEV && window.fyodorTestHost) ? 'Idle' : 'Use fyodor train');
    const abort=dialog.querySelector('#job-abort');
    abort.hidden=!request?.controller;
    abort.disabled=!!request?.controller?.signal.aborted;
  }
  function show(){
    if (!dialog.open) dialog.showModal();
    update();
  }
  trigger.onclick=show;
  dialog.querySelector('.icon-button').onclick=()=>dialog.close();
  dialog.querySelector('#job-abort').onclick=()=>{stop();update();};
  dialog.querySelectorAll('[data-job]').forEach(button=>button.onclick=()=>{
    const request=getRequest();
    let view=button.dataset.job;
    if (view==='generation'){
      view=request && !request.chatId?'playground':'chat';
      if (request?.chatId) getState().active=request.chatId;
    }
    dialog.close();
    navigate(view);
  });
  window.addEventListener('fyodor-benchmark',update);
  return {show,update};
}
