import {generationOptions} from './session.js';

export const LLAMA = 'llama.cpp';
export const llamaBase = 'http://127.0.0.1:8080/v1';
const hostedBase = 'https://api.openai.com/v1';

export function endpointBase({type, endpoint}) {
  const llama = type === LLAMA;
  const invalid = () => {
    throw Error(llama
      ? 'Use a loopback llama-server address such as http://127.0.0.1:8080/v1.'
      : 'Use an HTTP(S) base URL without credentials, query or fragment.');
  };
  if (typeof endpoint !== 'string' || /[?#\s\\]/.test(endpoint) || !/^https?:\/\//i.test(endpoint)) invalid();
  let url;
  try { url = new URL(endpoint); } catch { invalid(); }
  if (url.username || url.password) invalid();
  if (llama) {
    // URL canonicalizes literal IPv4/IPv6 addresses before this check.
    if (!['localhost','[::1]'].includes(url.hostname) && !/^127(?:\.\d+){3}$/.test(url.hostname)) invalid();
    if (!/^\/(?:v1\/?)?$/.test(url.pathname)) invalid();
    return url.origin + '/v1';
  }
  return url.href.replace(/\/+$/, '');
}

const validId = id => typeof id==='string' && id.length>0 && id.length<=512 &&
  id===id.trim() && !/[\x00-\x1f\x7f]/.test(id);

export function serverModels(result) {
  const list = result?.data;
  if (!Array.isArray(list) || list.length>512 || !list.every(m=>validId(m?.id)))
    throw Error('llama-server returned an invalid /v1/models list.');
  if (!list.length) throw Error('No models available. Load a GGUF in llama-server and try again.');
  return [...new Set(list.map(m=>m.id))];
}

// Native credentials stay in the sidecar connection. Keep the other two
// profiles independent even when switching providers in the same dialog.
export function restoreProviders(state) {
  const type = [LLAMA,'openai'].includes(state.provider?.type) ? state.provider.type : 'local';
  function restore(kind, fallback) {
    const legacy = kind==='openai' && ['openai','local'].includes(state.provider?.type) ? state.provider : null;
    const raw = state.connections?.[kind] ?? legacy;
    const profile = {type:kind, endpoint:fallback, apiKey:'', model:'', remember:false, stream:true, models:[]};
    if (!raw || raw.type!==kind && raw!==legacy) return profile;
    try { profile.endpoint=endpointBase({type:kind,endpoint:raw.endpoint}); }
    catch { return profile; } // Never move a stored credential to a fallback URL.
    if (validId(raw.model)) profile.model=raw.model;
    if (raw.remember===true && typeof raw.apiKey==='string') {
      profile.remember=true;
      profile.apiKey=raw.apiKey;
    }
    if (kind==='openai') profile.stream=raw.stream!==false;
    return profile;
  }
  const profiles = {local:{type:'local'}, openai:restore('openai',hostedBase), [LLAMA]:restore(LLAMA,llamaBase)};
  return {profiles,active:profiles[type]};
}

export function savedProviders(active, profiles) {
  const save = ({type,endpoint,apiKey,model,remember,stream}) =>
    ({type,endpoint,model,remember,stream,apiKey:remember ? apiKey : ''});
  return {provider:{type:active.type}, connections:{openai:save(profiles.openai), [LLAMA]:save(profiles[LLAMA])}};
}

export function selectedModels(profile) {
  return profile.models.length ? profile.models : profile.model ? [profile.model] : [];
}

export function endpointRequest(profile,params,messages,{stream=false,tools}={}) {
  if (!profile.model) throw Error(profile.type===LLAMA ? 'Find a llama-server model in Settings.' : 'Configure an endpoint model first.');
  const body={model:profile.model,messages,max_tokens:+params.max_tokens,
    temperature:+params.temperature,top_p:+params.top_p,stream};
  if (profile.type===LLAMA) Object.assign(body,generationOptions(params));
  if (+params.frequency_penalty) body.frequency_penalty=+params.frequency_penalty;
  if (+params.presence_penalty) body.presence_penalty=+params.presence_penalty;
  if (params.stop.trim()) body.stop=params.stop.split(',').map(x=>x.trim()).filter(Boolean);
  if (tools && profile.type==='openai') body.tools=tools;
  if (stream) body.stream_options={include_usage:true};
  return body;
}
