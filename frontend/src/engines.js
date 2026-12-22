// Keep a stable selection across upgrades. The llama.cpp server connection
// is a separate provider and must never be inferred from a local engine ID.
const previousId = 'llama-fyodor';
export const isTaffy = id => id==='taffy' || id===previousId;
export const restoreEngine = id => isTaffy(id) ? 'taffy' : 'nya';
export const engineLabel = id => isTaffy(id) ? 'Taffy' : id;
export const legacyTaffy = state => isTaffy(state.engine) && !state.taffy?.controls;

export function fallbackNote(result) {
  if (!isTaffy(result?.requested_engine) || result.engine!=='nya') return '';
  const why=typeof result.fallback_reason==='string' ? result.fallback_reason.trim() : '';
  return 'nya handles this Taffy request.' + (why ? ' ' + why : '');
}

// A desktop connected to an older backend still needs the old wire ID.
// Prefer the current capabilities even if a legacy field disagrees.
export function taffyStatus(caps) {
  const legacy = caps?.taffy===undefined && typeof caps?.llama_fyodor==='boolean';
  const key = legacy ? 'llama_fyodor' : 'taffy';
  const available = caps?.[key]===true;
  const error = caps?.[key+'_error'];
  const split = available && caps[key+'_split']===true;
  // Before split_active was added, split itself meant selected.
  const active = caps?.[key+'_split_active'];
  const controls = !legacy && caps?.taffy_controls===true;
  const turboquant = available && controls && caps?.taffy_turboquant===true;
  return {
    available, split, splitActive:split && (active===undefined || active===true),
    controls, options:controls && caps?.taffy_options===true,
    draft:available && controls && caps?.taffy_draft===true,
    mtp:available && controls && caps?.taffy_mtp===true,
    turboquant, turboquantCuda:turboquant && split && caps?.taffy_turboquant_cuda===true,
    id:legacy ? previousId : 'taffy',
    reason:typeof error==='string' ? error.replaceAll(previousId, 'Taffy') : '',
  };
}
