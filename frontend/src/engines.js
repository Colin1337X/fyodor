// Keep a stable selection across upgrades. The llama.cpp server connection
// is a separate provider and must never be inferred from a local engine ID.
const previousId = 'llama-fyodor';
export const isTaffy = id => id==='taffy' || id===previousId;
export const restoreEngine = id => isTaffy(id) ? 'taffy' : 'nya';
export const engineLabel = id => isTaffy(id) ? 'Taffy' : id;

// A desktop connected to an older backend still needs the old wire ID.
// Prefer the current capabilities even if a legacy field disagrees.
export function taffyStatus(caps) {
  const legacy = caps?.taffy===undefined && typeof caps?.llama_fyodor==='boolean';
  const key = legacy ? 'llama_fyodor' : 'taffy';
  const available = caps?.[key]===true;
  const error = caps?.[key+'_error'];
  return {
    available, split:available && caps[key+'_split']===true,
    id:legacy ? previousId : 'taffy',
    reason:typeof error==='string' ? error.replaceAll(previousId, 'Taffy') : '',
  };
}
