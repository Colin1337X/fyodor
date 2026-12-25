// Browser-only client. The C desktop links directly to the engine and store.
export async function getBackendConnection() {
  return {
    baseUrl: (import.meta.env.VITE_FYODOR_URL || "http://127.0.0.1:9473").replace(/\/+$/, ""),
    token: import.meta.env.VITE_FYODOR_TOKEN || "",
  };
}

// A disposable browser fixture can exercise the existing command controls.
export async function invokeDesktop(command, args = {}) {
  if (import.meta.env.DEV && window.fyodorTestHost) return window.fyodorTestHost.invoke(command, args);
  throw new Error("This operation is unavailable in the browser.");
}
async function dialog(kind, options) {
  return import.meta.env.DEV && window.fyodorTestHost ? invokeDesktop(kind, options) : null;
}
export const chooseModel=()=>dialog("open",{multiple:false,filters:[{name:"AI models",extensions:["gguf","onnx","safetensors"]}]});
export const chooseDataset=()=>dialog("open",{multiple:false,filters:[{name:"Training data",extensions:["txt","tsv"]}]});
export const chooseWorkspace=()=>dialog("open",{multiple:false,directory:true,title:"Choose a working folder for Fyodor Companion"});
export const chooseCheckpoint=(output=false)=>dialog(output?"save":"open",{filters:[{name:"Native Fyodor checkpoint",extensions:["ckpt"]}]});
export const chooseMetrics=()=>dialog("save",{filters:[{name:"Training metrics",extensions:["csv"]}]});
export const chooseOutput=()=>dialog("save",{filters:[{name:"GGUF model",extensions:["gguf"]}]});
