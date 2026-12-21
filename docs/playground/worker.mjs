import {loadRuntime} from "./runtime.mjs";

let ready;
self.onmessage = async ({data}) => {
  try {
    ready ??= loadRuntime({
      base: new URL(".", import.meta.url),
      progress: status => postMessage({status}),
    }).catch(error => {
      ready = null;
      throw error;
    });
    const run = await ready;
    postMessage({status: "Running Python…"});
    const result = await run(data.source, data.xml);
    postMessage({result});
  } catch (error) {
    postMessage({error: error.message || String(error)});
  }
};
