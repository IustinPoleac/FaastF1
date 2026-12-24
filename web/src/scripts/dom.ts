export const make = <K extends keyof HTMLElementTagNameMap>(tag: K, cls = '', text = '') => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text) node.textContent = text;
  return node;
};

export const shape = (tag: string, attrs: Record<string, string | number>, text = '') => {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  if (text) node.textContent = text;
  return node;
};

const files = new Map<string, Promise<unknown>>();
/** Fetch a JSON file once, however many parts of the page need it. */
export const load = <T>(src: string): Promise<T> => {
  let file = files.get(src);
  if (!file) {
    file = fetch(src).then((res) => {
      if (!res.ok) throw new Error(`${res.status} ${src}`);
      return res.json();
    });
    file.catch(() => files.delete(src));
    files.set(src, file);
  }
  return file as Promise<T>;
};

/** The driver selected on this page, shared by the replay and every chart. */
let picked = '';
const watchers = new Set<(code: string) => void>();
export const getPick = () => picked;
export const setPick = (code: string) => {
  if (!code || code === picked) return;
  picked = code;
  for (const tell of watchers) tell(code);
};
export const onPick = (tell: (code: string) => void) => {
  watchers.add(tell);
  return () => watchers.delete(tell);
};
