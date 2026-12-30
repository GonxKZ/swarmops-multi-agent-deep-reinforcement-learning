/** What the page has under a selector. If it is not there, or is something else, the page and the program differ. */
export function find<T extends Element>(root: ParentNode, selector: string, type: abstract new () => T): T {
  const found = root.querySelector(selector);
  if (!(found instanceof type)) throw new Error(`the page has no ${selector}`);
  return found;
}

/** An element with a text. What comes from a file only gets into the page through here, so it is never markup. */
export function element<K extends keyof HTMLElementTagNameMap>(
  name: K,
  text = "",
  className = "",
): HTMLElementTagNameMap[K] {
  const made = document.createElement(name);
  made.textContent = text;
  if (className !== "") made.className = className;
  return made;
}

/** Writes a text only if it is another one, so that nobody hears the same twice. */
export function write(node: Node, text: string): void {
  if (node.textContent !== text) node.textContent = text;
}
