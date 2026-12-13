import { headings } from "./headings.js";

/** A heading drawn in Coolvetica, with the real text kept for search and screen readers. */
export function headingMarkup(key, lang) {
  const { text, em, box, d } = headings[key][lang] ?? headings[key].id;
  return `<span class="sr">${text}</span><svg class="outline" viewBox="${box}" style="width:${em}em" aria-hidden="true"><path d="${d}"/></svg>`;
}
