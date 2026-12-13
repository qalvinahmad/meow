import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { headingMarkup } from "./src/heading.js";

export default defineConfig({
  plugins: [
    react(),
    {
      // Put the Indonesian headings into the HTML so they show before any script runs.
      name: "headings",
      transformIndexHtml: (html) =>
        html.replace(/(<[^>]*data-h="(\w+)"[^>]*>)[^<]*/g, (_, tag, key) => tag + headingMarkup(key, "id")),
    },
  ],
  resolve: { alias: { "@": new URL("./src", import.meta.url).pathname } },
});
