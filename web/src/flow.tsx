import { createRoot } from "react-dom/client";
import { FlowText } from "@/blocks/wispr-flow-text-animation";

const root = createRoot(document.getElementById("flow")!);
const target = document.getElementById("cat")!;
const calm = matchMedia("(prefers-reduced-motion: reduce)");

export function renderFlow(raw: string, clean: string) {
  root.render(<FlowText raw={raw} clean={clean} target={target} still={calm.matches} />);
}
