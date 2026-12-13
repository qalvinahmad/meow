// Based on Aceternity UI's "Wispr Flow Text Animation", added with
//   npx shadcn@latest add @aceternity/wispr-flow-text-animation
// Changes: the path editor is gone, the curve is fitted to the page, and a second
// ribbon carries the cleaned-up text away on the right, as on wisprflow.ai.
import { useLayoutEffect, useRef, useState, type RefObject } from "react";

type Point = { x: number; y: number };
type Layout = { width: number; height: number; enter: Point; exit: Point; scale: number };

const SPEED = 55; // pixels per second
const SEPARATOR = "   ";

/** Raw text: in from the left edge, once around the loop, down into the cat. */
function incomingPath({ enter, scale }: Layout) {
  // Drawn on an 818 x 583 grid whose bottom-right corner is the cat.
  const p = (x: number, y: number) => `${enter.x + (x - 818) * scale} ${enter.y + (y - 583) * scale}`;
  return (
    `M${p(-60, 292)}C${p(120, 345)} ${p(300, 350)} ${p(400, 245)}` +
    `C${p(485, 155)} ${p(460, 0)} ${p(325, 0)}C${p(190, 0)} ${p(165, 190)} ${p(215, 290)}` +
    `C${p(290, 440)} ${p(560, 570)} ${p(818, 583)}`
  );
}

/** Clean text: out of the cat and up to the right edge. */
function outgoingPath({ exit, width }: Layout) {
  const span = width - exit.x + 60;
  const rise = Math.min(150, span * 0.27);
  const p = (x: number, y: number) => `${exit.x + x * span} ${exit.y - y * rise}`;
  return `M${p(0, 0)}C${p(0.3, 0.05)} ${p(0.5, 0.4)} ${p(0.68, 0.68)}S${p(0.92, 1)} ${p(1, 1)}`;
}

function useLayout(ref: RefObject<SVGSVGElement | null>, target: HTMLElement) {
  const [layout, setLayout] = useState<Layout | null>(null);
  useLayoutEffect(() => {
    const svg = ref.current!;
    const measure = () => {
      const page = svg.getBoundingClientRect(), cat = target.getBoundingClientRect();
      if (!page.width || !cat.width) return;
      const left = cat.left - page.left, top = cat.top - page.top;
      const enter = { x: left + cat.width * 0.28, y: top + cat.height * 0.64 };
      setLayout({
        width: page.width,
        height: page.height,
        enter,
        exit: { x: left + cat.width * 0.86, y: top + cat.height * 0.66 },
        scale: Math.min(0.85, Math.max(0.44, enter.x / 818)),
      });
    };
    const observer = new ResizeObserver(measure);
    observer.observe(svg);
    observer.observe(target);
    return () => observer.disconnect();
  }, [ref, target]);
  return layout;
}

function Marquee({ id, d, text, className, still }: { id: string; d: string; text: string; className: string; still: boolean }) {
  const ruler = useRef<SVGTextElement>(null);
  const [size, setSize] = useState({ text: 0, path: 0 });
  const unit = text + SEPARATOR;

  useLayoutEffect(() => {
    let current = true;
    const measure = () => {
      if (!current || !ruler.current) return;
      const path = document.getElementById(id) as unknown as SVGPathElement;
      setSize({ text: ruler.current.getComputedTextLength(), path: path.getTotalLength() });
    };
    measure();
    document.fonts.ready.then(measure);
    return () => { current = false; };
  }, [id, d, unit]);

  const copies = size.text ? Math.ceil(size.path / size.text) + 1 : 1;
  return (
    <>
      <text ref={ruler} className={className} xmlSpace="preserve" visibility="hidden">{unit}</text>
      <text className={className} dy=".34em" xmlSpace="preserve">
        <textPath href={`#${id}`} startOffset={-size.text}>
          {unit.repeat(copies)}
          {size.text > 0 && !still && (
            // Slides right by exactly one copy, so the loop has no visible seam.
            <animate key={size.text} attributeName="startOffset" from={-size.text} to={0} dur={`${size.text / SPEED}s`} repeatCount="indefinite" />
          )}
        </textPath>
      </text>
    </>
  );
}

export interface FlowTextProps {
  raw: string;
  clean: string;
  /** The element the text runs into and out of. */
  target: HTMLElement;
  still?: boolean;
}

export function FlowText({ raw, clean, target, still = false }: FlowTextProps) {
  const ref = useRef<SVGSVGElement>(null);
  const layout = useLayout(ref, target);
  const incoming = layout && incomingPath(layout);
  const outgoing = layout && outgoingPath(layout);
  return (
    <svg ref={ref} className="flow-svg" width="100%" height="100%" aria-hidden="true">
      {incoming && outgoing && (
        <>
          <path id="flow-in" d={incoming} fill="none" />
          <Marquee id="flow-in" d={incoming} text={raw} className="flow-raw" still={still} />
          <path id="flow-out" d={outgoing} className="flow-ribbon" />
          <Marquee id="flow-out" d={outgoing} text={clean} className="flow-clean" still={still} />
        </>
      )}
    </svg>
  );
}
