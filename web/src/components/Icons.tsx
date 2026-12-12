import type { SVGProps } from "react";

type P = SVGProps<SVGSVGElement>;

function Base({ children, ...p }: P) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={2}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      width="1em"
      height="1em"
      {...p}
    >
      {children}
    </svg>
  );
}

export const Check = (p: P) => (
  <Base {...p}>
    <path d="M5 12.5l4.5 4.5L19 7.5" />
  </Base>
);
export const Cross = (p: P) => (
  <Base {...p}>
    <path d="M6 6l12 12M18 6L6 18" />
  </Base>
);
export const Question = (p: P) => (
  <Base {...p}>
    <path d="M9.2 9a3 3 0 015.6 1.2c0 2-2.8 2.4-2.8 4.3M12 18h.01" />
  </Base>
);
export const Dash = (p: P) => (
  <Base {...p}>
    <path d="M7 12h10" />
  </Base>
);
export const Pencil = (p: P) => (
  <Base {...p}>
    <path d="M4 20h4L19 9l-4-4L4 16v4zM13.5 6.5l4 4" />
  </Base>
);
export const Upload = (p: P) => (
  <Base {...p}>
    <path d="M12 16V4M7 9l5-5 5 5M5 20h14" />
  </Base>
);
export const Camera = (p: P) => (
  <Base {...p}>
    <path d="M4 8h3l2-3h6l2 3h3v11H4z" />
    <circle cx="12" cy="13" r="3.5" />
  </Base>
);
export const Spinner = ({ className = "", ...p }: P) => (
  <Base className={`animate-spin ${className}`} {...p}>
    <path d="M12 3a9 9 0 109 9" />
  </Base>
);
