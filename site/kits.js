// Drawn shirts for the Planner page: each club's colours and pattern, without badges or sponsors.
// Update CLUBS when clubs are promoted or a home kit changes; a club that isn't listed gets a plain grey shirt.
"use strict";

const Kits = (() => {
  // body, sleeves, trim, and any pattern: [kind, colours]. 2026/27 home shirts.
  const CLUBS = {
    ARS: ["#e0202a", "#ffffff", "#ffffff"],
    AVL: ["#5c1a33", "#a9cdec", "#a9cdec"],
    BOU: ["#d3202a", "#d3202a", "#151515", ["stripes", "#151515"]],
    BRE: ["#ffffff", "#d0202a", "#151515", ["stripes", "#d0202a"]],
    BHA: ["#1767c0", "#1767c0", "#ffffff", ["pinstripes", "#ffffff"]],
    CHE: ["#1c3d9e", "#1c3d9e", "#1c3d9e"],
    COV: ["#ffffff", "#2f7fc4", "#2f7fc4", ["stripes", "#2f7fc4"]],
    CRY: ["#ffffff", "#ffffff", "#c4122e", ["sash", "#c4122e", "#1b458f"]],
    EVE: ["#1f3f9f", "#1f3f9f", "#ffffff"],
    FUL: ["#ffffff", "#ffffff", "#151515"],
    HUL: ["#f0a01e", "#f0a01e", "#151515", ["stripes", "#151515"]],
    IPS: ["#1b3f94", "#1b3f94", "#ffffff"],
    LEE: ["#ffffff", "#ffffff", "#1d428a", ["hoops", "#e8c22a", "#3f74c4"]],
    LIV: ["#b0122e", "#b0122e", "#ffffff"],
    MCI: ["#93c8ec", "#93c8ec", "#ffffff"],
    MUN: ["#c8102e", "#c8102e", "#151515"],
    NEW: ["#ffffff", "#151515", "#151515", ["stripes", "#151515"]],
    NFO: ["#d32433", "#d32433", "#ffffff"],
    TOT: ["#ffffff", "#ffffff", "#132257"],
    SUN: ["#ffffff", "#d9202b", "#151515", ["stripes", "#d9202b"]],
  };
  const KEEPER = ["#8bc53f", "#6fa52e", "#2f4d12"];
  const UNKNOWN = ["#a9afba", "#a9afba", "#ffffff"];
  const upright = (xs, width, colour) => xs.map((x) => `<rect x="${x}" width="${width}" height="60" fill="${colour}"/>`).join("");
  const PATTERNS = {
    stripes: (colour) => upright([20, 29.5, 39], 5, colour),
    pinstripes: (colour) => upright([20.5, 26, 31.5, 37, 42.5], 1, colour),
    hoops: (one, two) => [18, 25, 32, 39, 46, 53].map((y, i) => `<rect y="${y}" width="64" height="1.3" fill="${i % 2 ? two : one}"/>`).join(""),
    sash: (one, two) => `<path d="M17 6 L23 6 L50 46 L50 55Z" fill="${one}"/><path d="M16 11 L17 6 L50 55 L46 57Z" fill="${two}"/>`,
  };
  const BODY = "M21 5 Q32 13 43 5 L48 8 L48 57 Q32 60 16 57 L16 8Z";
  let drawn = 0;  // each shirt clips its pattern with its own id

  function svg(club, pos) {
    const [body, sleeves, trim, pattern] = pos === "G" ? KEEPER : CLUBS[club] || UNKNOWN;
    const clip = `kit-${drawn++}`;
    const marks = pattern ? PATTERNS[pattern[0]](...pattern.slice(1)) : "";
    return `<svg class="pl-kit" viewBox="0 0 64 60" aria-hidden="true"><clipPath id="${clip}"><path d="${BODY}"/></clipPath>` +
      `<g stroke="#000" stroke-opacity=".33" stroke-width=".8" stroke-linejoin="round"><path d="M17 7 L3 18 L9 31 L17 26Z" fill="${sleeves}"/>` +
      `<path d="M47 7 L61 18 L55 31 L47 26Z" fill="${sleeves}"/><path d="${BODY}" fill="${body}"/></g>` +
      `<g clip-path="url(#${clip})">${marks}<path d="M40 0H64V60H44Z" fill="#000" opacity=".08"/></g>` +
      `<g fill="none" stroke="${trim}"><path d="M21 5 Q32 14 43 5" stroke-width="3"/>` +
      `<path d="M5 22 L9 31 L12 29M59 22 L55 31 L52 29" stroke-width="1.6"/></g></svg>`;
  }

  return { svg, CLUBS };
})();
