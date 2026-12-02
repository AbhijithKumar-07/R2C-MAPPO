import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "-apple-system", "BlinkMacSystemFont", "sans-serif"],
        mono: ["JetBrains Mono", "monospace"],
      },
      colors: {
        studio: {
          bg: "#101114",
          panel: "#16171b",
          header: "#131417",
          card: "#1c1d22",
          border: "#26282e",
          "border-light": "#343740",
          text: "#e2e8f0",
          muted: "#64748b",
          accent: "#22c55e",
          cyan: "#06b6d4",
          blue: "#3b82f6",
          purple: "#a855f7",
          orange: "#f97316",
        },
      },
    },
  },
  plugins: [],
};

export default config;
