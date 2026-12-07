import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        sans: ["var(--font-sans)", "-apple-system", "BlinkMacSystemFont", "sans-serif"],
        mono: ["var(--font-mono)", "monospace"],
      },
      colors: {
        ink: {
          canvas: "#f5f7fa",
          surface: "#ffffff",
          raised: "#eceff4",
          primary: "#111827",
          secondary: "#4b5565",
          muted: "#6b7487",
          accent: "#1d4ed8",
          "accent-hover": "#1e40af",
          positive: "#16a34a",
          negative: "#dc2626",
          warning: "#d97706",
        },
      },
      transitionTimingFunction: {
        unslop: "cubic-bezier(0.22, 1, 0.36, 1)",
      },
    },
  },
  plugins: [],
};

export default config;
