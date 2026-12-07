import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  transpilePackages: ["pixi.js"],
  async headers() {
    return [
      {
        source: "/(simulation|analytics|algorithms|training|)",
        headers: [
          {
            key: "Cache-Control",
            value: "no-store, must-revalidate",
          },
        ],
      },
    ];
  },
  async rewrites() {
    const rawHostPort = process.env.BACKEND_HOSTPORT;
    const backendUrl =
      process.env.BACKEND_URL ||
      (rawHostPort ? `http://${rawHostPort}` : "http://127.0.0.1:8000");
    return [
      {
        source: "/api/:path*",
        destination: `${backendUrl}/api/:path*`,
      },
    ];
  },
};

export default nextConfig;
