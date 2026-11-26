import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  async rewrites() {
    const destination = process.env.VERCEL
      ? "/api/index"
      : "http://127.0.0.1:8027/predict";
    return [{ source: "/predict", destination }];
  },
};

export default nextConfig;
