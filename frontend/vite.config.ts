import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import type { ProxyOptions } from "vite";
import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

const port = process.env.AGENTLAB_SERVER_PORT ?? "8811";
if (!/^[0-9]+$/.test(port) || +port < 1 || +port > 65535) throw new Error("Invalid AGENTLAB_SERVER_PORT");
const local = {
  host: "127.0.0.1",
  strictPort: true,
  proxy: {
    "/api": {
      target: "http://127.0.0.1:" + Number(port),
      configure(proxy) {
        // 服务异常退出时上游只有 close，没有 end。显式结束浏览器端的 SSE。
        proxy.on("proxyRes", (upstream, request, response) => {
          if (request.url?.split("?")[0] !== "/api/events") return;
          upstream.once("close", () => {
            if (!upstream.complete && !response.destroyed) response.end();
          });
        });
      },
    } satisfies ProxyOptions,
  },
};

export default defineConfig({
  plugins: [react(), tailwindcss(), {
    name: "agentlab-notices",
    apply: "build",
    generateBundle() {
      for (const path of ["README.md", "openmausbot/LICENSE", "openmausbot/NOTICE",
        "openmausbot/LICENSING.md", "openmausbot/third_party/t3-code/LICENSE"]) {
        const fileName = "third_party/" + path;
        this.emitFile({ type: "asset", fileName, source: readFileSync(new URL("../" + fileName, import.meta.url)) });
      }
      // Vite 的依赖清单不包含仅由 CSS 引入的字体。
      for (const name of ["geist", "geist-mono", "inter"]) {
        const license = new URL("./node_modules/@fontsource-variable/" + name + "/LICENSE", import.meta.url);
        this.emitFile({ type: "asset", fileName: "third_party/fonts/" + name + "/LICENSE", source: readFileSync(license) });
      }
    },
  }],
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  build: { license: { fileName: "third_party/dependencies.md" } },
  server: { ...local, port: 5188 },
  preview: { ...local, port: 4188 },
  test: { include: ["src/**/*.test.ts", "src/**/*.test.tsx"] },
});
