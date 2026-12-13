export class ApiError extends Error {
  constructor(readonly code: string, message: string) { super(message); }
}

export async function api<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const response = await fetch("/api" + path, {
    cache: "no-store", signal: signal ?? AbortSignal.timeout(15000),
    ...(body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json", "X-AgentLab": "1" },
      body: JSON.stringify(body),
    }),
  });
  const data = await response.json();
  if (!response.ok) throw new ApiError(data.error?.code, data.error?.message ?? "请求失败");
  return data;
}
