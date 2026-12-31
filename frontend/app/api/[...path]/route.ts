// Proxies browser calls to the FastAPI backend, so only the frontend port is exposed
// and BACKEND_URL is read at runtime (works with the same image in any environment).
const BACKEND = process.env.BACKEND_URL ?? "http://localhost:8000";

async function proxy(req: Request, { params }: { params: Promise<{ path: string[] }> }) {
  const { path } = await params;
  const url = `${BACKEND}/${path.join("/")}${new URL(req.url).search}`;
  try {
    const res = await fetch(url, {
      method: req.method,
      headers: { "Content-Type": "application/json" },
      body: req.method === "GET" ? undefined : await req.text(),
      cache: "no-store",
    });
    const headers = new Headers({ "Content-Type": res.headers.get("content-type") ?? "application/json" });
    const disposition = res.headers.get("content-disposition");
    if (disposition) headers.set("Content-Disposition", disposition);
    return new Response(await res.text(), { status: res.status, headers });
  } catch {
    return Response.json({ detail: `Backend unreachable at ${BACKEND}` }, { status: 502 });
  }
}

export const GET = proxy;
export const POST = proxy;
export const dynamic = "force-dynamic";
