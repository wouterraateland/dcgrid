// node:test's test() for the browser: collects tests, which run() then runs in order (see index.html)
const tests = [];

export function test(name, fn) {
  tests.push({ name, fn });
}

/** Runs the collected tests one at a time; onResult gets { name, ok, ms, error } after each. */
export async function run(onResult = () => {}) {
  const results = [];
  for (const { name, fn } of tests) {
    const t0 = performance.now();
    let error = null;
    try {
      await fn();
    } catch (e) {
      error = `${e?.name ?? "Error"}: ${e?.message ?? e}`;
    }
    const result = { name, ok: error === null, ms: Math.round(performance.now() - t0), error };
    results.push(result);
    onResult(result);
  }
  return results;
}
