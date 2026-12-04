// The parts of node:assert/strict the tests use, for running them in a browser (see index.html)
export class AssertionError extends Error {
  constructor(message) {
    super(message);
    this.name = "AssertionError";
  }
}

const show = (v) => {
  try {
    return typeof v === "string" ? JSON.stringify(v) : String(JSON.stringify(v) ?? v).slice(0, 200);
  } catch {
    return String(v);
  }
};
const fail = (message, fallback) => {
  if (message instanceof Error) throw message;
  throw new AssertionError(message ?? fallback);
};

function deepEqualValues(a, b) {
  if (Object.is(a, b)) return true;
  if (typeof a !== "object" || typeof b !== "object" || a === null || b === null) return false;
  if (Object.getPrototypeOf(a) !== Object.getPrototypeOf(b)) return false;
  if (ArrayBuffer.isView(a)) return a.length === b.length && Array.prototype.every.call(a, (x, i) => Object.is(x, b[i]));
  const ka = Object.keys(a), kb = Object.keys(b);
  return ka.length === kb.length && ka.every((k) => Object.prototype.hasOwnProperty.call(b, k) && deepEqualValues(a[k], b[k]));
}

// Whether an error matches throws/rejects' expectation: a function returning true, a class, a RegExp or an object of properties
function matches(error, expected) {
  if (expected === undefined) return true;
  if (expected instanceof RegExp) return expected.test(String(error?.message ?? error));
  if (typeof expected === "function") {
    if (expected.prototype !== undefined && error instanceof expected) return true;
    if (Error.isPrototypeOf(expected) || expected === Error) return false;
    return expected(error) === true;
  }
  if (typeof expected === "object") return Object.keys(expected).every((k) => deepEqualValues(error?.[k], expected[k]) || (expected[k] instanceof RegExp && expected[k].test(error?.[k])));
  return false;
}

function assert(value, message) {
  ok(value, message);
}
export function ok(value, message) {
  if (!value) fail(message, `Expected a truthy value, got ${show(value)}`);
}
export function equal(actual, expected, message) {
  if (!Object.is(actual, expected)) fail(message, `Expected ${show(actual)} to equal ${show(expected)}`);
}
export function notEqual(actual, expected, message) {
  if (Object.is(actual, expected)) fail(message, `Expected ${show(actual)} not to equal ${show(expected)}`);
}
export function deepEqual(actual, expected, message) {
  if (!deepEqualValues(actual, expected)) fail(message, `Expected ${show(actual)} to deep-equal ${show(expected)}`);
}
export function throws(fn, expected, message) {
  if (typeof expected === "string") [message, expected] = [expected, undefined];
  try {
    fn();
  } catch (e) {
    if (!matches(e, expected)) fail(message, `The error did not match: ${e?.message ?? e}`);
    return;
  }
  fail(message, "Missing expected exception");
}
export async function rejects(promiseOrFn, expected, message) {
  if (typeof expected === "string") [message, expected] = [expected, undefined];
  try {
    await (typeof promiseOrFn === "function" ? promiseOrFn() : promiseOrFn);
  } catch (e) {
    if (!matches(e, expected)) fail(message, `The rejection did not match: ${e?.message ?? e}`);
    return;
  }
  fail(message, "Missing expected rejection");
}

Object.assign(assert, { ok, equal, notEqual, deepEqual, strictEqual: equal, deepStrictEqual: deepEqual, throws, rejects, AssertionError });
export default assert;
