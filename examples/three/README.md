# three.js example

Smoke from the [`dcgrid`](../../js) package composited into a three.js scene ([src/main.ts](src/main.ts)): a torus knot stands in a plume, hidden by the smoke in front of it and hiding the smoke behind it.

- three.js renders on dcgrid's device (`new WebGPURenderer({ device })`) into a render target with a depth texture.
- dcgrid raymarches the smoke with three's camera as a matrix (`camera.matrixWorld × camera.projectionMatrixInverse`), stopping its rays at three's depth (`render(..., { depth })`), into a premultiplied `rgba16float` texture.
- A small pass draws the smoke over the scene into the canvas.

```sh
npm install   # links ../../js; build it first with `npm run build --prefix ../../js`
npm run dev
```
