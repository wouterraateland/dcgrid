# Showcase

Four scenes that use the [`dcgrid`](../../js) package beyond a preset scene ([src/scenes.ts](src/scenes.ts)):

- **Campfire**: a temperature field (an extra scalar with buoyancy) that glows through a color ramp, a flickering point light inside the smoke, and sources moved every frame (`setSource`, `placeSource`, `emissionField`, `lights`).
- **Two domains, one image**: two simulations placed in one world, one of them rotated, drawn together front to back and shadowing each other (`dcgrid.renderMulti`, `domainPosition`, `domainRotation`).
- **Smoke ring**: a vortex ring set as initial conditions on the adaptive grid, with a slice that shows the cells it refines (`setFields`, `criterionWeights`, the `cell_size` channel).
- **Branching from a checkpoint**: one run saved and loaded into three simulations that continue with different crosswinds (`saveState`, `loadState`).

```sh
npm install   # links ../../js; build it first with `npm run build --prefix ../../js`
npm run dev
```

Each scene compiles its simulations' pipelines when it starts, which takes several seconds.
