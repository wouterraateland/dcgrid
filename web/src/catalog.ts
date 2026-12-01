// The demo's scenes as the menu lists them: the library's presets, then the showcase scenes.
import { SHOWCASE, type ShowcaseScene } from "./showcase.ts";

export interface CatalogEntry {
  /** In URLs and thumbnail file names. */
  slug: string;
  title: string;
  text: string;
  /** A preset scene (its index in dcgrid.scenes), or a showcase scene. */
  preset?: number;
  showcase?: ShowcaseScene;
}

export const slug = (title: string) => title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");

const PRESET_TEXT: Record<string, string> = {
  "Sphere obstacle": "Smoke rises from a disk at the floor around a sphere; the adaptive grid refines along the swirling wake.",
  Wildfire: "Weather extension: a fire spreads over the hills, its heat lifting ash and smoke into the wind.",
  "Clouds over mountains": "Weather extension: moist air rises over mountains and condenses into clouds, ice and rain.",
};

/** The presets the menu lists (the library's others serve the showcase scenes and the tests). */
const LISTED_PRESETS = new Set(Object.keys(PRESET_TEXT));

/** The listed presets (by their names in dcgrid.scenes), then the showcase scenes. */
export function catalog(presets: readonly string[]): CatalogEntry[] {
  return [
    ...presets
      .map((title, preset) => ({ slug: slug(title), title, text: PRESET_TEXT[title] ?? "", preset }))
      .filter((e) => LISTED_PRESETS.has(e.title)),
    ...SHOWCASE.map((showcase) => ({ slug: slug(showcase.title), title: showcase.title, text: showcase.text, showcase })),
  ];
}

/** The thumbnail of an entry (public/thumbnails, written by scripts/thumbnails.ts). */
export const thumbnailUrl = (entry: CatalogEntry) => `${import.meta.env?.BASE_URL ?? "./"}thumbnails/${entry.slug}.png`;
