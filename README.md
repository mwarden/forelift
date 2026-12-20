# Forelift

*Foresight before you lift.*

Planning a workout on vacation or sizing up a gym before you join? Forelift turns gym photos into an illustrated equipment guide and a checklist for setting up a [MacroFactor Workouts gym profile](https://help.macrofactorapp.com/en/articles/300-set-up-your-gym-profiles).

Find a machine by its familiar name, see the corresponding MacroFactor entry, or tap another machine in the same room photo. The guide separates weights you can enter now from details to check on your next visit. You make the changes in MacroFactor yourself.

![Sample guide showing a highlighted flat bench and squat rack with close-ups](docs/gallery.webp)

## Try the demo without an API key

Run commands from the project root with Python 3.12 or later and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
uv sync --locked
uv run build_app --sample --serve
```

Open [the preview](http://127.0.0.1:8000/) and stop it with Ctrl+C. Try searching for **Power Rack** and then tap the bench in the room photo. Compare the 25 lb dumbbells in the gallery with the checklist. That size is inferred, so the checklist leaves it out.

The [sample inventory](src/gym_equipment/sample/equipment.json) and two original synthetic room images are included. The demo ignores local inventory and corrections. Every build, including the demo, replaces the generated site and summary. Rebuild your own guide before publishing it.

`uv sync` creates a project virtual environment in `.venv` using the pinned versions in `uv.lock`. If you prefer pip, create and activate a virtual environment with `python3 -m venv .venv` and `source .venv/bin/activate`, then run `python -m pip install .`. With that environment active, omit `uv run` from the commands below. Reinstall after source changes when using pip.

## Configure your gym

Copy the example and edit the local file.

```sh
cp .env.example .env
```

Environment variables override values in `.env`. Use one working directory per gym to keep inventories, photos, and corrections separate.

| Setting | Default | Purpose |
| --- | --- | --- |
| `GYM_NAME` | `Your Gym Name` | Title, checklist, summary, and browser progress |
| `PHOTOS_DIR` | `gym-photos` | Directory of original images, relative to the working directory or absolute |
| `OPENAI_API_KEY` | Empty | Used only for live identification |
| `OPENAI_MODEL` | `gpt-6.3-astra` | Vision model with Structured Outputs support |
| `UNITS` | `lb` | Preferred display units, either `lb` or `kg` |
| `CONCURRENCY` | `3` | Number of photos in progress at a time, from 1 to 32 |

For identification, create a project key in the [OpenAI API dashboard](https://platform.openai.com/api-keys) and check your [API billing settings](https://platform.openai.com/settings/organization/billing/overview). API usage is billed separately from ChatGPT. The command uses the first nonempty key from the environment, then `.env`, then a hidden terminal prompt. Leave the key blank in the file if you prefer entering it each time. Never share your key or include it in the website.

## Step 1 — Identify equipment

Place JPEG, PNG, WebP, or HEIC/HEIF images directly in `gym-photos/`. The command skips hidden files, symbolic links, and subdirectories. Include overlapping room views and closer shots of hard-to-read stack labels. Keep the original filenames and orientation after identification.

**A live run sends images and crops to OpenAI.** Only use photos you have permission to process. Review or redact sensitive details before running this step. Removing a photo from the website later does not undo an API request.

```sh
uv run identify_equipment --dry-run
uv run identify_equipment
```

The dry run validates settings and lists the selected filenames in processing order. It makes no API calls and requires no key. The second command writes `equipment.json` after completing and validating the inventory. The originals stay untouched.

| Option | Behavior |
| --- | --- |
| `--limit 3` | Process only the first three photos. A successful live run replaces the current inventory with this subset. |
| `--concurrency 2` | Override the configured concurrency for this run. Lower it if you hit rate limits. |
| `--audit-only` | Refresh visual audits. Reuse available detections and other valid checkpoints. Missing stages still run. |
| `--force` | Bypass all caches. Expect new API charges. |
| `--help` | Show the command reference. |

If interrupted, rerun the same command **without `--force` or `--audit-only`**. Successful stages are cached in `.work/` using photo content, instructions, schema, model settings, and stage inputs. Exact duplicates share processing. New images can require a new merge. Changing the gym name leaves detection results reusable.

Each merge batch reports whether it used a cached result or made an API request. If the model splits one weight set across several groups, the tool combines them locally. It keeps separate plate types, avoids adding counts across camera angles, and flags conflicting counts for a walk-through.

If a structured merge response fails an evidence check, the tool saves both the reason and the parsed result under `.work/rejected/merge/` and retries once. These files contain private observations. On a later run with matching inputs, the tool checks the normal cache first, then revalidates saved results before making another request. A recovered result must pass the same checks as a new response. Unfinished stages can still incur charges.

### Quality and cost

Budget for **two vision requests per unique uncached photo**, plus focused inspections of ambiguous markings and a visual merge. More than 64 sightings trigger smaller merge batches and final reconciliation. Retries can increase usage. Start with a small limit to gauge costs. The command reports cache hits, token usage, and estimated charges per stage. Estimates use the [default model's standard rates](https://developers.openai.com/api/docs/models/gpt-6.3-astra) and may differ from your bill. Other models report usage without a price estimate.

**Real-world example.** With the default settings (`gpt-6.3-astra`), Forelift processed nine gym photos and consolidated 184 sightings into 89 inventory items. The estimated total was **$8.22 across 36 API requests**, including two rejected merge responses.

| Run | API requests | Estimated cost |
| --- | ---: | ---: |
| Initial run through the interrupted second merge batch | 33 | $6.47 |
| Resumed run using all photo checkpoints and the first merge batch | 3 | $1.75 |
| **Total to complete the inventory** | **36** | **$8.22** |

The initial run reported merge costs in aggregate, so the exact cost without the two rejected responses is unknown. Photo resolution, visible equipment, overlap between views, and retries can all affect the total.

The default favors quality on crowded gym floors. Detection, visual auditing, and cross-photo matching use high reasoning effort. Auditing compares the original with numbered boxes and crops to catch missed or misplaced equipment. Focused reading uses medium effort because reasoning cannot recover a number that is absent from the pixels.

A smaller model such as [GPT-5.6 Terra](https://developers.openai.com/api/docs/models/gpt-5.6-terra), lower image detail, a single detection pass, or a text-only merge could reduce cost. The defaults preserve detail and give the model a second opportunity to catch mistakes. The model and effort choices have not been benchmarked on real gym photos. A model override must support the relevant [image inputs](https://developers.openai.com/api/docs/guides/images-vision), reasoning options, and [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs).

## Step 2 — Build the guide

```sh
uv run build_app
uv run build_app --serve
```

Either command builds the site offline from the inventory and the photos. The second also starts a localhost preview. Use `--port 8080` for another port. No credentials, hosted database, or frontend build tools are required.

- **Gallery** groups equipment by function. Search by name, brand, or MacroFactor entry. Select the full photo to explore nearby equipment or the close-up to enlarge it.
- **Checklist** follows the app's category and row order. Copy a plain-text entry guide or print the list. Uncertain matches are labeled. Several machines can share one app entry, and one plate collection can require separate bumper and conventional plate entries.
- **Verify in person** lists specific checks with photos. If a stack is unreadable, try **Scan with AI** in the machine editor or inspect the labels yourself.

Each browser saves checklist and verification progress separately for that gym and site address. Unchanged instructions keep their progress across rebuilds. Checking off a task does not edit the inventory or sync to another device.

The [catalog](src/gym_equipment/catalog.json) records 274 names across 13 app categories reviewed on December 20, 2026. App versions can differ. **Set Qty** appears only for dumbbells and bumper plates, where the editor was verified. **Edit Base Weight** and **Edit Inventory** remain manual follow-ups. Stack ranges use **Range Start**, **Range End**, and **Increment**. Printed units are retained, with approximate conversions labeled separately. Inferred sizes never enter the actionable weight list.

## Apply corrections without another API call

In the project root, copy [`corrections.json.example`](corrections.json.example) to `corrections.json` alongside `equipment.json`. Git ignores the local copy.

```sh
cp -n corrections.json.example corrections.json
```

The example shows how to confirm a cable machine's mapping and stack and replace an inferred dumbbell weight with a verified pair. **Replace or remove both sample entries before rebuilding your own guide.** Use item IDs from your `equipment.json` as keys under `items`. Use IDs from the [catalog](src/gym_equipment/catalog.json) for `catalog_id`. To exclude photos, list their filenames in `exclude_photos`, for example `["room-01.jpg"]`.

Run `uv run build_app --serve` again. The builder replaces only the top-level item fields you specify. When editing a list or the stack, supply the entire replacement value. Keep unresolved checks and remove resolved ones. A manually verified weight can use `{"value": 25, "unit": "lb", "count": 2, "source": "confirmed"}`.

For visual corrections, copy the item's `sightings` array and edit the relevant `bbox` or optional `polygon`. Keep the same photo and detection IDs. Coordinates are percentages of the upright image measured from the top left. The rectangle uses `x`, `y`, `width`, and `height`. A polygon is an ordered list of `[x, y]` points. To select a different view, set `best_photo` and optionally `best_detection_id`. Summary fields such as the top-level `bbox` are derived from the sightings.

Corrections survive identification runs. Review warnings if IDs change when a machine is split into variants or remapped. A missing item ID causes that correction to be skipped. Stale photo exclusions stop the build for review.

## Files and public hosting

| Path | Contents |
| --- | --- |
| `src/gym_equipment/` | Commands, models, processing stages, catalog, site templates, and sample |
| `tests/` | Mocked API, image, builder, command, catalog, and browser tests |
| `equipment.json` | Local inventory, evidence, and source photo references |
| `equipment-summary.md` | Local report with counts, checks, uncertainty, and highlight methods |
| `dist/` | Generated static site and metadata-free WebP derivatives |
| `.work/` | Local checkpoints, which may contain private observations |

The optional [Cloudflare Workers Static Assets](https://developers.cloudflare.com/workers/static-assets/) configuration points only at `dist/`. The builder creates a clean site and a [Wrangler asset allowlist](https://developers.cloudflare.com/workers/static-assets/binding/) for that build. Keep other files out of this directory. The builder refuses to replace a directory containing unexpected files.

**Hosting this site makes the displayed gym name, room photos, crops, and equipment details public.** Review the preview, including backgrounds and bystanders. Add original filenames to `exclude_photos` to omit them from every generated image. The builder uses another eligible sighting when available. Otherwise it shows the item without a photo. There is no automated face blur or access control.

For hosting, choose your own Worker name in `wrangler.jsonc`, build locally, inspect the output, and publish the static assets from your machine using your own Cloudflare account. Publishing is a separate manual operation. The builder never uploads the site. Keep originals, API keys, local configurations, corrections, and inventories out of Git and outside `dist/`. If you change the photo directory, add it to your local Git exclusions.

## Development

```sh
uv sync --locked
uv run playwright install chromium
uv run pytest -q
uv run ruff check
uv run ruff format --check
```

Tests use mock API responses and synthetic images. To reuse an existing Chromium installation, set `PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH` to its executable. Browser tests skip if the managed browser is absent and no override is supplied.

See the [implementation plan](docs/PLAN.md) for design decisions. This independent project is distributed under the [MIT license](LICENSE).
