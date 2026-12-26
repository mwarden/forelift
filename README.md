# Forelift

*Foresight before you lift.*

Planning a workout on vacation or sizing up a gym before you join? Forelift turns gym photos into an illustrated equipment guide and a checklist for setting up a [MacroFactor Workouts gym profile](https://help.macrofactorapp.com/en/articles/300-set-up-your-gym-profiles).

Search by exercise or equipment name, see the corresponding MacroFactor entry, or tap another machine in the same room photo. The guide shows what you can plan around before you arrive. A rack of dumbbells can establish availability even if none of the weight markings are readable. You make the changes in MacroFactor yourself.

![Sample guide showing a highlighted flat bench and squat rack with close-ups](docs/gallery.webp)

## Preview the existing guide

Run `./serve` from the project root to preview the site already in `dist/`. It uses `python3` and skips the build. Open the localhost link printed in your terminal and press Ctrl+C to stop the server.

Use `./serve --port 8080` to choose another port. To regenerate the guide and preview it in one step, run `uv run build_app --serve`.

## Try the demo without an API key

Run commands from the project root with Python 3.12 or later and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
uv sync --locked
uv run build_app --sample --serve
```

Open [the preview](http://127.0.0.1:8000/) and stop it with Ctrl+C. Open **Exercise availability** and follow **Lat pulldown** to see how a confirmed exercise can have a tentative catalog match. Try searching for **Power Rack** and then tap the bench in the room photo. In **Checklist**, try **Needs setup** to see why the inferred 25 lb dumbbells stay out of the weight list. Then open **To review** and accept the sample lat pulldown to reveal its recorded stack range. You can undo that choice.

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
| `CONCURRENCY` | `3` | Maximum concurrent photo jobs or station reviews, from 1 to 32 |

For identification, create a project key in the [OpenAI API dashboard](https://platform.openai.com/api-keys) and check your [API billing settings](https://platform.openai.com/settings/organization/billing/overview). API usage is billed separately from ChatGPT. The command uses the first nonempty key from the environment, then `.env`, then a hidden terminal prompt. Leave the key blank in the file if you prefer entering it each time. Never share your key or include it in the website.

## Step 1 — Identify equipment

Place JPEG, PNG, WebP, or HEIC/HEIF images directly in `gym-photos/`. The command skips hidden files, symbolic links, and subdirectories. Use whatever views are available. Reflections and overlapping room views can supply additional angles. Keep the original filenames and orientation after identification.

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
| `--benchmark` | Save the current inventory and compare a new identification run on the same photos. |
| `--force` | Bypass all caches. Expect new API charges. |
| `--help` | Show the command reference. |

If interrupted, rerun the same command **without `--force` or `--audit-only`**. Successful stages are cached in `.work/` using photo content, instructions, schema, model settings, and stage inputs. Exact duplicates share processing. New images can require a new merge. Changing the gym name leaves detection results reusable.

Each merge batch reports whether it used a cached result or made an API request. If the model splits one weight set across several groups, the tool combines them locally. It keeps separate plate types, avoids adding counts across camera angles, and flags conflicting counts for a walk-through.

If a merge, station, visual check, or consistency response fails an evidence check, the tool saves both the reason and the parsed result under `.work/rejected/<stage>/` and retries once. These files contain private observations. On a later run with matching inputs, the tool checks the normal cache first, then revalidates saved results before making another request. A recovered result must pass the same checks as a new response. Unfinished stages can still incur charges.

### How identification works

1. **Survey the scene.** Inspect the full photo and overlapping regions independently. The audit compares their findings against the original, a numbered overlay, and close-ups. It accounts for mirrors and repeated objects. A separate pass revisits potentially readable markings.
2. **Reconcile views.** Compare room layouts, landmarks, and crops across photos. Group angles of a physical station together, preserve distinct exercise positions, and exclude incidental storage. A possible extra item cannot erase a clear sighting.
3. **Inspect machines.** Review every selectorized, plate-loaded, and cable station group, plus unclear racks, benches, platforms, and cardio stations. The first review sees the room and enlarged crops for all angles without earlier guesses. It traces contact points, pivots, cables, and resistance paths. The next compares the evidence with the catalog. A plausible alternative stays separate from the leading match.
4. **Double-check questionable sightings.** An independent reviewer sees the room, a wider crop, and an enlarged detail without the proposed equipment name. It checks whether a partial shape continues into wall trim, glare, furniture, or a reflection. Excluding a challenged item as an artifact requires agreement from both reviewers. Obscured equipment can stay in the guide without a catalog match.
5. **Check the final inventory.** Compare the earlier findings with the working parts, catalog, and original photos. When a revised identification changes the equipment type, Forelift can replace or withdraw the old match, remove obsolete alternatives, and rebuild its setup questions. A bench behind a press should not inherit the press's starting resistance. The item ID stays stable through this review.

Equipment identity, availability, and profile settings are separate decisions. For example, a seat, thigh pads, and an overhead cable may establish a lat pulldown while the weight stack is unreadable. Only visible evidence supports an exact weight, brand, or stack range. Exercise suggestions are informational. Equipment missing from the photos may still be available at the gym.

### Compare two runs

With an existing `equipment.json`, run `uv run identify_equipment --benchmark`. This is a live run with normal caching. Forelift checks the filenames and available photo fingerprints, saves the previous inventory under `.work/baselines/<digest>/`, and replaces `equipment.json` only on success. If interrupted, repeat the same command. Rebuild the guide after it finishes.

Both inventories use the current scoring rules before manual corrections. The benchmark counts distinct MacroFactor entries. **Ready for profile entry** means a confirmed entry has the information needed for its editor. **Need configuration** includes missing weights, settings, and conflicting configurations. Weight-stack coverage includes cable stations and breaks out the **Pin Loaded Machines** category separately.

The report lists changed catalog matches and confidence changes for equipment with shared photo evidence. **No longer listed** flags items whose ID and sightings disappeared. A merge that preserves the sightings does not count as a removal. Review changes against the photos before deciding whether a missing item was a false positive.

The benchmark counts all recorded verification questions, including deferred settings. The guide shows which ones are actionable. Older inventories may lack condition or exercise data. Legacy questions that combined identification with a stack reading now count as two tasks.

For a different gym, start with a fresh inventory. Run the installed commands from a separate working directory with its own `.env` and `PHOTOS_DIR`. Relative photo paths start in that directory. This keeps the two gyms’ inventories, caches, corrections, and sites separate. Use `--benchmark` on subsequent runs with the same photos.

### Quality and cost

Budget for two full-photo requests per unique uncached image, **up to nine independent regional requests per photo**, focused label inspections, and a visual merge. Each reviewed station group adds **two requests**. The final consistency review adds one request per batch of up to 20 items, usually capped at 64 sightings to keep related views together. Batches with questionable sightings add one independent visual check each. For a 1360 × 1020 photo, Forelift surveys four overlapping regions. Very small images skip tiling. More than 64 sightings trigger smaller merge batches and final reconciliation. Retries can increase usage.

The command reports cache hits, token usage, and estimated charges per stage. Estimates use the [default model's standard rates](https://developers.openai.com/api/docs/models/gpt-6.3-astra) and may differ from your bill. Other models report usage without a price estimate.

**Processing each of two real gyms cost an estimated $20** with the default settings (`gpt-6.3-astra`, concurrency 3). The nine-photo gym had more sightings than the twelve-photo gym, so photo count alone was a poor predictor of cost.

| Gym | Photos | Sightings | Station reviews | Final items | API requests | Full estimate | Per photo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | 9 | 183 | 30 | 71 | 127 | $20.17 | $2.24 |
| Second | 12 | 119 | 32 | 57 | 166 | $20.22 | $1.68 |

These full estimates combine the original cost of the reused stages with the latest visual checks and consistency review. They exclude superseded reviews and include one consistency retry per gym. The latest benchmarks alone cost **$2.65 and $2.33**, respectively. Totals use the stage estimates before rounding to cents.

**First gym.** The benchmark reused 116 responses and made 11 new requests. The independent visual check examined 17 questionable items across five batches.

| Stage | API requests | Input tokens | Output tokens | Estimated cost |
| --- | ---: | ---: | ---: | ---: |
| Full-photo detection | 9 | 26,076 | 55,981 | $2.45 |
| Regional surveys | 34 | 126,640 | 104,778 | $5.20 |
| Visual audit | 9 | 165,938 | 45,157 | $3.13 |
| Cross-photo merge | 4 | 197,710 | 29,666 | $2.72 |
| Station mechanics | 30 | 112,664 | 12,467 | $1.40 |
| Catalog comparison | 30 | 336,950 | 10,321 | $2.61 |
| Independent visual check | 5 | 46,265 | 1,620 | $0.43 |
| Consistency review | 6 | 224,187 | 20,725 | $2.22 |
| **Total** | **127** | **1,236,430** | **280,715** | **$20.17** |

**Second gym.** The benchmark reused 158 responses and made eight new requests. The independent visual check examined 11 questionable items across three batches. Neither gym produced readable weight values or complete stack ranges.

| Stage | API requests | Input tokens | Output tokens | Estimated cost |
| --- | ---: | ---: | ---: | ---: |
| Full-photo detection | 12 | 33,116 | 58,142 | $2.59 |
| Regional surveys | 48 | 159,052 | 81,899 | $4.55 |
| Visual audit | 12 | 188,118 | 45,455 | $3.32 |
| Focused inspection | 19 | 28,731 | 996 | $0.27 |
| Cross-photo merge | 3 | 181,038 | 24,297 | $2.38 |
| Station mechanics | 32 | 115,614 | 19,531 | $1.71 |
| Catalog comparison | 32 | 354,434 | 19,024 | $3.07 |
| Independent visual check | 3 | 30,390 | 882 | $0.28 |
| Consistency review | 5 | 184,749 | 21,303 | $2.05 |
| **Total** | **166** | **1,275,242** | **271,529** | **$20.22** |

An earlier version processed the first gym's photos for an estimated **$8.22 across 36 requests**, including two rejected merge responses. That version lacked regional surveys, individual station reviews, and the final consistency review. The cost per photo varies with resolution, equipment density, overlap between views, and retries.

The default uses high reasoning effort for surveys, audits, merging, station reviews, independent visual checks, and the consistency review. Focused reading uses medium effort because reasoning cannot recover a number that is absent from the pixels. A model override must support the relevant [image inputs](https://developers.openai.com/api/docs/guides/images-vision), reasoning options, and [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs).

## Step 2 — Build the guide

```sh
uv run build_app
uv run build_app --serve
```

Either command builds the site offline from the inventory and the photos. The second also starts a localhost preview. Use `--port 8080` for another port. Use `./serve` to preview an existing build. No credentials, hosted database, or frontend build tools are required.

### Set up a MacroFactor profile

Start in **Checklist**. Each filter preserves MacroFactor’s category and entry order.

| View | What to do |
| --- | --- |
| **Ready** | Enter these items in MacroFactor. The photos support the match and its settings, or you accepted the match and Forelift has the settings. |
| **Needs setup** | Inspect a close-up or choose **Check settings** for missing weights, stack ranges, quantities, or other settings. |
| **To review** | Compare tentative matches with their source photos. Unmatched and unavailable equipment also appears here. |
| **Confirmed** | See all matches backed by clear photo evidence, including those that still need settings. |
| **All** | Browse the entire checklist in one pass. |

**Accept match** moves a candidate into **Ready** or **Needs setup**. If several machines could supply the same entry, choose the specific machine you checked. Its settings stay separate from the others. The original confidence label stays visible alongside **Accepted here**. Use **Undo acceptance** to return it to review. Checking off a review only records progress.

**Verify in person** opens with **Profile setup** when settings need attention. **Identify equipment** links to candidate entries. **Optional** covers extra capabilities, such as whether a medicine ball is suitable for slams. If a stack is unreadable, try **Scan with AI** in the machine editor or inspect the labels yourself.

The navigation count covers all active questions. Settings for tentative matches stay hidden until you accept them. The local `equipment-summary.md` lists deferred settings separately, including those for equipment that still needs a catalog match or a return to service. Use [corrections](#apply-corrections-without-another-api-call) to record a different match or add verified settings.

### Inspect the photo evidence

**Gallery** groups equipment by function. **Identification** describes the physical object. Each MacroFactor entry has its own match label. **Probable** means one candidate has stronger support. **Possible** means competing explanations remain open. **Unmatched** means the photos do not establish a catalog entry. One plate collection can support both conventional and bumper plate entries with different confidence levels.

Search by equipment name, brand, MacroFactor entry, or exercise. Select the room photo to explore nearby equipment or the close-up to enlarge it. **Exercise availability** lists representative exercises and their supporting equipment when the inventory includes that evidence.

**Equipment condition** appears on cards, in the checklist and its copied text, and in the Markdown summary. “2 seen · 1 marked unavailable” describes the photos. The other unit may still need a check. If all observed units for an entry are marked unavailable, the guide recommends leaving it off. A rebuild can recover explicit out-of-order labels in older inventories. Run identification again for a full condition review.

**Progress and accepted matches** stay in this browser for the gym and site address. Clipboard and print output follow the visible rows. Progress and **Reset** cover the selected filter, including completed rows hidden by the switch. Reset leaves accepted matches in place. A rebuild invalidates progress when instructions change and clears acceptance if the identification evidence changes. Browser choices never edit the inventory or sync to another device.

The [catalog](src/gym_equipment/catalog.json) records 274 names across 13 app categories reviewed on December 20, 2026. App versions can differ. **Set Qty** appears only for dumbbells and bumper plates, where the editor was verified. **Edit Base Weight** and **Edit Inventory** remain manual follow-ups. Stack ranges use **Range Start**, **Range End**, and **Increment**. Printed units are retained, with approximate conversions labeled separately. Inferred sizes never enter the actionable weight list.

## Apply corrections without another API call

In the project root, copy [`corrections.json.example`](corrections.json.example) to `corrections.json` alongside `equipment.json`. Git ignores the local copy.

```sh
cp -n corrections.json.example corrections.json
```

The example shows how to confirm a cable machine's mapping and stack and replace an inferred dumbbell weight with a verified pair. **Replace or remove both sample entries before rebuilding your own guide.** Use item IDs from your `equipment.json` as keys under `items`. Use IDs from the [catalog](src/gym_equipment/catalog.json) for `catalog_id`. To exclude photos, list their filenames in `exclude_photos`, for example `["room-01.jpg"]`.

Run `uv run build_app --serve` again. The builder replaces only the top-level item fields you specify. When editing a list or the stack, supply the entire replacement value. Keep unresolved checks and remove resolved ones. An explicit `"checks": []` clears the list. A replacement `mappings` list also clears old alternatives unless you supply a new `alternatives` list. For tentative matches, use `"level": "probable"` or `"level": "possible"`. An omitted level defaults to confirmed. Existing `"uncertain": true` mappings are read as possible when no level is set. A manually verified weight can use `{"value": 25, "unit": "lb", "count": 2, "source": "confirmed"}`.

To clear a service warning after a repair, set `"condition": null`. To supply a warning, include a `note`, an `unavailable_count` (positive integer or `null` if unknown), and a `views` list of the item's detection IDs. Keep `quantity` as the number seen. To classify a manual check, use its exact text as the key in `check_kinds`, for example `"check_kinds": {"Does the belt detach?": "capability"}`. Include the question in `checks` too. The other kinds are `identity` and `configuration`.

To correct exercises, replace the item’s `movements` list. Each exercise needs a `name`, a `level` (`confirmed`, `probable`, or `possible`), a short visual `basis`, and a `views` list containing one or more of that item’s sighting IDs. The [sample inventory](src/gym_equipment/sample/equipment.json) shows the format. Review exercises separately if you change a machine’s identity. An empty list removes its exercises.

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
