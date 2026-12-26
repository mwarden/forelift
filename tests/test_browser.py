"""Exercise the generated site over localhost using only the bundled synthetic photos."""

import json
import os
import subprocess
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
from playwright.sync_api import Error, expect, sync_playwright

from gym_equipment.builder import HERE


@pytest.fixture(scope="module")
def browser():
    path = os.getenv("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
    with sync_playwright() as playwright:
        try:
            chromium = playwright.chromium.launch(executable_path=path)
        except Error as error:
            if not path and "Executable doesn't exist" in str(error):
                pytest.skip("Install Chromium with uv run playwright install chromium")
            raise
        yield chromium
        chromium.close()


@pytest.fixture
def site(browser, tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    handler = partial(SimpleHTTPRequestHandler, directory=tmp_path / "dist")
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with browser.new_context(
                base_url=f"http://127.0.0.1:{server.server_port}",
                permissions=["clipboard-read", "clipboard-write"],
                has_touch=True,
            ) as context:
                page = context.new_page()
                page.set_default_timeout(5000)
                yield page
                assert not page.page_errors()
        finally:
            server.shutdown()
            thread.join()


def build(tmp_path, *args):
    subprocess.run([Path(sys.executable).with_name("build_app"), *args], cwd=tmp_path, check=True)


@pytest.fixture
def sample(site, tmp_path):
    build(tmp_path, "--sample")
    site.goto("/")
    return site


def test_gallery_filters_and_photo_navigation(sample):
    page = sample
    page.set_viewport_size({"width": 390, "height": 844})
    search = page.get_by_role("searchbox")
    titles = page.locator("article:visible h3")
    expect(titles).to_have_count(5)
    page.get_by_label("Category").select_option("Free weights")
    expect(titles).to_have_text(["Hex dumbbells", "Plate set"])
    page.get_by_label("Verify only").check()
    expect(titles).to_have_text(["Hex dumbbells"])
    search.fill("plates")
    expect(page.locator("#result-count")).to_have_text("0 of 5 items")
    page.get_by_role("button", name="Clear filters").click()
    expect(titles).to_have_count(5)

    for query in ("squat", "POWER-RACK"):
        search.fill(query)
        expect(titles).to_have_text(["Squat rack"])
    page.get_by_role("button", name="Explore room photo for Squat rack").tap()
    viewer = page.get_by_role("dialog", name="Squat rack")
    image = viewer.get_by_role("img")
    image.evaluate("img => img.decode()")
    photo = image.bounding_box()
    # Measure the SVG geometry itself, excluding the stroke around the selection.
    rect = viewer.locator("rect.selected").evaluate(
        """r => {
            const {x, y, width, height} = r.getBoundingClientRect();
            return {x, y, width, height};
        }"""
    )
    assert rect == pytest.approx(
        {
            "x": photo["x"] + 0.24 * photo["width"],
            "y": photo["y"] + 0.13 * photo["height"],
            "width": 0.38 * photo["width"],
            "height": 0.71 * photo["height"],
        },
        abs=1,
    )
    dialog = page.get_by_role("dialog")
    dialog.get_by_role("button", name="Plate set").press("Enter")
    expect(dialog).to_have_accessible_name("Plate set")
    bench = dialog.locator("polygon")
    expect(bench).to_have_attribute("points", "21.7,77 39.8,64.5 44,66.6 44,82 33.6,94 22,90.5")
    expect(bench).to_have_css("stroke", "none")
    expect(bench).to_have_css("fill", "none")
    expect(dialog.locator('.hotspot[data-id="power-rack"]')).to_have_css("stroke", "none")
    bench.tap()
    expect(dialog.get_by_role("button", name="Flat bench", pressed=True)).to_be_visible()
    expect(bench).not_to_have_css("stroke", "none")
    dialog.get_by_role("link", name="View equipment").click()
    expect(page.locator("#item-flat-bench")).to_be_focused()
    expect(search).to_have_value("")
    page.get_by_role("button", name="Enlarge close-up of Flat bench").tap()
    expect(dialog.get_by_role("img", name="Close-up of Flat bench")).to_be_visible()
    page.keyboard.press("Escape")
    expect(dialog).to_be_hidden()


def test_progress_and_copy(sample):
    page = sample
    page.locator("#item-dumbbells").get_by_role("link", name="Verify in person").click()
    task = page.get_by_role("checkbox", name="Hex dumbbells")
    task.check()
    page.get_by_role("navigation").get_by_text("Checklist").click()
    checklist = page.locator("#checklist")
    expect(checklist.locator("output")).to_have_text("0 of 4 complete")
    checklist.get_by_role("button", name="All 6").click()
    dumbbells = checklist.get_by_role("checkbox", name="Dumbbells")
    expect(dumbbells).not_to_be_checked()
    dumbbells.check()
    page.reload()
    checklist.get_by_role("button", name="All 6").click()
    expect(dumbbells).to_be_checked()
    expect(checklist.locator("output")).to_have_text("1 of 6 complete")

    page.get_by_role("button", name="Copy as text").click()
    expect(page.locator("#copy-status")).to_have_text("Checklist copied.")
    text = page.evaluate("navigator.clipboard.readText()")
    assert "[ ] Pin-Loaded Cable Lat Pulldown (Possible)" in text
    assert "Range Start" not in text
    line = text.split("[ ] Dumbbells\n")[1].splitlines()[0].strip()
    assert "20 lb (Set Qty 2)" in line and "25 lb" not in line
    expect(checklist.get_by_text(line, exact=True)).to_be_visible()

    page.get_by_role("button", name="Reset").click()
    confirm = page.get_by_role("dialog", name="Reset progress")
    expect(confirm).to_be_visible()
    confirm.get_by_role("button", name="Cancel").click()
    expect(dumbbells).to_be_checked()
    page.get_by_role("button", name="Reset").click()
    confirm.get_by_role("button", name="Reset").click()
    page.reload()
    checklist.get_by_role("button", name="All 6").click()
    expect(checklist.locator("output")).to_have_text("0 of 6 complete")
    page.get_by_role("navigation").get_by_text("Verify in person").click()
    expect(task).to_be_checked()
    expect(page.get_by_text("Read the first pair on the lower rack. Is it 25 lb?")).to_be_visible()


def test_availability_filter_export_and_progress(sample):
    page = sample
    page.set_viewport_size({"width": 320, "height": 720})
    page.locator('nav a[href="#checklist"]').click()
    checklist = page.locator("#checklist")
    filters = checklist.get_by_role("group", name="Filter by availability")
    checkboxes = checklist.get_by_role("checkbox")
    expect(filters.get_by_role("button", name="Ready 4", pressed=True)).to_be_visible()
    filters.get_by_role("button", name="Needs setup 1").click()
    dumbbells = checklist.get_by_role("checkbox", name="Dumbbells")
    expect(dumbbells).to_have_accessible_description("Confirmed Sizes to verify")
    dumbbells.check()
    filters.get_by_role("button", name="To review 1").click()
    expect(checkboxes).to_have_count(1)
    expect(checkboxes).to_have_accessible_description("Possible Review match")
    expect(checklist.locator("output")).to_have_text("0 of 1 complete")
    checkboxes.first.check()
    filters.get_by_role("button", name="Confirmed 5").click()
    expect(checkboxes).to_have_count(5)
    expect(checklist.locator("output")).to_have_text("1 of 5 complete")
    checklist.get_by_role("button", name="Copy as text").click()
    expect(page.locator("#copy-status")).to_have_text("Checklist copied.")
    text = page.evaluate("navigator.clipboard.readText()")
    assert "Cable Machines" not in text and "Pulldown" not in text
    assert "Confirmed · Sizes to verify" in text
    page.emulate_media(media="print")
    expect(filters).to_be_hidden()
    expect(checklist.locator("h2:visible")).to_have_text(["Free Weights", "Benches & Racks"])
    page.emulate_media(media="screen")
    checklist.get_by_role("button", name="Reset").click()
    page.get_by_role("dialog", name="Reset progress").get_by_role("button", name="Reset").click()
    filters.get_by_role("button", name="All 6").click()
    expect(checklist.locator("output")).to_have_text("1 of 6 complete")
    expect(dumbbells).not_to_be_checked()
    expect(checklist.get_by_role("checkbox", name="Pin-Loaded Cable Lat Pulldown")).to_be_checked()
    page.locator('nav a[href="#verify"]').click()
    expect(page.locator("#verify h2:visible")).to_have_text(["Profile setup 1"])
    page.get_by_role("button", name="All 2").click()
    expect(page.locator("#verify h2")).to_have_text(["Profile setup 1", "Identify equipment 1"])


def test_alternative_match_is_searchable_without_adding_an_entry(site, tmp_path, monkeypatch):
    sample = HERE / "sample"
    inventory = json.loads((sample / "equipment.json").read_text())
    machine = next(item for item in inventory["items"] if item["id"] == "lat-pulldown")
    machine["alternatives"] = [
        {"catalog_id": "seated-cable-row", "basis": "The low pulley is partly hidden."}
    ]
    (tmp_path / "equipment.json").write_text(json.dumps(inventory))
    monkeypatch.setenv("PHOTOS_DIR", str(sample / "photos"))
    build(tmp_path)
    site.goto("/")
    site.get_by_role("searchbox").fill("seated cable row")
    expect(site.locator("article:visible h3")).to_have_text(["Lat pulldown"])
    expect(site.locator(".alternatives")).to_contain_text("The low pulley is partly hidden.")
    site.locator('nav a[href="#checklist"]').click()
    checklist = site.locator("#checklist")
    checklist.get_by_role("button", name="All 6").click()
    expect(checklist.get_by_role("checkbox")).to_have_count(6)
    expect(checklist.get_by_text("Also possible · Seated Cable Row")).to_be_visible()


def test_condition_notices_filters_copy_and_capability_progress(site, tmp_path, monkeypatch):
    sample = HERE / "sample"
    inventory = json.loads((sample / "equipment.json").read_text())
    items = {item["id"]: item for item in inventory["items"]}
    question = "Does the pull-up bar have neutral grips?"
    items["power-rack"].update(
        quantity=2,
        condition={
            "note": "One rack is taped off.",
            "unavailable_count": 1,
            "views": ["strength-1"],
        },
        checks=[question],
        check_kinds={question: "capability"},
    )
    items["flat-bench"]["condition"] = {
        "note": "Out of service.",
        "unavailable_count": 1,
        "views": ["strength-2"],
    }
    (tmp_path / "equipment.json").write_text(json.dumps(inventory))
    monkeypatch.setenv("PHOTOS_DIR", str(sample / "photos"))
    build(tmp_path)
    site.set_viewport_size({"width": 320, "height": 720})
    site.goto("/")
    notice = "2 seen · 1 marked unavailable. One rack is taped off."
    rack = site.locator("#item-power-rack")
    expect(rack.get_by_text(notice)).to_be_visible()
    expect(site.locator("#item-flat-bench").get_by_text("Unavailable", exact=True)).to_be_visible()
    assert site.evaluate("document.documentElement.scrollWidth <= innerWidth")
    rack.get_by_role("link", name="Verify in person").click()
    expect(site.locator("#verify h2:visible")).to_have_text(["Optional capabilities 1"])
    site.get_by_role("button", name="All 3").click()
    expect(site.locator("#verify h2")).to_have_text(
        ["Profile setup 1", "Identify equipment 1", "Optional capabilities 1"]
    )
    task = site.get_by_role("checkbox", name="Squat rack")
    expect(task).to_have_accessible_description(question)
    task.check()
    site.reload()
    expect(task).to_be_checked()
    site.locator('nav a[href="#checklist"]').click()
    site.get_by_role("button", name="Confirmed 4").click()
    expect(site.get_by_role("checkbox", name="Power Rack")).to_have_accessible_description(
        f"Confirmed Ready {notice}"
    )
    site.get_by_role("button", name="Copy as text").click()
    expect(site.locator("#copy-status")).to_have_text("Checklist copied.")
    text = site.evaluate("navigator.clipboard.readText()")
    assert notice in text and "Flat Bench" not in text
    site.get_by_role("button", name="To review 2").click()
    site.get_by_role("button", name="Copy as text").click()
    expect(site.locator("#copy-status")).to_have_text("Checklist copied.")
    text = site.evaluate("navigator.clipboard.readText()")
    assert "1 seen · 1 marked unavailable. Out of service." in text
    assert "Enable" not in text and "Power Rack" not in text
    assert site.evaluate("document.documentElement.scrollWidth <= innerWidth")
    site.emulate_media(media="print")
    expect(site.locator("#checklist .condition:visible")).to_have_count(1)


def inventory_without_exercises():
    inventory = json.loads((HERE / "sample/equipment.json").read_text())
    for item in inventory["items"]:
        item.pop("movements", None)
    return inventory


@pytest.fixture
def exercise_site(site, tmp_path, monkeypatch):
    inventory = inventory_without_exercises()
    items = {item["id"]: item for item in inventory["items"]}
    items["lat-pulldown"]["movements"] = [
        {
            "name": "Vertical pull",
            "level": "confirmed",
            "basis": "A bar hangs from the high cable above the seat.",
            "views": ["studio-1"],
        }
    ]
    items["power-rack"]["movements"] = [
        {
            "name": "Vertical pull",
            "level": "probable",
            "basis": "The upper crossbar looks like a pull-up bar.",
            "views": ["strength-1"],
        },
        {
            "name": "Inverted row",
            "level": "possible",
            "basis": "The lower bar supports are partly hidden.",
            "views": ["strength-1"],
        },
    ]
    (tmp_path / "equipment.json").write_text(json.dumps(inventory))
    monkeypatch.setenv("PHOTOS_DIR", str(HERE / "sample/photos"))
    build(tmp_path)
    site.goto("/")
    return site


def test_exercise_guide_and_search_are_independent_of_catalog_matches(exercise_site):
    site = exercise_site
    index = site.locator("#exercise-guide")
    summary = index.locator("summary")
    expect(summary).to_contain_text("1 of 2 confirmed")
    summary.press("Enter")
    expect(index.get_by_role("listitem")).to_have_count(2)
    expect(index.get_by_text("A bar hangs from the high cable above the seat.")).to_be_visible()
    expect(index.get_by_role("link", name="Squat rack (Probable)")).to_be_visible()
    for width in (1440, 320):
        site.set_viewport_size({"width": width, "height": 800})
        assert site.evaluate("document.documentElement.scrollWidth <= innerWidth")

    search = site.get_by_role("searchbox")
    search.fill("partly hidden")
    expect(site.locator("#no-matches")).to_be_visible()
    search.fill("INVERTED-ROW")
    expect(site.locator("article:visible h3")).to_have_text(["Squat rack"])
    expect(site.locator("#item-power-rack .exercises")).to_contain_text("Possible")
    site.get_by_label("Verify only").check()
    expect(site.locator("#no-matches")).to_be_visible()
    source = index.get_by_role("link", name="Lat pulldown")
    source.tap()
    card = site.locator("#item-lat-pulldown")
    expect(card).to_be_focused()
    expect(card.locator(".exercises")).to_contain_text("Vertical pull Confirmed")
    expect(card.locator(".basis")).to_contain_text("Identification · Probable")
    expect(card.locator(".mapping .badge")).to_have_text("Possible match")
    card.locator(".photo-open").click()
    expect(site.locator("#viewer-mapping .badge")).to_have_text("Possible match")
    site.keyboard.press("Escape")
    # The same fragment must still reveal the card after another filter change.
    site.get_by_label("Category").select_option("Free weights")
    source.press("Enter")
    expect(card).to_be_focused()
    expect(site.get_by_label("Category")).to_have_value("")


def test_exercise_evidence_does_not_change_checklist_progress(exercise_site, tmp_path):
    site = exercise_site
    site.locator('nav a[href="#checklist"]').click()
    checklist = site.locator("#checklist")
    checklist.get_by_role("button", name="All 6").click()
    expect(checklist.get_by_role("checkbox")).to_have_count(6)
    lat = checklist.get_by_role("checkbox", name="Pin-Loaded Cable Lat Pulldown")
    expect(lat).to_have_accessible_description("Possible Review match")
    expect(checklist.locator(".exercises")).to_contain_text("Vertical pull Confirmed")
    checklist.get_by_role("button", name="Copy as text").click()
    expect(site.locator("#copy-status")).to_have_text("Checklist copied.")
    text = site.evaluate("navigator.clipboard.readText()")
    assert "Exercise · Vertical pull (Confirmed)" in text
    assert "[ ] Vertical pull" not in text
    lat.check()
    # An older inventory without exercise evidence still has identical entry instructions.
    (tmp_path / "equipment.json").write_text(json.dumps(inventory_without_exercises()))
    build(tmp_path)
    site.goto("/index.html#checklist")
    checklist.get_by_role("button", name="To review 1").click()
    expect(lat).to_be_checked()
    expect(site.locator("#exercise-guide")).to_have_count(0)


@pytest.mark.parametrize(("width", "height"), [(390, 844), (1440, 900)])
def test_layout_and_print(sample, width, height):
    page = sample
    page.set_viewport_size({"width": width, "height": height})
    page.evaluate("window.print = () => { window.printed = location.hash }")
    for panel in ("#gallery", "#checklist", "#verify"):
        page.locator(f'nav a[href="{panel}"]').click()
        expect(page.locator("main > section:visible")).to_have_id(panel[1:])
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        if panel == "#gallery":
            continue
        page.get_by_role("button", name="Print").click()
        assert page.evaluate("window.printed") == panel
        page.emulate_media(media="print")
        expect(page.locator("main > section:visible")).to_have_id(panel[1:])
        expect(page.locator("header, .actions, .progress").filter(visible=True)).to_have_count(0)
        expect(page.get_by_role("checkbox").first).to_be_visible()
        expect(page.get_by_role("article").first).to_have_css("break-inside", "avoid")
        page.emulate_media(media="screen")


def test_rebuild_resets_only_changed_instructions(site, tmp_path, monkeypatch):
    sample = HERE / "sample"
    (tmp_path / "equipment.json").write_bytes((sample / "equipment.json").read_bytes())
    monkeypatch.setenv("PHOTOS_DIR", str(sample / "photos"))
    monkeypatch.setenv("GYM_NAME", "Example")
    build(tmp_path)
    site.goto("/#checklist")
    site.get_by_role("button", name="To review 1").click()
    site.get_by_role("button", name="Accept match").click()
    rack = site.get_by_role("checkbox", name="Power Rack")
    lat = site.get_by_role("checkbox", name="Pin-Loaded Cable Lat Pulldown")
    rack.check()
    lat.check()
    stack = {"ranges": [{"start": 10, "end": 180, "increment": 10, "unit": "lb"}]}
    edits = {"items": {"lat-pulldown": {"stack": stack, "brand_model_note": "ExampleCo"}}}
    (tmp_path / "corrections.json").write_text(json.dumps(edits))
    build(tmp_path)
    site.goto("/index.html#checklist")
    expect(site.locator("#checklist article").get_by_text("Range End 180 lb")).to_be_visible()
    expect(lat).not_to_be_checked()
    expect(rack).to_be_checked()
    site.get_by_role("link", name="Gallery").click()
    site.get_by_role("searchbox").fill("exampleco")
    expect(site.locator("article:visible h3")).to_have_text(["Lat pulldown"])


def test_worklist_filters_hide_completed_and_accessibility_semantics(sample):
    page = sample
    expect(page.get_by_role("link", name="Skip to content")).to_be_attached()
    expect(page.get_by_role("switch", name="Verify only")).to_be_visible()

    page.locator('nav a[href="#verify"]').click()
    verify = page.locator("#verify")
    expect(verify.locator("section.entry-group")).to_have_count(2)
    task_filters = verify.get_by_role("group", name="Filter by task type")
    task_filters.get_by_role("button", name="Identify equipment 1").click()
    expect(verify.locator("article.row:visible")).to_have_count(1)
    expect(verify.locator("output")).to_have_text("0 of 1 complete")

    hide_done = verify.get_by_role("switch", name="Hide completed")
    verify.get_by_role("checkbox", name="Lat pulldown").check()
    hide_done.check()
    expect(verify.locator("article.row:visible")).to_have_count(0)
    expect(verify.get_by_text("All visible tasks are complete.")).to_be_visible()
    expect(verify.locator("output")).to_have_text("1 of 1 complete")

    # Following a card's verify link reveals the task even when filtered or hidden as completed.
    page.locator('nav a[href="#gallery"]').click()
    page.locator("#item-lat-pulldown").get_by_role("link", name="Verify in person").click()
    expect(verify.locator("article.row:visible")).to_have_count(1)
    expect(verify.get_by_role("checkbox", name="Lat pulldown")).to_be_checked()
    expect(hide_done).not_to_be_checked()


def test_acceptance_unlocks_only_the_chosen_machine_and_survives_reload(
    site, tmp_path, monkeypatch
):
    inventory = inventory_without_exercises()
    first = inventory["items"][0]
    first.pop("stack")
    first.pop("checks")
    other = json.loads(json.dumps(first))
    other.update(id="second-tower", name="Other tower", confidence="uncertain")
    other["sightings"][0].update(detection_id="studio-2")
    inventory["items"] = [first, other]
    (tmp_path / "equipment.json").write_text(json.dumps(inventory))
    monkeypatch.setenv("PHOTOS_DIR", str(HERE / "sample/photos"))
    build(tmp_path)
    site.set_viewport_size({"width": 320, "height": 780})
    site.goto("/#verify")
    verify = site.locator("#verify")
    expect(verify.locator("output")).to_have_text("0 of 2 complete")
    expect(verify.get_by_text("Read the stack", exact=False).first).to_be_hidden()
    verify.get_by_role("checkbox", name="Other tower").check()
    expect(verify.locator("output")).to_have_text("1 of 2 complete")
    verify.get_by_role("link", name="Review Pin-Loaded Cable Lat Pulldown").first.click()

    profile = site.locator("#checklist")
    match = profile.get_by_role(
        "button", name="Accept match for Pin-Loaded Cable Lat Pulldown from Other tower"
    )
    expect(match).to_be_visible()
    expect(profile.locator("article")).not_to_contain_text("Uncertain match")
    assert "Edit Machine" not in profile.inner_text()
    profile.get_by_role("checkbox").check()
    expect(site.locator("#verify-count")).to_have_text("2")
    match.click()
    expect(profile.get_by_role("checkbox")).not_to_be_checked()
    expect(profile.get_by_role("button", name="Needs setup 1", pressed=True)).to_be_visible()
    expect(profile.get_by_text("Accepted here", exact=True).filter(visible=True)).to_be_visible()
    expect(profile.get_by_role("button", name="Confirmed 0")).to_be_disabled()
    expect(site.locator("#verify-count")).to_have_text("3")
    profile.get_by_role("button", name="Copy as text").click()
    expect(site.locator("#copy-status")).to_have_text("Checklist copied.")
    copied = site.evaluate("navigator.clipboard.readText()")
    assert "Accepted here · Possible match" in copied and "Edit Machine" in copied
    assert "Other tower" in copied and "Confirmed" not in copied
    profile.get_by_role("link", name="Check settings").click()
    expect(verify.locator("h2:visible")).to_have_text(["Profile setup 1"])
    expect(verify.get_by_role("link", name="Set up Pin-Loaded Cable Lat Pulldown")).to_be_visible()
    site.emulate_media(media="print")
    expect(verify.locator("article:visible")).to_have_count(1)
    expect(verify.locator("article:visible label")).to_have_text("Other tower")
    site.emulate_media(media="screen")
    expect(verify.get_by_role("checkbox")).to_have_accessible_name("Other tower")
    expect(verify.get_by_role("checkbox")).not_to_be_checked()
    verify.get_by_role("checkbox").check()
    site.reload()
    expect(verify.get_by_role("checkbox")).to_be_checked()
    setup_link = site.url
    site.locator('nav a[href="#checklist"]').click()
    profile.get_by_role("button", name="Undo acceptance").click()
    expect(match).to_be_visible()
    expect(site.locator("#verify-count")).to_have_text("2")
    site.goto(setup_link)
    expect(match).to_be_visible()
    assert "Edit Machine" not in profile.inner_text()
    assert site.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_changed_identity_invalidates_acceptance_and_no_active_tasks_is_usable(
    site, tmp_path, monkeypatch
):
    inventory = inventory_without_exercises()
    first = inventory["items"][0]
    first.pop("stack")
    first.update(checks=["Read the dial."], check_kinds={"Read the dial.": "configuration"})
    inventory["items"] = [first]
    (tmp_path / "equipment.json").write_text(json.dumps(inventory))
    monkeypatch.setenv("PHOTOS_DIR", str(HERE / "sample/photos"))
    build(tmp_path)
    site.goto("/#verify")
    expect(site.locator(".no-tasks")).to_be_visible()
    expect(site.get_by_role("progressbar")).to_have_count(0)
    site.locator('nav a[href="#checklist"]').click()
    site.get_by_role("button", name="Accept match").click()
    site.get_by_role("link", name="Check settings").click()
    expect(site.get_by_text("Read the dial.")).to_be_visible()
    edits = {"items": {first["id"]: {"basis": "A different machine is visible behind the seat."}}}
    (tmp_path / "corrections.json").write_text(json.dumps(edits))
    build(tmp_path)
    site.goto("/index.html#checklist")
    expect(site.get_by_role("button", name="Accept match")).to_be_visible()
    expect(site.locator("#verify-count")).to_be_hidden()
