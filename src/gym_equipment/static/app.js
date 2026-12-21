"use strict";

const byId = id => document.getElementById(id);
const all = (selector, root = document) => [...root.querySelectorAll(selector)];

// Keep matching local to the displayed names. Weight and verification text
// should not accidentally match a search for a machine.
const search = byId("search");
const category = byId("category");
const verifyOnly = byId("verify-only");
function normalize(text) {
  return text.toLowerCase().replace(/[-\s]+/g, " ").trim();
}
const cards = all(".card").map(card => ({
  card,
  names: normalize(all("h3, .brand-note, .app-name, .alternative-name, .exercise-name", card)
    .map(el => el.textContent).join(" ")),
}));
function filterGallery() {
  const query = normalize(search.value);
  let count = 0;
  for (const { card, names } of cards) {
    card.hidden = !names.includes(query) ||
      (!!category.value && category.value !== card.dataset.category) ||
      (verifyOnly.checked && card.dataset.verify !== "yes");
    if (!card.hidden) count++;
  }
  for (const group of all(".group")) {
    const size = all(".card:not([hidden])", group).length;
    group.hidden = size === 0;
    group.querySelector(".count").textContent = size;
    group.classList.toggle("single", size === 1);
  }
  const label = cards.length === 1 ? "item" : "items";
  const prefix = count === cards.length ? "" : count + " of ";
  byId("result-count").textContent = prefix + cards.length + " " + label;
  byId("no-matches").hidden = count > 0;
}
function clearFilters() {
  search.value = category.value = "";
  verifyOnly.checked = false;
  filterGallery();
}
search.addEventListener("input", filterGallery);
category.addEventListener("change", filterGallery);
verifyOnly.addEventListener("change", filterGallery);
byId("clear").addEventListener("click", () => {
  clearFilters();
  search.focus();
});
filterGallery();

// A completed row is valid only while its displayed instructions are unchanged.
// Store text per ID so rebuilding with reordered rows preserves progress.
function storage(callback) {
  try {
    return callback(localStorage);
  } catch {
    byId("storage-warning").hidden = false;
  }
}

const confirmDialog = byId("confirm-reset");
const confirmMessage = byId("confirm-message");
const cancelReset = byId("cancel-reset");
const acceptReset = byId("accept-reset");
let pendingReset = null;

function askReset(scope, onConfirm) {
  confirmMessage.textContent = "Reset progress for " + scope + "?";
  pendingReset = onConfirm;
  confirmDialog.showModal();
  cancelReset.focus();
}
cancelReset.addEventListener("click", () => {
  pendingReset = null;
  confirmDialog.close();
});
acceptReset.addEventListener("click", () => {
  const action = pendingReset;
  pendingReset = null;
  confirmDialog.close();
  action?.();
});
confirmDialog.addEventListener("close", () => { pendingReset = null; });
confirmDialog.addEventListener("click", event => {
  if (event.target !== confirmDialog) return;
  const bounds = confirmDialog.getBoundingClientRect();
  if (event.clientX < bounds.left || event.clientX > bounds.right ||
      event.clientY < bounds.top || event.clientY > bounds.bottom) confirmDialog.close();
});

const worklistResetters = new Map();

function wireProgress(panel) {
  const boxes = all('.row input[type="checkbox"]', panel);
  if (!boxes.length) return;
  let activeFilter = "all";
  const reset = panel.querySelector(".reset");
  const hideCompleted = panel.querySelector(".hide-completed");
  const allDoneNotice = panel.querySelector(".all-done");
  const filters = all(".entry-filters button", panel);
  const { gym, sample } = document.body.dataset;

  function scopedBoxes() {
    return boxes.filter(box => {
      const row = box.closest(".row");
      return activeFilter === "all" || row.dataset.filter === activeFilter;
    });
  }
  function applyFilters() {
    const hideDone = Boolean(hideCompleted?.checked);
    let shown = 0;
    for (const row of all(".row", panel)) {
      const box = row.querySelector('input[type="checkbox"]');
      const matchesFilter = activeFilter === "all" || row.dataset.filter === activeFilter;
      row.hidden = !matchesFilter || (hideDone && box.checked);
      if (!row.hidden) shown++;
    }
    for (const group of all(".entry-group", panel)) {
      group.hidden = !group.querySelector(".row:not([hidden])");
    }
    const scoped = scopedBoxes();
    const done = scoped.filter(box => box.checked).length;
    const progress = panel.querySelector("progress");
    progress.max = scoped.length;
    progress.value = done;
    panel.querySelector("output").textContent = done + " of " + scoped.length + " complete";
    reset.disabled = !done;
    if (allDoneNotice) allDoneNotice.hidden = !(hideDone && scoped.length > 0 && shown === 0);
  }
  function showAll() {
    activeFilter = "all";
    for (const tab of filters) tab.setAttribute("aria-pressed", String(tab.dataset.filter === "all"));
    if (hideCompleted) hideCompleted.checked = false;
    applyFilters();
  }
  worklistResetters.set(panel, showAll);

  for (const button of filters) {
    button.addEventListener("click", () => {
      for (const tab of filters) tab.setAttribute("aria-pressed", String(tab === button));
      activeFilter = button.dataset.filter;
      if (panel.id === "checklist") {
        byId("copy-text").hidden = true;
        byId("copy-status").textContent = "";
      }
      applyFilters();
    });
  }
  hideCompleted?.addEventListener("change", () => {
    if (panel.id === "checklist") {
      byId("copy-text").hidden = true;
      byId("copy-status").textContent = "";
    }
    applyFilters();
  });

  const key = box => JSON.stringify(["equipment", gym, sample, panel.id, box.dataset.id]);
  for (const box of boxes) {
    // Exercise evidence can change without affecting the entry instructions.
    const body = box.closest(".row").querySelector(".row-body").cloneNode(true);
    body.querySelector(".exercises")?.remove();
    const signature = body.textContent.trim();
    const previous = storage(db => db.getItem(key(box)));
    box.checked = previous === signature;
    if (previous && !box.checked) storage(db => db.removeItem(key(box)));
    box.addEventListener("change", () => {
      storage(db => box.checked ? db.setItem(key(box), signature) : db.removeItem(key(box)));
      applyFilters();
    });
  }
  reset.addEventListener("click", () => {
    const scoped = scopedBoxes();
    const scope = scoped.length === boxes.length ? "this list" : "the visible entries";
    askReset(scope, () => {
      for (const box of scoped) {
        box.checked = false;
        storage(db => db.removeItem(key(box)));
      }
      applyFilters();
    });
  });
  applyFilters();
}
all(".worklist").forEach(wireProgress);

// Fragment links work as bookmarks, including links to filtered-out items.
const panels = all("main > section");
function navigate() {
  const hash = location.hash.slice(1);
  if (hash === "main") return;
  const target = byId(hash);
  const detail = target?.matches(".card, .row") && target;
  const panel = detail ? detail.closest("main > section") :
    panels.includes(target) ? target : byId("gallery");

  if (detail?.hidden) {
    if (panel.id === "gallery") clearFilters();
    else worklistResetters.get(panel)?.();
  }
  for (const section of panels) section.hidden = section !== panel;
  for (const link of all("nav a")) {
    if (link.hash === "#" + panel.id) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (detail) {
    detail.focus({ preventScroll: true });
    detail.scrollIntoView({ block: "center" });
  } else {
    window.scrollTo(0, 0);
    if (location.hash) panel.querySelector("h1").focus({ preventScroll: true });
  }
}
window.addEventListener("hashchange", navigate);
// A second visit to the same card can follow a filter change. Its hash won't change.
for (const link of all("#exercise-guide a")) {
  link.addEventListener("click", () => {
    if (location.hash === link.hash) navigate();
  });
}
navigate();

for (const button of all(".print")) {
  button.addEventListener("click", () => window.print());
}
byId("copy")?.addEventListener("click", async () => {
  const text = byId("copy-text");
  const status = byId("copy-status");
  const lines = [text.dataset.title];
  for (const group of all(".entry-group:not([hidden])", byId("checklist"))) {
    lines.push("", group.querySelector("h2").textContent);
    for (const row of all(".row:not([hidden])", group)) lines.push(row.dataset.copy);
  }
  text.value = lines.join("\n");
  try {
    await navigator.clipboard.writeText(text.value);
    text.hidden = true;
    status.textContent = "Checklist copied.";
  } catch {
    // Clipboard access can be denied or unavailable over plain HTTP.
    text.hidden = false;
    text.select();
    status.textContent = "Select and copy the text above.";
  }
});

// Each room photo has one inert template. The dialog exposes a button for
// every distinct item so even small or overlapping shapes are selectable.
const viewer = byId("viewer");
const content = byId("viewer-content");
const viewCard = byId("view-card");
const rooms = new Map(all("template[data-photo]").map(el => [el.dataset.photo, el]));
function selectItem(id) {
  const card = byId("item-" + id);
  byId("viewer-title").textContent = card.querySelector("h3").textContent;
  const names = all(".app-name", card).map(name =>
    name.textContent + (name.parentElement.querySelector(".badge") ? " (uncertain)" : "")
  );
  byId("viewer-mapping").textContent = "MacroFactor · " + (names.join(", ") || "No confirmed match");
  viewCard.href = "#" + card.id;
  for (const button of all(".neighbor", content)) {
    const active = button.dataset.id === id;
    button.setAttribute("aria-pressed", String(active));
    if (active) button.scrollIntoView({ block: "nearest", inline: "nearest" });
  }
  for (const shape of all(".hotspot", content)) {
    shape.classList.toggle("selected", shape.dataset.id === id);
  }
}
for (const button of all(".photo-open, .crop-open")) {
  button.addEventListener("click", () => {
    const img = button.querySelector("img");
    if (button.classList.contains("photo-open")) {
      content.replaceChildren(rooms.get(img.getAttribute("src")).content.cloneNode(true));
    } else {
      const enlarged = img.cloneNode();
      enlarged.loading = "eager";
      enlarged.className = "enlarged";
      content.replaceChildren(enlarged);
    }
    selectItem(button.dataset.id);
    viewer.showModal();
  });
}
content.addEventListener("click", event => {
  const button = event.target.closest(".neighbor");
  if (button) return selectItem(button.dataset.id);
  if (!event.target.matches(".hotspot")) return;
  // Tapping overlapping regions cycles through the equipment at that point.
  const hits = document.elementsFromPoint(event.clientX, event.clientY)
    .filter(el => el.matches(".hotspot"));
  const ids = [...new Set(hits.map(el => el.dataset.id))];
  const current = hits.find(el => el.classList.contains("selected"));
  if (ids.length) selectItem(ids[(ids.indexOf(current?.dataset.id) + 1) % ids.length]);
});
byId("close-viewer").addEventListener("click", () => viewer.close());
viewCard.addEventListener("click", () => {
  viewer.close();
  if (location.hash === viewCard.hash) navigate();
});
viewer.addEventListener("click", event => {
  if (event.target !== viewer) return;
  const bounds = viewer.getBoundingClientRect();
  if (event.clientX < bounds.left || event.clientX > bounds.right ||
      event.clientY < bounds.top || event.clientY > bounds.bottom) viewer.close();
});
