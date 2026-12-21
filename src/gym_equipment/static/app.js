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

const checklist = byId("checklist");
const verify = byId("verify");
const { gym, sample } = document.body.dataset;
const storageKey = (scope, id) => JSON.stringify(["equipment", gym, sample, scope, id]);
const progressKey = box => storageKey(box.closest(".worklist").id, box.dataset.id);
const candidates = all(".row", checklist).filter(row => row.querySelector(".match-action"));

function selectMatch(row, token) {
  const views = all(".entry-view", row);
  const current = views.find(view => view.dataset.token === token) || views[0];
  for (const view of views) view.hidden = view !== current;
  row.dataset.filter = current.dataset.stage;
  const box = row.querySelector("input");
  const description = box.getAttribute("aria-describedby").split(" ");
  description[0] = current.querySelector(".entry-status").id;
  box.setAttribute("aria-describedby", description.join(" "));
  return current.dataset.token;
}

function updateTasks() {
  const selected = new Set(candidates.map(row =>
    row.querySelector(".entry-view:not([hidden])").dataset.token
  ));
  for (const task of all("[data-requires]", verify)) {
    const unlocked = task.dataset.requires.split(" ").some(token => selected.has(token));
    task.querySelector("input").disabled = !unlocked;
  }
  for (const link of all("[data-match]", verify)) link.hidden = !selected.has(link.dataset.match);
}

for (const row of candidates) {
  const key = storageKey("match", row.id);
  const saved = storage(db => db.getItem(key));
  if (saved && !selectMatch(row, saved)) storage(db => db.removeItem(key));
  for (const button of all(".match-action", row)) {
    button.addEventListener("click", () => {
      const token = selectMatch(row, button.dataset.choose);
      storage(db => token ? db.setItem(key, token) : db.removeItem(key));
      // Finishing a review is separate from entering an accepted match.
      const box = row.querySelector("input");
      box.checked = false;
      storage(db => db.removeItem(progressKey(box)));
      updateTasks();
      verifyList?.refresh();
      profileList.refresh(row.dataset.filter);
      row.focus({ preventScroll: true });
      row.scrollIntoView({ block: "center" });
    });
  }
}
updateTasks();

function signature(box) {
  // Ignore other candidate settings, exercise evidence and navigation links.
  const body = box.closest(".row").querySelector(".row-body").cloneNode(true);
  for (const el of all("[hidden], .exercises, button, .setup-link, .profile-link", body)) el.remove();
  return body.textContent.trim().replace(/\s+/g, " ");
}

function wireProgress(panel) {
  const boxes = all('.row input[type="checkbox"]', panel);
  if (!boxes.length) return;
  const reset = panel.querySelector(".reset");
  const hideCompleted = panel.querySelector(".hide-completed");
  const filters = all(".entry-filters button", panel);
  let activeFilter;
  let scoped;
  function belongs(box, filter) {
    const row = box.closest(".row");
    if (filter === "confirmed") return row.dataset.confirmed === "yes";
    return filter === "all" || row.dataset.filter === filter;
  }
  function refresh(filter = activeFilter) {
    const eligible = boxes.filter(box => !box.disabled);
    for (const button of filters) {
      const count = eligible.filter(box => belongs(box, button.dataset.filter)).length;
      button.querySelector("span").textContent = count;
      button.disabled = !count;
      button.hidden = !count && panel === verify;
    }
    activeFilter = eligible.some(box => belongs(box, filter)) ? filter :
      filters.find(button => !button.disabled)?.dataset.filter;
    for (const button of filters) {
      button.setAttribute("aria-pressed", String(button.dataset.filter === activeFilter));
    }
    for (const hint of all("[data-for]", panel)) hint.hidden = hint.dataset.for !== activeFilter;
    scoped = eligible.filter(box => belongs(box, activeFilter));
    for (const box of boxes) {
      box.closest(".row").hidden = !scoped.includes(box) || (hideCompleted.checked && box.checked);
    }
    for (const group of all(".entry-group", panel)) {
      const shown = all(".row:not([hidden])", group).length;
      group.hidden = shown === 0;
      if (panel === verify) group.querySelector(".count").textContent = shown;
    }
    const done = scoped.filter(box => box.checked).length;
    const progress = panel.querySelector("progress");
    progress.max = scoped.length || 1;
    progress.value = done;
    panel.querySelector("output").textContent = done + " of " + scoped.length + " complete";
    reset.disabled = !done;
    panel.querySelector(".all-done").hidden = !(hideCompleted.checked && done && done === scoped.length);
    if (panel === verify) {
      byId("verify-count").textContent = eligible.length;
      byId("verify-count").hidden = !eligible.length;
      panel.querySelector(".no-tasks").hidden = !!eligible.length;
      for (const el of all(".actions, .progress, .worklist-bar", panel)) el.hidden = !eligible.length;
    } else {
      byId("copy").disabled = hideCompleted.checked && done === scoped.length;
      byId("copy-text").hidden = true;
      byId("copy-status").textContent = "";
    }
  }

  for (const button of filters) {
    button.addEventListener("click", () => refresh(button.dataset.filter));
  }
  hideCompleted.addEventListener("change", () => refresh());
  for (const box of boxes) {
    const key = progressKey(box);
    const previous = storage(db => db.getItem(key));
    box.checked = !!previous && previous.replace(/\s+/g, " ") === signature(box);
    if (previous && !box.checked) storage(db => db.removeItem(key));
    box.addEventListener("change", () => {
      storage(db => box.checked ? db.setItem(key, signature(box)) : db.removeItem(key));
      refresh();
    });
  }
  reset.addEventListener("click", () => {
    const scope = scoped.length === boxes.length ? "this list" : "this filter";
    askReset(scope, () => {
      for (const box of scoped) {
        box.checked = false;
        storage(db => db.removeItem(progressKey(box)));
      }
      refresh();
    });
  });
  refresh();
  return {
    refresh,
    reveal(row) {
      hideCompleted.checked = false;
      refresh(row.dataset.filter);
    },
  };
}
const profileList = wireProgress(checklist);
const verifyList = wireProgress(verify);

// Fragment links work as bookmarks, including links to filtered-out items.
const panels = all("main > section");
function navigate() {
  const hash = location.hash.slice(1);
  if (hash === "main") return;
  let target = byId(hash);
  // A saved setup link can outlive the acceptance that made it available.
  if (target?.matches("[data-requires]") && target.querySelector("input").disabled) {
    const token = target.dataset.requires.split(" ")[0];
    target = checklist.querySelector('[data-token="' + token + '"]')?.closest(".row");
  }
  const detail = target?.matches(".card, .row") && target;
  const panel = detail ? detail.closest("main > section") :
    panels.includes(target) ? target : byId("gallery");

  if (detail && panel === verify) verifyList.reveal(detail);
  if (detail && panel === checklist) profileList.reveal(detail);
  if (detail?.hidden && panel.id === "gallery") clearFilters();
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
for (const link of all("main a[href^='#']")) {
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
    for (const view of all(".row:not([hidden]) .entry-view:not([hidden])", group)) {
      lines.push(view.dataset.copy);
    }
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
  const summary = byId("viewer-mapping");
  const matches = all(".mapping", card);
  summary.replaceChildren("MacroFactor");
  for (const mapping of matches) {
    const name = mapping.querySelector(".app-name");
    summary.append(matches.length > 1 ? document.createElement("br") : " · ");
    if (name) summary.append(name.textContent, " ");
    summary.append(mapping.querySelector(".badge").cloneNode(true));
  }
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
