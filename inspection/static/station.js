const byId = id => document.getElementById(id);

function render(state) {
  byId("status").textContent = state.paused ? "Paused" : "Active";
  const last = state.last;
  byId("route").textContent = last?.route ?? "—";
  byId("label").textContent = last?.label ?? "—";
  byId("confidence").textContent = last?.confidence == null
    ? "—" : `${Math.round(last.confidence * 100)}%`;
  const frame = byId("frame");
  frame.hidden = !state.frame;
  byId("empty").hidden = Boolean(state.frame);
  byId("empty").textContent = last?.label === "camera unavailable"
    ? "Camera unavailable" : "Waiting for a capture";
  if (state.frame) frame.src = `data:image/png;base64,${state.frame}`;
  byId("message").textContent = state.message;
  byId("events").replaceChildren(...state.events.map(entry => {
    const item = document.createElement("li");
    item.textContent = `#${entry.sequence} ${entry.event} · ${entry.detail}`;
    return item;
  }));
}

async function update(url, options) {
  try {
    const response = await fetch(url, options);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Station request failed");
    render(data);
  } catch (error) {
    byId("message").textContent = error.message;
  }
}

for (const form of document.querySelectorAll("form")) {
  form.addEventListener("submit", async event => {
    event.preventDefault();
    const button = form.querySelector("button");
    button.disabled = true;
    try {
      await update(form.getAttribute("action"), { method: "POST", body: new FormData(form) });
    } finally {
      button.disabled = false;
    }
  });
}

update("/state");
